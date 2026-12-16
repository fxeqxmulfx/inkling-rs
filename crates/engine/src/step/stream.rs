//! The experts of a batch that the GPU's cache does not hold, which the GPU streams from the nodes while the nodes take
//! the others: those that the most of the batch's tokens chose, as many as the GPU copies over the bus in the time that
//! the nodes take the rest. Each node's experts are frozen, page-locked where they are, so that the GPU copies them at
//! the bus's speed while the node's threads read them. The GPU copies a round of experts at a time, of each node its
//! pairs' gate and up rows and its columns of down, in ik-cpu's layout; puts them back in the checkpoint's, in slots of
//! its own; and works out their pairs there, as it does those of its cache. The copies run beside the kernels, into
//! [`STAGES`] stages in turn: of a batch, those of the first rounds that it guesses while the GPU works out the
//! attention before; the others' while the cache's experts are worked out, and each round's after while the GPU puts
//! back and works out the rounds before.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use ik_cpu::Format::{Mxfp8, Nvfp4};
use ik_cpu::{Experts, Format, Matrix};
use ik_model::config::Hp;
use kernite_cuda::{Beside, Buffer, Cuda, Frozen, Grid, Part, Plain};
use kernite_graph_engine::Near;

use super::{Done, Kernels, ReadTerms, Scales, Terms, products, quantize, set_words};
use crate::Result;
use crate::experts::{self, Bank, Cached, NONE};
use crate::shape::EXPERTS;

/// The most experts that the GPU copies at once, and so the slots it has for them: a round, of a GPU of 3 GiB free
/// at least; of one of less, half as many, so that its stages take the memory of half as many of these.
pub const ROUND: usize = 4;

/// The stages that the GPU copies rounds into. Of 8192 tokens of a prompt, where the GPU guessed two rounds while it
/// worked out the attention before, with two the third round's copies began once the GPU had put back the first's,
/// after the cache's experts: and it waited for them 83 ms of 73 batches.
pub const STAGES: usize = 3;

/// What the nodes' and the GPU's parts of a batch's experts cost, in microseconds, as the engine measures them: a group
/// of up to 4 of an expert's tokens at the nodes, and an expert that the GPU streams, each of NVFP4 and of MXFP8.
pub struct Cost {
    group: [AtomicU32; 2],
    expert: [AtomicU32; 2],
}

impl Cost {
    /// What the format's expert costs the GPU, and its group the nodes.
    pub fn of(&self, format: Format) -> (f32, f32) {
        let (get, f) = (|a: &AtomicU32| f32::from_bits(a.load(Ordering::Relaxed)), usize::from(format == Mxfp8));
        (get(&self.expert[f]), get(&self.group[f]))
    }

    /// A node's call that took `seconds` for `groups` groups of the format's, of 16 at least: the cost of its group
    /// goes a quarter of the way to what it took.
    pub fn took(&self, format: Format, groups: usize, seconds: f64) {
        if groups >= 16 {
            let group = &self.group[usize::from(format == Mxfp8)];
            let was = f32::from_bits(group.load(Ordering::Relaxed));
            let now = (seconds * 1e6 / groups as f64) as f32;
            group.store((0.75 * was + 0.25 * now).to_bits(), Ordering::Relaxed);
        }
    }

    /// Has the GPU stream every expert of a batch that its cache does not hold: an expert costs it nothing.
    #[cfg(test)]
    pub fn stream_all(&self) {
        for a in &self.expert {
            a.store(0f32.to_bits(), Ordering::Relaxed);
        }
    }
}

/// Of a batch's picks of experts, `picked` of each, the experts that the GPU streams, into `order`: `first`, those
/// whose copies [`prefetch`](Stream::prefetch) began, then of the others that `held` gives no slot, the most picked
/// first, as many as make the longer of the two parts the shortest, the GPU's at `expert` each and the nodes' at
/// `group` each of their groups of 4 of an expert's tokens.
pub fn choose(
    picked: &[u32; EXPERTS],
    held: &[u32; EXPERTS],
    (expert, group): (f32, f32),
    first: &[usize],
    order: &mut Vec<usize>,
) {
    let picks: [u32; EXPERTS] =
        std::array::from_fn(|e| if held[e] == NONE && !first.contains(&e) { picked[e] } else { 0 });
    order.clear();
    order.extend((0..EXPERTS).filter(|&e| picks[e] > 0));
    order.sort_by_key(|&e| Reverse(picks[e]));
    let nodes = |e: &usize| picks[*e].div_ceil(4) as f32 * group;
    let mut left: f32 = order.iter().map(nodes).sum();
    let (mut best, mut least) = (0, left);
    for (k, e) in order.iter().enumerate() {
        left -= nodes(e);
        let longer = left.max((k + 1) as f32 * expert);
        if longer < least {
            (best, least) = (k + 1, longer);
        }
    }
    order.truncate(best);
    order.splice(0..0, first.iter().copied());
}

/// A matrix of each node's part of the experts, frozen, which the copies beside that read it hold as well.
type Frozen8 = Rc<Frozen<Arc<Experts<Near<u8>>>, u8>>;

/// The copies of a round's experts, of each matrix of each node, `[m * nodes + p]`, to a stage that they hold.
type Copies = Vec<Beside<Buffer<u8>, Frozen8>>;

/// A node's part of the vocabulary head, frozen, which the GPU copies its own back from as a long prompt's steps end.
pub type HeadPart = Rc<Frozen<Arc<Matrix<Near<u32>>>, u32>>;

/// The words of the vocabulary head that the GPU copies back at a visit's start, beside the step: of 883 MB, 37
/// pieces, fewer than a step's 48 visits.
const PIECE: usize = 6 << 20;

/// The vocabulary head that the GPU copies back from the nodes' `parts`, in order, a piece at a time: the words it
/// copied or copies, and the copy, or the memory it copies to where none runs.
struct Returning {
    parts: Vec<HeadPart>,
    at: usize,
    copy: Option<Beside<Buffer<u32>, HeadPart>>,
    to: Option<Buffer<u32>>,
}

impl Returning {
    /// Starts the copy of the next `most` words at most, of a part, where there are more.
    fn next(&mut self, cuda: &Cuda, most: usize) -> Done {
        let mut first = 0;
        for part in &self.parts {
            if self.at < first + part.len() {
                let (start, to) = (self.at - first, self.to.take().ok_or("no head to copy to")?);
                let end = part.len().min(start.saturating_add(most));
                self.copy = Some(cuda.copy_beside(to, Rc::clone(part), &[(self.at, start..end)])?);
                self.at += end - start;
                return Ok(());
            }
            first += part.len();
        }
        Ok(())
    }
}

/// A swap of a layer's cache, `(out, e)`: expert `e` takes the slot of `out`, or with no `out` its slot of the cache's
/// that it does not fill.
type Swap = (Option<usize>, usize);

/// Swaps of a layer's cache, a round's at most, and the copies of their experts `e` to a stage: the spare, or one of
/// the others.
struct Swaps {
    layer: usize,
    swaps: Vec<Swap>,
    copies: Copies,
    spare: bool,
}

/// What the GPU streams the experts with.
pub struct Stream {
    /// Each layer's experts at each node, of gate and up and of down, frozen once the nodes have them.
    frozen: Vec<Vec<[Frozen8; 2]>>,
    /// The stages that no copy holds: each the layout's bytes of a round's experts, of each matrix of each node,
    /// `[m * nodes + p]`, of `room` bytes, room for a round's experts of either format. There are [`STAGES`].
    stages: Vec<Vec<Buffer<u8>>>,
    /// The stage that swaps take beside, where no copy holds it: of a batch's steps, the only one, so that the
    /// stream keeps its [`STAGES`].
    spare: Vec<Vec<Buffer<u8>>>,
    /// Whether the steps are a batch's, whose experts the GPU streams.
    pub batching: bool,
    room: Vec<usize>,
    /// How many experts a round has.
    pub round: usize,
    /// The copies of the rounds queued that no round has joined, in order; and the layer and the experts in order
    /// whose rounds they are, and how many rounds of them are queued.
    copying: VecDeque<Copies>,
    queued: (usize, Vec<usize>, usize),
    /// The experts in order that each layer's last batch streamed.
    last: Vec<Vec<usize>>,
    /// The swaps of the caches whose experts no copy holds yet, of a layer and a round's at most each, in order; and
    /// those whose experts are copied to a stage, which [`land`](Stream::land) puts in their slots.
    waiting: VecDeque<(usize, Vec<Swap>)>,
    swapping: VecDeque<Swaps>,
    /// How many experts it has streamed.
    pub streamed: usize,
    /// The slots of a round's experts, of gate and up and of down, as a bank of either format has them: the codes,
    /// and the scales of NVFP4 and of MXFP8.
    codes: [Buffer<u32>; 2],
    halves: [Buffer<u16>; 2],
    bytes: [Buffer<u8>; 2],
    pub cost: Arc<Cost>,
    /// The vocabulary head that it copies back beside a long prompt's last step.
    head: Option<Returning>,
}

/// Of a matrix of an expert of each format, `m` 0 for gate and up and 1 for down: the rows of the checkpoint's and
/// the values of a row.
fn shape(hp: &Hp, m: usize) -> (usize, usize) {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    if m == 0 { (2 * nff, n) } else { (n, nff) }
}

/// The layout's bytes of node `p` of `nodes`'s part of an expert's matrix `m` of `format`.
fn laid(hp: &Hp, format: Format, m: usize, p: usize, nodes: usize) -> usize {
    let (n, w) = (hp.n_embd, experts::pairs(hp.n_ff_exp, p, nodes).len());
    if m == 0 { 2 * w * format.laid(n) } else { n * format.laid(w) }
}

impl Stream {
    /// The GPU's memory for the experts of `hp` at `nodes` nodes, in rounds of `round`, which streams none until
    /// [`freeze`](Stream::freeze).
    pub fn new(cuda: &Cuda, hp: &Hp, nodes: usize, round: usize) -> Result<Stream> {
        let formats = [Nvfp4, Mxfp8];
        let most = |m: usize, p: usize| formats.map(|f| laid(hp, f, m, p, nodes)).into_iter().max().unwrap_or(0);
        let room: Vec<usize> = (0..2 * nodes).map(|mp| round * most(mp / nodes, mp % nodes)).collect();
        let each = |m: usize, f: Format, of: usize| {
            let (rows, k) = shape(hp, m);
            round * rows * f.row(k)[of]
        };
        fn alloc<T: Plain>(cuda: &Cuda, len: usize) -> Result<Buffer<T>> {
            Ok(cuda.alloc(len.max(1))?)
        }
        let codes = [0, 1].map(|m| formats.map(|f| each(m, f, 0) / 4).into_iter().max().unwrap_or(0));
        let stage = || room.iter().map(|&bytes| alloc(cuda, bytes)).collect::<Result<Vec<_>>>();
        Ok(Stream {
            frozen: vec![],
            stages: (0..STAGES).map(|_| stage()).collect::<Result<_>>()?,
            spare: vec![stage()?],
            batching: false,
            room,
            round,
            copying: VecDeque::new(),
            queued: (0, vec![], 0),
            last: vec![],
            waiting: VecDeque::new(),
            swapping: VecDeque::new(),
            streamed: 0,
            codes: [alloc(cuda, codes[0])?, alloc(cuda, codes[1])?],
            halves: [alloc(cuda, each(0, Nvfp4, 1) / 2)?, alloc(cuda, each(1, Nvfp4, 1) / 2)?],
            bytes: [alloc(cuda, each(0, Mxfp8, 1))?, alloc(cuda, each(1, Mxfp8, 1))?],
            cost: Arc::new(Cost {
                group: [AtomicU32::new(100f32.to_bits()), AtomicU32::new(100f32.to_bits())],
                expert: [AtomicU32::new(0), AtomicU32::new(0)],
            }),
            head: None,
        })
    }

    /// Freezes each layer's experts at the nodes, `at_nodes`, for the GPU to stream, and measures the bus: an expert of
    /// each format costs its bytes at the speed of a copy of the stage's bytes from a node, and 20 µs of calls.
    pub fn freeze(&mut self, cuda: &Cuda, hp: &Hp, at_nodes: &[Vec<Arc<Experts<Near<u8>>>>]) -> Result<()> {
        for layer in at_nodes {
            let mut each = vec![];
            for node in layer {
                let gate_up = Rc::new(cuda.freeze(node.clone(), |e| e.laid(0))?);
                each.push([gate_up, Rc::new(cuda.freeze(node.clone(), |e| e.laid(1))?)]);
            }
            self.frozen.push(each);
        }
        let from = self.frozen.first().and_then(|l| l.last()).ok_or("no node's experts to stream")?;
        // The stage of the gate and up of the node that the experts are copied from.
        let nodes = self.room.len() / 2;
        let to = self.stages.first_mut().and_then(|s| s.get_mut(nodes - 1)).ok_or("no stage")?;
        let len = to.len().min(from[0].len());
        let mut speed = 0.0;
        for _ in 0..2 {
            let start = Instant::now();
            cuda.copy(&mut to.part_mut(..len)?, &from[0].part(..len)?)?;
            cuda.sync()?;
            speed = len as f64 / start.elapsed().as_secs_f64();
        }
        let nodes = at_nodes.first().map_or(1, Vec::len);
        for (f, format) in [Nvfp4, Mxfp8].into_iter().enumerate() {
            let bytes: usize = (0..2).flat_map(|m| (0..nodes).map(move |p| laid(hp, format, m, p, nodes))).sum();
            let micros = (bytes as f64 / speed * 1e6) as f32 + 20.0;
            self.cost.expert[f].store(micros.to_bits(), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Starts the swaps of each layer's cache, `swaps[i]` `(out, e)` each: the GPU copies each expert `e` from the
    /// nodes beside the runs, as many of a layer's at a time as a stage holds, into the stages that no copy holds, of
    /// a batch's steps the spare alone, and [`land`](Stream::land) puts them in the slots of the experts `out`. A swap
    /// that takes the host's reads of the checkpoint and a wait for the copies between two runs kept the GPU waiting
    /// 80 ms after a prompt, where it put 81 experts in the cache, and 12 to 24 ms after each 32 tokens of the next
    /// 100. Of a prompt of 8192 tokens in 4 steps, where the swaps after a step took the stages that the next streams
    /// in, it waited 106 ms for them, and 1.86 s took 1.79 with a spare.
    pub fn swap(&mut self, cuda: &Cuda, swaps: &[Vec<(usize, usize)>]) -> Done {
        for (layer, swaps) in swaps.iter().enumerate() {
            for round in swaps.chunks(self.holds(layer)) {
                self.waiting.push_back((layer, round.iter().map(|&(out, e)| (Some(out), e)).collect()));
            }
        }
        self.copy_swaps(cuda)
    }

    /// Starts to fill the slots that the caches have and do not fill, with the experts `coming` that
    /// [`grow`](experts::grow) gives, `(layer, e, slot)` each, as [`swap`](Stream::swap) does swaps. The host read
    /// them from the checkpoint and the GPU waited 74 ms, where a decoding's steps gave the cache the memory of a
    /// batch's and it took 90 experts more.
    pub fn fill(&mut self, cuda: &Cuda, coming: &[(usize, usize, usize)]) -> Done {
        for layer in coming.chunk_by(|a, b| a.0 == b.0) {
            for round in layer.chunks(self.holds(layer[0].0)) {
                self.waiting.push_back((round[0].0, round.iter().map(|&(_, e, _)| (None, e)).collect()));
            }
        }
        self.copy_swaps(cuda)
    }

    /// Starts to copy the vocabulary head back into `to` from the nodes' `parts`, in order, beside the steps: a piece
    /// at each visit's start, as [`head_piece`](Stream::head_piece) starts them, while the attention leaves the bus
    /// idle.
    pub fn return_head(&mut self, to: Buffer<u32>, parts: Vec<HeadPart>) {
        self.head = Some(Returning { parts, at: 0, copy: None, to: Some(to) });
    }

    /// Starts the copy of the next piece of the head that it copies back, where the one before has ended.
    pub fn head_piece(&mut self, cuda: &Cuda) -> Done {
        let Some(head) = &mut self.head else { return Ok(()) };
        if let Some(copy) = &head.copy
            && !copy.done()?
        {
            return Ok(());
        }
        if let Some(copy) = head.copy.take() {
            head.to = Some(copy.wait()?.0.into_inner());
        }
        head.next(cuda, PIECE)
    }

    /// The vocabulary head that it copied back, where it did, for the work that the GPU is given after the call, which
    /// waits for the copies: of the pieces left, those start now. The host waits for none.
    pub fn head(&mut self, cuda: &Cuda) -> Result<Option<Buffer<u32>>> {
        let Some(mut head) = self.head.take() else { return Ok(None) };
        let words: usize = head.parts.iter().map(|p| p.len()).sum();
        loop {
            if let Some(copy) = head.copy.take() {
                head.to = Some(copy.join()?.0);
            }
            if head.at >= words {
                return Ok(head.to);
            }
            head.next(cuda, usize::MAX)?;
        }
    }

    /// The experts of `layer` that a stage holds: a round's of the larger format, and more of the smaller.
    fn holds(&self, layer: usize) -> usize {
        let Some(frozen) = self.frozen.get(layer) else { return self.round };
        let each = |mp: usize| frozen.get(mp % frozen.len()).map_or(0, |f| f[mp / frozen.len()].len() / EXPERTS);
        self.room.iter().enumerate().map(|(mp, &room)| room / each(mp).max(1)).min().unwrap_or(self.round).max(1)
    }

    /// Whether it has swaps whose experts it has not put in their slots.
    pub fn swapping(&self) -> bool {
        !(self.waiting.is_empty() && self.swapping.is_empty())
    }

    /// Starts the copies of the swaps waiting, as many rounds as there are stages that no copy holds: of a batch's
    /// steps, the spare's alone.
    fn copy_swaps(&mut self, cuda: &Cuda) -> Done {
        while !self.waiting.is_empty() {
            let (stage, spare) = match (self.spare.pop(), self.batching) {
                (Some(stage), _) => (stage, true),
                (None, true) => break,
                (None, false) => match self.stages.pop() {
                    Some(stage) => (stage, false),
                    None => break,
                },
            };
            let (layer, swaps) = self.waiting.pop_front().ok_or("no swaps waiting")?;
            let frozen = self.frozen.get(layer).ok_or("a layer past the frozen experts")?;
            let nodes = frozen.len();
            let mut copies = Vec::with_capacity(stage.len());
            for (mp, to) in stage.into_iter().enumerate() {
                let from = &frozen.get(mp % nodes).ok_or("a node past the frozen experts")?[mp / nodes];
                let each = from.len() / EXPERTS;
                let pieces: Vec<_> =
                    swaps.iter().enumerate().map(|(z, &(_, e))| (z * each, e * each..(e + 1) * each)).collect();
                copies.push(cuda.copy_beside(to, Rc::clone(from), &pieces)?);
            }
            self.swapping.push_back(Swaps { layer, swaps, copies, spare });
        }
        Ok(())
    }

    /// Puts in their slots of the caches, `cached`, the experts of the swaps whose copies have ended, or with `all` of
    /// every swap started, and of a batch's steps of every swap started before one of the stages that the stream
    /// takes, as the GPU puts back the experts it streams, in the kernels' order: the work before sees the experts
    /// that the slots held, and the work after the experts swapped in, as the tables and the nodes then say, so that
    /// no node's work may be in flight.
    pub fn land(&mut self, (cuda, k, hp): (&Cuda, &Kernels, &Hp), cached: &[RefCell<Cached>], all: bool) -> Done {
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        loop {
            let Some(front) = self.swapping.front() else { return Ok(()) };
            let mut ended = true;
            for copy in &front.copies {
                ended = ended && copy.done()?;
            }
            let taken = self.batching && self.swapping.iter().any(|s| !s.spare);
            if !(all || ended || taken) {
                return Ok(());
            }
            let Swaps { layer, swaps, copies, spare } = self.swapping.pop_front().ok_or("no swaps copied")?;
            let mut stage = Vec::with_capacity(copies.len());
            for copy in copies {
                stage.push(copy.join()?.0);
            }
            let frozen = self.frozen.get(layer).ok_or("a layer past the frozen experts")?;
            let nodes = frozen.len();
            let mut c = cached.get(layer).ok_or("a layer past the caches")?.borrow_mut();
            let (format, slot_each, before) = (c.format, c.each(hp), c.held.all());
            for (z, &(out, e)) in swaps.iter().enumerate() {
                let place = c.place(out, e)?;
                let slot = place.0;
                for (mp, laid) in stage.iter().enumerate() {
                    let (p, m) = (mp % nodes, mp / nodes);
                    let pairs = experts::pairs(nff, p, nodes);
                    let each = frozen.get(p).ok_or("a node past the frozen experts")?[m].len() / EXPERTS;
                    let per = [n / 64, nff / 64][m];
                    let (g, [groups, rows, base]) = node(format, m, per, &pairs, n, 1);
                    let laid = laid.part(z * each..(z + 1) * each)?;
                    let p = [per, groups, rows, shape(hp, m).0 * per, base, each, 1].map(|x| x as u32);
                    let [words, scales] = slot_each[m];
                    let (words, scales) = (slot * words..(slot + 1) * words, slot * scales..(slot + 1) * scales);
                    let bank = if m == 0 { &mut c.gate_up } else { &mut c.down };
                    put(k, format, m, g, &laid, bank, (words, scales), p)?;
                }
                c.put_in((out, e), place);
            }
            let held = c.held.all();
            retable(k, &mut c.table, &before, &held)?;
            drop(c);
            if spare {
                self.spare.push(stage)
            } else {
                self.stages.push(stage)
            }
            self.copy_swaps(cuda)?;
        }
    }

    /// Starts the copies of the experts of `order` of layer `ip`, whose rounds [`run`](Stream::run) works out: those of
    /// the first rounds, a stage's each, beside the work that the GPU is given after. The copies of the rounds that
    /// `order` starts with, which [`prefetch`](Stream::prefetch) began, are kept; those of other rounds that no run
    /// joined are waited for, and their stages kept.
    pub fn begin(&mut self, cuda: &Cuda, ip: usize, order: &[usize]) -> Done {
        let (layer, ref queued, rounds) = self.queued;
        let kept = self.copying.len();
        let rounds_of = |o: &[usize]| o.chunks(self.round).take(kept).map(<[usize]>::to_vec).collect::<Vec<_>>();
        let begun = layer == ip && rounds == kept && rounds_of(order) == rounds_of(queued);
        if self.last.len() <= ip {
            self.last.resize(ip + 1, vec![]);
        }
        self.last[ip] = order.to_vec();
        if begun {
            self.queued = (ip, order.to_vec(), kept);
            return self.queue(cuda);
        }
        self.start(cuda, ip, order)
    }

    /// Guesses the experts of layer `ip` that a batch streams, before its routing has chosen any, into `guess`, and
    /// starts their copies, while the GPU works out the attention before them and the bus is idle: those that the
    /// layer's last batch streamed that `held` gives no slot, in whole rounds, of a stage but one's at most. Of 8192
    /// tokens of a prompt, 91% of the guesses of a layer's experts from those of the batch before were streamed, and
    /// 83% from a visit before of the same batch; the prompt took 1.88 s, and 1.90 with no guesses. Guesses made
    /// whole of the most used experts left gained nothing, and a fourth stage lost 2%.
    pub fn prefetch(&mut self, cuda: &Cuda, ip: usize, held: &[u32; EXPERTS], guess: &mut Vec<usize>) -> Done {
        guess.clear();
        let last = self.last.get(ip).map_or(&[][..], Vec::as_slice);
        guess.extend(last.iter().copied().filter(|&e| held[e] == NONE).take((STAGES - 1) * self.round));
        guess.truncate(guess.len() / self.round * self.round);
        if guess.is_empty() {
            return Ok(());
        }
        self.start(cuda, ip, guess)
    }

    /// Starts the copies of the first rounds of `order` of layer `ip`, as [`begin`](Stream::begin) does, once those
    /// of the rounds that no run joined have ended.
    fn start(&mut self, cuda: &Cuda, ip: usize, order: &[usize]) -> Done {
        while let Some(copies) = self.copying.pop_front() {
            let mut stage = vec![];
            for copy in copies {
                stage.push(copy.wait()?.0.into_inner());
            }
            self.stages.push(stage);
        }
        self.queued = (ip, order.to_vec(), 0);
        self.queue(cuda)
    }

    /// Queues the copies of the rounds after those queued, as many as there are stages that no copy holds, after the
    /// work that the GPU was given so far: of each matrix of each node, its part of each of the round's experts in
    /// turn. A stage that an error lost is made again.
    fn queue(&mut self, cuda: &Cuda) -> Done {
        let (ip, ref order, ref mut rounds) = self.queued;
        let frozen = self.frozen.get(ip).ok_or("a layer past the frozen experts")?;
        let nodes = frozen.len();
        while let Some(round) = order.chunks(self.round).nth(*rounds) {
            if self.stages.len() + self.copying.len() < STAGES {
                let stage = self.room.iter().map(|&bytes| Ok(cuda.alloc(bytes.max(1))?));
                self.stages.push(stage.collect::<Result<Vec<_>>>()?);
            }
            let Some(stage) = self.stages.pop() else { break };
            let mut copies = Vec::with_capacity(stage.len());
            for (mp, to) in stage.into_iter().enumerate() {
                let from = &frozen.get(mp % nodes).ok_or("a node past the frozen experts")?[mp / nodes];
                let each = from.len() / EXPERTS;
                let pieces: Vec<_> =
                    round.iter().enumerate().map(|(z, &e)| (z * each, e * each..(e + 1) * each)).collect();
                copies.push(cuda.copy_beside(to, Rc::clone(from), &pieces)?);
            }
            self.copying.push_back(copies);
            *rounds += 1;
        }
        Ok(())
    }

    /// Streams the experts of `order` of layer `ip`, whose cache is `c`, a round at a time, and works out their
    /// pairs: those of round `r`'s experts are its `counts[r]` items, after those of the rounds before, from item
    /// `first` on of `items` and `toks`, as `group` gives them, of the tokens of `x` `[tokens][n]`, into their rows of
    /// `act` and `y`. The copies of the experts are those that [`begin`](Stream::begin) started, begun now where it was
    /// not called for them: each round's work waits for its copies, and the copies of the round a stage's after start
    /// then.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        (cuda, k, hp): (&Cuda, &Kernels, &Hp),
        c: &Cached,
        ip: usize,
        (order, counts, first): (&[usize], &[u32], usize),
        (items, toks): (&Part<&Buffer<u32>>, &Part<&Buffer<u32>>),
        (x, x_terms): (&Part<&Buffer<f32>>, ReadTerms<'_, '_>),
        (act, y, terms): (&mut Part<&mut Buffer<f32>>, &mut Part<&mut Buffer<f32>>, Terms<'_, '_>),
        tokens: usize,
    ) -> Done {
        // Begun where its rounds are queued, none joined yet.
        let (layer, ref queued, rounds) = self.queued;
        if (layer, queued.as_slice(), rounds) != (ip, order, self.copying.len()) || rounds == 0 {
            self.begin(cuda, ip, order)?;
        }
        let (qc, qs, qg) = terms;
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        // An expert's bytes of each matrix at each node in the layer's format, as the copies lay them in a stage: less
        // than the stage's room for one, which is for either format.
        let frozen = self.frozen.get(ip).ok_or("a layer past the frozen experts")?;
        let eaches: Vec<[usize; 2]> = frozen.iter().map(|f| f.each_ref().map(|m| m.len() / EXPERTS)).collect();
        let nodes = eaches.len();
        let mut first = first;
        for (round, &count) in order.chunks(self.round).zip(counts) {
            let copies = self.copying.pop_front().ok_or("a round's experts that no copy holds")?;
            let mut stage = Vec::with_capacity(copies.len());
            for copy in copies {
                stage.push(copy.join()?.0);
            }
            for (mp, laid) in stage.iter().enumerate() {
                let (p, m) = (mp % nodes, mp / nodes);
                let pairs = experts::pairs(nff, p, nodes);
                let each = eaches[p][m];
                let per = [n / 64, nff / 64][m];
                let (g, [groups, rows, base]) = node(c.format, m, per, &pairs, n, round.len());
                let laid = laid.part(..round.len() * each)?;
                let p = [per, groups, rows, shape(hp, m).0 * per, base, each, round.len()].map(|x| x as u32);
                let into = (&mut self.codes[m], &mut self.halves[m], &mut self.bytes[m]);
                unlay(k, c.format, m, g, &laid, into, p)?;
            }
            // The round [`STAGES`] after is copied to this stage once the GPU has put this round's experts back.
            self.stages.push(stage);
            self.queue(cuda)?;
            let count = count as usize;
            let (to, end) = (first, first + count);
            let mine = (&items.part(2 * to..2 * end)?, &toks.part(32 * to..32 * end)?);
            let scales = |m: usize| match c.format {
                Nvfp4 => Scales::Nvfp4(&self.halves[m]),
                Mxfp8 => Scales::Mxfp8(&self.bytes[m]),
            };
            // Of halves two a word, 32 pairs an item.
            let mut a = act.part_mut(16 * to * nff..16 * end * nff)?;
            let (gu, down) = ((&self.codes[0], scales(0)), (&self.codes[1], scales(1)));
            products::<1>(k, hp, gu, &c.factors[0], self.round, mine, x, &mut a, count, tokens, x_terms)?;
            let mut out = y.part_mut(16 * to * n..16 * end * n)?;
            quantize::<0>(k, hp, c.format, &a, 32 * count, (&mut *qc, &mut *qs, &mut *qg))?;
            let q = (&*qc, &*qs, &*qg);
            products::<0>(k, hp, down, &c.factors[1], self.round, mine, &a, &mut out, count, tokens, q)?;
            (first, self.streamed) = (end, self.streamed + round.len());
        }
        Ok(())
    }
}

/// The grid of [`unlay`] of `many` experts' matrix `m` of rows of `per` groups of a node of `pairs`, rows of `n` values
/// of down, and its groups a row, rows and first group: of NVFP4 a block's tiles of 8 rows, as the bank has them,
/// [`ik_gpu::experts::nvfp4_run`], its first group 8 times a row's.
fn node(format: Format, m: usize, per: usize, pairs: &Range<usize>, n: usize, many: usize) -> (Grid, [usize; 3]) {
    let tile = if format == Nvfp4 { 8 } else { 1 };
    let (groups, rows, base) = match m {
        0 => (per, 2 * pairs.len(), 2 * pairs.start * per),
        _ => (pairs.len() / 64, n, tile * pairs.start / 64),
    };
    (Grid::of([groups.div_ceil(32), rows / tile, many], [32, tile, 1]), [groups, rows, base])
}

/// Puts back a round's experts of matrix `m`, gate and up where 0, else down, as the bank has them: from `laid`,
/// in ik-cpu's layout of `format`, into `codes` and the format's scales, `halves` or `bytes`, by `unlay_nvfp4` or
/// `unlay_mxfp8` on `g`, `p` the kernel's numbers from `per` on.
fn unlay(
    k: &Kernels,
    format: Format,
    m: usize,
    g: Grid,
    laid: &Part<&Buffer<u8>>,
    (codes, halves, bytes): (&mut Buffer<u32>, &mut Buffer<u16>, &mut Buffer<u8>),
    p: [u32; 7],
) -> Done {
    let ([per, count, rows, slot, base, each, many], ex) = (p, &k.experts);
    match (format, m) {
        (Nvfp4, 0) => ex.unlay_nvfp4::<1>(g, laid, codes, halves, per, count, rows, slot, base, each, many)?,
        (Nvfp4, _) => ex.unlay_nvfp4::<0>(g, laid, codes, halves, per, count, rows, slot, base, each, many)?,
        (Mxfp8, 0) => ex.unlay_mxfp8::<1>(g, laid, codes, bytes, per, count, rows, slot, base, each, many)?,
        (Mxfp8, _) => ex.unlay_mxfp8::<0>(g, laid, codes, bytes, per, count, rows, slot, base, each, many)?,
    }
    Ok(())
}

/// Writes the words of `table` that `held` has and `before` had not: the slots of a round of swaps, by [`set_words`],
/// with no wait of the host, where a copy of the whole table waited behind the swaps' copies over the bus.
fn retable(k: &Kernels, table: &mut Buffer<u32>, before: &[u32; EXPERTS], held: &[u32; EXPERTS]) -> Done {
    let changed: Vec<[u32; 2]> = (0..EXPERTS).filter(|&e| before[e] != held[e]).map(|e| [e as u32, held[e]]).collect();
    set_words(k, table, EXPERTS, &changed)
}

/// Puts back an expert's matrix `m` from `laid` into a slot of `bank`, its codes `words` and its scales `scales`, as
/// [`unlay`] does a round's.
#[allow(clippy::too_many_arguments)]
fn put(
    k: &Kernels,
    format: Format,
    m: usize,
    g: Grid,
    laid: &Part<&Buffer<u8>>,
    bank: &mut Bank,
    (words, scales): (Range<usize>, Range<usize>),
    p: [u32; 7],
) -> Done {
    let ([per, count, rows, slot, base, each, many], ex) = (p, &k.experts);
    match (bank, format, m) {
        (Bank::Nvfp4(codes, halves), Nvfp4, _) => {
            let (codes, halves) = (&mut codes.part_mut(words)?, &mut halves.part_mut(scales)?);
            match m {
                0 => ex.unlay_nvfp4::<1>(g, laid, codes, halves, per, count, rows, slot, base, each, many)?,
                _ => ex.unlay_nvfp4::<0>(g, laid, codes, halves, per, count, rows, slot, base, each, many)?,
            }
        }
        (Bank::Mxfp8(codes, bytes), Mxfp8, _) => {
            let (codes, bytes) = (&mut codes.part_mut(words)?, &mut bytes.part_mut(scales)?);
            match m {
                0 => ex.unlay_mxfp8::<1>(g, laid, codes, bytes, per, count, rows, slot, base, each, many)?,
                _ => ex.unlay_mxfp8::<0>(g, laid, codes, bytes, per, count, rows, slot, base, each, many)?,
            }
        }
        _ => return Err("a bank of another format".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{EXPERTS, NONE, choose};

    /// The experts whose copies began come first, as they are, and the others after them as the costs choose them:
    /// of four picked, one held, and a guess of one of them and one not picked, with an expert that costs the GPU
    /// nothing all the others; with one that costs the GPU as much as the nodes' groups of the first, that one alone.
    #[test]
    fn the_guessed_experts_come_first_and_the_costs_choose_the_others() {
        let (mut picked, mut held) = ([0u32; EXPERTS], [NONE; EXPERTS]);
        for (e, picks) in [(1, 40), (2, 30), (3, 20), (4, 10)] {
            picked[e] = picks;
        }
        held[2] = 0;
        let mut order = vec![];
        choose(&picked, &held, (0.0, 100.0), &[3, 9], &mut order);
        assert_eq!(order, [3, 9, 1, 4]);
        choose(&picked, &held, (1000.0, 100.0), &[3, 9], &mut order);
        assert_eq!(order, [3, 9, 1]);
        choose(&picked, &held, (0.0, 100.0), &[], &mut order);
        assert_eq!(order, [1, 3, 4]);
    }
}
