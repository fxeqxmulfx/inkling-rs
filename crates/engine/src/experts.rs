//! The routed experts of each layer: those that the GPU's cache holds, in its slots, as the checkpoint has them,
//! NVFP4's in tiles of 8 rows, [`banked`], and all of them at the CPU's NUMA nodes, each node a range of each expert's
//! pairs, in ik-cpu's layout, for those that the cache does not hold. The cache holds as many of each layer as the
//! memory of the GPU that the rest leaves: it gives some back as the caches of K and V grow, and takes them again, from
//! the checkpoint, as they shrink. The nodes count the experts the routing chooses, and the engine puts the most used
//! in the cache in the place of the least.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use ik_cpu::{Experts, Format, Source};
use ik_model::checkpoint::{Checkpoint, Dtype};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda, Plain, Unified};
use kernite_graph_engine::{Near, Node};
use zerocopy::IntoBytes;

use crate::shape::EXPERTS;
use crate::{Error, Result};

/// What `table` holds of an expert that the cache does not: a number not below any count of slots.
pub const NONE: u32 = u32::MAX;

/// The slot of each expert of a layer, or [`NONE`], as the host has it: the nodes' threads read it as they run a step,
/// and the engine changes it between steps.
pub struct Held([AtomicU32; EXPERTS]);

impl Held {
    /// No expert held.
    fn new() -> Held {
        Held(std::array::from_fn(|_| AtomicU32::new(NONE)))
    }

    /// The slot of expert `e`, or [`NONE`], as of one past the layer's experts.
    pub fn get(&self, e: usize) -> u32 {
        self.0.get(e).map_or(NONE, |slot| slot.load(Ordering::Relaxed))
    }

    /// Makes `slot` the slot of expert `e`.
    fn set(&self, e: usize, slot: u32) {
        if let Some(at) = self.0.get(e) {
            at.store(slot, Ordering::Relaxed);
        }
    }

    /// The slot of each expert.
    pub fn all(&self) -> [u32; EXPERTS] {
        std::array::from_fn(|e| self.get(e))
    }
}

/// A layer's experts as the checkpoint has them: the codes and the scales of gate_up and of down, each
/// `[experts][rows][.]`, and the factors of each expert's two.
pub struct Checkpointed {
    pub format: Format,
    pub codes: [Vec<u8>; 2],
    pub scales: [Vec<u8>; 2],
    pub factors: [Vec<f32>; 2],
}

/// The codes and scales of the experts of a matrix that the cache holds, `[slots][rows][.]` as [`banked`] has them: the
/// codes as words, and the scales as the kernel of the format reads them, two E4M3 in a `u16` and a UE8M0 a byte. Its
/// buffers are reserved for all of a layer's experts, and have memory for the slots it has: none where it has none, as
/// a step then lends them to no kernel.
pub enum Bank {
    Nvfp4(Buffer<u32>, Buffer<u16>),
    Mxfp8(Buffer<u32>, Buffer<u8>),
}

impl Bank {
    /// The bank of the matrices of `format` of `rows` rows of `k` values, with no slot.
    fn new(cuda: &Cuda, format: Format, rows: usize, k: usize) -> Result<Bank> {
        let [qw, sw] = format.row(k);
        let (codes, scales) = (EXPERTS * rows * qw / 4, EXPERTS * rows * sw);
        let mut bank = match format {
            Format::Nvfp4 => Bank::Nvfp4(cuda.reserve(codes)?, cuda.reserve(scales / 2)?),
            Format::Mxfp8 => Bank::Mxfp8(cuda.reserve(codes)?, cuda.reserve(scales)?),
        };
        bank.resize(0, [0, 0])?;
        Ok(bank)
    }

    /// Makes it have `slots` slots, each of `each` codes and scales; those it keeps are as they were.
    fn resize(&mut self, slots: usize, each: [usize; 2]) -> Result<()> {
        fn set<T: Plain>(buffer: &mut Buffer<T>, len: usize) -> Result<()> {
            Ok(if len > buffer.len() { buffer.grow(len) } else { buffer.shrink(len) }?)
        }
        match self {
            Bank::Nvfp4(codes, scales) => set(codes, slots * each[0]).and_then(|()| set(scales, slots * each[1])),
            Bank::Mxfp8(codes, scales) => set(codes, slots * each[0]).and_then(|()| set(scales, slots * each[1])),
        }
    }

    /// Writes to slot `slot` an expert's `codes` and `scales` of the matrix, as [`banked`] has them.
    fn write(&mut self, slot: usize, codes: &[u8], scales: &[u8]) -> Result<()> {
        fn put<T: Plain>(buffer: &mut Buffer<T>, slot: usize, data: &[T]) -> Result<()> {
            let at = slot * data.len();
            Ok(buffer.part_mut(at..at + data.len())?.write(data)?)
        }
        let words: Vec<u32> = codes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
        match self {
            Bank::Nvfp4(c, s) => {
                put(c, slot, &words)?;
                put(s, slot, &scales.as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p)).collect::<Vec<_>>())
            }
            Bank::Mxfp8(c, s) => put(c, slot, &words).and_then(|()| put(s, slot, scales)),
        }
    }
}

/// Fills an expert's codes and scales of a matrix, as the checkpoint has them: `fill(expert, matrix, codes, scales)`,
/// of gate_up, 0, or down, 1.
pub type Fill<'a> = dyn FnMut(usize, usize, &mut [u8], &mut [u8]) -> Result<()> + 'a;

/// The experts of a layer that the GPU's cache holds: the first `slots` of its order, each in the slot of its place in
/// it.
pub struct Cached {
    pub format: Format,
    /// The layer's experts, the most used first.
    order: Vec<usize>,
    pub slots: usize,
    /// The slot of each expert, or [`NONE`]: on the GPU, and as the host has it.
    pub table: Buffer<u32>,
    pub held: Arc<Held>,
    pub gate_up: Bank,
    pub down: Bank,
    /// The factor of each expert's gate_up and down, `[128]` each.
    pub factors: [Buffer<f32>; 2],
}

impl Cached {
    /// The cache of a layer of `format` and of the `factors` of its experts, which holds none of them, and holds them
    /// in `order`, the most used first.
    pub fn new(cuda: &Cuda, hp: &Hp, format: Format, factors: &[Vec<f32>; 2], order: Vec<usize>) -> Result<Cached> {
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        let [gf, df] = [0, 1].map(|m| cuda.upload(&factors[m]));
        Ok(Cached {
            format,
            order,
            slots: 0,
            table: cuda.upload(&[NONE; EXPERTS])?,
            held: Arc::new(Held::new()),
            gate_up: Bank::new(cuda, format, 2 * nff, n)?,
            down: Bank::new(cuda, format, n, nff)?,
            factors: [gf?, df?],
        })
    }

    /// The bytes of the GPU's memory that a slot takes.
    pub fn slot_bytes(&self, hp: &Hp) -> usize {
        slot_bytes(hp, self.format)
    }

    /// The bytes of the GPU's memory that the banks of `slots` slots take: whole granules, of `granule` bytes.
    fn mapped(&self, hp: &Hp, slots: usize, granule: usize) -> usize {
        let ([gu, d], scale) = (self.each(hp), if self.format == Format::Nvfp4 { 2 } else { 1 });
        let buffers = [(gu[0], 4), (gu[1], scale), (d[0], 4), (d[1], scale)];
        buffers.iter().map(|&(each, size)| (slots * each * size).next_multiple_of(granule)).sum()
    }

    /// The codes and scales of a slot of gate_up and of down, as the banks hold them.
    pub fn each(&self, hp: &Hp) -> [[usize; 2]; 2] {
        each(hp, self.format)
    }

    /// Writes expert `e`'s gate_up and down to slot `slot`, with what `fill` gives.
    fn write(&mut self, hp: &Hp, slot: usize, e: usize, fill: &mut Fill) -> Result<()> {
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        for (m, rows, k) in [(0, 2 * nff, n), (1, n, nff)] {
            let [qw, sw] = self.format.row(k);
            let (mut codes, mut scales) = (vec![0; rows * qw], vec![0; rows * sw]);
            fill(e, m, &mut codes, &mut scales)?;
            banked(self.format, m, k, &mut codes, &mut scales)?;
            let bank = if m == 0 { &mut self.gate_up } else { &mut self.down };
            bank.write(slot, &codes, &scales)?;
        }
        Ok(())
    }

    /// Takes slots, so that it holds the first `slots` of its order, those that it did not, with what `fill` gives.
    pub fn grow(&mut self, hp: &Hp, slots: usize, fill: &mut Fill) -> Result<()> {
        let slots = slots.min(EXPERTS);
        if slots <= self.slots {
            return Ok(());
        }
        let [gu, d] = self.each(hp);
        self.gate_up.resize(slots, gu)?;
        self.down.resize(slots, d)?;
        for slot in self.slots..slots {
            self.write(hp, slot, self.order[slot], fill)?;
            self.held.set(self.order[slot], slot as u32);
        }
        self.slots = slots;
        Ok(self.table.write(&self.held.all())?)
    }

    /// The swaps that put in the cache experts used more than some it holds, by `uses` of each, `most` at most, as
    /// [`swaps`] chooses them.
    pub fn swaps(&self, uses: &[u32; EXPERTS], most: usize) -> Vec<(usize, usize)> {
        swaps(&self.order[..self.slots], &self.order[self.slots..], uses, most)
    }

    /// Of a swap of expert `out`, which the cache holds, for `e`, which it does not: the slot of `out`, which `e`
    /// takes, and the place of `e` in the order. With no `out`, the slot is that of the place of `e`, which the cache
    /// has, as [`grow`] gives it, and does not fill.
    pub fn place(&self, out: Option<usize>, e: usize) -> Result<(usize, usize)> {
        let at = self.order.iter().position(|&x| x == e).ok_or("an expert past the order")?;
        match out {
            Some(out) if at >= self.slots && (self.held.get(out) as usize) < self.slots => {
                Ok((self.held.get(out) as usize, at))
            }
            None if at < self.slots && self.held.get(e) == NONE => Ok((at, at)),
            Some(out) => {
                Err(format!("expert {e} put in the place of {out}: the cache holds the first, or not the second")
                    .into())
            }
            None => Err(format!("expert {e} put in its slot: the cache has none for it, or holds it").into()),
        }
    }

    /// Has expert `e` hold `slot`, of `out` if there is one, as [`place`](Cached::place) gives them, once its bytes
    /// are there: the expert of a slot is the one at its place in the order. The table on the GPU is as it was.
    pub fn put_in(&mut self, (out, e): (Option<usize>, usize), (slot, at): (usize, usize)) {
        self.order.swap(slot, at);
        if let Some(out) = out {
            self.held.set(out, NONE);
        }
        self.held.set(e, slot as u32);
    }

    /// Puts the experts that it does not hold in the order of their `uses`, the most used first, which
    /// [`grow`](Cached::grow) takes them in.
    pub fn prefer(&mut self, uses: &[u32; EXPERTS]) {
        if let Some(others) = self.order.get_mut(self.slots..) {
            others.sort_by_key(|&e| Reverse(uses[e]));
        }
    }

    /// Gives slots back, so that it holds the first `slots` of its order.
    pub fn shrink(&mut self, hp: &Hp, slots: usize) -> Result<()> {
        if slots >= self.slots {
            return Ok(());
        }
        for &e in &self.order[slots..self.slots] {
            self.held.set(e, NONE);
        }
        self.table.write(&self.held.all())?;
        self.slots = slots;
        let [gu, d] = self.each(hp);
        self.gate_up.resize(slots, gu)?;
        self.down.resize(slots, d)
    }
}

/// The codes and scales of a slot of gate_up and of down of a layer of `format`, as the banks hold them: the codes as
/// words, and the scales as elements of the bank of the format.
fn each(hp: &Hp, format: Format) -> [[usize; 2]; 2] {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    [(2 * nff, n), (n, nff)].map(|(rows, k)| {
        let [qw, sw] = format.row(k);
        [rows * qw / 4, if format == Format::Nvfp4 { rows * sw / 2 } else { rows * sw }]
    })
}

/// The experts that a round of swaps reads into the stage at once, for the GPU to copy them from there before the
/// next are read.
const STAGED: usize = 8;

/// Page-locked memory that the experts coming into the caches are read into from the checkpoint, by threads at once,
/// and that the GPU copies them from: of each type of the banks' elements, as much as [`STAGED`] experts of either
/// format take.
pub struct Stage {
    words: Unified<'static, u32>,
    halves: Unified<'static, u16>,
    bytes: Unified<'static, u8>,
}

impl Stage {
    /// The stage of the experts of `hp`, made as the engine loads: the driver takes some milliseconds to lock each
    /// megabyte of it, which a round of swaps would wait for.
    pub fn new(cuda: &Cuda, hp: &Hp) -> Result<Stage> {
        let sum = |format| {
            let [[gw, gs], [dw, ds]] = each(hp, format);
            [gw + dw, gs + ds]
        };
        let ([nw, ns], [mw, ms]) = (sum(Format::Nvfp4), sum(Format::Mxfp8));
        Ok(Stage {
            words: cuda.pinned(STAGED * nw.max(mw))?,
            halves: cuda.pinned(STAGED * ns)?,
            bytes: cuda.pinned(STAGED * ms)?,
        })
    }
}

/// What `mutex` guards, whether or not a thread panicked with it.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The first `len` of `rest`, which keeps those after.
fn take<'a, T>(rest: &mut &'a mut [T], len: usize) -> Result<&'a mut [T]> {
    let (first, after) = std::mem::take(rest).split_at_mut_checked(len).ok_or("a stage too small")?;
    *rest = after;
    Ok(first)
}

/// A matrix of an expert coming into a layer's cache: the layer, its format, the expert and the matrix, the slot, and
/// where in the stage its codes and scales go, as words and as the scales' type.
struct Coming {
    i: usize,
    format: Format,
    e: usize,
    m: usize,
    slot: usize,
    words: Range<usize>,
    scales: Range<usize>,
}

/// Has the GPU copy elements `from` of `stage` to elements `to` of `bank`.
fn put<T: Plain>(
    cuda: &Cuda,
    bank: &mut Buffer<T>,
    to: Range<usize>,
    stage: &Unified<'static, T>,
    from: Range<usize>,
) -> Result<()> {
    let mut to = bank.part_mut(to)?;
    Ok(cuda.copy(&mut to, &stage.part(from)?)?)
}

/// Writes each of `coming`, `(i, e, slot)`, expert `e` of layer `i`, to its slot of the layer's cache of `cached`. Of
/// each [`STAGED`] of them, threads read the checkpoint's codes and scales at once into `stage`, as [`banked`] has
/// them, a thread for each matrix, and the GPU then copies them from there into the slots, as the next are read where
/// the host has waited for it. The threads are a grid of kernite-cpu's on no CPU in particular, which leaves the
/// calling thread on all the CPUs it may run on.
fn load<C: std::ops::DerefMut<Target = Cached>>(
    cuda: &Cuda,
    ck: &Checkpoint,
    hp: &Hp,
    cached: &mut [C],
    coming: &[(usize, usize, usize)],
    stage: &mut Stage,
) -> Result<()> {
    for chunk in coming.chunks(STAGED) {
        // Where each matrix goes, in the stage and in the cache.
        let (mut coming, mut cursors) = (vec![], [0; 3]);
        for &(i, e, slot) in chunk {
            let format = cached.get(i).ok_or("a layer past the caches")?.format;
            for (m, [words, scales]) in each(hp, format).into_iter().enumerate() {
                let kind = if format == Format::Nvfp4 { 1 } else { 2 };
                let (w, s) = (cursors[0], cursors[kind]);
                (cursors[0], cursors[kind]) = (w + words, s + scales);
                coming.push(Coming { i, format, e, m, slot, words: w..w + words, scales: s..s + scales });
            }
        }
        {
            // The host reaches the stage once the GPU has copied what it held.
            let Stage { words, halves, bytes } = &mut *stage;
            let (mut w, mut h, mut b) = (words.host_mut()?, halves.host_mut()?, bytes.host_mut()?);
            let mut jobs = vec![];
            for x in &coming {
                let codes = take(&mut w, x.words.len())?;
                let scales = match x.format {
                    Format::Nvfp4 => take(&mut h, x.scales.len())?.as_mut_bytes(),
                    Format::Mxfp8 => take(&mut b, x.scales.len())?,
                };
                jobs.push(Mutex::new(Some((x, codes, scales))));
            }
            // A grid on no CPU in particular, which the system puts where the CPUs are free: the thread that runs the
            // graph is on one CPU, which its own threads would share.
            let failed = Mutex::new(Ok(()));
            kernite_cpu::launch(kernite_cpu::Grid::new(1, jobs.len()), |place| {
                let job = jobs.get(place.tid()[0]).and_then(|job| lock(job).take());
                if let Some((x, codes, scales)) = job
                    && let Err(error) = fill(ck, hp, x.i, x.format, x.e, x.m, codes.as_mut_bytes(), scales)
                        .and_then(|()| banked(x.format, x.m, matrix(hp, x.i, x.m).2, codes.as_mut_bytes(), scales))
                {
                    *lock(&failed) = Err(error);
                }
            })?;
            failed.into_inner().unwrap_or_else(PoisonError::into_inner)?;
        }
        for x in &coming {
            let c = &mut **cached.get_mut(x.i).ok_or("a layer past the caches")?;
            let (slot, [words_each, scales_each]) = (x.slot, c.each(hp).get(x.m).copied().ok_or("a matrix past two")?);
            let (w, s) = (slot * words_each..(slot + 1) * words_each, slot * scales_each..(slot + 1) * scales_each);
            match if x.m == 0 { &mut c.gate_up } else { &mut c.down } {
                Bank::Nvfp4(codes, scales) => {
                    put(cuda, codes, w, &stage.words, x.words.clone())?;
                    put(cuda, scales, s, &stage.halves, x.scales.clone())?;
                }
                Bank::Mxfp8(codes, scales) => {
                    put(cuda, codes, w, &stage.words, x.words.clone())?;
                    put(cuda, scales, s, &stage.bytes, x.scales.clone())?;
                }
            }
        }
    }
    Ok(())
}

/// Has each layer's cache of `cached` take `slots[i]` slots, where it has fewer, for the experts of its order that it
/// did not hold: which it gives, `(layer, e, slot)` each, and which the cache holds once [`fill_grown`] puts them in
/// their slots, or a stream does.
pub fn grow(hp: &Hp, cached: &mut [&mut Cached], slots: &[usize]) -> Result<Vec<(usize, usize, usize)>> {
    let mut coming = vec![];
    for (i, (c, &slots)) in cached.iter_mut().zip(slots).enumerate() {
        let slots = slots.min(EXPERTS);
        if slots > c.slots {
            let [gu, d] = c.each(hp);
            c.gate_up.resize(slots, gu)?;
            c.down.resize(slots, d)?;
            coming.extend((c.slots..slots).filter_map(|slot| Some((i, *c.order.get(slot)?, slot))));
            c.slots = slots;
        }
    }
    Ok(coming)
}

/// The slots of each layer's cache of `cached`, of `hp`, as many as it has at least and `most` at most, whose banks
/// take at most `bytes` of the GPU's memory more than theirs do, in granules of `granule` bytes: each slot in turn to
/// the layer whose next expert the routing chose the most, by `uses` of each layer's, the experts of each in the order
/// of their uses, or of as many, to the layer whose banks take the fewest bytes, so that with no uses each takes as
/// many bytes. A
/// slot spares the nodes the time of reading its expert's bytes at each use, and the GPU takes the time of reading
/// them instead, both by its bytes: so a slot is worth the uses of its expert by each byte that it takes, of either
/// format. A layer that a token visits three times counts its uses of each visit.
pub fn more(
    cached: &[&Cached],
    hp: &Hp,
    uses: &[[u32; EXPERTS]],
    bytes: usize,
    granule: usize,
    most: usize,
) -> Vec<usize> {
    let (ranked, most) = (ranked(uses), most.min(EXPERTS));
    let mut slots: Vec<usize> = cached.iter().map(|c| c.slots).collect();
    let next = |i: usize, s: usize| {
        let mapped = cached.get(i).map_or(0, |c| c.mapped(hp, s, granule));
        (ranked.get(i).and_then(|u| u.get(s)).copied().unwrap_or(0), Reverse(mapped), Reverse(i))
    };
    let mut heap: BinaryHeap<_> = (0..cached.len()).filter(|&i| slots[i] < most).map(|i| next(i, slots[i])).collect();
    let mut left = bytes;
    while let Some((_, _, Reverse(i))) = heap.pop() {
        let (Some(c), Some(s)) = (cached.get(i), slots.get_mut(i)) else { continue };
        let cost = c.mapped(hp, *s + 1, granule) - c.mapped(hp, *s, granule);
        if cost <= left {
            (left, *s) = (left - cost, *s + 1);
            if *s < most {
                heap.push(next(i, *s));
            }
        }
    }
    slots
}

/// The slots of each layer's cache of `cached`, of `hp`, as many as it has at most, whose banks take at least `bytes`
/// of the GPU's memory fewer than theirs do, or none: as [`more`] gives slots, the other way, each slot in turn of the
/// layer whose last expert the routing chose the least, or of as many, of the layer whose banks take the most bytes.
pub fn fewer(cached: &[&Cached], hp: &Hp, uses: &[[u32; EXPERTS]], bytes: usize, granule: usize) -> Vec<usize> {
    let ranked = ranked(uses);
    let mut slots: Vec<usize> = cached.iter().map(|c| c.slots).collect();
    let last = |i: usize, s: usize| {
        let mapped = cached.get(i).map_or(0, |c| c.mapped(hp, s, granule));
        (Reverse(ranked.get(i).and_then(|u| u.get(s - 1)).copied().unwrap_or(0)), mapped, i)
    };
    let mut heap: BinaryHeap<_> = (0..cached.len()).filter(|&i| slots[i] > 0).map(|i| last(i, slots[i])).collect();
    let mut freed = 0;
    while freed < bytes {
        let Some((_, _, i)) = heap.pop() else { break };
        let (Some(c), Some(s)) = (cached.get(i), slots.get_mut(i)) else { continue };
        (freed, *s) = (freed + c.mapped(hp, *s, granule) - c.mapped(hp, *s - 1, granule), *s - 1);
        if *s > 0 {
            heap.push(last(i, *s));
        }
    }
    slots
}

/// The `uses` of each layer's experts, the most first.
/// The uses `uses` of each layer's experts, or the prior's before the routing has chosen any, of each visit of a token
/// to the layer, of `hp`'s schedule: what a slot is worth to a long prompt's steps, as they give the memory of the
/// cache. A layer that a token visits three times holds nearly all of its experts, and in a batch's steps its visits
/// wait for the GPU's products, not for the bus, which then streams the experts that it gave up; the layers visited
/// once, which gave theirs by the uses of all visits, wait for the bus. Of 3 prompts of 8192 tokens in steps of 2048,
/// each after 300 tokens of the last one's decoding: 5104, 5599 and 5778 t/s -> 5211, 5764 and 5875.
pub fn of_each_visit(hp: &Hp, mut uses: Vec<[u32; EXPERTS]>) -> Vec<[u32; EXPERTS]> {
    if uses.iter().flatten().all(|&u| u == 0) {
        uses = prior(uses.len());
    }
    let mut visits = vec![0; uses.len()];
    for step in hp.schedule() {
        if let Some(v) = visits.get_mut(step.ip) {
            *v += 1;
        }
    }
    for (uses, &v) in uses.iter_mut().zip(&visits) {
        uses.iter_mut().for_each(|u| *u /= u32::max(v, 1));
    }
    uses
}

fn ranked(uses: &[[u32; EXPERTS]]) -> Vec<[u32; EXPERTS]> {
    let rank = |&uses: &[u32; EXPERTS]| {
        let mut ranked = uses;
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        ranked
    };
    uses.iter().map(rank).collect()
}

/// Puts in the slots of the caches the experts `coming` that [`grow`] gives, as [`load`] reads them into `stage` as
/// swaps do.
pub fn fill_grown(
    cuda: &Cuda,
    ck: &Checkpoint,
    hp: &Hp,
    cached: &mut [&mut Cached],
    coming: &[(usize, usize, usize)],
    stage: &mut Stage,
) -> Result<()> {
    load(cuda, ck, hp, cached, coming, stage)?;
    let mut filled = vec![false; cached.len()];
    for &(i, e, slot) in coming {
        cached.get_mut(i).ok_or("a layer past the caches")?.held.set(e, slot as u32);
        filled[i] = true;
    }
    for (c, filled) in cached.iter_mut().zip(filled) {
        if filled {
            c.table.write(&c.held.all())?;
        }
    }
    Ok(cuda.sync()?)
}

/// Puts in each layer's cache the experts that `swaps` gives it, `(out, e)` each: expert `e`, which it does not hold,
/// in the slot of expert `out`, which it holds, as [`load`] reads them into `stage`.
pub fn swap(
    cuda: &Cuda,
    ck: &Checkpoint,
    hp: &Hp,
    cached: &[RefCell<Cached>],
    swaps: &[Vec<(usize, usize)>],
    stage: &mut Stage,
) -> Result<()> {
    // The slot that each takes, and its place in the order.
    let mut slots = vec![];
    for (i, (c, swaps)) in cached.iter().zip(swaps).enumerate() {
        let c = c.borrow();
        for &(out, e) in swaps {
            slots.push((i, out, e, c.place(Some(out), e)?));
        }
    }
    let mut held: Vec<_> = cached.iter().map(RefCell::borrow_mut).collect();
    let coming: Vec<_> = slots.iter().map(|&(i, _, e, (slot, _))| (i, e, slot)).collect();
    load(cuda, ck, hp, &mut held, &coming, stage)?;
    drop(held);
    for (i, out, e, place) in slots {
        cached.get(i).ok_or("a layer past the caches")?.borrow_mut().put_in((Some(out), e), place);
    }
    for (c, swaps) in cached.iter().zip(swaps) {
        if !swaps.is_empty() {
            let mut c = c.borrow_mut();
            let held = c.held.all();
            c.table.write(&held)?;
        }
    }
    Ok(cuda.sync()?)
}

/// The checkpoint's types of the codes and of the scales of experts of `format`.
fn dtypes(format: Format) -> (Dtype, Dtype) {
    match format {
        Format::Nvfp4 => (Dtype::U8, Dtype::F8E4M3),
        Format::Mxfp8 => (Dtype::F8E4M3, Dtype::U8),
    }
}

/// An expert's `codes` and `scales` of matrix `m` of rows of `k` values, as the checkpoint has them, as the cache's
/// bank holds them: of NVFP4 in tiles of 8 rows, gate_up's rows in tiles of 8 pairs' gates then ups,
/// [`ik_gpu::experts::tile_nvfp4`], so that a tile's run of 64 values is 512 bytes in a row; of MXFP8 as they are.
fn banked(format: Format, m: usize, k: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<()> {
    match format {
        Format::Nvfp4 => Ok(ik_gpu::experts::tile_nvfp4(m == 0, k, codes, scales)?),
        Format::Mxfp8 => Ok(()),
    }
}

/// The name of matrix `m` of the experts of layer `i`, gate_up, 0, or down, 1, its rows and the values of a row.
fn matrix(hp: &Hp, i: usize, m: usize) -> (String, usize, usize) {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let (w, rows, k) = if m == 0 { ("w13", 2 * nff, n) } else { ("w2", n, nff) };
    (format!("model.llm.layers.{i}.mlp.experts.{w}"), rows, k)
}

/// Fills `codes` and `scales` with expert `e`'s of matrix `m` of layer `i`, of `format`, from the checkpoint's file.
#[allow(clippy::too_many_arguments)]
pub fn fill(
    ck: &Checkpoint,
    hp: &Hp,
    i: usize,
    format: Format,
    e: usize,
    m: usize,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    let ((qt, st), (name, rows, k)) = (dtypes(format), matrix(hp, i, m));
    let [qw, sw] = format.row(k);
    ck.read(ck.of(&format!("{name}_weight"), qt, &[hp.n_expert, rows, qw])?, e * rows * qw, codes)?;
    Ok(ck.read(ck.of(&format!("{name}_weight_scale"), st, &[hp.n_expert, rows, sw])?, e * rows * sw, scales)?)
}

/// The format of layer `i`'s experts and the factors of each one's gate_up and down, which the checkpoint has apart
/// from their codes and scales.
pub fn kind(ck: &Checkpoint, hp: &Hp, i: usize) -> Result<(Format, [Vec<f32>; 2])> {
    let ne = hp.n_expert;
    let format = match ck.tensor(&format!("{}_weight", matrix(hp, i, 0).0))?.dtype {
        Dtype::U8 => Format::Nvfp4,
        Dtype::F8E4M3 => Format::Mxfp8,
        d => {
            return Err(
                format!("layer {i}: experts of {d:?}; the engine reads NVFP4 (U8 codes) or MXFP8 (F8_E4M3)").into()
            );
        }
    };
    let mut factors = vec![];
    for m in 0..2 {
        let name = matrix(hp, i, m).0;
        let each: Vec<f32> = match format {
            Format::Nvfp4 => {
                let amax = ck.floats(&format!("{name}_weight_amax"))?;
                let denominator = ck.floats(&format!("{name}_weight_outer_scale_denominator"))?;
                let denominator = denominator.first().ok_or("an NVFP4 matrix's denominator is empty")?;
                amax.iter().map(|a| a / denominator).collect()
            }
            Format::Mxfp8 => vec![1.0; ne],
        };
        if each.len() != ne {
            return Err(format!("layer {i}: {} factors of {name} for {ne} experts", each.len()).into());
        }
        factors.push(each);
    }
    let [gf, df]: [_; 2] = factors.try_into().map_err(|_| "two matrices")?;
    Ok((format, [gf, df]))
}

/// The experts of layer `i` as the checkpoint has them.
pub fn read(ck: &Checkpoint, hp: &Hp, i: usize) -> Result<Checkpointed> {
    let (format, factors) = kind(ck, hp, i)?;
    let (qt, st) = dtypes(format);
    let mut parts = vec![];
    for m in 0..2 {
        let (name, rows, k) = matrix(hp, i, m);
        let [qw, sw] = format.row(k);
        let codes = ck.bytes(&format!("{name}_weight"), qt, &[hp.n_expert, rows, qw])?;
        let scales = ck.bytes(&format!("{name}_weight_scale"), st, &[hp.n_expert, rows, sw])?;
        parts.push((codes, scales));
    }
    let [(gq, gs), (dq, ds)]: [_; 2] = parts.try_into().map_err(|_| "two matrices")?;
    Ok(Checkpointed { format, codes: [gq, dq], scales: [gs, ds], factors })
}

impl Checkpointed {
    /// Fills `codes` and `scales` with expert `e`'s of matrix `m`, as [`Fill`] does.
    pub fn fill(&self, e: usize, m: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<()> {
        let (c, s) = (&self.codes[m], &self.scales[m]);
        let (c, s) = (c.get(e * codes.len()..(e + 1) * codes.len()), s.get(e * scales.len()..(e + 1) * scales.len()));
        codes.copy_from_slice(c.ok_or("an expert past the layer's")?);
        scales.copy_from_slice(s.ok_or("an expert past the layer's")?);
        Ok(())
    }
}

/// The swaps that put experts used more than some of `held` in their slots, by `uses` of each, `most` at most: each of
/// the most used of `others`, and the least used of `held`, whose slot it takes, where the first was used half again as
/// often, and 4 times more, so that two used about as much are not swapped back and forth.
fn swaps(held: &[usize], others: &[usize], uses: &[u32; EXPERTS], most: usize) -> Vec<(usize, usize)> {
    let mut cold = held.to_vec();
    cold.sort_by_key(|&e| uses[e]);
    let mut hot = others.to_vec();
    hot.sort_by_key(|&e| Reverse(uses[e]));
    let more = |&(out, e): &(usize, usize)| uses[e] > uses[out] + uses[out] / 2 + 4;
    cold.into_iter().zip(hot).take(most).take_while(more).collect()
}

/// How often the routing chose each expert of each layer, `[layers][128]`, which the nodes count as they are given it;
/// and of all its choices since the engine was made, how many, and how many the GPU's cache held.
pub struct Uses {
    counts: Vec<[AtomicU32; EXPERTS]>,
    chosen: AtomicU64,
    held: AtomicU64,
}

/// Of Inkling-2, how often its routing chooses each expert of each layer, of 1024 tokens of text of many kinds,
/// `[24][128]` little-endian u16: of each source, its share of each expert's uses, of the sources of the drafter's
/// guessed tokens and as much of each, 8 runs of 2048 tokens of each read as prompts. A layer that a token visits three
/// times counts the uses of each visit.
const PRIOR: &[u8] = include_bytes!("uses.bin");

/// The uses of each expert of `layers` layers that the caches are made for before the routing has chosen any: of
/// Inkling-2's, those of [`PRIOR`], and of another model's, none.
pub fn prior(layers: usize) -> Vec<[u32; EXPERTS]> {
    let prior = |i: usize, e: usize| {
        let at = 2 * (i * EXPERTS + e);
        let bytes = PRIOR.get(at..at + 2).filter(|_| PRIOR.len() == 2 * layers * EXPERTS);
        bytes.map_or(0, |b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    };
    (0..layers).map(|i| std::array::from_fn(|e| prior(i, e))).collect()
}

impl Uses {
    /// No use of the experts of `layers` layers.
    pub fn new(layers: usize) -> Uses {
        let counts = (0..layers).map(|_| std::array::from_fn(|_| AtomicU32::new(0))).collect();
        Uses { counts, chosen: AtomicU64::new(0), held: AtomicU64::new(0) }
    }

    /// Counts the choices of the experts of layer `ip`, `picked` of each, of which the cache holds those that `held`
    /// gives a slot: one atomic add of each expert chosen.
    pub fn add(&self, ip: usize, picked: &[u32; EXPERTS], held: &[u32]) {
        let in_slots = picked.iter().zip(held).filter(|&(_, &slot)| slot != NONE);
        let hits: u64 = in_slots.map(|(&count, _)| u64::from(count)).sum();
        for (count, &more) in self.counts.get(ip).into_iter().flatten().zip(picked).filter(|(_, more)| **more > 0) {
            count.fetch_add(more, Ordering::Relaxed);
        }
        self.chosen.fetch_add(picked.iter().map(|&count| u64::from(count)).sum(), Ordering::Relaxed);
        self.held.fetch_add(hits, Ordering::Relaxed);
    }

    /// How often each expert of each layer was chosen.
    pub fn all(&self) -> Vec<[u32; EXPERTS]> {
        (0..self.counts.len()).map(|ip| self.of(ip)).collect()
    }

    /// How often each expert of layer `ip` was chosen.
    pub fn of(&self, ip: usize) -> [u32; EXPERTS] {
        std::array::from_fn(|e| self.counts.get(ip).map_or(0, |l| l[e].load(Ordering::Relaxed)))
    }

    /// Of the experts chosen since the engine was made, how many, and how many the cache held.
    pub fn hits(&self) -> (u64, u64) {
        (self.chosen.load(Ordering::Relaxed), self.held.load(Ordering::Relaxed))
    }

    /// Halves each count, so that the choices of late count more than those of long ago.
    pub fn halve(&self) {
        for count in self.counts.iter().flatten() {
            count.store(count.load(Ordering::Relaxed) / 2, Ordering::Relaxed);
        }
    }
}

/// The bytes that a slot of the cache takes of a layer of `format`.
pub fn slot_bytes(hp: &Hp, format: Format) -> usize {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let [q, s] = format.row(n);
    let [dq, ds] = format.row(nff);
    2 * nff * (q + s) + n * (dq + ds)
}

/// The pairs of each expert that node `p` of `nodes` has: as many groups of 64 as another, or one more.
pub fn pairs(nff: usize, p: usize, nodes: usize) -> std::ops::Range<usize> {
    let groups = nff / 64;
    let at = |p: usize| p * groups / nodes * 64;
    at(p)..at(p + 1)
}

/// The experts of `layer` at each of `nodes`, in memory of each. With `pin`, the GPU that copies from the memory
/// page-locked, the memory is page-locked once before it is written: pages that the system gives then stay on the node
/// when the memory is page-locked again, where it would otherwise move those it had put where it moves pages from,
/// to any node.
pub fn at_nodes(
    hp: &Hp,
    layer: &Checkpointed,
    nodes: &[Node],
    pin: Option<&kernite_cuda::Cuda>,
) -> Result<Vec<Arc<Experts<Near<u8>>>>> {
    let source = Source {
        format: layer.format,
        n: hp.n_embd,
        pairs: hp.n_ff_exp,
        gate_up: [&layer.codes[0], &layer.scales[0]],
        down: [&layer.codes[1], &layer.scales[1]],
        factors: [&layer.factors[0], &layer.factors[1]],
        beta: hp.situ_beta,
        lb: hp.situ_lb,
    };
    let each = nodes.iter().enumerate().map(|(p, node)| {
        let pairs = pairs(hp.n_ff_exp, p, nodes.len());
        let room = |len| {
            let mut near = node.zeros::<u8>(len)?;
            if let Some(cuda) = pin {
                drop(cuda.register(&mut near[..])?);
            }
            Ok::<_, Error>(near)
        };
        Experts::new(&source, pairs, room).map(Arc::new)
    });
    each.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer of the loop core counts its uses of each of its three visits; with no uses, the prior's, which a model
    /// of other layers than Inkling-2's has none of.
    #[test]
    fn a_long_prompt_counts_the_uses_of_each_visit() {
        let hp = crate::synthetic::hp();
        let uses = of_each_visit(&hp, vec![[6; EXPERTS]; hp.n_phys]);
        assert_eq!(uses.iter().map(|u| u[0]).collect::<Vec<_>>(), [6, 2, 2, 6]);
        assert!(uses.iter().all(|u| u.iter().all(|&x| x == u[0])));
        assert_eq!(of_each_visit(&hp, vec![[0; EXPERTS]; hp.n_phys]), vec![[0; EXPERTS]; hp.n_phys]);
    }

    #[test]
    fn the_nodes_have_all_the_pairs_once_in_whole_groups() {
        for nodes in 1..=8 {
            let ranges: Vec<_> = (0..nodes).map(|p| pairs(1152, p, nodes)).collect();
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges[nodes - 1].end, 1152);
            for (a, b) in ranges.iter().zip(&ranges[1..]) {
                assert_eq!(a.end, b.start);
            }
            for r in &ranges {
                assert!(r.start.is_multiple_of(64) && r.len() >= 128, "{nodes}: {r:?}");
            }
        }
    }

    #[test]
    fn the_most_used_take_the_slots_of_the_least_used_when_they_are_used_half_again_as_often() {
        // The cache holds 0, 1, 2 and 50. Expert 9 is used far more than 1, the least used it holds, and takes its
        // slot; 8 is used more than 2 and 50, the next, but not half again as often and 4 times more, and takes none.
        let held = [0, 1, 2, 50];
        let others: Vec<usize> = (3..EXPERTS).filter(|&e| e != 50).collect();
        let mut uses = [0; EXPERTS];
        (uses[0], uses[1], uses[2], uses[50], uses[9], uses[8]) = (100, 3, 40, 40, 90, 64);
        assert_eq!(swaps(&held, &others, &uses, 8), [(1, 9)]);
        uses[8] = 65;
        assert_eq!(swaps(&held, &others, &uses, 8), [(1, 9), (2, 8)]);
        assert_eq!(swaps(&held, &others, &uses, 1), [(1, 9)]);
        // A few uses more than none are not enough, and a cache of all or of none swaps nothing.
        let few = std::array::from_fn(|e| u32::from(e == 99) * 4);
        assert_eq!(swaps(&held, &others, &few, 8), []);
        assert_eq!(swaps(&[], &others, &uses, 8), []);
        assert_eq!(swaps(&held, &[], &uses, 8), []);
    }

    /// Of three layers' caches of Inkling-2's experts, two of NVFP4 and one of MXFP8: with no uses, each takes as many
    /// bytes; else the slots go to the most used experts first, of either format, and are given back from the least
    /// used. It runs where a GPU is, which makes the caches.
    #[test]
    fn the_slots_go_to_the_most_used_experts_of_any_layer() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: no caches are made");
            return;
        };
        let hp = Hp { n_embd: 2304, n_ff_exp: 1152, ..crate::synthetic::hp() };
        let granule = cuda.granule().unwrap();
        let factors = [vec![1.0; 2 * hp.n_ff_exp], vec![1.0; hp.n_embd]];
        let make = |format| Cached::new(&cuda, &hp, format, &factors, (0..EXPERTS).collect()).unwrap();
        let mut caches = [make(Format::Nvfp4), make(Format::Nvfp4), make(Format::Mxfp8)];
        let bytes = |caches: &[Cached], slots: &[usize]| -> Vec<usize> {
            caches.iter().zip(slots).map(|(c, &s)| c.mapped(&hp, s, granule)).collect()
        };
        let budget = 300 << 20;
        let shared: Vec<&Cached> = caches.iter().collect();
        let slots = more(&shared, &hp, &[[0; EXPERTS]; 3], budget, granule, EXPERTS);
        let taken = bytes(&caches, &slots);
        let apart = taken.iter().max().unwrap() - taken.iter().min().unwrap();
        assert!(apart <= slot_bytes(&hp, Format::Mxfp8) + 4 * granule, "{slots:?} take {taken:?}");
        assert!(taken.iter().sum::<usize>() <= budget);
        // The MXFP8 layer's first 10 experts are used the most, then the NVFP4 layers' experts, and its others least.
        let mut uses = [[2; EXPERTS], [2; EXPERTS], [1; EXPERTS]];
        uses[2][..10].fill(100);
        let slots = more(&shared, &hp, &uses, budget, granule, EXPERTS);
        assert_eq!(slots[2], 10, "{slots:?}");
        assert!(slots[0].abs_diff(slots[1]) <= 1 && slots[0] > 10, "{slots:?}");
        assert!(bytes(&caches, &slots).iter().sum::<usize>() <= budget);
        // A layer gives back first the slots of the experts used the least: of the second layer, whose are used less
        // than the first's, and less than the last 10 of the MXFP8 layer's.
        let mut uses = [[5; EXPERTS], [3; EXPERTS], [1; EXPERTS]];
        uses[2][..10].fill(100);
        for (c, s) in caches.iter_mut().zip([20, 20, 10]) {
            c.slots = s;
        }
        let shared: Vec<&Cached> = caches.iter().collect();
        let freed = 5 * slot_bytes(&hp, Format::Nvfp4);
        let slots = fewer(&shared, &hp, &uses, freed, granule);
        assert!(slots[0] == 20 && slots[1] < 20 && slots[2] == 10, "{slots:?}");
        let (was, now) = (bytes(&caches, &[20, 20, 10]), bytes(&caches, &slots));
        assert!(was.iter().sum::<usize>() - now.iter().sum::<usize>() >= freed, "{slots:?}");
        assert_eq!(fewer(&shared, &hp, &uses, usize::MAX, granule), [0, 0, 0]);
    }
}
