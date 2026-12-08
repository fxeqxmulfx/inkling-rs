//! The experts of a batch that the GPU's cache does not hold, which the GPU streams from the nodes while the nodes take
//! the others: those that the most of the batch's tokens chose, as many as the GPU copies over the bus in the time that
//! the nodes take the rest. Each node's experts are frozen, page-locked where they are, so that the GPU copies them at
//! the bus's speed while the node's threads read them. The GPU copies [`ROUND`] experts at a time, of each node its
//! pairs' gate and up rows and its columns of down, in ik-cpu's layout; puts them back in the checkpoint's, in slots of
//! its own; and works out their pairs there, as it does those of its cache.

use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use ik_cpu::Format::{Mxfp8, Nvfp4};
use ik_cpu::{Experts, Format};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda, Frozen, Grid, Part, Plain};
use kernite_graph_engine::Near;

use super::{Done, Kernels, Scales, Terms, grid, products};
use crate::experts::{self, Cached, NONE};
use crate::shape::EXPERTS;
use crate::{Result, text};

/// The experts that the GPU copies at once, and so the slots it has for them.
pub const ROUND: usize = 4;

/// What the nodes' and the GPU's parts of a batch's experts cost, in microseconds, as the engine measures them: a group
/// of up to 4 of an expert's tokens at the nodes, and an expert that the GPU streams, of NVFP4 and of MXFP8.
pub struct Cost {
    group: AtomicU32,
    expert: [AtomicU32; 2],
}

impl Cost {
    /// What the format's expert costs the GPU, and a group the nodes.
    pub fn of(&self, format: Format) -> (f32, f32) {
        let get = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Relaxed));
        (get(&self.expert[usize::from(format == Mxfp8)]), get(&self.group))
    }

    /// A node's call that took `seconds` for `groups` groups, of 16 at least: the cost of a group goes a quarter of the
    /// way to what it took.
    pub fn took(&self, groups: usize, seconds: f64) {
        if groups >= 16 {
            let was = f32::from_bits(self.group.load(Ordering::Relaxed));
            let now = (seconds * 1e6 / groups as f64) as f32;
            self.group.store((0.75 * was + 0.25 * now).to_bits(), Ordering::Relaxed);
        }
    }
}

/// Of a batch's picks of experts, `ids`, the experts that the GPU streams, into `order`: of those that `held` gives
/// no slot, the most picked first, as many as make the longer of the two parts the shortest, the GPU's at `expert`
/// each and the nodes' at `group` each of their groups of 4 of an expert's tokens.
pub fn choose(ids: &[u32], held: &[u32; EXPERTS], (expert, group): (f32, f32), order: &mut Vec<usize>) {
    let mut picks = [0u32; EXPERTS];
    for &id in ids {
        if let (Some(count), Some(&NONE)) = (picks.get_mut(id as usize), held.get(id as usize)) {
            *count += 1;
        }
    }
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
}

/// A matrix of each node's part of the experts, frozen.
type Frozen8 = Frozen<Arc<Experts<Near<u8>>>, u8>;

/// What the GPU streams the experts with.
pub struct Stream {
    /// Each layer's experts at each node, of gate and up and of down, frozen once the nodes have them.
    frozen: Vec<Vec<[Frozen8; 2]>>,
    /// The layout's bytes of a round's experts, of each matrix of each node from `at[m][p]` on, room for an expert of
    /// either format.
    staged: Buffer<u8>,
    at: [Vec<usize>; 2],
    /// The slots of a round's experts, of gate and up and of down, as a bank of either format has them: the codes,
    /// and the scales of NVFP4 and of MXFP8.
    codes: [Buffer<u32>; 2],
    halves: [Buffer<u16>; 2],
    bytes: [Buffer<u8>; 2],
    pub cost: Arc<Cost>,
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
    /// The GPU's memory for the experts of `hp` at `nodes` nodes, which streams none until [`freeze`](Stream::freeze).
    pub fn new(cuda: &Cuda, hp: &Hp, nodes: usize) -> Result<Stream> {
        let formats = [Nvfp4, Mxfp8];
        let room = |m: usize, p: usize| formats.map(|f| laid(hp, f, m, p, nodes)).into_iter().max().unwrap_or(0);
        let (mut at, mut end) = ([vec![], vec![]], 0);
        for (m, at) in at.iter_mut().enumerate() {
            for p in 0..nodes {
                at.push(end);
                end += ROUND * room(m, p);
            }
        }
        let each = |m: usize, f: Format, of: usize| {
            let (rows, k) = shape(hp, m);
            ROUND * rows * f.row(k)[of]
        };
        fn alloc<T: Plain>(cuda: &Cuda, len: usize) -> Result<Buffer<T>> {
            cuda.alloc(len.max(1)).map_err(text)
        }
        let codes = [0, 1].map(|m| formats.map(|f| each(m, f, 0) / 4).into_iter().max().unwrap_or(0));
        Ok(Stream {
            frozen: vec![],
            staged: alloc(cuda, end)?,
            at,
            codes: [alloc(cuda, codes[0])?, alloc(cuda, codes[1])?],
            halves: [alloc(cuda, each(0, Nvfp4, 1) / 2)?, alloc(cuda, each(1, Nvfp4, 1) / 2)?],
            bytes: [alloc(cuda, each(0, Mxfp8, 1))?, alloc(cuda, each(1, Mxfp8, 1))?],
            cost: Arc::new(Cost {
                group: AtomicU32::new(100f32.to_bits()),
                expert: [AtomicU32::new(0), AtomicU32::new(0)],
            }),
        })
    }

    /// Freezes each layer's experts at the nodes, `at_nodes`, for the GPU to stream, and measures the bus: an expert of
    /// each format costs its bytes at the speed of a copy of the stage's bytes from a node, and 20 µs of calls.
    pub fn freeze(&mut self, cuda: &Cuda, hp: &Hp, at_nodes: &[Vec<Arc<Experts<Near<u8>>>>]) -> Result<()> {
        for layer in at_nodes {
            let mut each = vec![];
            for node in layer {
                let gate_up = cuda.freeze(node.clone(), |e| e.laid(0)).map_err(text)?;
                each.push([gate_up, cuda.freeze(node.clone(), |e| e.laid(1)).map_err(text)?]);
            }
            self.frozen.push(each);
        }
        let from = self.frozen.first().and_then(|l| l.last()).ok_or("no node's experts to stream")?;
        let len = self.staged.len().min(from[0].len());
        let mut speed = 0.0;
        for _ in 0..2 {
            let start = Instant::now();
            cuda.copy(&mut self.staged.part_mut(..len).ok_or("a stage past")?, &from[0].part(..len).ok_or("past")?)
                .map_err(text)?;
            cuda.sync().map_err(text)?;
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

    /// Streams the experts of `order` of layer `ip`, whose cache is `c`, [`ROUND`] at a time, and works out their
    /// pairs: those of round `r`'s experts are its `counts[r]` items, after those of the rounds before, from item
    /// `first` on of `items` and `toks`, as `group` gives them, of the tokens of `x` `[tokens][n]`, into their rows of
    /// `act` and `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        (cuda, k, hp): (&Cuda, &Kernels, &Hp),
        c: &Cached,
        ip: usize,
        (order, counts, first): (&[usize], &[u32], usize),
        (items, toks): (&Part<&Buffer<u32>>, &Part<&Buffer<u32>>),
        x: &Part<&Buffer<f32>>,
        (act, y, terms): (&mut Part<&mut Buffer<f32>>, &mut Part<&mut Buffer<f32>>, Terms<'_, '_>),
        tokens: usize,
    ) -> Done {
        let (qc, qs, qg) = terms;
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        let frozen = self.frozen.get(ip).ok_or("a layer past the frozen experts")?;
        let nodes = frozen.len();
        let mut first = first;
        for (round, &count) in order.chunks(ROUND).zip(counts) {
            for (p, matrices) in frozen.iter().enumerate() {
                let pairs = experts::pairs(nff, p, nodes);
                for (m, from) in matrices.iter().enumerate() {
                    let (each, at) = (from.len() / EXPERTS, self.at[m][p]);
                    for (z, &e) in round.iter().enumerate() {
                        let mut to = self.staged.part_mut(at + z * each..at + (z + 1) * each).ok_or("a stage past")?;
                        cuda.copy(&mut to, &from.part(e * each..(e + 1) * each).ok_or("an expert past a node's")?)?;
                    }
                    let per = [n / 64, nff / 64][m];
                    let (groups, rows, base) = match m {
                        0 => (per, 2 * pairs.len(), 2 * pairs.start * per),
                        _ => (pairs.len() / 64, n, pairs.start / 64),
                    };
                    let g = grid([groups.div_ceil(32), rows, round.len()], [32, 1, 1]);
                    let laid = self.staged.part(at..at + round.len() * each).ok_or("a stage past")?;
                    let p = [per, groups, rows, shape(hp, m).0 * per, base, each, round.len()].map(|x| x as u32);
                    let into = (&mut self.codes[m], &mut self.halves[m], &mut self.bytes[m]);
                    unlay(k, c.format, m, g, &laid, into, p)?;
                }
            }
            let count = count as usize;
            let (to, end) = (first, first + count);
            let mine = (
                &items.part(2 * to..2 * end).ok_or("items past the room")?,
                &toks.part(32 * to..32 * end).ok_or("tokens past the room")?,
            );
            let scales = |m: usize| match c.format {
                Nvfp4 => Scales::Nvfp4(&self.halves[m]),
                Mxfp8 => Scales::Mxfp8(&self.bytes[m]),
            };
            let mut a = act.part_mut(32 * to * nff..32 * end * nff).ok_or("activations past")?;
            let (gu, down) = ((&self.codes[0], scales(0)), (&self.codes[1], scales(1)));
            let q = (&mut *qc, &mut *qs, &mut *qg);
            products::<1>(k, hp, gu, &c.factors[0], ROUND, mine, x, &mut a, count, tokens, q)?;
            let mut out = y.part_mut(32 * to * n..32 * end * n).ok_or("outputs past")?;
            let q = (&mut *qc, &mut *qs, &mut *qg);
            products::<0>(k, hp, down, &c.factors[1], ROUND, mine, &a, &mut out, count, tokens, q)?;
            first = end;
        }
        Ok(())
    }
}

/// Puts back a round's experts of matrix `m`, gate and up where 0, else down, as the checkpoint has them: from `laid`,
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
