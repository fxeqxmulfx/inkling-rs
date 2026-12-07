//! The positions of the slots of full attention that the window of the GPU's rings has moved past, where a sequence is
//! longer than the GPU's memory holds the caches of. Each node holds the K and V of its blocks of [`BLOCK`] positions,
//! as many as another, in page-locked memory of its own, which the GPU writes each position's rows to as it writes them
//! to its ring: of a block, each kv head's values of each row, a head's after another's, so that a node's threads read
//! a head's keys in a run. A token's queries go to the nodes, which give the partials of the positions before its
//! window, the GPU's first chunks, before those of its ring's; a batch's stay at the GPU, which takes copies of the
//! nodes' blocks, a few at a time, and keeps the softmax of the positions before each query's window for `flash` to
//! merge; and the GPU brings the window back from the nodes where a sequence goes back to a position whose window the
//! ring has moved past.

use std::ops::Range;
use std::rc::Rc;

use ik_cpu::far::{SCRATCH, partials};
use kernite_cuda::{Buffer, Cuda};
use kernite_graph::{Common, CpuPlace, Gpu, Graph, Mem, QueuePlace};
use kernite_graph_engine::Node;

use super::{Done, Kernels, Kv, buffer, common, grid, part, part_mut};
use crate::shape::{CHUNK, GROUP, HEAD, HEADS, KV, KV_HEADS};
use crate::{Result, text};

/// The positions of a node's block: the rows of a ring are a multiple, so that a block's rows are one run in a ring as
/// in a node's memory.
pub const BLOCK: usize = 1024;

/// The blocks of a node that the GPU takes a copy of at once, for a batch's queries.
const STAGED: usize = 4;

/// The floats of a batch's most scores and sums of each query head, as `far` keeps them, of each token.
pub const STATS: usize = 3 * 32 * 2;

/// The bytes of the GPU's memory that the nodes' positions take, of batches of `batch` tokens at most, in granules of
/// `granule` bytes.
pub fn gpu_bytes(batch: usize, granule: usize) -> usize {
    let staged = 2 * (STAGED * BLOCK * KV * size_of::<u16>()).next_multiple_of(granule);
    let state = [HEADS * HEAD, STATS].map(|floats| (batch * floats * size_of::<f32>()).next_multiple_of(granule));
    staged + state[0] + state[1]
}

/// Where the positions are, and which a token's window has.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The rows of each ring of full attention at most, and the positions of a token's window, its own the last, of a
    /// ring of so many: the nodes have those before.
    pub rows: usize,
    pub window: usize,
    /// The nodes, and the blocks of each: block `b` of positions is block `b / nodes` of node `b % nodes`.
    pub nodes: usize,
    blocks: usize,
}

impl Layout {
    /// The positions before the window of a token at `pos`, of a ring of `cap` rows: none where the ring has not the
    /// most rows, as it has all the positions.
    pub fn before(&self, pos: usize, cap: usize) -> usize {
        if cap == self.rows { (pos + 1).saturating_sub(self.window) } else { 0 }
    }

    /// The window of a ring of `cap` rows: `all` where the ring has not the most rows.
    pub fn window(&self, cap: usize, all: usize) -> usize {
        if cap == self.rows { self.window } else { all }
    }

    /// The rows of a node's K, or V, of each slot: the blocks', and one of no position, which a kernel of the nodes
    /// reads past the last.
    fn rows_of_slot(&self) -> usize {
        self.blocks * BLOCK + 1
    }

    /// The elements of a node's memory of slot `j` of full attention: its K, and then its V.
    fn slot(&self, j: usize) -> Range<usize> {
        let each = self.rows_of_slot() * KV;
        2 * j * each..2 * (j + 1) * each
    }

    /// The rows in its node's memory of positions `x` of block `b`, which go down as the positions go on.
    fn rows(&self, b: usize, x: &Range<usize>) -> Range<usize> {
        let top = (self.blocks - b / self.nodes) * BLOCK;
        let first = top - (x.end - b * BLOCK);
        first..first + x.len()
    }
}

/// Where `keep` and `back` take row `row` of a node's memory, of one of its blocks: `32 (8192 b + w)`, of row `w` of
/// block `b`, in runs of 4 values.
fn base(row: usize) -> u32 {
    (32 * (8 * BLOCK * (row / BLOCK) + row % BLOCK)) as u32
}

/// Positions `x` split at the multiples of [`BLOCK`]: each block, and its positions.
fn blocks(x: Range<usize>) -> impl Iterator<Item = (usize, Range<usize>)> {
    let each = move |b: usize| (b, x.start.max(b * BLOCK)..x.end.min((b + 1) * BLOCK));
    (x.start / BLOCK..x.end.div_ceil(BLOCK)).map(each).filter(|(_, x)| !x.is_empty())
}

/// The rows of a ring of `cap` rows, a multiple of [`BLOCK`], of positions `x` of one block: one run.
fn ring_rows(cap: usize, x: &Range<usize>) -> Range<usize> {
    let a = x.start % cap;
    cap - a - x.len()..cap - a
}

/// The positions the nodes hold, and what their calls share.
pub struct Far {
    pub layout: Layout,
    /// Of each node, of each slot of full attention, K and then V, each `[blocks][8][BLOCK][128]` and a row of `KV`
    /// after them, of the rows that [`Layout::rows`] gives: of a block, each kv head's values of each row, a head's
    /// after another's.
    stores: Vec<Mem<Common<u16>>>,
    /// A token's queries, clipped, and then its sinks, `[HEADS HEAD + HEADS]`.
    q: Mem<Common<f32>>,
    /// The nodes' partials of each query head of a kv head, and their most scores and sums, `[nodes][KV]` each, as
    /// `acc` and `ml` have a chunk's.
    parts: [Mem<Common<f32>>; 4],
    /// Each node's threads' room, [`SCRATCH`] floats each.
    scratch: Vec<Mem<[f32]>>,
    /// The GPU's copies of [`STAGED`] blocks of a node's K and V at a time, which a batch's queries take.
    staged: [Mem<Buffer<u16>>; 2],
    /// A batch's softmax of the positions before each query's window, as `far` keeps it and `flash` takes it: the sums
    /// of the values weighed, `[batch][HEADS HEAD]`, and the most scores and sums, [`STATS`] floats of each token.
    pub(super) acc: Mem<Buffer<f32>>,
    pub(super) ml: Mem<Buffer<f32>>,
}

impl Far {
    /// The memory of `fulls` slots of full attention of sequences of `ctx` positions at most, of rings of `rows` rows
    /// at most and windows of `window` positions, and of batches of `batch` tokens at most, in `g`, at `nodes`, whose
    /// places have `threads` each: each node's made by this thread on a CPU of the node's, so that the system gives it
    /// pages of the node's, and the thread put back on `home` after, or on any CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        g: &mut Graph<'static>,
        cuda: &Cuda,
        nodes: &[Node],
        threads: &[usize],
        fulls: usize,
        batch: usize,
        (ctx, rows, window): (usize, usize, usize),
        home: Option<usize>,
    ) -> Result<Far> {
        if !rows.is_multiple_of(BLOCK) || window > rows || window < BLOCK {
            return Err(format!("rings of {rows} rows and windows of {window}"));
        }
        let blocks = ctx.div_ceil(BLOCK).div_ceil(nodes.len());
        let layout = Layout { rows, window, nodes: nodes.len(), blocks };
        let len = fulls * layout.slot(0).len();
        let mut stores = vec![];
        let to = |cpus: &[usize]| kernite_cpu::launch(kernite_cpu::Grid::new(1, 1).on(cpus), |_| ()).map_err(text);
        for node in nodes {
            to(node.cpus().get(..1).ok_or("a node of no CPU")?)?;
            stores.push(g.memory(Box::new(Common::<u16>::new(Some(cuda), len).map_err(text)?)).map_err(text)?);
        }
        match home {
            Some(cpu) => to(&[cpu])?,
            None => kernite_cpu::launch(kernite_cpu::Grid::new(1, 1), |_| ()).map_err(text)?,
        }
        let each = nodes.len() * KV;
        let parts = [common(g, cuda, each)?, common(g, cuda, each)?, common(g, cuda, each)?, common(g, cuda, each)?];
        let scratch: Result<Vec<_>> =
            threads.iter().map(|&t| g.memory(vec![0.0f32; t * SCRATCH]).map_err(text)).collect();
        let staged = [buffer(g, cuda, STAGED * BLOCK * KV)?, buffer(g, cuda, STAGED * BLOCK * KV)?];
        let (acc, ml) = (buffer(g, cuda, batch * HEADS * HEAD)?, buffer(g, cuda, batch * STATS)?);
        let q = common(g, cuda, HEADS * HEAD + HEADS)?;
        Ok(Far { layout, stores, q, parts, scratch: scratch?, staged, acc, ml })
    }

    /// Writes to `g` the launches of `keep`, at `gpu`, that write the rows of K and V of slot `il` of `kv`, slot `j`
    /// of full attention, of the `t` positions from `pos`'s to the nodes that hold them.
    #[allow(clippy::too_many_arguments)]
    pub fn keep(
        &mut self,
        g: &mut Graph<'static>,
        gpu: QueuePlace<Gpu>,
        kernels: &Rc<Kernels>,
        kv: &Rc<Kv>,
        pos: &Mem<[u32]>,
        il: usize,
        j: usize,
        t: usize,
    ) {
        let (layout, each) = (self.layout, self.layout.rows_of_slot() * KV);
        for (p, store) in self.stores.iter_mut().enumerate() {
            let (k, kv) = (kernels.clone(), kv.clone());
            gpu.call(g, (pos.part(..), store.part_mut(layout.slot(j))), move |(pos, mut kept)| -> Done {
                let first = pos.first().map_or(0, |&p| p as usize);
                let ([kc, vc], at) = kv.caches(il)?;
                let cap = at.len() / KV;
                for (b, x) in blocks(first..first + t).filter(|(b, _)| b % layout.nodes == p) {
                    let (ring, rows) = (ring_rows(cap, &x), layout.rows(b, &x));
                    for (values, cache) in [kc, vc].into_iter().enumerate() {
                        let cache = cache.borrow();
                        let mut to = kept.part_mut(values * each..(values + 1) * each).ok_or("past a node's")?;
                        let (g, from, runs) =
                            (grid([ring.len(), 8, 1], [32, 1, 1]), part(&cache, at.clone())?, 32 * ring.len());
                        k.prefill.keep(g, &from, &mut to, ring.start as u32, base(rows.start), runs as u32)?;
                    }
                }
                Ok(())
            });
        }
    }

    /// Writes to `g` the partials of a token's queries, the first `HEADS HEAD` floats of `q`, and sinks, `sinks` of
    /// `qproj`, of the positions before its window, of slot `j` of full attention, whose ring has `cap` rows, at the
    /// nodes, whose places and threads are `cpus`: the GPU copies them for the nodes, by `cuda`, where there are such.
    #[allow(clippy::too_many_arguments)]
    pub fn token(
        &mut self,
        g: &mut Graph<'static>,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        cuda: &Cuda,
        pos: &Mem<[u32]>,
        q: &Mem<Buffer<f32>>,
        qproj: &Mem<Buffer<f32>>,
        sinks: Range<usize>,
        j: usize,
        cap: usize,
        scale: f32,
    ) {
        let Far { layout, stores, q: host, parts, scratch, .. } = self;
        let (layout, nh, c) = (*layout, HEADS * HEAD, cuda.clone());
        let access = (pos.part(..), q.part(..nh), qproj.part(sinks), host.part_mut(..));
        gpu.call(g, access, move |(pos, q, sinks, mut host)| -> Done {
            if layout.before(pos.first().map_or(0, |&p| p as usize), cap) == 0 {
                return Ok(());
            }
            c.copy(&mut host.part_mut(..nh).ok_or("queries past")?, &q)?;
            Ok(c.copy(&mut host.part_mut(nh..).ok_or("sinks past")?, &sinks)?)
        });
        let each = layout.rows_of_slot() * KV;
        for (p, ((&(place, threads), store), scratch)) in cpus.iter().zip(&*stores).zip(scratch).enumerate() {
            let node = p * KV..(p + 1) * KV;
            let [a0, a1, a2, ml] = parts.each_mut().map(|part| part.part_mut(node.clone()));
            let access =
                ((pos.part(..), host.part(..), store.part(layout.slot(j))), (a0, a1, a2, ml), scratch.part_mut(..));
            place.call(g, access, move |((pos, q, kv), (a0, a1, a2, ml), scratch)| -> Done {
                let before = layout.before(pos.first().map_or(0, |&p| p as usize), cap);
                if before == 0 {
                    return Ok(());
                }
                let chunks: Vec<Range<usize>> = blocks(0..before)
                    .filter(|(b, _)| b % layout.nodes == p)
                    .flat_map(|(b, x)| {
                        let rows = layout.rows(b, &x);
                        rows.clone().step_by(CHUNK).map(move |r| r..(r + CHUNK).min(rows.end))
                    })
                    .collect();
                let ((k, v), (q, sinks)) = (kv.split_at(each), q.split_at(nh));
                Ok(partials(place.grid(1, threads), q, sinks, scale, [k, v], &chunks, scratch, [a0, a1, a2], ml)?)
            });
        }
    }

    /// Writes to `g` the softmax, at `gpu`, of a batch's `t` queries `q` and their sinks, `sinks` of each token's
    /// `qrows` floats of `qproj`, of the positions before their windows of slot `j` of full attention, whose ring has
    /// `cap` rows, at `pos` on, that the nodes hold: each node's blocks, [`STAGED`] at a time, copied to the GPU by
    /// `cuda`, and `far` of them, which keeps it for `flash`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch(
        &mut self,
        g: &mut Graph<'static>,
        gpu: QueuePlace<Gpu>,
        (cuda, kernels): (&Cuda, &Rc<Kernels>),
        pos: &Mem<[u32]>,
        (q, qproj): (&Mem<Buffer<f32>>, &Mem<Buffer<f32>>),
        (qrows, sinks): (usize, Range<usize>),
        (j, cap, t, scale): (usize, usize, usize, f32),
    ) {
        let Far { layout, stores, staged: [sk, sv], acc, ml, .. } = self;
        let (layout, nh, each) = (*layout, HEADS * HEAD, layout.rows_of_slot() * KV);
        for (p, store) in stores.iter().enumerate() {
            let (c, k, sinks) = (cuda.clone(), kernels.clone(), sinks.clone());
            let access = (
                (pos.part(..), store.part(layout.slot(j)), q.part(..t * nh), qproj.part(..t * qrows)),
                (sk.part_mut(..), sv.part_mut(..), acc.part_mut(..t * nh), ml.part_mut(..t * STATS)),
            );
            gpu.call(g, access, move |((pos, kept, q, qp), (mut sk, mut sv, mut acc, mut ml))| -> Done {
                let first = pos.first().map_or(0, |&p| p as usize);
                // The node's blocks of the positions before the last token's window, from its first.
                let blocks = layout.before(first + t - 1, cap).div_ceil(BLOCK);
                let (mine, top) = (blocks.saturating_sub(p).div_ceil(layout.nodes), layout.blocks * BLOCK);
                for from in (0..mine).step_by(STAGED) {
                    let count = STAGED.min(mine - from);
                    let rows = (top - (from + count) * BLOCK) * KV..(top - from * BLOCK) * KV;
                    for (values, to) in [&mut sk, &mut sv].into_iter().enumerate() {
                        let rows = kept.part(values * each + rows.start..values * each + rows.end);
                        let to = to.part_mut(..count * BLOCK * KV);
                        c.copy(&mut to.ok_or("rows past the copies")?, &rows.ok_or("rows past a node's")?)?;
                    }
                    let g = grid([KV_HEADS, t.div_ceil(16), 1], [4, 8, 1]);
                    let fresh = u32::from(p == 0 && from == 0);
                    let [t32, first, count, last] = [t, first, count, from + count - 1].map(|x| x as u32);
                    let [nodes, node, window] = [layout.nodes, p, layout.window].map(|x| x as u32);
                    let [qstride, sinks] = [qrows / 4, sinks.start].map(|x| x as u32);
                    for h in 0..GROUP as u32 {
                        k.prefill.far(
                            g, &q, &qp, &sk, &sv, &mut acc, &mut ml, t32, first, count, last, nodes, node, window,
                            qstride, sinks, h, fresh, scale,
                        )?;
                    }
                }
                Ok(())
            });
        }
    }

    /// Writes to `g` the copies of the nodes' partials to the first chunks of `acc` and `ml`, at `gpu` by `cuda`, where
    /// they gave any, of a token of a ring of `cap` rows.
    pub fn merge(
        &self,
        g: &mut Graph<'static>,
        gpu: QueuePlace<Gpu>,
        cuda: &Cuda,
        pos: &Mem<[u32]>,
        to: [&mut Mem<Buffer<f32>>; 4],
        cap: usize,
    ) {
        let (layout, each) = (self.layout, self.layout.nodes * KV);
        for (from, to) in self.parts.iter().zip(to) {
            let c = cuda.clone();
            gpu.call(g, (pos.part(..), from.part(..), to.part_mut(..each)), move |(pos, from, mut to)| -> Done {
                if layout.before(pos.first().map_or(0, |&p| p as usize), cap) == 0 {
                    return Ok(());
                }
                Ok(c.copy(&mut to, &from)?)
            });
        }
    }

    /// Writes to `g` the launches of `back`, at `gpu`, that bring back to the ring of slot `il` of `kv`, slot `j` of
    /// full attention, the positions of the window of a token at `pos` that it has moved past, of a sequence of `len`.
    #[allow(clippy::too_many_arguments)]
    pub fn back(
        &self,
        g: &mut Graph<'static>,
        gpu: QueuePlace<Gpu>,
        kernels: &Rc<Kernels>,
        kv: &Rc<Kv>,
        il: usize,
        j: usize,
        pos: usize,
        len: usize,
    ) {
        let (layout, each, cap) = (self.layout, self.layout.rows_of_slot() * KV, kv.rows[il]);
        let gone = (pos + 1).saturating_sub(layout.window)..pos.min(len.saturating_sub(cap));
        if cap != layout.rows || gone.is_empty() {
            return;
        }
        for (b, x) in blocks(gone) {
            let (k, kv, (ring, rows)) = (kernels.clone(), kv.clone(), (ring_rows(cap, &x), layout.rows(b, &x)));
            let store = &self.stores[b % layout.nodes];
            gpu.call(g, store.part(layout.slot(j)), move |kept| -> Done {
                let ([kc, vc], at) = kv.caches(il)?;
                for (values, cache) in [kc, vc].into_iter().enumerate() {
                    let mut cache = cache.borrow_mut();
                    let from = kept.part(values * each..(values + 1) * each).ok_or("past a node's")?;
                    let g = grid([8, ring.len(), 1], [32, 1, 1]);
                    k.prefill.back(
                        g,
                        &from,
                        &mut part_mut(&mut cache, at.clone())?,
                        ring.start as u32,
                        base(rows.start),
                    )?;
                }
                Ok(())
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node's blocks are every other of two nodes', and a block's positions go down its rows, as they go down a
    /// ring's, so that a run of positions in a block is a run of rows in both.
    #[test]
    fn a_blocks_positions_are_a_run_of_rows_in_its_nodes_memory_and_in_a_ring() {
        let layout = Layout { rows: 4096, window: 3840, nodes: 2, blocks: 3 };
        assert_eq!(
            blocks(1000..3100).collect::<Vec<_>>(),
            [(0, 1000..1024), (1, 1024..2048), (2, 2048..3072), (3, 3072..3100)]
        );
        assert_eq!(blocks(5..5).count(), 0);
        // Block 0 is node 0's first, its position 0 the row before the last block's; block 3 node 1's second.
        assert_eq!(layout.rows(0, &(0..1)), 3071..3072);
        assert_eq!(layout.rows(0, &(0..1024)), 2048..3072);
        assert_eq!(layout.rows(3, &(3072..3100)), 2048 - 28..2048);
        assert_eq!(layout.rows(1, &(1024..1030)), 3066..3072);
        assert_eq!(ring_rows(4096, &(4096..4100)), 4092..4096);
        assert_eq!(ring_rows(4096, &(3072..4096)), 0..1024);
        assert_eq!(layout.slot(1), 2 * 3073 * KV..4 * 3073 * KV);
        assert_eq!((layout.before(3839, 4096), layout.before(3840, 4096), layout.before(5000, 3072)), (0, 1, 0));
    }
}
