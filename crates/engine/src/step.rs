//! A step as a graph of calls, kernite-graph's: the GPU's kernels, a call each, the copies between the GPU and the
//! host, and a call at each NUMA node for its part of the experts that the GPU's cache does not hold. A step is of
//! `t` tokens: of one, a decode step, or of a batch of a prompt's, which the attention, the dense products and the
//! experts take at once. The graph is written once for a number of tokens, for the visits of [`Hp::schedule`], and run
//! for each step of that many: what a run changes, the tokens and their first position, the calls read from the
//! host's memory when they are made.
//!
//! The residual streams are rows of one buffer, `stack`, each `t` rows of `n`, a token's each: the blocks' streams, one
//! after another, and the current one after them, so that a mix reads the states as one run of rows. A visit that
//! starts a block writes its output to the row after its input's, which stays as the block's stream. A pass of the loop
//! after the first copies the bank of the pass before, its blocks after its first and its output, to `bank`, and starts
//! again from the prelude's output.
//!
//! The caches of K and V hold a position's row before the rows of the positions before it, so that a token's keys are
//! one run of rows, or two where a sliding window's ring wraps: the row of position `p` is `cap - 1 - p % cap`. They
//! are buffers of [`Kv`]'s, not the graph's memory, so that the full-attention ones are made anew with more rows as the
//! sequence grows: the calls that reach them are all at the GPU, whose calls run in the order they are written.
//!
//! A batch's experts: those that the GPU's cache holds go in items of 32 of a pair of a token and an expert, which the
//! host groups by slot; the nodes take the others, grouped by expert; and each token's sum is convolved onto its
//! stream. A batch's short convolutions read the 3 inputs of their rings before the batch's, and leave its last 3.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use ik_cpu::{Experts, Format, Matrix, Room, order};
use ik_model::config::Hp;
use ik_model::vision::{PICTURES, Pictures};
use kernite_cuda::{Buffer, Cuda, Grid, Memory as Reads, MemoryMut as Writes, Part, Plain};
use kernite_graph::{Common, CpuPlace, Gpu, Graph, Mem, QueuePlace, Read, Writing};
use kernite_graph_engine::Near;

use crate::Result;
use crate::draft::Drafter;
use crate::engine::SURE;
use crate::experts::{self, Bank, NONE};
use crate::shape::{
    ALONE, CHUNK, EXPERT_ROWS, EXPERTS, GATES, GROUP, HEAD, HEADS, KV, KV_HEADS, REL, STATES, T_MAX, USED,
};
use crate::weights::{Dense, Layer, Rows, SKETCH_COLS, SKETCH_STEP, Sketch, Weights};

pub mod far;
pub mod stream;

use far::Far;

/// The GPU's kernels.
pub struct Kernels {
    pub vector: ik_gpu::vector::kernels::Kernels,
    pub attention: ik_gpu::attention::kernels::Kernels,
    pub dense: kernite_dense::kernels::Kernels,
    pub experts: ik_gpu::experts::kernels::Kernels,
    pub prefill: ik_gpu::prefill::kernels::Kernels,
    pub draft: ik_gpu::draft::kernels::Kernels,
    pub vision: ik_gpu::vision::kernels::Kernels,
    pub sample: ik_gpu::sample::kernels::Kernels,
    /// The GPU's SMs.
    pub sms: usize,
}

impl Kernels {
    pub fn load(cuda: &Cuda) -> Result<Kernels> {
        Ok(Kernels {
            vector: ik_gpu::vector::kernels::Kernels::load(cuda)?,
            attention: ik_gpu::attention::kernels::Kernels::load(cuda)?,
            dense: kernite_dense::kernels::Kernels::load(cuda)?,
            experts: ik_gpu::experts::kernels::Kernels::load(cuda)?,
            prefill: ik_gpu::prefill::kernels::Kernels::load(cuda)?,
            draft: ik_gpu::draft::kernels::Kernels::load(cuda)?,
            vision: ik_gpu::vision::kernels::Kernels::load(cuda)?,
            sample: ik_gpu::sample::kernels::Kernels::load(cuda)?,
            sms: cuda.multiprocessors() as usize,
        })
    }
}

/// What the graph's calls are given beside its memory: the GPU's calls share what the GPU has, and the nodes' calls,
/// on threads of their own, what the host has.
pub struct Given {
    pub hp: Hp,
    pub cuda: Cuda,
    pub kernels: Rc<Kernels>,
    pub weights: Rc<Weights>,
    /// Each layer's cache of experts, which a swap changes between runs, and a batch's steps at a visit's start too,
    /// whose calls read it as they run.
    pub cached: Vec<RefCell<experts::Cached>>,
    /// Each layer's experts at each node.
    pub at_nodes: Vec<Vec<Arc<Experts<Near<u8>>>>>,
    /// The rows of the vocabulary head that the nodes hold, a part at each: those past the GPU's, or all of them, where
    /// the GPU lends its own to a long prompt's steps; none else. A step's nodes multiply the rows past the GPU's.
    pub head: Vec<Arc<Matrix<Near<u32>>>>,
    /// Of each layer, the attention's q, k and v projections at each node, as its `qkv` has their rows, and its output
    /// projection: none where the GPU has them.
    pub qkv: Vec<Vec<Arc<Matrix<Near<u32>>>>>,
    pub wo: Vec<Vec<Arc<Matrix<Near<u32>>>>>,
    /// The embedding, BF16 `[vocab][n]`, which the host has.
    pub embed: Arc<Vec<u16>>,
    /// The rows of the pictures that the sequence may read, which stand in for the embedding's of their ids.
    pub pictures: Arc<RwLock<Pictures>>,
    /// How often the routing chose each expert, which the first node counts.
    pub uses: Arc<experts::Uses>,
    /// What the GPU streams a batch's experts with, where its cache does not hold them all.
    pub stream: Option<Rc<RefCell<stream::Stream>>>,
    /// The drafter whose guesses a cycle's step takes, and how many, where there is one.
    pub draft: Option<(Rc<Drafter>, usize)>,
}

/// A visit of a layer, as the step's bookkeeping of the streams has it.
#[derive(Clone, Copy, Debug)]
struct Visit {
    /// The slot of its caches, and its layer.
    il: usize,
    ip: usize,
    /// Whether it is of the loop's second or third pass.
    looped: bool,
    /// The row of `stack` of the current stream, and so the states of a mix, the rows up to it.
    x: usize,
    /// Whether it starts a block: its output goes to the row after.
    starts: bool,
    /// What it does first at the loop's start: keeps the stream as the prelude's, or starts a pass after the first,
    /// whose bank is `stack`'s rows `from..from + count`, and whose stream starts at row `to`.
    keep: bool,
    pass: Option<(usize, usize, usize)>,
    /// The states of the bank of its pass.
    bank: usize,
}

/// The visits of a step, and the rows of `stack` that it uses, and that of the output's stream.
fn visits(hp: &Hp) -> Result<(Vec<Visit>, usize, usize)> {
    let (mut x, mut prelude, mut bank, mut rows) = (0, 0, 0, 1);
    let mut out = vec![];
    for st in hp.schedule() {
        let (mut keep, mut pass) = (false, None);
        if st.ip == hp.loop_start {
            if st.pass == 0 {
                keep = true;
                prelude = x;
            } else {
                bank = x - prelude;
                pass = Some((prelude + 1, bank, prelude));
                x = prelude;
            }
        }
        let starts = st.ip.is_multiple_of(hp.block_size);
        out.push(Visit { il: st.il, ip: st.ip, looped: st.pass > 0, x, starts, keep, pass, bank });
        if starts {
            x += 1;
        }
        rows = rows.max(x + 1);
        if x + 1 > STATES || bank > STATES {
            return Err(format!("a mix of {} states; the kernels mix {STATES} at most", (x + 1).max(bank)).into());
        }
    }
    Ok((out, rows, x))
}

/// The threads of a block of `nvfp4`: a warp is 8 along x by 4 along y, which share its 8 rows as `nvfp4` says, and the
/// block's warps are along z.
const NVFP4_THREADS: [usize; 3] = [8, 4, EXPERT_ROWS / 8];

/// The threads of a block of `mxfp8`: 16 along a warp's runs, its halves along y, its warps along z.
const MXFP8_THREADS: [usize; 3] = [16, 2, EXPERT_ROWS / 8];

/// A grid of a thread for each of `n` elements of each of `tokens`, in blocks of 256, the token along y.
fn each(n: usize, tokens: usize) -> Grid {
    Grid::of([n.div_ceil(256), tokens, 1], [256, 1, 1])
}

/// A grid of a block for each of `tokens`, along z: of 1024 threads, which take a token's 2304 values in one pass,
/// where the tokens are fewer than 64, and the blocks too few to fill the GPU; else of 256, 6 of which an SM holds at
/// once where it holds one of 1024. A batch of 2048 tokens' norm took 70 us with blocks of 1024, and takes 46 now.
fn norms(tokens: usize) -> Grid {
    Grid::of([1, 1, tokens], [if tokens < 64 { 1024 } else { 256 }, 1, 1])
}

/// How long a node's threads spin for the next launch, and its place's thread for the next call, before they sleep:
/// longer than a token takes, since a token misses the GPU's cache at some visits only, and a thread woken from its
/// sleep, once its core has gone idle, costs the visit about 100 us.
pub(crate) const NODE_SPIN: Duration = Duration::from_millis(30);

/// The tokens of a product of tokens each alone, as [`gemv`](kernite_dense::kernels) takes them: how many, and in
/// floats how far apart their inputs are in `x` and in `x2`, and their products in `y`.
#[derive(Clone, Copy, Debug)]
struct Tokens {
    count: usize,
    x: usize,
    x2: usize,
    y: usize,
}

impl Tokens {
    /// One token, of products of `y` floats at most.
    fn one(y: usize) -> Tokens {
        Tokens { count: 1, x: 0, x2: 0, y }
    }

    /// `count` tokens, of inputs `x` floats apart and products `y` apart.
    fn of(count: usize, x: usize, y: usize) -> Tokens {
        Tokens { count, x, x2: x, y }
    }

    /// The parameters of `gemv`: the tokens' runs apart in `x` and in `x2`, and their products' floats in `y`.
    fn params(self) -> [usize; 3] {
        [self.x / 8, self.x2 / 8, self.y]
    }
}

/// The dense product of tokens each alone, `y = d x`, as [`gemv`](kernite_dense::kernels) has it, of `x` as it is.
fn gemv(k: &Kernels, d: &Dense, x: &impl Reads<f32>, y: &mut impl Writes<f32>, tokens: Tokens) -> Done {
    gemv_of::<0>(k, d, x, x, x, y, 0.0, tokens)
}

/// The dense product of tokens each alone, of `x` normed by its rms, `eps` and the weights `g`.
fn gemv_normed(
    k: &Kernels,
    d: &Dense,
    x: &impl Reads<f32>,
    g: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    eps: f32,
    tokens: Tokens,
) -> Done {
    gemv_of::<1>(k, d, x, x, g, y, eps, tokens)
}

/// `y = d x` of `x` as `gemv` takes it of `P`, of `tokens`, of [`tokens_product`].
#[allow(clippy::too_many_arguments)]
fn gemv_of<const P: usize>(
    k: &Kernels,
    d: &Dense,
    x: &impl Reads<f32>,
    x2: &impl Reads<f32>,
    g: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    e: f32,
    tokens: Tokens,
) -> Done {
    let ([tx, tx2, _], q) = (tokens.params(), d.k / 8 / P.max(1));
    // The runs of the tokens before the last and of the last.
    let before = tokens.count.saturating_sub(1);
    let (xs, xs2) = (before * tx + q, if P == 2 { before * tx2 + q } else { 0 });
    tokens_product::<P>(k, d, (x, x2, g), y, e, [0, xs, xs2, ONE, ONE, 0, q], tokens)
}

/// The `second` and `third` of `gemv` that leave all rows to one input.
const ONE: usize = u32::MAX as usize;

/// The rows from which on a matrix's products are `gemv_mma`'s, of a block for each 16 rows and 8 tokens, on the
/// tensor cores, which takes 8 tokens as fast as one; of fewer, whose blocks are too few to keep the GPU's reads in
/// flight, `gemv`'s, of a block for each 4 rows and token, which takes one token in less time: on this PC, of 128 rows
/// of 2304, 2.3 us where `gemv_mma` takes 3.9, of 1536 rows 9.9 us where it takes 10.4, and of 8 tokens 33.5 where it
/// takes 10.4. Which a matrix's are does not hang on the count of tokens, so that each token's products are the same,
/// bit for bit, of any count. Of 4 rows a block, a token's take as long as of 2, and 8 tokens' a third less: of the
/// router, 128 rows of 2304, 3.00 us where 2 rows took 2.95, and of 8 tokens 4.21 where they took 6.17.
pub(crate) const MMA_ROWS: usize = 256;

/// The warps of a block of `gemv_mma` of `k` columns: 8 of 4608 at most, else 16, as many as keep the GPU's reads in
/// flight, each round of 64 columns of a warp's. Of 8608 rows of 2304, in the engine, 8 take 52.7 us where 4 took 54.5.
pub(crate) fn mma_warps(k: usize) -> usize {
    if k <= 4608 { 8 } else { 16 }
}

/// `y = d x` of the tokens, of `gemv_mma` of a matrix of [`MMA_ROWS`] rows or more, of [`mma_warps`], else of `gemv`:
/// of `x`, `x2` and `g` as they take them of `P`, and of `[zx, xs, xs2, second, third, zg, gs]`, which `second` and
/// `third`, where they are not [`ONE`], are multiples of 16 of.
#[allow(clippy::too_many_arguments)]
fn tokens_product<const P: usize>(
    k: &Kernels,
    d: &Dense,
    (x, x2, g): (&impl Reads<f32>, &impl Reads<f32>, &impl Reads<f32>),
    y: &mut impl Writes<f32>,
    e: f32,
    [zx, xs, xs2, s2, s3, zg, gs]: [usize; 7],
    tokens: Tokens,
) -> Done {
    let (w, kd, rs, q) = (&d.w, &k.dense, d.rows, d.k / 8 / P.max(1));
    let ([tx, tx2, ty], n) = (tokens.params(), tokens.count);
    if [s2, s3].iter().any(|&end| end != ONE && end % 16 != 0) {
        return Err(format!("inputs from rows {s2} and {s3} on, which are not multiples of 16").into());
    }
    if d.rows < MMA_ROWS {
        if !d.rows.is_multiple_of(4) {
            return Err(format!("a product of {} rows, which `gemv` takes 4 at a time", d.rows).into());
        }
        let b = Grid::of([tokens.count, d.rows.div_ceil(4), 1], [32 * d.k.div_ceil(256).clamp(1, 16), 1, 1]);
        kd.gemv::<4, P>(b, w, x, x2, g, y, rs, q, e, zx, 0, xs, xs2, 1, s2, s3, zg, gs, tx, tx2, ty, n)?;
        return Ok(());
    }
    let b = Grid::of([d.rows.div_ceil(16), tokens.count.div_ceil(8), 1], [4, 8, mma_warps(d.k)]);
    match mma_warps(d.k) {
        8 => {
            kd.gemv_mma::<8, P, 0>(b, w, x, x2, g, y, rs, q, e, zx, 0, xs, xs2, 1, s2, s3, zg, gs, tx, tx2, ty, n, w)?
        }
        _ => {
            kd.gemv_mma::<16, P, 0>(b, w, x, x2, g, y, rs, q, e, zx, 0, xs, xs2, 1, s2, s3, zg, gs, tx, tx2, ty, n, w)?
        }
    }
    Ok(())
}

/// The screen's buffers of [`screened_head`]: each token's input in two parts and their scales, the bounds of each
/// tile's logits, and the tiles it keeps.
type Screen<'a, U, F> = (&'a mut U, &'a mut F, &'a mut F, &'a mut F, &'a mut U);

/// The logits of the rows of the vocabulary head `d`, all of it, that may hold the most likely token of any of
/// `tokens`, of their outputs `x` normed by its rms, `eps` and the weights `g`, as [`gemv_normed`] has them, bit for
/// bit, before the soft cap `cap`, of a vocabulary of the first `vocab` rows: [`sketch_input`](kernite_dense::kernels)
/// parts each token's input normed into two of 8 bits, `screen` bounds each tile of 16 rows' logits by the head's
/// `sketch`, `limit` keeps the tiles of the rows whose logits capped may be the greatest of a token's, and `gemv_mma`
/// sums only those tiles' rows. Of a `draw` of one token, its draws, the bound of its greatest key, its scale and
/// least share, `screen` writes each row's sketch product to `y` too, and `limit_drawn` keeps the tiles that may hold
/// the token `drawn` draws, of those and the bounds.
#[allow(clippy::too_many_arguments)]
fn screened_head(
    k: &Kernels,
    d: &Dense,
    sketch: &Sketch,
    (x, g): (&impl Reads<f32>, &impl Reads<f32>),
    (xq, xs, lo, hi, keep): Screen<impl Writes<u32>, impl Writes<f32>>,
    y: &mut impl Writes<f32>,
    (eps, cap, vocab): (f32, f32, usize),
    tokens: Tokens,
    draw: Option<(&impl Reads<u32>, &mut impl Writes<f32>, f32, f32)>,
) -> Done {
    let (quads, tiles, count) = (d.k / 8, d.rows / 16, tokens.count);
    let [tx, _, ty] = tokens.params();
    let (kd, rs) = (&k.dense, d.rows);
    let fits = d.rows >= MMA_ROWS && d.rows.is_multiple_of(16) && mma_warps(d.k) == 8 && d.k <= SKETCH_COLS;
    let fits = fits && d.k.is_multiple_of(SKETCH_STEP);
    if !fits || tokens.x != d.k || count > ALONE {
        return Err(format!("a screen of {count} tokens of a head of {} rows of {}", d.rows, d.k).into());
    }
    kd.sketch_input(Grid::of([count, 1, 1], [quads.next_multiple_of(32), 1, 1]), x, g, xq, xs, quads, eps, 1)?;
    let (block, supers) = (Grid::of([tiles, 1, 1], [4, 8, 9]), d.k / 128);
    let (sk, rounds) = ((&sketch.codes, &sketch.s, &sketch.e), supers / 9);
    let one = Grid::of([1, 1, 1], [1024, 1, 1]);
    match draw {
        Some((draws, bound, scale, least)) if count == 1 => {
            // Each row's sketch product into `y`, which no drafter's sureness holds back.
            let (sure, all) = (&*xs, f32::NEG_INFINITY);
            kd.screen::<1>(
                block, sk.0, sk.1, sk.2, &*xq, &*xs, lo, hi, rs, vocab, supers, rounds, tiles, 1, y, sure, all,
            )?;
            let bounds = (&*lo, &*hi, &*y, &*xs);
            k.sample.limit_drawn(
                one, bounds.0, bounds.1, bounds.2, bounds.3, draws, keep, bound, tiles, vocab, scale, least, cap,
            )?
        }
        Some(_) => return Err(format!("a draw of the screen of {count} tokens").into()),
        None => {
            // Of the head's tokens, no `mids`, nor how sure the drafter is.
            kd.screen::<0>(
                block, sk.0, sk.1, sk.2, &*xq, &*xs, lo, hi, rs, vocab, supers, rounds, tiles, count, y, &*xs, 0.0,
            )?;
            k.dense.limit(one, &*lo, &*hi, &*xs, keep, tiles, count, cap)?
        }
    }
    let b = Grid::of([tiles, count.div_ceil(8), 1], [4, 8, 8]);
    let xs = (count - 1) * tx + quads;
    kd.gemv_mma::<8, 1, 1>(
        b, &d.w, x, x, g, y, rs, quads, eps, 0, 0, xs, 0, 1, ONE, ONE, 0, quads, tx, tx, ty, count, &*keep,
    )?;
    Ok(())
}

/// `y = d x` of the three inputs of each of `tokens`, each normed by its rms, `eps` and its weights: rows `ends[0]..` of
/// `d` take the second input and the second weights, and `ends[1]..` the third, multiples of 16. `x` has a token's
/// inputs and `g` the weights one after another, `apart` floats on, or one only, where `apart` is 0.
#[allow(clippy::too_many_arguments)]
fn gemv_three(
    k: &Kernels,
    d: &Dense,
    ends: [usize; 2],
    x: &impl Reads<f32>,
    xs: usize,
    g: &impl Reads<f32>,
    gs: usize,
    apart: [usize; 2],
    y: &mut impl Writes<f32>,
    eps: f32,
    tokens: Tokens,
) -> Done {
    let [second, third, xs, gs] = [ends[0], ends[1], xs / 8, gs / 8];
    let [zx, zg] = apart.map(|a| a / 8);
    tokens_product::<1>(k, d, (x, x, g), y, eps, [zx, xs, 0, second, third, zg, gs], tokens)
}

/// The rows of a full-attention slot's caches for a sequence of `len` tokens, of `ctx` at most: the sequence's, and the
/// 16 positions after it that a batch's last block of queries reads, in whole granules of the GPU's memory, 1024 rows of
/// 2 KiB, and `ctx + 16` at most.
pub fn full_rows(len: usize, ctx: usize) -> usize {
    (len + 16).next_multiple_of(1024).min((ctx + 16).next_multiple_of(1024))
}

/// The rows of a sliding window's ring of `hp`, of steps of `batch` tokens at most: its window and the tokens of a
/// batch's step, or of a branch, the more.
fn ring(hp: &Hp, batch: usize) -> usize {
    (hp.n_swa + T_MAX.max(batch)).next_multiple_of(CHUNK)
}

/// The caches of K and V of each slot, `[rows][1024]` each, f16: a sliding window's hold its window, and a branch's
/// tokens after it, or a batch's, the more; a full-attention slot's the sequence, as [`full_rows`] gives them, a
/// multiple of 1024 rows, 2 MiB, which the GPU's memory is taken in. The windows' are parts of two buffers, of K and of
/// V, that hold them all, as a window's alone would take 4 MiB. The calls at the GPU borrow each while they are made.
pub struct Kv {
    /// The windows' K and V: each window's after those of the windows before it.
    windows: [RefCell<Buffer<u16>>; 2],
    /// Of each slot of full attention, K and V.
    fulls: Vec<[RefCell<Buffer<u16>>; 2]>,
    /// Of each slot, its rows, and where they are.
    rows: Vec<usize>,
    at: Vec<At>,
    /// The slots of full attention.
    full: Vec<usize>,
}

/// The buffers of a slot's K and V.
type Caches<'a> = [&'a RefCell<Buffer<u16>>; 2];

/// Where a slot's caches are: from a row of the windows' on, or the caches of the slot of full attention of an index.
#[derive(Clone, Copy)]
enum At {
    Window(usize),
    Full(usize),
}

impl Kv {
    /// The rows of each cache of full attention.
    fn full_rows(&self) -> Option<usize> {
        self.full.first().map(|&il| self.rows[il])
    }

    /// Slot `il`'s caches of K and V: the buffers they are in, and their elements in each.
    fn caches(&self, il: usize) -> std::result::Result<(Caches<'_>, Range<usize>), &'static str> {
        let rows = *self.rows.get(il).ok_or("a slot past the caches")?;
        match *self.at.get(il).ok_or("a slot past the caches")? {
            At::Window(row) => Ok((self.windows.each_ref(), row * KV..(row + rows) * KV)),
            At::Full(j) => Ok((self.fulls.get(j).ok_or("a slot past the caches")?.each_ref(), 0..rows * KV)),
        }
    }

    /// Makes each sliding window's ring one of `cap` rows, by `cuda`, where it is not, with the `window` positions
    /// before `pos` in the rows they are at in the new, those that the tokens after read, and the others zero. A ring
    /// of `cap` rows has position `p` at row `cap - 1 - p % cap`, so the positions go in runs that neither ring wraps
    /// within.
    fn rewindow(&mut self, cuda: &Cuda, cap: usize, pos: usize, window: usize) -> Result<()> {
        let windows: Vec<usize> = (0..self.at.len()).filter(|&il| matches!(self.at[il], At::Window(_))).collect();
        let Some(&old) = windows.first().map(|&il| &self.rows[il]).filter(|&&old| old != cap) else {
            return Ok(());
        };
        for buffer in &mut self.windows {
            let (mut new, buffer) = (cuda.alloc::<u16>(windows.len() * cap * KV)?, buffer.get_mut());
            for (k, &il) in windows.iter().enumerate() {
                let At::Window(from) = self.at[il] else { continue };
                let mut a = pos.saturating_sub(window);
                while a < pos {
                    let b = pos.min(a + old - a % old).min(a + cap - a % cap);
                    let (was, to) = (from + old - 1 - (b - 1) % old, k * cap + cap - 1 - (b - 1) % cap);
                    let to = new.part_mut(to * KV..(to + b - a) * KV)?;
                    let from = buffer.part(was * KV..(was + b - a) * KV)?;
                    cuda.copy(&mut { to }, &from)?;
                    a = b;
                }
            }
            *buffer = new;
        }
        for (k, &il) in windows.iter().enumerate() {
            (self.rows[il], self.at[il]) = (cap, At::Window(k * cap));
        }
        Ok(())
    }

    /// Makes each cache of full attention one of `rows` rows, by `cuda`, with its first `used` positions in the rows
    /// they are at in the new, and the others zero: a cache at a time, so that the memory it takes beside the new rows
    /// is one cache's old rows.
    fn resize(&mut self, cuda: &Cuda, rows: usize, used: usize) -> Result<()> {
        for (&il, caches) in self.full.iter().zip(&mut self.fulls) {
            let old = self.rows[il];
            for cache in caches {
                let mut new = cuda.alloc::<u16>(rows * KV)?;
                if used > 0 {
                    let to = new.part_mut((rows - used) * KV..rows * KV)?;
                    let from = cache.get_mut();
                    let from = from.part((old - used) * KV..old * KV)?;
                    cuda.copy(&mut { to }, &from)?;
                }
                *cache.get_mut() = new;
            }
            self.rows[il] = rows;
        }
        Ok(())
    }
}

/// The most items of 32 pairs of a token and an expert that a batch of `batch` tokens gives the GPU's cache: of each
/// expert, its pairs in 32s, and one less than full.
fn most_items(batch: usize) -> usize {
    USED * batch / 32 + crate::shape::EXPERTS
}

/// What the engine saves of a sequence, to come back to: at the end of a prompt the rings of the convolutions and the
/// sliding windows' rows, which [`Memory::windows`] copies, at a checkpoint the rings alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    Prompt,
    Checkpoint,
}

/// Writes to graph `g` a copy at `gpu`, by `cuda`, of part `from` of memory `a` to part `to` of `b`.
macro_rules! copy {
    ($g:expr, $gpu:expr, $cuda:expr, $a:expr, $from:expr, $b:expr, $to:expr) => {{
        let c = $cuda.clone();
        $gpu.call($g, ($a.part($from), $b.part_mut($to)), move |(f, mut t)| c.copy(&mut t, &f));
    }};
}

/// The step's memory, of a step of a batch's most tokens: the GPU's buffers, and what the host has. Of a step of fewer,
/// the first rows.
pub struct Memory {
    /// The most tokens of a step, which the sliding windows' rings have room for after their window.
    batch: usize,
    /// The most tokens of a step of any batch that the memory is made for again.
    most: usize,
    stack: Mem<Buffer<f32>>,
    prelude: Mem<Buffer<f32>>,
    bank: Mem<Buffer<f32>>,
    /// The mixes of the attention's inputs, `[3][t][n]`, where the experts after have their outputs, `y`; the inputs
    /// after their controllers, `[4][t][n]`, the experts' last; the inverses of the rms of the rows that [`mix`]
    /// writes, of the messages, the attention's inputs, the experts' input and the output, `[9][t]`, as [`Inv`] lays
    /// them, which a batch's controllers take; the controllers' gates, `[t][64]`, or the 3 controllers' of tokens each
    /// alone, `[t][3][64]`; the messages of the pass before, `[4][t][n]`.
    ///
    /// The attention's memory and the experts' that a visit's calls reach in turn are one, in five buffers each of a
    /// part of each: no call reaches both, and neither's is read once the other's calls start. Of a step of 2048
    /// tokens, they gave the cache of experts 157 MB, of the 1014 MB that the step's buffers took apart.
    ins_y: Mem<Buffer<f32>>,
    ctl: Mem<Buffer<f32>>,
    inv: Mem<Buffer<f32>>,
    gates: Mem<Buffer<f32>>,
    msgs: Mem<Buffer<f32>>,
    /// The q, k and v inputs normed, `[3][t][n]`, and their projections, `[t][rows]`: of a batch, those of k and v
    /// after the 3 rows of their convolutions' rings, and before a row that `kv_batch`'s bound of the taps reaches; of
    /// a token, all three in `qproj_act`, one after another, as the layer's `qkv` has their rows. The experts after
    /// have their activations in `qproj_act`, and their input in the order of NVFP4's gate and up, `xw`, in `kproj_xw`.
    normed: Mem<Buffer<f32>>,
    qproj_act: Mem<Buffer<f32>>,
    kproj_xw: Mem<Buffer<f32>>,
    vproj: Mem<Buffer<f32>>,
    /// What a full-attention layer's clips are times, of each token, which the host writes before a run, and a sliding
    /// window's, 1s.
    taus: Mem<Buffer<f32>>,
    ones: Mem<Buffer<f32>>,
    /// The queries and relative states clipped; of each token alone, the relative biases `[extent][24]`, the partials
    /// of each query head of a kv head and their most scores and sums, `[partials][8][128]` each, the nodes' first
    /// where they hold positions of the token's, one each; and the attention's output, `[t][3072]`, and its
    /// projection, `[t][n]`, which the experts' sums take after it, before their short convolution. The experts after
    /// have their input mixed, `ffn`, in `q_ffn`, and normed, `xn`, in `att_xn`.
    q_ffn: Mem<Buffer<f32>>,
    r: Mem<Buffer<f32>>,
    bias: Mem<Buffer<f32>>,
    acc: [Mem<Buffer<f32>>; GROUP],
    ml: Mem<Buffer<f32>>,
    partials: usize,
    att_xn: Mem<Buffer<f32>>,
    a: Mem<Buffer<f32>>,
    /// The router's logits, the experts, their weights and their slots of the cache, `[t][8]`; the cache's experts'
    /// activations and outputs, of a token `[8][nff]` and `[8][n]`, and of a batch of its pairs' rows, f16 and BF16
    /// two a word, `[pairs][nff / 2]` and `[pairs][n / 2]`, are in `qproj_act` and `ins_y`.
    logits_r: Mem<Buffer<f32>>,
    ids: Mem<Buffer<u32>>,
    wts: Mem<Buffer<f32>>,
    places: Mem<Buffer<u32>>,
    /// The rows a batch's experts multiply, where the GPU multiplies them in FP4: their two terms of NVFP4, codes,
    /// scales and the factor of each row, as [`quantize`] writes them, of the tokens' inputs, once a visit, in
    /// `x_terms`, and of the pairs' activations, each round's, in `terms`.
    x_terms: Quantized,
    terms: Quantized,
    /// A batch's items of the cache's experts and of those that the GPU streams, the token of each pair's row and the
    /// row of each pair of a token, which the host writes, as [`group`] gives them, on the GPU and as the host has
    /// them; and how many items, of the cache and then of each round of the stream.
    items: Mem<Buffer<u32>>,
    toks: Mem<Buffer<u32>>,
    rows: Mem<Buffer<u32>>,
    items_host: Mem<Common<u32>>,
    toks_host: Mem<Common<u32>>,
    rows_host: Mem<Common<u32>>,
    count: Mem<[u32]>,
    /// Of each expert, its place among those that the GPU streams for a batch, or [`NONE`]; and the counts of items
    /// of each round of them, after the cache's in `count`.
    stream_of: Mem<[u32]>,
    /// The experts whose copies [`Stream::prefetch`](stream::Stream::prefetch) began for a visit's batch, in order,
    /// [`NONE`] past them.
    guess: Mem<[u32]>,
    /// The output's mixes, and the logits.
    out: Mem<Buffer<f32>>,
    logits: Mem<Buffer<f32>>,
    /// Of a step that screens the vocabulary head by its sketch, as [`screened_head`] does: each token's input in two
    /// parts of 8 bits, `[ALONE][n / 8][4]`, and their scales and norm, `[ALONE][4]`; each token's bounds of the logits
    /// of each tile of 16 rows, `[ALONE][tiles]` each; which tiles any token's most likely may be in; and of a step
    /// that draws one token, the bound of its greatest key that `limit_drawn` gives `drawn`.
    screen_x: Mem<Buffer<u32>>,
    screen_s: Mem<Buffer<f32>>,
    screen_lo: Mem<Buffer<f32>>,
    screen_hi: Mem<Buffer<f32>>,
    keep: Mem<Buffer<u32>>,
    screen_k: Mem<Buffer<f32>>,
    /// The taps of a drafter, `[targets][tokens][n]`: of a visit of `tapped`, its input, the stream as it starts; of
    /// the visits' count, the output normed. No taps where it is empty.
    taps: Mem<Buffer<f32>>,
    tapped: Vec<usize>,
    /// The caches of K and V, which only the engine has between steps; the rings of the short convolutions of K, and of
    /// V, `[slots][1024][4]`, and of the attention's output and the experts', `[slots][2][n][4]`.
    kv: Rc<Kv>,
    /// The slots of a sliding window.
    swa: Vec<usize>,
    rings_k: Mem<Buffer<f32>>,
    rings_v: Mem<Buffer<f32>>,
    rings_n: Mem<Buffer<f32>>,
    /// Of a step of tokens each alone, the rings after each of its tokens, `[ALONE][.]` as `rings_k`, `rings_v` and
    /// `rings_n` each, which the sequence goes back to where it keeps the first tokens of a step alone, as it does a
    /// drafter's guesses that the model would have made; where there is no drafter, of K's and V's, a ring's alone,
    /// and of the others', none. Where they are kept, a step of tokens each alone has its rings of the others from
    /// them at its end.
    hist_k: Mem<Buffer<f32>>,
    hist_v: Mem<Buffer<f32>>,
    hist_n: Mem<Buffer<f32>>,
    /// Of a drafter's cycle, which the first node writes: of its step's tokens, how many the sequence keeps, how many
    /// there are, and the token after those kept; that token's embedding. And the drafter's guesses after it, and how
    /// sure it is of each.
    pub kept: Mem<[u32]>,
    anchor: Mem<Common<f32>>,
    pub picks: Mem<Common<u32>>,
    pub sure: Mem<Common<f32>>,
    /// The tokens, the first one's position, and what the host wants of the last one, as [`Want`] numbers it, with the
    /// bits of a draw's scale and least share, which the host writes before a run; and of a draw, of each token, the
    /// guess after it and the bits of two numbers drawn, as [`sample`](ik_gpu::sample::kernels) takes them.
    pub token: Mem<[u32]>,
    pub pos: Mem<[u32]>,
    pub want: Mem<[u32]>,
    pub draws: Mem<Common<u32>>,
    /// What is saved of the sequence, as [`Saved`] numbers them: the rings, and the sliding windows' rows at the end of
    /// the prompt, `[slots of a window][2][window][1024]`.
    saved_kv: [Mem<Common<f32>>; 2],
    saved_n: [Mem<Common<f32>>; 2],
    windows: Mem<Common<u16>>,
    /// The tokens' embeddings, which a node's thread writes; what the nodes are given of the experts' input, of tokens
    /// each alone and, in BF16, two a word, of a batch, the experts and their weights, and the parts that they give,
    /// `[nodes][t][n]`; each node's input of tokens each alone, in its order, `[nodes][ALONE][n]`; and the logits,
    /// `[vocab]`.
    embedded: Mem<Common<f32>>,
    xn_host: Mem<Common<f32>>,
    xb_host: Mem<Common<u32>>,
    ids_host: Mem<Common<u32>>,
    wts_host: Mem<Common<f32>>,
    parts: Mem<Common<f32>>,
    ordered: Mem<[f32]>,
    pub logits_host: Mem<Common<f32>>,
    /// The last token's output normed, which the nodes' rows of the vocabulary head take, and their logits.
    head_x: Mem<Common<f32>>,
    head_y: Mem<Common<f32>>,
    /// The attention's inputs normed, which the nodes' q, k and v projections take, and their products.
    normed_host: Mem<Common<f32>>,
    q_host: Mem<Common<f32>>,
    k_host: Mem<Common<f32>>,
    v_host: Mem<Common<f32>>,
    /// The attention's output, which the nodes' output projections take, and their products.
    att_host: Mem<Common<f32>>,
    wo_host: Mem<Common<f32>>,
    /// The index of the greatest logit, of a step that wants it alone.
    pub best_host: Mem<Common<u32>>,
    /// Each node's room for its part of a batch's experts, which its calls of all the visits share, one at a time.
    rooms: Vec<Arc<Mutex<Room>>>,
    /// The positions that the nodes hold, where a sequence may be longer than the rings of full attention.
    far: Option<Far>,
}

/// Part `p` of `parts` of `count` things: as many as another, or one more.
fn share(count: usize, p: usize, parts: usize) -> Range<usize> {
    p * count / parts..(p + 1) * count / parts
}

/// The rows of node `p` of `nodes` of `rows`, a multiple of 16 at least as many as the nodes: as many groups of 16 as
/// another, or one more.
pub fn node_rows(rows: usize, p: usize, nodes: usize) -> Range<usize> {
    let groups = share(rows / 16, p, nodes);
    16 * groups.start..16 * groups.end
}

/// A buffer of the GPU's of `len` elements, one at least, all zero, in `g`.
fn buffer<T: Plain + 'static>(g: &mut G<impl Sized>, cuda: &Cuda, len: usize) -> Result<Mem<Buffer<T>>> {
    Ok(g.memory(cuda.alloc::<T>(len.max(1))?)?)
}

/// Memory of `len` elements, all zero, that the host and the GPU of `cuda` both reach, in `g`.
fn common<T: Plain + 'static>(g: &mut G<impl Sized>, cuda: &Cuda, len: usize) -> Result<Mem<Common<T>>> {
    Ok(g.memory(Common::<T>::new(Some(cuda), len.max(1))?)?)
}

/// What sizes the GPU's memory of a batch: [`Memory::batched`] gives it each buffer whose elements a batch's tokens
/// count, with as many as a batch has.
trait Size {
    /// A buffer, all zero.
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, len: usize) -> Result<()>;
    /// A buffer of `values`.
    fn values(&mut self, x: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()>;
}

/// Counts the bytes of the GPU's memory of a batch, of each buffer in whole granules of `granule`.
struct Count {
    bytes: usize,
    granule: usize,
}

impl Size for Count {
    fn gpu<T: Plain + 'static>(&mut self, _: &mut Mem<Buffer<T>>, len: usize) -> Result<()> {
        self.bytes += (len.max(1) * size_of::<T>()).next_multiple_of(self.granule);
        Ok(())
    }

    fn values(&mut self, _: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()> {
        self.bytes += (values.len().max(1) * size_of::<f32>()).next_multiple_of(self.granule);
        Ok(())
    }
}

/// Frees the memory of a batch in `g`, by `cuda`, before [`Make`] makes it again: a buffer of one element in the place
/// of each, so that the memory of the new and the old is never taken at once.
struct Empty<'a, E> {
    g: &'a mut G<E>,
    cuda: &'a Cuda,
}

impl<E> Size for Empty<'_, E> {
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, _: usize) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.alloc::<T>(1)?)?)
    }

    fn values(&mut self, x: &mut Mem<Buffer<f32>>, _: &[f32]) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.upload(&[1.0])?)?)
    }
}

/// Makes the memory of a batch in `g`, by `cuda`, in the place of each memory there was.
struct Make<'a, E> {
    g: &'a mut G<E>,
    cuda: &'a Cuda,
}

impl<E> Size for Make<'_, E> {
    fn gpu<T: Plain + 'static>(&mut self, x: &mut Mem<Buffer<T>>, len: usize) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.alloc::<T>(len.max(1))?)?)
    }

    fn values(&mut self, x: &mut Mem<Buffer<f32>>, values: &[f32]) -> Result<()> {
        Ok(self.g.replace(x, self.cuda.upload(values)?)?)
    }
}

/// Of K's, V's and the others' rings, each.
type Three<T> = (T, T, T);

/// The rings of `rings`, of K, V and the others, as they were after the `kept` first tokens of a step of tokens each
/// alone, of their history `hists`, `[ALONE][.]` each, of `lens`' floats of K's and V's, and of the others'.
fn back_to(
    c: &Cuda,
    (hk, hv, hn): &Three<Part<&Buffer<f32>>>,
    (rk, rv, rn): &mut Three<Part<&mut Buffer<f32>>>,
    kept: usize,
    (lk, ln): (usize, usize),
) -> Done {
    let at = |len: usize| (kept - 1) * len..kept * len;
    c.copy(rk, &hk.part(at(lk))?)?;
    c.copy(rv, &hv.part(at(lk))?)?;
    c.copy(rn, &hn.part(at(ln))?)?;
    Ok(())
}

impl Memory {
    /// The memory of steps of `batch` tokens at most, in `g`, for a model of `hp` and `w`, sequences of `ctx` tokens at
    /// most, and `nodes` nodes; whose GPU's buffers [`rebatch`](Memory::rebatch) makes again for batches of `most`
    /// tokens at most, and the rest of which has room for those.
    #[allow(clippy::too_many_arguments)]
    pub fn new<E>(
        g: &mut G<E>,
        hp: &Hp,
        cuda: &Cuda,
        w: &Weights,
        ctx: usize,
        nodes: usize,
        (batch, most): (usize, usize),
    ) -> Result<Memory> {
        let n = hp.n_embd;
        let sixteens = |b: usize| b > 0 && b.is_multiple_of(16);
        if batch > most || !sixteens(batch) || !sixteens(most) || most > w.pad {
            return Err(format!(
                "batches of {batch} to {most} tokens; the engine takes multiples of 16, {} at most",
                w.pad
            )
            .into());
        }
        let f = |g: &mut G<E>, len: usize| buffer::<f32>(g, cuda, len);
        let slots = hp.n_slots();
        let swa_of = |il: usize| {
            let st = hp.schedule().into_iter().find(|st| st.il == il);
            st.is_none_or(|st| hp.is_swa[st.ip])
        };
        // A full-attention slot's caches start with the rows of a batch, and a partial's room is for those of `ctx`, or
        // of as many as the GPU's free memory holds the caches of, where fewer.
        let full_slots = (0..slots).filter(|&il| !swa_of(il)).count();
        let holds = cuda.memory()?.0 / (2 * full_slots.max(1) * KV * size_of::<u16>());
        let ctx = ctx.min(holds);
        let (mut swa, mut fulls, mut rows_of, mut at, mut full) = (vec![], vec![], vec![], vec![], vec![]);
        // A window's ring has room for a batch's tokens after the window, and the partials of a token for those of the
        // largest batch's, and of tokens each alone, for the chunks of a window before the ring's end and after it.
        let (window, mut chunks) = (ring(hp, batch), 1);
        for il in 0..slots {
            let (rows, most) = match swa_of(il) {
                true => {
                    at.push(At::Window(swa.len() * window));
                    swa.push(il);
                    (window, ring(hp, most))
                }
                false => {
                    let cache = || cuda.alloc::<u16>(full_rows(batch, ctx) * KV).map(RefCell::new);
                    at.push(At::Full(fulls.len()));
                    fulls.push([cache()?, cache()?]);
                    full.push(il);
                    (full_rows(batch, ctx), ctx + 16)
                }
            };
            rows_of.push(rows);
            chunks = chunks.max(most.div_ceil(CHUNK) + 1).max(2 * hp.n_swa.div_ceil(CHUNK));
        }
        let windows = || cuda.alloc::<u16>(swa.len() * window * KV).map(RefCell::new);
        let kv = Kv { windows: [windows()?, windows()?], fulls, rows: rows_of, at, full };
        let extent = w.layers.iter().map(|l| l.extent).max().unwrap_or(1);
        let (nh, b) = (HEADS * HEAD, most);
        let qrows = w.layers.first().map_or(1, |l| l.q.rows);
        let kvrows = w.layers.iter().map(|l| l.k.rows.max(l.v.rows)).max().unwrap_or(KV);
        // The GPU's buffers of a batch, which `rebatch` makes for steps of `batch` tokens.
        let (gf, gu) = (|g: &mut G<E>| f(g, 1), |g: &mut G<E>| buffer::<u32>(g, cuda, 1));
        let mut memory = Memory {
            batch: 0,
            most,
            stack: gf(g)?,
            prelude: gf(g)?,
            bank: gf(g)?,
            ins_y: gf(g)?,
            ctl: gf(g)?,
            inv: gf(g)?,
            gates: gf(g)?,
            msgs: gf(g)?,
            normed: gf(g)?,
            qproj_act: gf(g)?,
            kproj_xw: gf(g)?,
            vproj: gf(g)?,
            taus: gf(g)?,
            ones: gf(g)?,
            q_ffn: gf(g)?,
            r: gf(g)?,
            bias: f(g, ALONE * extent * HEADS)?,
            acc: [f(g, (nodes + chunks) * KV)?, f(g, (nodes + chunks) * KV)?, f(g, (nodes + chunks) * KV)?],
            ml: f(g, (nodes + chunks) * KV)?,
            partials: nodes + chunks,
            att_xn: gf(g)?,
            a: gf(g)?,
            logits_r: gf(g)?,
            ids: gu(g)?,
            wts: gf(g)?,
            places: gu(g)?,
            x_terms: (gu(g)?, gu(g)?, gf(g)?),
            terms: (gu(g)?, gu(g)?, gf(g)?),
            items: gu(g)?,
            toks: gu(g)?,
            rows: gu(g)?,
            items_host: common(g, cuda, 2 * most_items(b))?,
            toks_host: common(g, cuda, 32 * most_items(b))?,
            rows_host: common(g, cuda, b * USED)?,
            count: g.memory(vec![0u32; 1 + crate::shape::EXPERTS])?,
            stream_of: g.memory(vec![NONE; crate::shape::EXPERTS])?,
            guess: g.memory(vec![NONE; (stream::STAGES - 1) * stream::ROUND])?,
            out: gf(g)?,
            taps: gf(g)?,
            tapped: vec![],
            logits: f(g, ALONE * hp.n_vocab_padded)?,
            screen_x: buffer(g, cuda, ALONE * 2 * n / 4)?,
            screen_s: f(g, ALONE * 4)?,
            screen_lo: f(g, ALONE * hp.n_vocab_padded / 16)?,
            screen_hi: f(g, ALONE * hp.n_vocab_padded / 16)?,
            screen_k: f(g, 1)?,
            keep: buffer(g, cuda, hp.n_vocab_padded / 16)?,
            kv: Rc::new(kv),
            rings_k: f(g, slots * KV * 4)?,
            rings_v: f(g, slots * KV * 4)?,
            rings_n: f(g, slots * 2 * n * 4)?,
            hist_k: f(g, KV * 4)?,
            hist_v: f(g, KV * 4)?,
            hist_n: f(g, 1)?,
            kept: g.memory(vec![0u32; 3])?,
            anchor: common(g, cuda, n)?,
            picks: common(g, cuda, ALONE)?,
            sure: common(g, cuda, ALONE)?,
            token: g.memory(vec![0u32; b])?,
            pos: g.memory(vec![0u32])?,
            want: g.memory(vec![1u32, 0, 0])?,
            draws: common(g, cuda, 3 * ALONE)?,
            saved_kv: [common(g, cuda, slots * 2 * KV * 4)?, common(g, cuda, slots * 2 * KV * 4)?],
            saved_n: [common(g, cuda, slots * 2 * n * 4)?, common(g, cuda, slots * 2 * n * 4)?],
            windows: common(g, cuda, swa.len() * 2 * hp.n_swa * KV)?,
            swa,
            embedded: common(g, cuda, b * n)?,
            xn_host: common(g, cuda, b * n)?,
            xb_host: common(g, cuda, b * n / 2)?,
            ids_host: common(g, cuda, b * USED)?,
            wts_host: common(g, cuda, b * USED)?,
            parts: common(g, cuda, nodes * b * n)?,
            ordered: g.memory(vec![0.0f32; nodes * ALONE * n])?,
            logits_host: common(g, cuda, ALONE * hp.n_vocab_padded)?,
            head_x: common(g, cuda, n)?,
            head_y: common(g, cuda, hp.n_vocab_padded)?,
            normed_host: common(g, cuda, 3 * b * n)?,
            q_host: common(g, cuda, b * qrows)?,
            k_host: common(g, cuda, b * kvrows)?,
            v_host: common(g, cuda, b * kvrows)?,
            att_host: common(g, cuda, b * nh)?,
            wo_host: common(g, cuda, b * n)?,
            best_host: common(g, cuda, ALONE)?,
            rooms: (0..nodes).map(|_| Arc::default()).collect(),
            far: None,
        };
        memory.batched(&mut Make { g, cuda }, hp, w, batch)?;
        memory.batch = batch;
        Ok(memory)
    }

    /// Gives `size` each of the GPU's buffers whose elements the tokens of a batch count, with as many as a batch of
    /// `b` has, for a model of `hp` and `w`.
    fn batched(&mut self, size: &mut impl Size, hp: &Hp, w: &Weights, b: usize) -> Result<()> {
        let (n, nff, nh) = (hp.n_embd, hp.n_ff_exp, HEADS * HEAD);
        let (_, rows, _) = visits(hp)?;
        let qrows = w.layers.first().map_or(1, |l| l.q.rows);
        let kvrows = w.layers.iter().map(|l| l.k.rows.max(l.v.rows)).max().unwrap_or(KV);
        let qkv = w.layers.iter().map(|l| l.qkv.rows).max().unwrap_or(0);
        let pairs = 32 * most_items(b);
        let ([inputs, values], of) = match cfg!(feature = "blackwell") {
            true => ([b * n, pairs.max(USED) * nff], pairs.max(USED)),
            false => ([64, 64], 1),
        };
        let floats = [
            (&mut self.stack, rows * b * n),
            (&mut self.prelude, b * n),
            (&mut self.bank, rows * b * n),
            (&mut self.ins_y, (3 * b * n).max(pairs.max(USED) * n / 2)),
            (&mut self.ctl, 4 * b * n),
            (&mut self.inv, Inv::ROWS * b),
            (&mut self.gates, b.max(3 * b.min(ALONE)) * GATES),
            (&mut self.msgs, 4 * b * n),
            (&mut self.normed, 3 * b * n),
            (&mut self.qproj_act, (b * qrows).max(b.min(ALONE) * qkv).max(pairs.max(USED) * nff / 2)),
            (&mut self.kproj_xw, ((b + 4) * kvrows).max(b * n)),
            (&mut self.vproj, (b + 4) * kvrows),
            (&mut self.taus, b),
            (&mut self.q_ffn, b * nh.max(n)),
            (&mut self.r, b * HEADS * REL),
            (&mut self.att_xn, b * nh.max(n)),
            (&mut self.a, b * n),
            (&mut self.logits_r, b * hp.n_expert),
            (&mut self.wts, b * USED),
            (&mut self.x_terms.2, b),
            (&mut self.terms.2, of),
            (&mut self.out, b * n),
            (&mut self.taps, self.tapped.len() * b * n),
        ];
        for (x, len) in floats {
            size.gpu(x, len)?;
        }
        let words = [
            (&mut self.ids, b * USED),
            (&mut self.places, b * USED),
            (&mut self.x_terms.0, inputs / 4),
            (&mut self.x_terms.1, inputs / 32),
            (&mut self.terms.0, values / 4),
            (&mut self.terms.1, values / 32),
            (&mut self.items, 2 * most_items(b)),
            (&mut self.toks, pairs),
            (&mut self.rows, b * USED),
        ];
        for (x, len) in words {
            size.gpu(x, len)?;
        }
        size.values(&mut self.ones, &vec![1.0; b])
    }

    /// Makes the memory again for steps of `b` tokens at most, of the model of `hp` and `w`, in `g`, by `cuda`, after
    /// `pos` positions of a sequence: a multiple of 16, as many as the memory was made for at most. It drops the
    /// calls of each page of the graph, which reach the memory there was.
    #[allow(clippy::too_many_arguments)]
    pub fn rebatch<E>(&mut self, g: &mut G<E>, cuda: &Cuda, hp: &Hp, w: &Weights, b: usize, pos: usize) -> Result<()> {
        if b == 0 || !b.is_multiple_of(16) || b > self.most || self.far.is_some() && b != self.batch {
            return Err(format!("batches of {b} tokens; the memory was made for {} at most", self.most).into());
        }
        g.clear_pages();
        self.batched(&mut Empty { g, cuda }, hp, w, b)?;
        let kv = Rc::get_mut(&mut self.kv).ok_or("the graph has calls that hold the caches of K and V")?;
        kv.rewindow(cuda, ring(hp, b), pos, hp.n_swa)?;
        self.batched(&mut Make { g, cuda }, hp, w, b)?;
        self.batch = b;
        Ok(())
    }

    /// The bytes of the GPU's memory of a batch of `b` tokens, of the model of `hp` and `w`, of each buffer in whole
    /// granules of `granule`: its buffers, and the sliding windows' rings.
    pub fn bytes(&mut self, hp: &Hp, w: &Weights, b: usize, granule: usize) -> Result<usize> {
        let mut count = Count { bytes: 0, granule };
        self.batched(&mut count, hp, w, b)?;
        let rings = (self.swa.len() * ring(hp, b) * KV * size_of::<u16>()).next_multiple_of(granule);
        Ok(count.bytes + 2 * rings)
    }

    /// Makes the nodes hold the positions of the slots of full attention of sequences of `ctx` at most, in `g`, by
    /// `cuda`, in the memory of each of `nodes`, whose places have `threads` each, of rings of `rows` rows at most and
    /// windows of `window` positions: the GPU's rings hold the window of each token, and the nodes all positions. This
    /// thread makes each node's memory on a CPU of the node's, and goes back to CPU `home` after, or to any.
    #[allow(clippy::too_many_arguments)]
    pub fn far<E>(
        &mut self,
        g: &mut G<E>,
        cuda: &Cuda,
        nodes: &[kernite_graph_engine::Node],
        threads: &[usize],
        (ctx, rows, window): (usize, usize, usize),
        home: Option<usize>,
    ) -> Result<()> {
        let (fulls, batch) = (self.kv.full.len(), self.batch);
        self.far = Some(Far::new(g, cuda, nodes, threads, fulls, batch, (ctx, rows, window), home)?);
        Ok(())
    }

    /// Where the nodes hold the positions, the most rows of a ring of full attention.
    pub fn ring(&self) -> Option<usize> {
        self.far.as_ref().map(|far| far.layout.rows)
    }

    /// The rows of each sliding window's cache, where the model has them.
    pub fn window_rows(&self) -> Option<usize> {
        let kv = &self.kv;
        (0..kv.at.len()).find(|&il| matches!(kv.at[il], At::Window(_))).map(|il| kv.rows[il])
    }

    /// The most tokens of a step.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Has the steps write the taps of `targets`, as a drafter's context takes them: of a visit, its input; of the
    /// visits' count, the output normed. It makes the memory of a batch again, of the model of `hp` and `w`, in `g`,
    /// by `cuda`, which drops the calls of each page of the graph.
    pub fn tap<E>(&mut self, g: &mut G<E>, cuda: &Cuda, hp: &Hp, w: &Weights, targets: &[usize]) -> Result<()> {
        let count = visits(hp)?.0.len();
        if let Some(&far) = targets.iter().find(|&&t| t > count) {
            return Err(format!("a tap of visit {far}, of {count} visits").into());
        }
        g.clear_pages();
        self.tapped = targets.to_vec();
        self.batched(&mut Make { g, cuda }, hp, w, self.batch)
    }

    /// Makes room in `g`, by `cuda`, for the partials of the attention of [`ALONE`] tokens each alone, where it has
    /// none: it drops the calls of each page of the graph then.
    pub fn alone<E>(&mut self, g: &mut G<E>, cuda: &Cuda) -> Result<()> {
        let partials = ALONE * self.partials * KV;
        if self.ml.len() >= partials {
            return Ok(());
        }
        g.clear_pages();
        let make = &mut Make { g, cuda };
        for acc in &mut self.acc {
            make.gpu(acc, partials)?;
        }
        make.gpu(&mut self.ml, partials)
    }

    /// Makes room for a drafter's cycles in `g`, by `cuda`: of each ring, its history after each token of a step of
    /// tokens each alone, and the partials of the tokens, as [`alone`](Memory::alone) makes it. It drops the calls of
    /// each page of the graph.
    pub fn draft<E>(&mut self, g: &mut G<E>, cuda: &Cuda) -> Result<()> {
        self.alone(g, cuda)?;
        g.clear_pages();
        let (lk, ln) = (self.rings_k.len(), self.rings_n.len());
        let make = &mut Make { g, cuda };
        make.gpu(&mut self.hist_k, ALONE * lk)?;
        make.gpu(&mut self.hist_v, ALONE * lk)?;
        make.gpu(&mut self.hist_n, ALONE * ln)
    }

    /// Whether the steps of tokens each alone keep the rings after each token, as a drafter's cycles take them.
    fn drafts(&self) -> bool {
        self.hist_n.len() >= ALONE * self.rings_n.len()
    }

    /// Writes to `g` the GPU's copy at `gpu` of the rings as they were after the `kept` first tokens of the last step
    /// of tokens each alone, 1 at least, of [`draft`](Memory::draft)'s history: in a run of its own.
    pub fn rewind<'e>(&mut self, g: &mut W<'e>, given: &'e Given, gpu: QueuePlace<Gpu>, kept: usize) -> Result<()> {
        let c = &given.cuda;
        if kept == 0 || kept > ALONE || !self.drafts() {
            return Err(format!("the rings after {kept} tokens of a step, of none kept").into());
        }
        let lens = (self.rings_k.len(), self.rings_n.len());
        let hists = (&self.hist_k, &self.hist_v, &self.hist_n);
        let rings = (&mut self.rings_k, &mut self.rings_v, &mut self.rings_n);
        gpu.call(g, (hists, rings), move |(hists, mut rings)| back_to(c, &hists, &mut rings, kept, lens));
        Ok(())
    }

    /// The taps of the last step's `t` tokens, as [`tap`](Memory::tap) has the steps write them, `[targets][t][n]`, by
    /// a run of its own of the page that `g` is at, on `gpu`.
    pub fn taps(&self, g: &mut G, gpu: QueuePlace<Gpu>, n: usize, t: usize) -> Result<Vec<f32>> {
        let out = Arc::new(Mutex::new(vec![]));
        let to = out.clone();
        let len = self.tapped.len() * t * n;
        g.clear();
        gpu.call(g, self.taps.part(..len), move |taps| -> Done {
            *to.lock().map_err(|_| "a lock that a thread let go of in a panic")? = taps.read()?;
            Ok(())
        });
        g.run()?;
        g.clear();
        let taps = out.lock().map_err(|_| "a lock that a thread let go of in a panic")?.clone();
        Ok(taps)
    }

    /// The most tokens of a step of any batch that [`rebatch`](Memory::rebatch) makes the memory for.
    pub fn most(&self) -> usize {
        self.most
    }

    /// The rows of each cache of full attention, where there is one: the sequence it holds, and the 16 positions after
    /// it, at most.
    pub fn rows(&self) -> Option<usize> {
        self.kv.full_rows()
    }

    /// The longest sequence whose caches of full attention grow, as [`full_rows`] has them grow, within `bytes` of
    /// memory more than they have now: the last growth takes its rows beside a cache's old ones, as [`growth`] has it.
    ///
    /// [`growth`]: Memory::growth
    pub fn longest(&self, bytes: usize) -> usize {
        let (caches, old) = (2 * self.kv.full.len(), self.kv.full_rows().unwrap_or(0));
        if caches == 0 {
            return usize::MAX;
        }
        let rows = (bytes / (KV * size_of::<u16>())).saturating_sub(old) / caches + old;
        (rows / 1024 * 1024).saturating_sub(16)
    }

    /// The bytes of the GPU's memory that making the caches of full attention `rows` rows each takes while they are
    /// made: the rows they gain, and a cache's old rows beside its new.
    pub fn growth(&self, rows: usize) -> usize {
        let (caches, old) = (2 * self.kv.full.len(), self.kv.full_rows().unwrap_or(0));
        (caches * rows.saturating_sub(old) + old) * KV * size_of::<u16>()
    }

    /// Makes the caches of full attention `rows` rows each, by `cuda`, with the sequence's first `used` positions as
    /// they were. The graph has no calls: they would have its caches of before.
    pub fn resize(&mut self, cuda: &Cuda, rows: usize, used: usize) -> Result<()> {
        let kv = Rc::get_mut(&mut self.kv).ok_or("the graph has calls that hold the caches of K and V")?;
        kv.resize(cuda, rows, used)
    }
}

/// What the host wants of the last token of a step, which it writes in [`Memory::want`] as this numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// Nothing: of a step of a prompt but its last.
    Nothing,
    /// The logits, in [`Memory::logits_host`].
    Logits,
    /// The index of the greatest logit, the most likely token, in [`Memory::best_host`], and not the logits.
    Best,
    /// A token drawn of the logits, as [`Memory::want`] and [`Memory::draws`] have the draw, in
    /// [`Memory::best_host`], and not the logits.
    Sample,
}

/// What a call gives the graph.
type Done = std::result::Result<(), kernite_graph::AnyError>;

/// The engine's graph, which holds `E`: what its calls use, the [`Given`], once it has it.
pub type G<E = Given> = Graph<'static, Gpu, E>;

/// The engine's graph as [`Graph::write`] lends it, whose calls borrow the [`Given`], `&'e`.
pub type W<'e> = Writing<'e, 'static, Gpu, Given>;

/// Where an input of the attention is: the current stream, a mix of the streams, or a controller's output; each a row
/// of `t` tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Input {
    Stack(usize),
    Ins(usize),
    Ctl(usize),
}

/// Where a controller's input is: the current stream, a mix of the streams, or the experts' input.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cur {
    Stack(usize),
    Ins(usize),
    Ffn,
}

/// The part of `rows` rows of `size` floats from `at` on.
fn cur<'a>(
    stack: &'a Mem<Buffer<f32>>,
    ins: &'a Mem<Buffer<f32>>,
    ffn: &'a Mem<Buffer<f32>>,
    size: usize,
    at: Cur,
    rows: usize,
) -> Read<'a, Buffer<f32>> {
    match at {
        Cur::Stack(row) => stack.part(row * size..(row + rows) * size),
        Cur::Ins(row) => ins.part(row * size..(row + rows) * size),
        Cur::Ffn => ffn.part(..rows * size),
    }
}

/// The part of `size` floats that `input` is.
fn input<'a>(
    stack: &'a Mem<Buffer<f32>>,
    ins: &'a Mem<Buffer<f32>>,
    ctl: &'a Mem<Buffer<f32>>,
    size: usize,
    at: Input,
) -> Read<'a, Buffer<f32>> {
    match at {
        Input::Stack(row) => stack.part(row * size..(row + 1) * size),
        Input::Ins(row) => ins.part(row * size..(row + 1) * size),
        Input::Ctl(row) => ctl.part(row * size..(row + 1) * size),
    }
}

/// A token's three inputs, `inputs`, as one part, and the floats from one to the next: one row where they are one,
/// else three rows of `ins` or of `ctl` in a row.
fn inputs_of<'a>(
    stack: &'a Mem<Buffer<f32>>,
    ins: &'a Mem<Buffer<f32>>,
    ctl: &'a Mem<Buffer<f32>>,
    size: usize,
    inputs: [Input; 3],
) -> Result<(Read<'a, Buffer<f32>>, usize)> {
    match inputs {
        [a, b, c] if a == b && b == c => Ok((input(stack, ins, ctl, size, a), 0)),
        [Input::Ins(0), Input::Ins(1), Input::Ins(2)] => Ok((ins.part(..3 * size), size)),
        [Input::Ctl(0), Input::Ctl(1), Input::Ctl(2)] => Ok((ctl.part(..3 * size), size)),
        _ => Err("a token's inputs are neither one row nor three in a row".into()),
    }
}

/// Sets words of `x`, `[at, to]` each of `words`, `at` below `n`, by `set_words`, 8 at a time, after the work that the
/// queue was given before: with no copy, which waits behind the copies over the bus that run beside the kernels. Of a
/// drafted run of 1024 tokens, 32 copies of a few words waited over 100 us each, 46.7 ms in all.
pub(crate) fn set_words(k: &Kernels, x: &mut impl Writes<u32>, n: usize, words: &[[u32; 2]]) -> Done {
    for eight in words.chunks(8) {
        let mut p = [[u32::MAX, 0]; 8];
        p[..eight.len()].copy_from_slice(eight);
        let [[a0, t0], [a1, t1], [a2, t2], [a3, t3], [a4, t4], [a5, t5], [a6, t6], [a7, t7]] = p;
        let g = Grid::of([n.div_ceil(128), 1, 1], [128, 1, 1]);
        k.vector.set_words(g, x, n, a0, t0, a1, t1, a2, t2, a3, t3, a4, t4, a5, t5, a6, t6, a7, t7)?;
    }
    Ok(())
}

/// The rows of the inverses of the rms of a batch's rows that [`mix`] writes, `[ROWS][t]`, in `inv`.
struct Inv;

impl Inv {
    /// Of the messages, 4, those of the attention's inputs, 3 at most, the experts' input's and the output's.
    const MSGS: usize = 0;
    const INS: usize = 4;
    const FFN: usize = 7;
    const OUT: usize = 8;
    const ROWS: usize = 9;
}

/// `mix::<s>`, of `s` states, 1 to 6, of each of `tokens`; and with `inverses`, the inverse of the rms of each row it
/// writes into `inv`, as a batch's controllers take them.
#[allow(clippy::too_many_arguments)]
fn mix(
    k: &Kernels,
    s: usize,
    stack: &impl Reads<f32>,
    q: &impl Reads<f32>,
    (out, inv): (&mut impl Writes<f32>, &mut impl Writes<f32>),
    (n, eps): (usize, f32),
    queries: usize,
    (tokens, inverses): (usize, bool),
) -> Done {
    let (g, n) = (Grid::of([1, queries, tokens], [576, 1, 1]), n / 4);
    let v = &k.vector;
    match (s, inverses) {
        (1, false) => v.mix::<1, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (2, false) => v.mix::<2, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (3, false) => v.mix::<3, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (4, false) => v.mix::<4, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (5, false) => v.mix::<5, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (6, false) => v.mix::<6, 0>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (1, true) => v.mix::<1, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (2, true) => v.mix::<2, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (3, true) => v.mix::<3, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (4, true) => v.mix::<4, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (5, true) => v.mix::<5, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        (6, true) => v.mix::<6, 1>(g, stack, q, out, inv, n, tokens, queries, eps)?,
        _ => return Err(format!("a mix of {s} states").into()),
    }
    Ok(())
}

/// `y[t] = d x[t]` of each of `tokens`, `x` `[tokens][d.k]` and `y` `[tokens][d.rows]`: by `gemv` of one, and by
/// `gemm` of more.
fn product(k: &Kernels, d: &Dense, x: &impl Reads<f32>, y: &mut impl Writes<f32>, tokens: usize) -> Done {
    match tokens {
        1 => gemv(k, d, x, y, Tokens::one(d.rows))?,
        _ => rows_product(k, d, &(0..d.rows), x, y, tokens)?,
    }
    Ok(())
}

/// The product of a batch's `tokens` rows of `x` and rows `at` of `d`.
fn rows_product(
    k: &Kernels,
    d: &Dense,
    at: &Range<usize>,
    x: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    tokens: usize,
) -> Done {
    let w = d.w.part(at.start * d.k / 2..at.end * d.k / 2)?;
    gemm(k, &w, x, y, (at.len(), d.k), tokens)
}

/// `y`, the products of the `tokens` rows of `x` and `rows` of `w`, of `values` each. By `gemm_shared`, a block for
/// each 128 rows and 128 tokens that stages both in shared memory, where the blocks are 5 for each 4 SMs at least: the
/// q of a batch of 2048 took 789 us, the o 437 and the k and v 140, where `gemm` took 955, 520 and 196; of 512 tokens,
/// 72 blocks of an o, 182 us, where `gemm` took 147. Else by `gemm`: a block for each 64 rows and 32 tokens, of 4
/// warps that split each row's values where the blocks are fewer than 16 an SM, as of a controller's `down`, which
/// took 135 us of a warp and 52 of 4; else of one, as the blocks of an SM then keep more of the tokens' tile in L1.
pub(crate) fn gemm(
    k: &Kernels,
    w: &impl Reads<u32>,
    x: &impl Reads<f32>,
    y: &mut impl Writes<f32>,
    (rows, values): (usize, usize),
    tokens: usize,
) -> Done {
    let (quads, runs) = (rows / 4, values / 8);
    let staged = [rows.div_ceil(128), tokens.div_ceil(128), 1];
    if 4 * staged[0] * staged[1] >= 5 * k.sms {
        let grid = Grid::of(staged, [4, 8, 8]).with_shared(49728);
        return Ok(k.dense.gemm_shared(grid, w, x, y, quads, runs, tokens)?);
    }
    let blocks = [rows.div_ceil(64), tokens.div_ceil(32), 1];
    Ok(match blocks[0] * blocks[1] < 16 * k.sms {
        true => k.dense.gemm::<4>(Grid::of(blocks, [4, 8, 4]), w, x, y, quads, runs, tokens),
        false => k.dense.gemm::<1>(Grid::of(blocks, [4, 8, 1]), w, x, y, quads, runs, tokens),
    }?)
}

/// The keys of a token at position `pos` of a cache of `cap` rows and a window of `window`: the runs of their rows, to
/// the ring's end and past it, each its first row and count.
fn keys(pos: usize, cap: usize, window: usize) -> [(usize, usize); 2] {
    let total = (pos + 1).min(window).min(cap);
    let row = cap - 1 - pos % cap;
    let first = total.min(cap - row);
    [(row, first), (0, total - first)]
}

/// The chunks of `partials` of the keys of `t` tokens each alone at positions `pos` on, of a cache of `cap` rows, a
/// multiple of [`CHUNK`], and a window of `window`: the row the first starts at, and how many, one after another round
/// the ring's end, hold the keys of any. The last token's row is the first of all, and a token's keys reach as many
/// rows on as it is before the last, and its keys' count. Keys that the ring's end does not part end where the last
/// chunk does, or the first starts at row 0; those that it parts are in the ring's own chunks, which none runs past.
fn chunks(pos: usize, t: usize, cap: usize, window: usize) -> (usize, usize) {
    let last = pos + t.max(1) - 1;
    let start = cap - 1 - last % cap;
    let span = (pos..=last).map(|p| last - p + (p + 1).min(window).min(cap)).max().unwrap_or(0).min(cap);
    let end = start + span;
    if end <= cap {
        let count = span.div_ceil(CHUNK);
        return (end.saturating_sub(count * CHUNK), count);
    }
    let base = start / CHUNK * CHUNK;
    (base, (end - base).div_ceil(CHUNK).min(cap / CHUNK))
}

/// The runs of a batch's `tokens`, at positions `pos` on, whose rows of a cache of `cap` rows, `tokens` at least, go
/// down one by one as the tokens go on: each its first token, how many, and the row of its last. The second has none
/// where the cache's ring does not wrap.
fn runs(pos: usize, tokens: usize, cap: usize) -> [(usize, usize, usize); 2] {
    let first = tokens.min(cap - pos % cap);
    let row = |last: usize| cap - 1 - (pos + last) % cap;
    let second = tokens - first;
    [(0, first, row(first.max(1) - 1)), (first, second, row((first + second).max(1) - 1))]
}

/// How many of the pairs of a token and an expert of `ids` are of each expert.
fn picked(ids: &[u32]) -> [u32; EXPERTS] {
    let mut picked = [0; EXPERTS];
    for &id in ids {
        if let Some(count) = picked.get_mut(id as usize) {
            *count += 1;
        }
    }
    picked
}

/// Experts of a batch in slots, as `group_nvfp4` and `group_mxfp8` take them, in sections: of each pair of a token and
/// an expert of `ids` `[tokens][8]`, `picked` of each expert, whose expert `places` gives a section and a slot, in
/// items of 32 of a slot, `items[2 y]` the slot and `items[2 y + 1]` the expert, each section's after those of the
/// sections before, its slots in order, and each slot's pairs in the order of `ids`. Of a section of `count` items
/// from item `first` on, pair `i` of item `first + y` is row `32 first + 8 (y + (i / 8) count) + i % 8`: its token at
/// that row of `toks`, `u32::MAX` where the item has fewer pairs, and the row at the pair's place of `rows`, which the
/// others keep. `counts[s]` takes the count of section `s`, and of none after the last. Experts of one section have
/// slots of their own.
fn group(
    ids: &[u32],
    (places, picked): (&[(u32, u32); EXPERTS], &[u32; EXPERTS]),
    (items, toks, rows): (&mut [u32], &mut [u32], &mut [u32]),
    counts: &mut [u32],
) -> std::result::Result<(), String> {
    let mut order: Vec<usize> = (0..EXPERTS).filter(|&e| places[e].0 != NONE && picked[e] > 0).collect();
    order.sort_unstable_by_key(|&e| places[e]);
    counts.fill(0);
    for &e in &order {
        let section = counts.get_mut(places[e].0 as usize).ok_or("a section past the counts' room")?;
        *section += picked[e].div_ceil(32);
    }
    let end = counts.iter().sum::<u32>() as usize;
    if 2 * end > items.len() || 32 * end > toks.len() || rows.len() < ids.len() {
        return Err(format!("{end} items of experts in slots, for room of {}", items.len() / 2));
    }
    // Of each expert in a slot, the row of its first pair and the rows that a pair 8 on in its item is past it, 8 of
    // its section's count, and how many of its pairs have rows: pair `r` of an expert is pair `r % 32` of its item
    // `r / 32`. Of each, its items, and the rows past its last pair, none. The pairs then take their rows in one pass:
    // of a batch of 2048 tokens, the host's call took 93 us, where with the pairs sorted first it took 150.
    let mut at = [(NONE, 0u32, 0u32); EXPERTS];
    let (mut first, mut y, mut section) = (0, 0, 0);
    for &e in &order {
        let (s, slot) = places[e];
        if s != section {
            (first, y, section) = (first + counts[section as usize] as usize, 0, s);
        }
        let (count, mine) = (counts[s as usize], picked[e].div_ceil(32) as usize);
        at[e] = ((32 * first + 8 * y) as u32, 8 * count, 0);
        for item in items[2 * (first + y)..2 * (first + y + mine)].as_chunks_mut::<2>().0 {
            *item = [slot, e as u32];
        }
        for r in picked[e]..32 * mine as u32 {
            toks[(at[e].0 + 8 * (r >> 5) + (r >> 3 & 3) * at[e].1 + (r & 7)) as usize] = u32::MAX;
        }
        y += mine;
    }
    for (p, &id) in ids.iter().enumerate() {
        let Some((first, apart, done)) = at.get_mut(id as usize).filter(|a| a.0 != NONE) else { continue };
        let r = *done;
        if r >= picked[id as usize] {
            return Err("a batch of more pairs than were picked".into());
        }
        let row = *first + 8 * (r >> 5) + (r >> 3 & 3) * *apart + (r & 7);
        (*done, toks[row as usize], rows[p]) = (r + 1, p as u32 / USED as u32, row);
    }
    Ok(())
}

/// The scales of a bank of experts in slots, of NVFP4 or of MXFP8.
enum Scales<'a> {
    Nvfp4(&'a Buffer<u16>),
    Mxfp8(&'a Buffer<u8>),
}

impl Bank {
    /// Its codes and scales.
    fn parts(&self) -> (&Buffer<u32>, Scales<'_>) {
        match self {
            Bank::Nvfp4(codes, scales) => (codes, Scales::Nvfp4(scales)),
            Bank::Mxfp8(codes, scales) => (codes, Scales::Mxfp8(scales)),
        }
    }
}

/// The memory of the two terms of NVFP4 of the rows that [`products`] multiplies: codes, scales and factors.
type Quantized = (Mem<Buffer<u32>>, Mem<Buffer<u32>>, Mem<Buffer<f32>>);

/// The rows that [`products`] multiplies as two terms of NVFP4, codes, scales and factors, which [`quantize`] writes.
type Terms<'a, 'b> =
    (&'a mut Part<&'b mut Buffer<u32>>, &'a mut Part<&'b mut Buffer<u32>>, &'a mut Part<&'b mut Buffer<f32>>);

/// Those terms, as [`products`] reads them.
type ReadTerms<'a, 'b> = (&'a Part<&'b Buffer<u32>>, &'a Part<&'b Buffer<u32>>, &'a Part<&'b Buffer<f32>>);

/// Whether the GPU multiplies experts of `format` in FP4, with `UP` their gate and up, else their down: of NVFP4,
/// where 4 of the products' tiles of 64 rows go into a block.
fn fp4<const UP: usize>(hp: &Hp, format: Format) -> bool {
    let tiles = [hp.n_embd / 64, hp.n_ff_exp / 32][UP];
    cfg!(feature = "blackwell") && format == Format::Nvfp4 && tiles.is_multiple_of(4)
}

/// Of experts that the GPU multiplies in FP4, [`fp4`], the two terms of NVFP4 of each of `rows` rows of `x` into
/// `terms`, which [`products`] multiplies: with `UP`, of the tokens' inputs, f32 `[rows][n]`, which gate and up
/// multiply, once a visit; else of the pairs' activations, f16 two a word `[rows][nff / 2]`, which down multiplies.
/// Of 2048 tokens, each round of a visit's took 36 us where it wrote the inputs' again.
fn quantize<const UP: usize>(
    k: &Kernels,
    hp: &Hp,
    format: Format,
    x: &impl Reads<f32>,
    rows: usize,
    terms: (&mut impl Writes<u32>, &mut impl Writes<u32>, &mut impl Writes<f32>),
) -> Done {
    if !fp4::<UP>(hp, format) || rows == 0 {
        return Ok(());
    }
    #[cfg(feature = "blackwell")]
    {
        let ((xc, xs, xg), ex) = (terms, &k.experts);
        let (q, steps) = (Grid::of([1, rows.div_ceil(4), 1], [32, 4, 1]), [hp.n_ff_exp, hp.n_embd][UP] / 64);
        let [steps, rows] = [steps, rows].map(|v| v as u32);
        match UP {
            1 => ex.quantize::<0>(q, x, xc, xs, xg, steps, rows)?,
            _ => ex.quantize::<1>(q, x, xc, xs, xg, steps, rows)?,
        }
    }
    #[cfg(not(feature = "blackwell"))]
    let _ = (k, x, terms);
    Ok(())
}

/// The products of `count` items of 32 pairs of a bank of `slots` slots, its `codes` and `scales`, whose experts have
/// `factors`, of `items` and `toks` as [`group`] gives them: with `UP`, gate and up of the pairs' tokens of `x`
/// `[tokens][n]`, into the SITU of each pair's in `out` `[pairs][nff / 2]`, f16 two a word; else down of the pairs'
/// rows of `x`, so written, into `out` `[pairs][n / 2]`, BF16 two a word. Of experts that the GPU multiplies in FP4,
/// [`fp4`], `group_fp4` multiplies the rows' `terms` that [`quantize`] wrote; else the products take `x` as it is, in
/// f16.
#[allow(clippy::too_many_arguments)]
fn products<const UP: usize>(
    k: &Kernels,
    hp: &Hp,
    (codes, scales): (&Buffer<u32>, Scales<'_>),
    factors: &Buffer<f32>,
    slots: usize,
    (items, toks): (&impl Reads<u32>, &impl Reads<u32>),
    x: &impl Reads<f32>,
    out: &mut impl Writes<f32>,
    count: usize,
    tokens: usize,
    terms: (&impl Reads<u32>, &impl Reads<u32>, &impl Reads<f32>),
) -> Done {
    if count == 0 {
        return Ok(());
    }
    let (n, nff, beta, lb, ex) = (hp.n_embd, hp.n_ff_exp, hp.situ_beta, hp.situ_lb, &k.experts);
    let (tiles, [quads, groups, slots, last]) = match UP {
        1 => (nff / 32, [nff / 4, n / 32, slots, tokens]),
        _ => (n / 64, [n / 4, nff / 32, slots, 32 * count]),
    };
    let g = Grid::of([tiles, count, 1], [4, 8, 1]);
    match scales {
        // Of the GPU's FP4, 4 of `group_nvfp4`'s blocks in one, of the tiles of 64 rows, where they go into 4.
        #[cfg(feature = "blackwell")]
        Scales::Nvfp4(s) if fp4::<UP>(hp, Format::Nvfp4) => {
            let ((xc, xs, xg), steps) = (terms, groups / 2);
            let g = Grid::of([tiles / 4, count, 1], [4, 8, 4]);
            ex.group_fp4::<UP>(g, codes, s, factors, items, toks, xc, xs, xg, out, quads, steps, slots, last, beta, lb)?
        }
        Scales::Nvfp4(s) => {
            let (_, steps) = (terms, groups / 2);
            ex.group_nvfp4::<UP>(g, codes, s, factors, items, toks, x, out, quads, steps, slots, last, beta, lb)?
        }
        Scales::Mxfp8(s) => {
            ex.group_mxfp8::<UP>(g, codes, s, factors, items, toks, x, out, quads, groups, slots, last, beta, lb)?
        }
    }
    Ok(())
}

impl Memory {
    /// Writes the calls of a step of `tokens` to `g`, 1 to [`Memory::batch`]: the GPU's at `gpu`, and each node's at its
    /// place, of the threads given. Of tokens `alone`, [`ALONE`] at most, each token's sums are those of a step of it
    /// alone, bit for bit, and each has its logits, as a step of one token has; a step of one token is alone. Where
    /// there is a drafter, it commits the tokens after, or of a `cycle`, as [`cycle`](Memory::cycle) has it.
    #[allow(clippy::too_many_arguments)]
    pub fn write<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        tokens: usize,
        alone: bool,
        cycle: bool,
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        if tokens == 0 || tokens > m.batch {
            return Err(format!("a step of {tokens} tokens; the engine takes 1 to {}", m.batch).into());
        }
        let alone = alone || tokens == 1;
        // Tokens each alone have the GPU's projections and vocabulary head, and the caches of K and V.
        let of_nodes =
            given.qkv.iter().chain(&given.wo).any(|p| !p.is_empty()) || w.unembed.rows < given.hp.n_vocab_padded;
        if alone && tokens > 1 && (tokens > ALONE || of_nodes || m.far.is_some()) {
            return Err(
                format!("{tokens} tokens each alone; the engine takes {ALONE} at most, of the GPU's weights").into()
            );
        }
        if alone && m.ml.len() < tokens * m.partials * KV {
            return Err(format!(
                "{tokens} tokens each alone, of room for the partials of one: `Memory::alone` makes it"
            )
            .into());
        }
        let hp = &given.hp;
        let (n, eps, t) = (hp.n_embd, hp.eps, tokens);
        let (t32, tn) = (t as u32, t * n);
        let (visits, _, last) = visits(hp)?;
        let count = visits.len();
        // The embeddings of the tokens, by node 0's threads, one of each 64 tokens, and of a picture's ids its rows. Of
        // steps of 2048 tokens, one thread took 4.8 ms, which the GPU waited for, and the threads 1.1.
        let (embed, &(cpu0, threads)) = (&given.embed, cpus.first().ok_or("an engine of no node")?);
        let threads = threads.min(t.div_ceil(64));
        let pictures = &given.pictures;
        cpu0.call(g, (m.token.part(..t), m.embedded.part_mut(..tn)), move |(tokens, x)| -> Done {
            let words = |token: u32| (token < PICTURES).then(|| token as usize * n..(token as usize + 1) * n);
            if let Some(&token) = tokens.iter().find(|&&token| words(token).is_some_and(|row| row.end > embed.len())) {
                return Err(format!("token {token} is past the embedding").into());
            }
            let rows = kernite_cpu::Rows::new(x, n).by_rows(1);
            kernite_cpu::launch_parts(cpu0.grid(1, threads), rows, |_, mut x| {
                for r in x.rows() {
                    let row = tokens.get(r).and_then(|&token| embed.get(words(token)?));
                    if let (Some(x), Some(row)) = (x.row_mut(r), row) {
                        x.iter_mut().zip(row).for_each(|(x, &b)| *x = f32::from_bits(u32::from(b) << 16));
                    }
                }
            })?;
            for (&token, x) in tokens.iter().zip(x.chunks_exact_mut(n)).filter(|&(&token, _)| token >= PICTURES) {
                let held = pictures.read().map_err(|_| "a thread that held the pictures failed")?;
                x.copy_from_slice(held.row(token).ok_or_else(|| format!("id {token} is of no picture held"))?);
            }
            Ok(())
        });
        // A sequence starts with its rings at 0.
        let zeros = (vec![0.0f32; m.rings_k.len()], vec![0.0f32; m.rings_n.len()]);
        let rings = (&mut m.rings_k, &mut m.rings_v, &mut m.rings_n);
        gpu.call(g, (&m.pos, rings), move |(pos, (mut rk, mut rv, mut rn))| -> Done {
            if pos.first() == Some(&0) {
                rk.write(&zeros.0)?;
                rv.write(&zeros.0)?;
                rn.write(&zeros.1)?;
            }
            Ok(())
        });
        // The clips' factor of each token's position.
        let (h, mut taus) = (hp.clone(), vec![0.0; t]);
        gpu.call(g, (&m.pos, m.taus.part_mut(..t)), move |(pos, mut out)| -> Done {
            let first = pos.first().map_or(0, |&p| p as usize);
            taus.iter_mut().enumerate().for_each(|(i, tau)| *tau = h.tau(first + i));
            Ok(out.write(&taus)?)
        });
        // The embeddings over the bus once, into the GPU's memory, which the norm reads twice: of steps of 2048 tokens,
        // `rms_norm` took 3.0 to 3.6 ms where it read them over the bus, and the copy takes 1.7 to 2.3, beside the
        // copies of experts. The first visit writes `a` after.
        gpu.call(g, (m.embedded.part(..tn), m.a.part_mut(..tn)), move |(x, mut y)| {
            k.vision.raw_rows(Grid::of([t, 1, 1], [576, 1, 1]), &x, &mut y, (n / 4) as u32, 0, t32)
        });
        gpu.call(g, (m.a.part(..tn), m.stack.part_mut(..tn)), move |(x, mut y)| {
            k.dense.rms_norm(norms(t), &x, &w.tok_norm, &mut y, n, t32, n, eps)
        });
        // A picture's rows go in as they are, not normed: of a step that has one.
        let access = (m.token.part(..t), m.a.part(..tn), m.stack.part_mut(..tn));
        gpu.call(g, access, move |(tokens, x, mut y)| -> Done {
            let mut first = 0;
            for run in tokens.chunk_by(|a, b| (*a >= PICTURES) == (*b >= PICTURES)) {
                if run.first().is_some_and(|&token| token >= PICTURES) {
                    let g = Grid::of([run.len(), 1, 1], [576, 1, 1]);
                    k.vision.raw_rows(g, &x, &mut y, (n / 4) as u32, first, t32)?;
                }
                first += run.len();
            }
            Ok(())
        });
        for (visit, v) in visits.into_iter().enumerate() {
            let l = &given.weights.layers[v.ip];
            let swa = l.swa;
            let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
            let cuda = &given.cuda;
            // Of a batch, the copies of the experts that the visit's are likely to stream, while the GPU works out
            // the attention and the bus is idle. Of 8192 tokens of a prompt, the bus was busy 109 ms of the 781 that
            // the attention and the rest took, and the GPU waited for it 330 ms of the experts' 1026.
            if let (false, Some(st)) = (alone, &given.stream) {
                let (ip, mut guessed) = (v.ip, vec![]);
                gpu.call(g, &mut m.guess, move |guess| -> Done {
                    // First the swaps whose copies have ended, in their slots before the routing reads them: no node
                    // works, as the sum of the visit before waited for them.
                    let mut st = st.borrow_mut();
                    st.land((cuda, &given.kernels, &given.hp), &given.cached, false)?;
                    let held = given.cached[ip].borrow().held.all();
                    st.prefetch(cuda, ip, &held, &mut guessed)?;
                    st.head_piece(cuda)?;
                    guess.fill(NONE);
                    guess.iter_mut().zip(&guessed).for_each(|(at, &e)| *at = e as u32);
                    Ok(())
                });
            }
            if v.keep {
                gpu.call(
                    g,
                    (m.stack.part(v.x * tn..(v.x + 1) * tn), m.prelude.part_mut(..tn)),
                    move |(from, mut to)| cuda.copy(&mut to, &from),
                );
            }
            if let Some((from, count, to)) = v.pass {
                gpu.call(
                    g,
                    (m.stack.part(from * tn..(from + count) * tn), m.bank.part_mut(..count * tn)),
                    move |(f, mut t)| c.copy(&mut t, &f),
                );
                gpu.call(g, (m.prelude.part(..tn), m.stack.part_mut(to * tn..(to + 1) * tn)), move |(f, mut t)| {
                    c.copy(&mut t, &f)
                });
            }
            for (at, _) in m.tapped.iter().enumerate().filter(|&(_, &target)| target == visit) {
                let access = (m.stack.part(v.x * tn..(v.x + 1) * tn), m.taps.part_mut(at * tn..(at + 1) * tn));
                gpu.call(g, access, move |(from, mut to)| c.copy(&mut to, &from));
            }
            let ip = v.ip;
            // The messages of the pass before.
            if lp {
                let s = v.bank;
                let access = (
                    m.bank.part(..s * tn),
                    (m.msgs.part_mut(..4 * tn), m.inv.part_mut(Inv::MSGS * t..(Inv::MSGS + 4) * t)),
                );
                gpu.call(g, access, move |(bank, (mut msgs, mut inv))| {
                    let msg_q = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.msg_q;
                    mix(k, s, &bank, msg_q, (&mut msgs, &mut inv), (n, eps), 4, (t, !alone))
                });
            }
            // The attention's inputs.
            let mut inputs = [Input::Stack(v.x); 3];
            if let Some((_, queries)) = &l.attn_q {
                let (s, queries) = (v.x + 1, *queries);
                let outs = (m.ins_y.part_mut(..queries * tn), m.inv.part_mut(Inv::INS * t..(Inv::INS + queries) * t));
                gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut ins, mut inv))| {
                    let aq = &w.layers[ip].attn_q.as_ref().ok_or("no queries")?.0;
                    mix(k, s, &stack, aq, (&mut ins, &mut inv), (n, eps), queries, (t, !alone))
                });
                inputs = [0, 1, 2].map(|j| Input::Ins(j.min(queries - 1)));
            }
            if lp {
                let curs = [0, 1, 2].map(|c| match inputs[if swa { 0 } else { c }] {
                    Input::Ins(row) => Cur::Ins(row),
                    _ => Cur::Stack(v.x),
                });
                // Of tokens each alone, the three at once, where their inputs are one, or one row after another.
                let step = match curs {
                    [a, b, c] if a == b && b == c => Some(0),
                    [Cur::Ins(a), Cur::Ins(b), Cur::Ins(c)] if b == a + 1 && c == b + 1 => Some(1),
                    _ => None,
                };
                match step.filter(|_| alone) {
                    Some(step) => m.control(g, given, gpu, ip, 0..3, curs[0], step, (t, alone)),
                    None => {
                        for (c, &cur) in curs.iter().enumerate() {
                            m.control(g, given, gpu, ip, c..c + 1, cur, 0, (t, alone));
                        }
                    }
                }
                inputs = [0, 1, 2].map(Input::Ctl);
            }
            let nin = if swa && !lp { 1 } else { 3 };
            let at_nodes = given.qkv.get(ip).ok_or("a layer past the projections")?;
            if alone && at_nodes.is_empty() {
                // A token's projections at once, each of its own input, which it norms: of tokens each alone, each
                // token's one after another.
                let (x, apart) = inputs_of(&m.stack, &m.ins_y, &m.ctl, tn, inputs)?;
                let all = l.qkv.rows;
                let (xs, norms) = (if apart == 0 { tn } else { 3 * tn }, if swa { 0 } else { n });
                gpu.call(g, (x, m.qproj_act.part_mut(..t * all)), move |(x, mut y)| {
                    let (l, tokens) = (&w.layers[ip], Tokens::of(t, n, all));
                    let (ends, gs) = ([l.k.at.start, l.v.at.start], if swa { n } else { 3 * n });
                    gemv_three(k, &l.qkv, ends, &x, xs, &l.in_norms, gs, [apart, norms], &mut y, eps, tokens)
                });
            } else {
                // A batch's inputs normed, and their projections, k's and v's after the rows of their rings.
                for (j, &at) in inputs.iter().enumerate().take(nin) {
                    let src = input(&m.stack, &m.ins_y, &m.ctl, tn, at);
                    let norm = if swa { 0..n } else { j * n..(j + 1) * n };
                    gpu.call(g, (src, m.normed.part_mut(j * tn..(j + 1) * tn)), move |(x, mut y)| -> Done {
                        let norm = w.layers[ip].in_norms.part(norm.clone())?;
                        Ok(k.dense.rms_norm(norms(t), &x, &norm, &mut y, n, t32, n, eps)?)
                    });
                }
                if !at_nodes.is_empty() {
                    m.qkv_at_nodes(g, given, gpu, cpus, ip, nin, t)?;
                }
                let projections = [(0, l.q.rows), (1.min(nin - 1), l.k.rows), (2.min(nin - 1), l.v.rows)];
                for (which, (j, rows)) in projections.into_iter().enumerate().filter(|_| at_nodes.is_empty()) {
                    let y = match which {
                        0 => m.qproj_act.part_mut(..t * rows),
                        1 => m.kproj_xw.part_mut(3 * rows..(3 + t) * rows),
                        _ => m.vproj.part_mut(3 * rows..(3 + t) * rows),
                    };
                    let x = m.normed.part(j * tn..(j + 1) * tn);
                    gpu.call(g, (x, y), move |(x, mut y)| {
                        let l = &w.layers[ip];
                        rows_product(k, &l.qkv, &[&l.q, &l.k, &l.v][which].at, &x, &mut y, t)
                    });
                }
            }
            m.attention(g, given, gpu, cpus, v, (t, alone))?;
            m.experts(g, given, gpu, cpus, v, (t, alone))?;
        }
        // The output: the mix of the streams by its query; of the last token's, the unembedding, which norms it, and
        // the soft cap.
        let s = last + 1;
        let outs = (m.out.part_mut(..tn), m.inv.part_mut(Inv::OUT * t..(Inv::OUT + 1) * t));
        gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut out, mut inv))| {
            mix(k, s, &stack, &w.out_q, (&mut out, &mut inv), (n, eps), 1, (t, false))
        });
        for (at, _) in m.tapped.iter().enumerate().filter(|&(_, &target)| target == count) {
            gpu.call(g, (m.out.part(..tn), m.taps.part_mut(at * tn..(at + 1) * tn)), move |(x, mut y)| {
                k.dense.rms_norm(norms(t), &x, &w.out_norm, &mut y, n, t32, n, eps)
            });
        }
        // A step of a prompt but its last makes no logits; of tokens each alone, each token's, `vocab` floats apart. The
        // GPU's rows of the vocabulary head, and the nodes' of the others, of the output normed, which the GPU then
        // has: the soft cap of all.
        let (cap, vocab) = (hp.softcap, hp.n_vocab_padded);
        let (rows, nodes, heads) = (given.weights.unembed.rows, given.head.len(), if alone { t } else { 1 });
        let nothing = |want: &[u32]| want.first() == Some(&(Want::Nothing as u32));
        let best = |want: &[u32]| want.first() == Some(&(Want::Best as u32));
        // Of a step that wants a token drawn after one token, the draw's scale and least share.
        let drawn = move |want: &[u32]| match want {
            &[w, scale, least] if w == Want::Sample as u32 && heads == 1 => {
                Some((f32::from_bits(scale), f32::from_bits(least)))
            }
            _ => None,
        };
        let (screens, words) = (rows == vocab && given.weights.sketch.is_some(), hp.n_vocab);
        let (x, y) = (m.out.part(tn - heads * n..tn), m.logits.part_mut(..heads * rows.max(1)));
        let screen = (&mut m.screen_x, &mut m.screen_s, &mut m.screen_lo);
        let access = ((&m.want, &m.draws, &mut m.screen_k), x, y, screen, &mut m.screen_hi, &mut m.keep);
        gpu.call(g, access, move |((want, draws, mut bound), x, mut y, (mut xq, mut xs, mut lo), mut hi, mut keep)| {
            if nothing(want) || w.unembed.rows == 0 {
                return Ok(());
            }
            let tokens = Tokens::of(heads, n, rows);
            let draw = drawn(want).map(|(scale, least)| (&draws, &mut bound, scale, least));
            if let Some(sketch) = w.sketch.as_ref().filter(|_| screens && (best(want) || draw.is_some())) {
                let screen = (&mut xq, &mut xs, &mut lo, &mut hi, &mut keep);
                let numbers = (eps, cap, words);
                let input = (&x, &w.out_norm);
                return screened_head(k, &w.unembed, sketch, input, screen, &mut y, numbers, tokens, draw);
            }
            gemv_normed(k, &w.unembed, &x, &w.out_norm, &mut y, eps, tokens)?;
            if rows < vocab {
                return Ok(());
            }
            Ok(k.dense.softcap(each(heads * vocab, 1), &mut y, heads * vocab, cap)?)
        });
        if rows < vocab {
            gpu.call(g, (&m.want, m.out.part(tn - n..tn), &mut m.head_x), move |(want, x, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(k.dense.rms_norm(norms(1), &x, &w.out_norm, &mut y, n, 1, n, eps)?)
            });
            for (p, &(place, threads)) in cpus.iter().enumerate() {
                let head = given.head.get(p).ok_or("a node of no rows of the vocabulary head")?.clone();
                let to = m.head_y.part_mut(node_rows(vocab - rows, p, nodes));
                place.call(g, (&m.want, &m.head_x, to), move |(want, x, y)| -> Done {
                    if nothing(want) {
                        return Ok(());
                    }
                    Ok(head.product(place.grid(1, threads), 0..head.rows(), x, y)?)
                });
            }
            let access = (&m.want, m.head_y.part(..vocab - rows), m.logits.part_mut(rows..vocab));
            gpu.call(g, access, move |(want, from, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(c.copy(&mut y, &from)?)
            });
            gpu.call(g, (&m.want, &mut m.logits), move |(want, mut y)| -> Done {
                if nothing(want) {
                    return Ok(());
                }
                Ok(k.dense.softcap(each(vocab, 1), &mut y, vocab, cap)?)
            });
        }
        // Of a step that wants the most likely token alone, its index, and not the logits; of each token's: of the
        // tiles of rows that the screen keeps, where it screens. Of one that wants a token drawn, each token's.
        let (padded, vocab) = (hp.n_vocab_padded, hp.n_vocab);
        let screened = (&m.keep, &m.draws, &m.screen_k);
        let access = (&m.want, m.logits.part(..heads * padded), screened, m.best_host.part_mut(..heads));
        gpu.call(g, access, move |(want, logits, (keep, draws, bound), mut most)| -> Done {
            let (block, quads) = (Grid::of([heads, 1, 1], [1024, 1, 1]), padded / 4);
            if let Some((scale, least)) = drawn(want).filter(|_| screens) {
                let tiles = (padded / 16) as u32;
                let kept = (&logits, &keep, &draws, &bound);
                return Ok(k
                    .sample
                    .drawn(block, kept.0, kept.1, kept.2, kept.3, &mut most, tiles, vocab, scale, least, cap)?);
            }
            if let &[w, scale, least] = want
                && w == Want::Sample as u32
            {
                let (scale, least) = (f32::from_bits(scale), f32::from_bits(least));
                return Ok(k.sample.sample(block, &logits, &draws, &mut most, quads, vocab, scale, least)?);
            }
            if !best(want) {
                return Ok(());
            }
            if screens {
                let tiles = (padded / 16) as u32;
                return Ok(k.dense.best(block, &logits, &keep, &mut most, tiles, quads, vocab, cap)?);
            }
            Ok(k.dense.argmax(block, &logits, quads, vocab, &mut most)?)
        });
        let access = (&m.want, m.logits.part(..heads * padded), m.logits_host.part_mut(..heads * padded));
        gpu.call(g, access, move |(want, from, mut to)| -> Done {
            if want.first() != Some(&(Want::Logits as u32)) {
                return Ok(());
            }
            Ok(c.copy(&mut to, &from)?)
        });
        // Where the steps keep the rings after each token, the rings after the last; a cycle's, after those it keeps.
        if alone && t > 1 && m.drafts() && !cycle {
            m.rewind(g, given, gpu, t)?;
        }
        match (&given.draft, cycle) {
            (Some((d, guesses)), true) => m.cycle(g, given, (gpu, cpus), d, *guesses, t),
            (Some((d, _)), false) => {
                let (d, len) = (d.clone(), m.tapped.len() * tn);
                gpu.call(g, (&m.pos, m.taps.part(..len)), move |(pos, taps)| {
                    d.commit(k, &taps, pos.first().map_or(0, |&p| p as usize), (t, t))
                });
                Ok(())
            }
            (None, true) => Err("a cycle of no drafter".into()),
            (None, false) => Ok(()),
        }
    }

    /// The calls of a drafter's cycle after its step of `t` tokens each alone, the first the token after the sequence
    /// and the others `d`'s guesses after it, which wants the most likely token after each: at the first node, how
    /// many of them the sequence keeps, the first and each guess that is the most likely after the one before, and the
    /// embedding of the most likely after them; at the GPU, the rings after them, of the step's history, the
    /// drafter's commit of them, and its `guesses` guesses after that token.
    fn cycle<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        (gpu, cpus): (QueuePlace<Gpu>, &[(CpuPlace, usize)]),
        d: &Rc<Drafter>,
        guesses: usize,
        t: usize,
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let n = given.hp.n_embd;
        if !m.drafts() || t > ALONE || guesses >= ALONE || m.tapped.is_empty() {
            return Err(format!("a cycle of {t} tokens and {guesses} guesses, of an engine that does not draft").into());
        }
        let (embed, cpu0) = (&given.embed, cpus.first().ok_or("an engine of no node")?.0);
        let access = (m.token.part(..t), m.best_host.part(..t), &mut m.kept, m.anchor.part_mut(..n));
        cpu0.call(g, access, move |(tokens, best, kept, x)| -> Done {
            let taken = tokens.iter().skip(1).zip(best).take_while(|(guess, best)| guess == best).count();
            let next = *best.get(taken).ok_or("no most likely token")?;
            kept.copy_from_slice(&[taken as u32 + 1, t as u32, next]);
            let row = next as usize;
            let row = embed.get(row * n..(row + 1) * n).ok_or_else(|| format!("token {row} is past the embedding"))?;
            x.iter_mut().zip(row).for_each(|(x, &b)| *x = f32::from_bits(u32::from(b) << 16));
            Ok(())
        });
        if t > 1 {
            let lens = (m.rings_k.len(), m.rings_n.len());
            let hists = (&m.hist_k, &m.hist_v, &m.hist_n);
            let rings = (&mut m.rings_k, &mut m.rings_v, &mut m.rings_n);
            gpu.call(g, (&m.kept, hists, rings), move |(kept, hists, mut rings)| {
                back_to(c, &hists, &mut rings, kept.first().map_or(0, |&k| k as usize), lens)
            });
        }
        let first = |x: &[u32]| x.first().map_or(0, |&x| x as usize);
        let (dc, len) = (d.clone(), m.tapped.len() * t * n);
        gpu.call(g, (&m.kept, &m.pos, m.taps.part(..len)), move |(kept, pos, taps)| {
            dc.commit(k, &taps, first(pos), (first(kept), t))
        });
        let dc = d.clone();
        let (eps, rows, cap) =
            (given.hp.eps, given.weights.unembed.rows.min(given.hp.n_vocab) / 32 * 32, given.hp.softcap);
        let outs = (m.picks.part_mut(..guesses), m.sure.part_mut(..guesses));
        let access = ((&m.kept, &m.pos), &m.anchor, outs);
        gpu.call(g, access, move |((kept, pos), x, (mut picks, mut sure))| {
            let next = *kept.get(2).ok_or("no token after those kept")?;
            let screen = w.guessed.as_ref().map(|sketch| (sketch, cap));
            let (head, at) = ((&w.unembed.w, rows, screen), first(pos) + first(kept));
            let outs = (&mut picks, &mut sure, SURE);
            dc.guess(k, c, (&w.tok_norm, eps), &x, head, next, outs, at, guesses)
        });
        Ok(())
    }

    /// The attention of a visit: K and V of the tokens into its slot's caches, the queries and relative states clipped,
    /// the attention, and the output's projection and convolution onto the stream. Of a token, the relative biases,
    /// the partials of its keys and their merge, and of tokens `alone` each so, the K and V of each after the one's
    /// before; of a batch, `flash`.
    fn attention<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        (t, alone): (usize, bool),
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let hp = &given.hp;
        let (n, eps, ip, il) = (hp.n_embd, hp.eps, v.ip, v.il);
        let (tn, nh) = (t * n, HEADS * HEAD);
        let l = &given.weights.layers[ip];
        let swa = l.swa;
        let cap = m.kv.rows[il];
        let (qk_clip, rel_clip) = (hp.qk_clip, hp.rel_clip);
        // K and V into the caches, and the queries and the relative states, clipped.
        let cscale = 1.0 / (((if swa { 1 } else { 2 }) * hp.n_conv + 1) as f32).sqrt();
        let (qp, gp, rp, sp) = (l.q.parts[0].clone(), l.q.parts[1].clone(), l.q.parts[2].clone(), l.q.parts[3].clone());
        let qrows = l.q.rows;
        let post = |tokens: Range<usize>| if swa { m.ones.part(tokens) } else { m.taus.part(tokens) };
        let extent = l.extent;
        let ring = il * KV * 4..(il + 1) * KV * 4;
        // Of a slot of full attention, its index among them, and where the nodes hold its positions, where they are.
        let full = match m.kv.at[il] {
            At::Full(j) => Some(j),
            At::Window(_) => None,
        };
        let host = m.far.as_ref().map(|far| far.layout).filter(|_| full.is_some());
        let (all, eh) = (l.qkv.rows, extent * HEADS);
        // A token's projections, k's and v's after q's, and of tokens each alone, each token's after the one's before.
        let of = |i: usize, r: &Range<usize>| i * all + r.start..i * all + r.end;
        if alone {
            // The tokens' in one launch, which takes the relative biases straight from the relative states, and the K
            // and V of each token after the one's before, as the rings of K and V go on, and their history.
            let (drafts, lk) = (m.drafts(), m.rings_k.len());
            let kv = m.kv.clone();
            let tokens = |r: &Range<usize>| of(0, r).start..of(t - 1, r).end;
            let at = |rows: &Rows, part: usize| {
                rows.parts.get(part).map_or(0..0, |p| tokens(&(rows.at.start + p.start..rows.at.start + p.end)))
            };
            let (has_kt, has_vt) = (l.k.parts.len() > 1, l.v.parts.len() > 1);
            let heads = (
                &m.pos,
                (m.qproj_act.part(at(&l.k, 0)), m.qproj_act.part(at(&l.k, 1))),
                (m.qproj_act.part(at(&l.v, 0)), m.qproj_act.part(at(&l.v, 1))),
            );
            let rings = (m.rings_k.part_mut(ring.clone()), m.rings_v.part_mut(ring.clone()));
            // Of tokens whose step keeps the rings after each, a token's after the one's before; else the last's.
            let (hist, slots) = match drafts {
                true => (ring.start..(t - 1) * lk + ring.end, lk / ring.len()),
                false => (0..ring.len(), 0),
            };
            let hists = (m.hist_k.part_mut(hist.clone()), m.hist_v.part_mut(hist));
            let (q, bias) = (m.q_ffn.part_mut(..t * nh), m.bias.part_mut(..t * eh));
            let queries = (post(0..t), m.qproj_act.part(tokens(&qp)), m.qproj_act.part(tokens(&rp)), q, bias);
            let access = ((heads, rings), hists, queries);
            let strides = [all, if has_kt { all } else { 0 }, if has_vt { all } else { 0 }, slots].map(|s| s as u32);
            gpu.call(
                g,
                access,
                move |(
                    ((pos, (kh, kt), (vh, vt)), (mut kr, mut vr)),
                    (mut kd, mut vd),
                    (post, qx, rx, mut q, mut bias),
                )|
                      -> Done {
                    if extent > 1024 {
                        return Err(
                            format!("relative biases of {extent} distances; the engine takes 1024 at most").into()
                        );
                    }
                    let (l, ([kc, vc], at)) = (&w.layers[ip], kv.caches(il)?);
                    let (mut kc, mut vc) = (kc.borrow_mut(), vc.borrow_mut());
                    let (mut kc, mut vc) = (kc.part_mut(at.clone())?, vc.part_mut(at)?);
                    let none = || w.no_taps.part(..);
                    let kt = if has_kt { kt } else { none()? };
                    let vt = if has_vt { vt } else { none()? };
                    let g = Grid::of([11, HEADS, t], [128, 1, 1]);
                    let row = (cap - 1 - pos.first().map_or(0, |&p| p as usize) % cap) as u32;
                    let (kc, vc, (kw, vw)) = (&mut kc, &mut vc, (&l.k_conv, &l.v_conv));
                    let (qs, rs, rproj) = (&l.q_clip, &l.rel_clip, &l.rel_proj);
                    let ([stride, ks, vs, hs], clips) = (strides, (qk_clip, rel_clip));
                    k.vector.prep(
                        g, &kh, &kt, kw, &mut kr, &mut kd, kc, &vh, &vt, vw, &mut vr, &mut vd, vc, &qx, qs, &rx, rs,
                        &post, &mut q, rproj, &mut bias, t, stride, ks, vs, hs, row, cap, extent, cscale, clips.0,
                        clips.1, eps,
                    )?;
                    Ok(())
                },
            );
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.keep(g, gpu, &given.kernels, &m.kv, &m.pos, il, j, t);
            }
        } else {
            for (values, proj, d, rings) in
                [(0u32, &mut m.kproj_xw, &l.k, &mut m.rings_k), (1, &mut m.vproj, &l.v, &mut m.rings_v)]
            {
                let (stride, kv) = (d.rows, m.kv.clone());
                let taps = d.parts.get(1).cloned();
                let has_taps = taps.is_some();
                // The ring's 3 inputs before the batch's rows, the batch's tokens a run at a time, and the last 3
                // inputs into the ring.
                let rows = (3 + t) * stride;
                let k3 = &given.kernels;
                gpu.call(g, (rings.part(ring.clone()), proj.part_mut(..3 * stride)), move |(r, mut a)| {
                    k3.vector.unring(each(KV, 3), &r, &mut a, KV, stride)
                });
                let taps = taps.map_or(0..0, |p| 3 * stride + p.start..rows + stride);
                let access = (&m.pos, proj.part(..rows), proj.part(taps));
                gpu.call(g, access, move |(pos, proj, taps)| -> Done {
                    let (l, (caches, at)) = (&w.layers[ip], kv.caches(il)?);
                    let mut cache = caches.get(values as usize).ok_or("a cache past K and V")?.borrow_mut();
                    let cache = &mut cache.part_mut(at)?;
                    let conv = if values == 0 { &l.k_conv } else { &l.v_conv };
                    let first = pos.first().map_or(0, |&p| p as usize);
                    for (from, count, low) in runs(first, t, cap) {
                        if count == 0 {
                            continue;
                        }
                        let (g, v) = (Grid::of([KV_HEADS, count, 1], [HEAD, 1, 1]), &k.vector);
                        match has_taps {
                            true => v.kv_batch(
                                g, &proj, &taps, conv, cache, stride, stride, low, from, count, cscale, qk_clip, eps,
                                values,
                            )?,
                            false => v.kv_batch(
                                g, &proj, &w.no_taps, conv, cache, stride, 0, low, from, count, cscale, qk_clip, eps,
                                values,
                            )?,
                        }
                    }
                    Ok(())
                });
                gpu.call(g, (proj.part(3 * stride..rows), rings.part_mut(ring.clone())), move |(a, mut r)| {
                    k.vector.ring(each(KV, 1), &a, &mut r, KV, stride, t)
                });
            }
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.keep(g, gpu, &given.kernels, &m.kv, &m.pos, il, j, t);
            }
            let of_tokens = |p: &std::ops::Range<usize>| p.start..(t - 1) * qrows + p.end;
            let q32 = qrows as u32;
            gpu.call(
                g,
                (post(0..t), m.qproj_act.part(of_tokens(&qp)), m.q_ffn.part_mut(..t * nh)),
                move |(post, x, mut y)| -> Done {
                    let g = Grid::of([HEADS, t, 1], [HEAD, 1, 1]);
                    Ok(k.vector.clip_q(g, &x, &w.layers[ip].q_clip, &post, &mut y, HEADS, t, q32, qk_clip)?)
                },
            );
            let access = (post(0..t), m.qproj_act.part(of_tokens(&rp)), m.r.part_mut(..t * HEADS * REL));
            gpu.call(g, access, move |(post, x, mut y)| -> Done {
                let (rels, clip) = (HEADS * REL, &w.layers[ip].rel_clip);
                Ok(k.vector.clip_r(each(HEADS * REL, t), &x, clip, &post, &mut y, rels, t, q32, rel_clip)?)
            });
        }
        let scale = 1.0 / (HEAD as f32).sqrt();
        let first = |pos: &[u32]| pos.first().map_or(0, |&p| p as usize);
        if alone {
            // The partials of the tokens' keys, in one launch, and their merge, gated, in another: of a slot of full
            // attention whose positions before the token's window the nodes hold, of a token, theirs first.
            let window = if swa { hp.n_swa } else { host.map_or(usize::MAX, |h| h.window(cap, usize::MAX)) }.min(cap);
            let shift = move |pos: &[u32]| host.map_or(0, |h| if h.before(first(pos), cap) > 0 { h.nodes } else { 0 });
            if let (Some(far), Some(j)) = (&mut m.far, full) {
                far.token(g, gpu, cpus, &given.cuda, &m.pos, &m.q_ffn, &m.qproj_act, sp.clone(), j, cap, scale);
            }
            let of_all = |p: &Range<usize>| p.start..(t - 1) * all + p.end;
            let (kv, rows) = (m.kv.clone(), m.partials);
            let [a0, a1, a2] = &mut m.acc;
            let access = (
                (&m.pos, m.q_ffn.part(..t * nh), m.bias.part(..t * eh)),
                (m.qproj_act.part(of_all(&sp)), a0.part_mut(..), a1.part_mut(..), a2.part_mut(..), &mut m.ml),
            );
            gpu.call(g, access, move |((pos, q, bias), (sink, mut a0, mut a1, mut a2, mut ml))| -> Done {
                let ([kc, vc], at) = kv.caches(il)?;
                let (kc, vc) = (kc.borrow(), vc.borrow());
                let (kc, vc) = (kc.part(at.clone())?, vc.part(at)?);
                let ((base, count), shift) = (chunks(first(pos), t, cap, window), shift(pos));
                if shift + count > rows || !cap.is_multiple_of(CHUNK) {
                    return Err(
                        format!("{} chunks of partials, of room for {rows}, of {cap} rows", shift + count).into()
                    );
                }
                let g = Grid::of([t, KV_HEADS, count], [32, 8, 1]);
                let at = [first(pos), cap, window, extent, shift, base, all, rows].map(|x| x as u32);
                let quads = (KV / 8) as u32;
                Ok(k.attention.partials(
                    g, &kc, &vc, &q, &bias, &sink, &mut a0, &mut a1, &mut a2, &mut ml, quads, at[0], at[1], at[2],
                    at[3], at[4], at[5], scale, t, at[6], at[7],
                )?)
            });
            if let Some(far) = &m.far.as_ref().filter(|_| full.is_some()) {
                let [a0, a1, a2] = &mut m.acc;
                far.merge(g, gpu, &given.cuda, &m.pos, [a0, a1, a2, &mut m.ml], cap);
            }
            let [a0, a1, a2] = &m.acc;
            let access = (
                (&m.pos, a0.part(..), a1.part(..), a2.part(..)),
                (&m.ml, m.qproj_act.part(of_all(&gp)), m.att_xn.part_mut(..t * nh)),
            );
            gpu.call(g, access, move |((pos, a0, a1, a2), (ml, gate, mut att))| -> Done {
                let chunks = shift(pos) + chunks(first(pos), t, cap, window).1;
                let g = Grid::of([4 * KV_HEADS, GROUP, t], [4, 16, 2]);
                Ok(k.attention.reduce(g, &a0, &a1, &a2, &ml, &gate, &mut att, chunks, rows, all)?)
            });
        } else {
            // The query heads of each kv head's place, a launch of `flash`, a warp each: of a slot of full attention
            // whose positions before the queries' windows the nodes hold, after the softmax of those, which it merges.
            let window = if swa { hp.n_swa } else { host.map_or(cap, |h| h.window(cap, cap)) };
            let pad = given.weights.pad;
            if let (Some(far), Some(jf)) = (&mut m.far, full) {
                let given = (&given.cuda, &given.kernels);
                far.batch(g, gpu, given, &m.pos, (&m.q_ffn, &m.qproj_act), (qrows, sp.clone()), (jf, cap, t, scale));
            }
            let kv = m.kv.clone();
            let held = match (&m.far, full) {
                (Some(far), Some(_)) => (far.acc.part(..t * nh), far.ml.part(..t * far::STATS)),
                _ => (m.q_ffn.part(..t * nh), m.q_ffn.part(..t * far::STATS)),
            };
            let access = (
                (&m.pos, m.q_ffn.part(..t * nh), m.r.part(..t * HEADS * REL), m.qproj_act.part(..t * qrows)),
                held,
                m.att_xn.part_mut(..t * nh),
            );
            gpu.call(g, access, move |((pos, q, r, qp), (held, stats), mut out)| -> Done {
                let ([kc, vc], at) = kv.caches(il)?;
                let (kc, vc) = (kc.borrow(), vc.borrow());
                let (kc, vc) = (kc.part(at.clone())?, vc.part(at)?);
                let first = pos.first().map_or(0, |&p| p as usize);
                let merged = u32::from(host.is_some_and(|h| h.before(first + t - 1, cap) > 0));
                let g = Grid::of([KV_HEADS, t.div_ceil(16), 1], [4, 8, GROUP]);
                let [qstride, sinks, gates] = [qrows / 4, sp.start, gp.start / 4];
                Ok(k.prefill.flash(
                    g,
                    &q,
                    &r,
                    &qp,
                    &kc,
                    &vc,
                    &w.layers[ip].profiles,
                    &held,
                    &stats,
                    &mut out,
                    t,
                    first,
                    cap,
                    window,
                    extent,
                    pad,
                    qstride,
                    sinks,
                    gates,
                    merged,
                    scale,
                )?)
            });
        }
        // The output's projection, and its convolution onto the stream: a visit that starts a block writes it to the
        // row after its input's. Where the nodes hold the projection, each takes a token's rows as many as another, or
        // a batch's tokens so, of the attention's output in page-locked memory, and the GPU takes their products back.
        let at_nodes = given.wo.get(ip).ok_or("a layer past the projections")?;
        if at_nodes.is_empty() {
            gpu.call(g, (m.att_xn.part(..t * nh), m.a.part_mut(..t * n)), move |(x, mut y)| match alone {
                true => gemv(k, &w.layers[ip].wo, &x, &mut y, Tokens::of(t, nh, n)),
                false => product(k, &w.layers[ip].wo, &x, &mut y, t),
            });
        } else {
            gpu.call(g, (m.att_xn.part(..t * nh), m.att_host.part_mut(..t * nh)), move |(x, mut y)| c.copy(&mut y, &x));
            for (p, (&(place, threads), wo)) in cpus.iter().zip(at_nodes).enumerate() {
                let (tokens, rows) = match t {
                    1 => (0..1, node_rows(n, p, cpus.len())),
                    _ => (share(t, p, cpus.len()), 0..n),
                };
                let wo = wo.clone();
                let x = m.att_host.part(tokens.start * nh..tokens.end * nh);
                let y = match t {
                    1 => m.wo_host.part_mut(rows.clone()),
                    _ => m.wo_host.part_mut(tokens.start * n..tokens.end * n),
                };
                place.call(g, (x, y), move |(x, y)| wo.product(place.grid(1, threads), rows.clone(), x, y));
            }
            gpu.call(g, (m.wo_host.part(..t * n), m.a.part_mut(..t * n)), move |(x, mut y)| c.copy(&mut y, &x));
        }
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let (to, add) = if v.starts { (v.x + 1, 0) } else { (v.x, 1) };
        let ring = 2 * il * n * 4;
        if t > 1 {
            m.convolve(g, given, gpu, ip, |l| &l.post_conv, ring, (to, add), (t, alone));
            return Ok(());
        }
        let access = (m.a.part(..n), m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(to * tn..(to + 1) * tn));
        gpu.call(g, access, move |(a, mut ring, mut x)| {
            k.vector.conv_res(each(n, 1), &a, &w.layers[ip].post_conv, &mut ring, &mut x, n, pscale, add)
        });
        Ok(())
    }

    /// The q, k and v projections of layer `ip`, at the nodes, of the `nin` inputs of `t` tokens in `normed`, which the
    /// GPU copies to page-locked memory: of a token each node takes rows of each projection as many as another, of a
    /// batch its tokens so, in one launch. The GPU takes their products back, of a token to `qproj` one after another
    /// as the layer's `qkv` has their rows, of a batch q's to `qproj`, and k's and v's after the rows of their rings.
    #[allow(clippy::too_many_arguments)]
    fn qkv_at_nodes<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        ip: usize,
        nin: usize,
        t: usize,
    ) -> Result<()> {
        let c = &given.cuda;
        let m = self;
        let (n, l) = (given.hp.n_embd, &given.weights.layers[ip]);
        let tn = t * n;
        gpu.call(g, (m.normed.part(..nin * tn), m.normed_host.part_mut(..nin * tn)), move |(x, mut y)| {
            c.copy(&mut y, &x)
        });
        let (ats, inputs) = ([&l.q.at, &l.k.at, &l.v.at].map(Range::clone), [0, 1.min(nin - 1), 2.min(nin - 1)]);
        let copies = given.qkv.get(ip).ok_or("a layer past the projections")?;
        for (p, (&(place, threads), qkv)) in cpus.iter().zip(copies).enumerate() {
            let tokens = if t == 1 { 0..1 } else { share(t, p, cpus.len()) };
            // Each projection's rows that the node takes, and where its products go.
            let [rq, rk, rv] = ats.clone().map(|at| match t {
                1 => {
                    let r = node_rows(at.len(), p, cpus.len());
                    (at.start + r.start..at.start + r.end, r)
                }
                _ => (at.clone(), tokens.start * at.len()..tokens.end * at.len()),
            });
            let ys = (m.q_host.part_mut(rq.1), m.k_host.part_mut(rk.1), m.v_host.part_mut(rv.1));
            let (qkv, rows) = (qkv.clone(), [rq.0, rk.0, rv.0]);
            place.call(g, (m.normed_host.part(..nin * tn), ys), move |(x, (yq, yk, yv))| -> Done {
                let x = |j: usize| x.get(j * tn + tokens.start * n..j * tn + tokens.end * n).ok_or("an input past");
                let [rq, rk, rv] = rows.clone();
                let jobs = [(rq, x(inputs[0])?, yq), (rk, x(inputs[1])?, yk), (rv, x(inputs[2])?, yv)];
                Ok(qkv.products(place.grid(1, threads), jobs)?)
            });
        }
        let ends = [&m.q_host, &m.k_host, &m.v_host];
        for (which, (from, at)) in ends.into_iter().zip(ats).enumerate() {
            let rows = at.len();
            let to = match (t, which) {
                (1, _) => m.qproj_act.part_mut(at),
                (_, 0) => m.qproj_act.part_mut(..t * rows),
                (_, 1) => m.kproj_xw.part_mut(3 * rows..(3 + t) * rows),
                _ => m.vproj.part_mut(3 * rows..(3 + t) * rows),
            };
            gpu.call(g, (from.part(..t * rows), to), move |(x, mut y)| c.copy(&mut y, &x));
        }
        Ok(())
    }

    /// The short convolution of a batch's `t` rows of `a`, the inputs after the 3 of its ring `ring..ring + 4n` of
    /// `rings_n`, by the weights `conv` of layer `ip`'s: onto row `to.0` of the streams, added where `to.1` is 1,
    /// written over it where 0. The batch's last 3 inputs go to the ring; of tokens each alone, where the steps keep
    /// the rings after each, those, in the same launch, of which the step's end has the ring.
    #[allow(clippy::too_many_arguments)]
    fn convolve<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        ip: usize,
        conv: fn(&Layer) -> &Buffer<f32>,
        ring: usize,
        (to, add): (usize, u32),
        (t, alone): (usize, bool),
    ) {
        let (k, w) = (&given.kernels, &given.weights);
        let m = self;
        let n = given.hp.n_embd;
        let tn = t * n;
        let pscale = 1.0 / ((given.hp.n_conv + 1) as f32).sqrt();
        let (drafts, ln) = (m.drafts(), m.rings_n.len());
        let (rings, x) = (m.rings_n.part(ring..ring + n * 4), m.stack.part_mut(to * tn..(to + 1) * tn));
        if alone && drafts {
            let access = (m.a.part(..tn), rings, x, m.hist_n.part_mut(ring..ring + (t - 1) * ln + n * 4));
            gpu.call(g, access, move |(a, r, mut x, mut h)| -> Done {
                let (c, quads) = (conv(&w.layers[ip]), ln / 4);
                Ok(k.vector.conv_batch::<1>(each(n, t), &a, &r, c, &mut x, &mut h, n, n, t, quads, pscale, add)?)
            });
            return;
        }
        gpu.call(g, (m.a.part(..tn), rings, x, m.hist_n.part_mut(..0)), move |(a, r, mut x, mut h)| -> Done {
            let c = conv(&w.layers[ip]);
            Ok(k.vector.conv_batch::<0>(each(n, t), &a, &r, c, &mut x, &mut h, n, n, t, 0, pscale, add)?)
        });
        gpu.call(g, (m.a.part(..tn), m.rings_n.part_mut(ring..ring + n * 4)), move |(a, mut r)| {
            k.vector.ring(each(n, 1), &a, &mut r, n, n, t)
        });
    }

    /// The experts of a visit: their input, mixed, controlled and normed; the router; the cache's experts on the GPU,
    /// and each node's part of the others; and their sum, convolved, onto the stream.
    fn experts<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        (t, alone): (usize, bool),
    ) -> Result<()> {
        let (k, w, c) = (&given.kernels, &given.weights, &given.cuda);
        let m = self;
        let hp = &given.hp;
        let (n, eps, ip, il) = (hp.n_embd, hp.eps, v.ip, v.il);
        let tn = t * n;
        let l = &given.weights.layers[ip];
        let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
        let x = if v.starts { v.x + 1 } else { v.x };
        let s = x + 1;
        let outs = (m.q_ffn.part_mut(..tn), m.inv.part_mut(Inv::FFN * t..(Inv::FFN + 1) * t));
        gpu.call(g, (m.stack.part(..s * tn), outs), move |(stack, (mut out, mut inv))| {
            mix(k, s, &stack, &w.layers[ip].ffn_q, (&mut out, &mut inv), (n, eps), 1, (t, !alone))
        });
        let src = if lp {
            m.control(g, given, gpu, ip, 3..4, Cur::Ffn, 0, (t, alone));
            m.ctl.part(3 * tn..4 * tn)
        } else {
            m.q_ffn.part(..tn)
        };
        // A batch's input normed, for its router and the experts; a token's router and route norm it.
        let (scale, e) = (hp.w_scale, hp.n_expert);
        let cached = &given.cached;
        // The experts and their weights, on the GPU and for the nodes, with the input.
        let (used, outs) = (m.ids.part_mut(..t * USED), (m.wts.part_mut(..t * USED), m.places.part_mut(..t * USED)));
        let host = (m.xn_host.part_mut(..tn), m.ids_host.part_mut(..t * USED), m.wts_host.part_mut(..t * USED));
        let (inputs, logits) = ((src, m.att_xn.part_mut(..tn)), m.logits_r.part_mut(..t * e));
        let access = ((inputs, logits, used, outs), (m.kproj_xw.part_mut(..tn), host));
        gpu.call(g, access, move |(((x, mut xn), mut logits, mut ids, outs), (mut xw, host))| -> Done {
            let ((mut wts, mut slots), (l, (mut xh, mut ih, mut wh), c)) =
                (outs, (&w.layers[ip], host, cached[ip].borrow()));
            let (norm, bias, table) = (&l.ffn_norm, &l.router_bias, &c.table);
            let (g, quads) = (Grid::of([1, t, 1], [128, 1, 1]), n / 4);
            match alone {
                true => {
                    gemv_normed(k, &l.router, &x, norm, &mut logits, eps, Tokens::of(t, n, e))?;
                    k.experts.route(
                        g, &logits, bias, table, &x, norm, &mut ids, &mut wts, &mut slots, &mut xn, &mut xh, &mut xw,
                        &mut ih, &mut wh, t, quads, scale, eps, 1,
                    )?
                }
                // A batch's input normed into `xn`, of which the route reads none.
                false => {
                    k.dense.rms_norm(norms(t), &x, norm, &mut xn, n, t, n, eps)?;
                    product(k, &l.router, &xn, &mut logits, t)?;
                    k.experts.route(
                        g, &logits, bias, table, &x, norm, &mut ids, &mut wts, &mut slots, &mut xn, &mut xh, &mut xw,
                        &mut ih, &mut wh, t, quads, scale, eps, 0,
                    )?
                }
            }
            Ok(())
        });
        if alone {
            m.token_experts(g, given, gpu, cpus, v, t);
            return Ok(());
        }
        // The cache's experts, in items that the host groups; and those that the GPU streams, chosen by what each part
        // costs, in rounds of items after them.
        let (held, slots) = (given.cached[ip].borrow().held.clone(), given.cached[ip].borrow().slots);
        let format = given.cached[ip].borrow().format;
        let cost = given.stream.as_ref().map(|s| (s.borrow().cost.clone(), s.borrow().round));
        // The tokens' inputs in two terms of NVFP4 where the GPU multiplies FP4, which each round's gate and up take:
        // as the host groups the pairs, which they need not wait for. Of steps of 2048 tokens, the GPU's first group of
        // a visit began a median 297 us after the routing where it came after the grouping, and 260 so.
        if (slots > 0 || given.stream.is_some()) && fp4::<1>(&given.hp, format) {
            let terms = (&mut m.x_terms.0, &mut m.x_terms.1, &mut m.x_terms.2);
            let hp = &given.hp;
            gpu.call(g, (m.att_xn.part(..tn), terms), move |(x, (mut qc, mut qs, mut qg))| {
                quantize::<1>(k, hp, format, &x, t, (&mut qc, &mut qs, &mut qg))
            });
        }
        let (cpu0, uses) = (cpus[0].0, &given.uses);
        let mut order = vec![];
        let access = (&mut m.items_host, &mut m.toks_host, m.rows_host.part_mut(..t * USED));
        let mut first = vec![];
        cpu0.call(
            g,
            ((m.ids_host.part(..t * USED), &m.guess), access, (&mut m.count, &mut m.stream_of)),
            move |((ids, guess), (items, toks, rows), (count, stream_of))| -> Done {
                // The cache's experts, in section 0, and those of each round that the GPU streams in one after: first
                // those whose copies began before the routing, of which the cache's and those not picked have no
                // pairs.
                let (held, picked) = (held.all(), picked(ids));
                uses.add(ip, &picked, &held);
                let mut places: [(u32, u32); EXPERTS] =
                    std::array::from_fn(|e| (if held[e] == NONE { NONE } else { 0 }, held[e]));
                stream_of.fill(NONE);
                if let Some((cost, each)) = &cost {
                    first.clear();
                    first.extend(guess.iter().filter(|_| !alone).take_while(|&&e| e != NONE).map(|&e| e as usize));
                    stream::choose(&picked, &held, cost.of(format), &first, &mut order);
                    for (r, round) in order.chunks(*each).enumerate() {
                        for (z, &e) in round.iter().enumerate() {
                            stream_of[e] = (r * each + z) as u32;
                            if held[e] == NONE {
                                places[e] = (1 + r as u32, z as u32);
                            }
                        }
                    }
                }
                rows.fill(NONE);
                Ok(group(ids, (&places, &picked), (items, toks, rows), count)?)
            },
        );
        // The host's have room for the items of any batch, and the GPU's for those of this one: the batch's, which
        // the SMs copy, as a copy over the bus waits for those of the experts that the GPU streams.
        let (ni, nt) = (m.items.len(), m.toks.len());
        let from = (&m.count, m.items_host.part(..ni), m.toks_host.part(..nt), m.rows_host.part(..t * USED));
        let to = (&mut m.items, &mut m.toks, m.rows.part_mut(..t * USED));
        gpu.call(g, (from, to), move |((count, items, toks, rows), (mut i, mut tk, mut r))| -> Done {
            let end = count.iter().sum::<u32>() as usize;
            let n = [2 * end, 32 * end, t * USED];
            let g = Grid::of([n.iter().sum::<usize>().div_ceil(256), 1, 1], [256, 1, 1]);
            let [ni, nt, nr] = n.map(|n| n as u32);
            Ok(k.vector.copy_words(g, &items, &mut i, ni, &toks, &mut tk, nt, &rows, &mut r, nr)?)
        });
        // The input of the tokens that the nodes have experts of, whose pairs have no row of the GPU's, to the host in
        // BF16. Of a prompt of 8192 tokens, 28% of the tokens of a visit had an expert that the cache did not hold, and
        // 3.9% one that the GPU did not stream either: copied before the grouping, they slowed the bus's copies of the
        // experts.
        let access = (m.rows.part(..t * USED), m.att_xn.part(..tn), m.xb_host.part_mut(..tn / 2));
        gpu.call(g, access, move |(rows, xn, mut xb)| -> Done {
            let octs = (n / 8) as u32;
            Ok(k.experts.to_host(Grid::of([t, 1, 1], [128, 1, 1]), &rows, &xn, &mut xb, t, octs)?)
        });
        // The copies of the experts that the GPU streams, beside the work of the cache's.
        if let Some(st) = &given.stream {
            let mut order = vec![];
            gpu.call(g, &m.stream_of, move |stream_of| {
                order.clear();
                order.extend((0..crate::shape::EXPERTS).filter(|&e| stream_of[e] != NONE));
                order.sort_by_key(|&e| stream_of[e]);
                st.borrow_mut().begin(c, ip, &order)
            });
        }
        let hp = &given.hp;
        if slots > 0 {
            let terms = (&m.x_terms.0, &m.x_terms.1, &m.x_terms.2);
            let access = ((&m.count, &m.items, &m.toks), m.att_xn.part(..tn), &mut m.qproj_act);
            gpu.call(g, (access, terms), move |(((count, items, toks), x, mut act), (qc, qs, qg))| {
                let (c, y) = (given.cached[ip].borrow(), count.first().map_or(0, |&y| y as usize));
                let (q, it) = ((&qc, &qs, &qg), (&items, &toks));
                products::<1>(k, hp, c.gate_up.parts(), &c.factors[0], c.slots, it, &x, &mut act, y, t, q)
            });
            let terms = (&mut m.terms.0, &mut m.terms.1, &mut m.terms.2);
            let access = ((&m.count, &m.items, &m.toks), &m.qproj_act, &mut m.ins_y);
            gpu.call(g, (access, terms), move |(((count, items, toks), act, mut out), (mut qc, mut qs, mut qg))| {
                let (c, y) = (given.cached[ip].borrow(), count.first().map_or(0, |&y| y as usize));
                quantize::<0>(k, hp, c.format, &act, 32 * y, (&mut qc, &mut qs, &mut qg))?;
                let (q, it) = ((&qc, &qs, &qg), (&items, &toks));
                products::<0>(k, hp, c.down.parts(), &c.factors[1], c.slots, it, &act, &mut out, y, t, q)
            });
        }
        if let Some(st) = &given.stream {
            let mut order = vec![];
            let x_terms = (&m.x_terms.0, &m.x_terms.1, &m.x_terms.2);
            let access = ((&m.count, &m.stream_of, &m.items, &m.toks), m.att_xn.part(..tn), x_terms);
            let terms = (&mut m.terms.0, &mut m.terms.1, &mut m.terms.2);
            let outs = (&mut m.qproj_act, &mut m.ins_y, terms);
            gpu.call(g, (access, outs), move |(read, (mut act, mut y, (mut qc, mut qs, mut qg)))| {
                let ((count, stream_of, items, toks), x, (xc, xs, xg)) = read;
                order.clear();
                order.extend((0..crate::shape::EXPERTS).filter(|&e| stream_of[e] != NONE));
                order.sort_by_key(|&e| stream_of[e]);
                if order.is_empty() {
                    return Ok(());
                }
                let first = count.first().map_or(0, |&y| y as usize);
                let (cached, rounds) =
                    (given.cached[ip].borrow(), (order.as_slice(), count.get(1..).unwrap_or_default(), first));
                let outs = (&mut act, &mut y, (&mut qc, &mut qs, &mut qg));
                st.borrow_mut().run((c, k, hp), &cached, ip, rounds, (&items, &toks), (&x, (&xc, &xs, &xg)), outs, t)
            });
        }
        // Each node's part of the others, which says what a group of an expert's tokens costs it.
        for (p, &(place, threads)) in cpus.iter().enumerate() {
            let (node, held) = (given.at_nodes[ip][p].clone(), given.cached[ip].borrow().held.clone());
            let format = given.cached[ip].borrow().format;
            let (room, mut picks) = (m.rooms[p].clone(), vec![]);
            let cost = given.stream.as_ref().map(|s| s.borrow().cost.clone());
            let (xb, ids, wts) = (m.xb_host.part(..tn / 2), m.ids_host.part(..t * USED), m.wts_host.part(..t * USED));
            let access = ((xb, ids, wts, &m.stream_of), m.parts.part_mut(p * tn..(p + 1) * tn));
            place.call(g, access, move |((xb, ids, wts, stream_of), out)| -> Done {
                let mut tokens = [0u32; crate::shape::EXPERTS];
                picks.clear();
                for (i, (&id, &wt)) in ids.iter().zip(wts).enumerate() {
                    let e = id as usize;
                    if held.get(e) == NONE && stream_of.get(e) == Some(&NONE) {
                        picks.push((i / USED, e, wt));
                        tokens[e] += 1;
                    }
                }
                let mut room = room.lock().map_err(|_| "a node's room was left by a call that panicked")?;
                let start = std::time::Instant::now();
                node.batch(place.grid(1, threads), xb, &picks, &mut room, out)?;
                if let Some(cost) = &cost {
                    let groups = tokens.iter().map(|&c| c.div_ceil(4) as usize).sum();
                    cost.took(format, groups, start.elapsed().as_secs_f64());
                }
                Ok(())
            });
        }
        // Their sum, convolved, onto the stream.
        let nodes = cpus.len();
        let access = (&m.count, &m.ins_y, m.wts.part(..t * USED), m.rows.part(..t * USED));
        gpu.call(g, (access, m.parts.part(..nodes * tn), m.a.part_mut(..tn)), move |(sums, parts, mut a)| {
            let (count, y, wts, rows) = sums;
            let (g, pairs, ex) = (each(n / 2, t), 32 * count.iter().sum::<u32>(), &k.experts);
            match nodes {
                1 => ex.moe_sum::<1>(g, &y, &wts, &rows, &parts, &mut a, n / 2, t, pairs)?,
                2 => ex.moe_sum::<2>(g, &y, &wts, &rows, &parts, &mut a, n / 2, t, pairs)?,
                4 => ex.moe_sum::<4>(g, &y, &wts, &rows, &parts, &mut a, n / 2, t, pairs)?,
                8 => ex.moe_sum::<8>(g, &y, &wts, &rows, &parts, &mut a, n / 2, t, pairs)?,
                _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
            }
            Done::Ok(())
        });
        m.convolve(g, given, gpu, ip, |l| &l.ffn_conv, (2 * il + 1) * n * 4, (x, 1), (t, false));
        Ok(())
    }

    /// The experts of a token, after the router: the cache's on the GPU, each node's part of the others, and their sum,
    /// convolved, onto the stream. Of `t` tokens each alone, each token's so: the GPU's of all at once, the token along
    /// x, the nodes' of all at once too, and their sums, then convolved as a batch's are.
    fn token_experts<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
        t: usize,
    ) {
        let (k, w, e) = (&given.kernels, &given.weights, &given.cached);
        let m = self;
        let hp = &given.hp;
        let (n, nff, ip, il) = (hp.n_embd, hp.n_ff_exp, v.ip, v.il);
        let tn = t * n;
        let x = if v.starts { v.x + 1 } else { v.x };
        let (beta, lb) = (hp.situ_beta, hp.situ_lb);
        let slots = given.cached[ip].borrow().slots;
        if slots > 0 {
            let routed = (m.ids.part(..t * USED), m.places.part(..t * USED));
            let access = (routed, (m.att_xn.part(..tn), m.kproj_xw.part(..tn)));
            gpu.call(g, (access, &mut m.qproj_act), move |(((ids, places), (x, xw)), mut act)| -> Done {
                let c = e[ip].borrow();
                let (rows, blocks) = (2 * nff, 2 * nff / EXPERT_ROWS);
                let g = |threads| Grid::of([t, USED, blocks], threads);
                let [k32, slots] = [n / 32, c.slots];
                // A token's input is `n` floats on: in runs of 4 of `xw`, of 32 of `x`.
                let [runs4, runs32] = [n / 4, n / 32];
                match &c.gate_up {
                    Bank::Nvfp4(codes, scales) => k.experts.nvfp4::<1>(
                        g(NVFP4_THREADS),
                        codes,
                        scales,
                        &c.factors[0],
                        &ids,
                        &places,
                        &xw,
                        &mut act,
                        rows,
                        k32 / 2,
                        slots,
                        0,
                        blocks,
                        nff,
                        beta,
                        lb,
                        runs4,
                    )?,
                    Bank::Mxfp8(codes, scales) => k.experts.mxfp8::<1>(
                        g(MXFP8_THREADS),
                        codes,
                        scales,
                        &places,
                        &x,
                        &mut act,
                        rows,
                        k32,
                        slots,
                        0,
                        blocks,
                        nff,
                        beta,
                        lb,
                        runs32,
                    )?,
                }
                Ok(())
            });
            let access = ((m.ids.part(..t * USED), m.places.part(..t * USED)), &m.qproj_act, &mut m.ins_y);
            gpu.call(g, access, move |((ids, places), act, mut y)| -> Done {
                let c = e[ip].borrow();
                let blocks = n / EXPERT_ROWS;
                let g = |threads| Grid::of([t, USED, blocks], threads);
                let [k32, slots] = [nff / 32, c.slots];
                // A token's input is its 8 experts' activations, in runs of 32.
                let runs = (USED * nff / 32) as u32;
                match &c.down {
                    Bank::Nvfp4(codes, scales) => k.experts.nvfp4::<0>(
                        g(NVFP4_THREADS),
                        codes,
                        scales,
                        &c.factors[1],
                        &ids,
                        &places,
                        &act,
                        &mut y,
                        n,
                        k32 / 2,
                        slots,
                        k32,
                        blocks,
                        n,
                        beta,
                        lb,
                        runs,
                    )?,
                    Bank::Mxfp8(codes, scales) => k.experts.mxfp8::<0>(
                        g(MXFP8_THREADS),
                        codes,
                        scales,
                        &places,
                        &act,
                        &mut y,
                        n,
                        k32,
                        slots,
                        k32,
                        blocks,
                        n,
                        beta,
                        lb,
                        runs,
                    )?,
                }
                Ok(())
            });
        }
        // Each node's part of the others, of the tokens at once, each token's as of it alone.
        for (p, &(place, threads)) in cpus.iter().enumerate() {
            let (node, held) = (given.at_nodes[ip][p].clone(), given.cached[ip].borrow().held.clone());
            let uses = (p == 0).then_some(&given.uses);
            let (room, mut picks, mine) = (m.rooms[p].clone(), vec![], p * ALONE * n);
            let access = (
                m.xn_host.part(..tn),
                m.ids_host.part(..t * USED),
                m.wts_host.part(..t * USED),
                (m.parts.part_mut(p * tn..(p + 1) * tn), m.ordered.part_mut(mine..mine + tn)),
            );
            place.call(g, access, move |(xn, ids, wts, (out, ordered))| -> Done {
                if let Some(uses) = &uses {
                    uses.add(ip, &picked(ids), &held.all());
                }
                picks.clear();
                let tokens = xn.chunks_exact(n).zip(ids.as_chunks::<USED>().0).zip(wts.as_chunks::<USED>().0);
                for (i, ((xn, ids), wts)) in tokens.enumerate() {
                    let first = picks.len();
                    let misses = ids.iter().zip(wts).filter(|&(&id, _)| held.get(id as usize) == NONE);
                    picks.extend(misses.map(|(&id, &wt)| (i, id as usize, wt)));
                    if picks.len() > first {
                        order(&[xn], &mut ordered[i * n..(i + 1) * n]);
                    }
                }
                // Tokens whose experts the GPU all has give parts of 0, with no launch to wake the node's threads.
                if picks.is_empty() {
                    out.fill(0.0);
                    return Ok(());
                }
                let mut room = room.lock().map_err(|_| "a node's room was left by a call that panicked")?;
                Ok(node.step(place.grid(1, threads).spin(NODE_SPIN), ordered, &picks, &mut room, out)?)
            });
        }
        // Their sum, convolved, onto the stream: of a token, in one launch; of tokens each alone, the sums as one
        // token's, and their convolutions as a batch's, which are each as a token's.
        let nodes = cpus.len();
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let ring = (2 * il + 1) * n * 4;
        if t > 1 {
            let access = (&m.ins_y, m.wts.part(..t * USED), m.ids.part(..t * USED), m.parts.part(..nodes * tn));
            gpu.call(g, (access, m.a.part_mut(..tn)), move |((y, wts, ids, parts), mut a)| -> Done {
                let (c, ex) = (e[ip].borrow(), &k.experts);
                let (g, slots) = (each(n, t), c.slots);
                match nodes {
                    1 => ex.moe_rows::<1>(g, &y, &wts, &ids, &c.table, &parts, &mut a, n, slots, t)?,
                    2 => ex.moe_rows::<2>(g, &y, &wts, &ids, &c.table, &parts, &mut a, n, slots, t)?,
                    4 => ex.moe_rows::<4>(g, &y, &wts, &ids, &c.table, &parts, &mut a, n, slots, t)?,
                    8 => ex.moe_rows::<8>(g, &y, &wts, &ids, &c.table, &parts, &mut a, n, slots, t)?,
                    _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
                }
                Ok(())
            });
            m.convolve(g, given, gpu, ip, |l| &l.ffn_conv, ring, (x, 1), (t, true));
            return;
        }
        let access = (
            (&m.ins_y, m.wts.part(..USED), m.places.part(..USED), m.parts.part(..nodes * n)),
            (m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(x * n..(x + 1) * n)),
        );
        gpu.call(g, access, move |((y, wts, places, parts), (mut ring, mut x))| -> Done {
            let (c, conv) = (e[ip].borrow(), &w.layers[ip].ffn_conv);
            let (g, slots) = (each(n, 1), c.slots);
            let ex = &k.experts;
            match nodes {
                1 => ex.moe_res::<1>(g, &y, &wts, &places, &parts, conv, &mut ring, &mut x, n, slots, pscale)?,
                2 => ex.moe_res::<2>(g, &y, &wts, &places, &parts, conv, &mut ring, &mut x, n, slots, pscale)?,
                4 => ex.moe_res::<4>(g, &y, &wts, &places, &parts, conv, &mut ring, &mut x, n, slots, pscale)?,
                8 => ex.moe_res::<8>(g, &y, &wts, &places, &parts, conv, &mut ring, &mut x, n, slots, pscale)?,
                _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
            }
            Ok(())
        });
    }

    /// Writes to `g` the copies that save what `saved` is of the sequence at `pos`, or with `back` that bring it back
    /// to it from `len` tokens: and the positions of the window of `pos` that the rings of full attention have moved
    /// past, from the nodes. The sliding windows' rows are [`windows`](Memory::windows)'.
    #[allow(clippy::too_many_arguments)]
    pub fn save<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        saved: Saved,
        pos: usize,
        back: bool,
        len: usize,
    ) {
        let m = self;
        let (cuda, which) = (&given.cuda, saved as usize);
        // The rings of K, then those of V.
        let half = m.rings_k.len();
        match back {
            true => {
                copy!(g, gpu, cuda, m.saved_kv[which], ..half, m.rings_k, ..);
                copy!(g, gpu, cuda, m.saved_kv[which], half.., m.rings_v, ..);
                copy!(g, gpu, cuda, m.saved_n[which], .., m.rings_n, ..);
            }
            false => {
                copy!(g, gpu, cuda, m.rings_k, .., m.saved_kv[which], ..half);
                copy!(g, gpu, cuda, m.rings_v, .., m.saved_kv[which], half..);
                copy!(g, gpu, cuda, m.rings_n, .., m.saved_n[which], ..);
            }
        }
        if let Some(far) = m.far.as_ref().filter(|_| back) {
            for (j, &il) in m.kv.full.iter().enumerate() {
                far.back(g, gpu, &given.kernels, &m.kv, il, j, pos, len);
            }
        }
    }

    /// Writes to `g` the copies that save to the host the rows of each sliding window that the token at `pos` reads,
    /// but its own, those of the keys of the token before, or with `back` that bring them back.
    pub fn windows<'e>(&mut self, g: &mut W<'e>, given: &'e Given, gpu: QueuePlace<Gpu>, pos: usize, back: bool) {
        let m = self;
        let (cuda, window) = (&given.cuda, given.hp.n_swa);
        if pos == 0 {
            return;
        }
        for (k, &il) in m.swa.iter().enumerate() {
            let cap = m.kv.rows[il];
            let mut done = 0;
            for (row, count) in keys(pos - 1, cap, window).into_iter().filter(|l| l.1 > 0) {
                for values in 0..2 {
                    let (c, kv) = (cuda.clone(), m.kv.clone());
                    let (live, kept) = (row * KV, ((2 * k + values) * window + done) * KV);
                    let (live, kept) = (live..live + count * KV, kept..kept + count * KV);
                    match back {
                        true => gpu.call(g, m.windows.part(kept), move |w| -> Done {
                            let (caches, at) = kv.caches(il)?;
                            let mut cache = caches.get(values).ok_or("a cache past K and V")?.borrow_mut();
                            let live = at.start + live.start..at.start + live.end;
                            Ok(c.copy(&mut cache.part_mut(live)?, &w)?)
                        }),
                        false => gpu.call(g, m.windows.part_mut(kept), move |mut w| -> Done {
                            let (caches, at) = kv.caches(il)?;
                            let cache = caches.get(values).ok_or("a cache past K and V")?.borrow();
                            let live = at.start + live.start..at.start + live.end;
                            Ok(c.copy(&mut w, &cache.part(live)?)?)
                        }),
                    };
                }
                done += count;
            }
        }
    }

    /// Controllers `cs` of layer `ip`'s visit, of each of `t` tokens: each of its input and its message, into its row of
    /// `ctl`. The input of the first is at `at`, and of each after it `step` rows on, 0 or 1; more than one are of
    /// tokens `alone`, in one launch of the gates' products and one of the controllers. Tokens `alone` have each
    /// token's gates as a token's, the token along x.
    #[allow(clippy::too_many_arguments)]
    fn control<'e>(
        &mut self,
        g: &mut W<'e>,
        given: &'e Given,
        gpu: QueuePlace<Gpu>,
        ip: usize,
        cs: Range<usize>,
        at: Cur,
        step: usize,
        (t, alone): (usize, bool),
    ) {
        let (k, w) = (&given.kernels, &given.weights);
        let m = self;
        let (n, eps) = (given.hp.n_embd, given.hp.eps);
        let tn = t * n;
        let (first, count) = (cs.start, cs.len());
        // A controller's words of its down product, and of its forget and gain rows.
        let (downs, fgs) = (GATES * n, n * GATES);
        let ins = if step == 0 { 1 } else { count };
        // The gates of each token's input and message, each normed: of a token in one product, which norms them; of a
        // batch, by the inverses of their rms, which `mix` wrote, or `rms` of a row of the stack.
        let src = cur(&m.stack, &m.ins_y, &m.q_ffn, tn, at, ins);
        if alone {
            let access = (src, m.msgs.part(first * tn..(first + count) * tn), m.gates.part_mut(..t * count * GATES));
            gpu.call(g, access, move |(x, msg, mut y)| -> Done {
                let c = w.layers[ip].controllers.as_ref().ok_or("no controllers")?;
                let down = c.down.w.part(first * downs..(first + count) * downs)?;
                let quads = (n / 8) as u32;
                let block = Grid::of([t, GATES / 4, count], [32 * (2 * n).div_ceil(256).min(16), 1, 1]);
                let [rows, zx, zx2, xs, xs2] = [GATES, step * tn / 8, tn / 8, ins * tn / 8, count * tn / 8];
                Ok(k.dense.gemv::<4, 2>(
                    block,
                    &down,
                    &x,
                    &msg,
                    &w.ones,
                    &mut y,
                    rows,
                    quads,
                    eps,
                    zx,
                    zx2,
                    xs,
                    xs2,
                    count,
                    ONE,
                    ONE,
                    0,
                    quads,
                    quads,
                    quads,
                    count * rows,
                    t,
                )?)
            });
        } else {
            let row = match at {
                Cur::Ins(row) => Inv::INS + row,
                Cur::Ffn => Inv::FFN,
                Cur::Stack(_) => Inv::INS,
            };
            if let Cur::Stack(_) = at {
                gpu.call(g, (src, m.inv.part_mut(row * t..(row + 1) * t)), move |(x, mut inv)| -> Done {
                    Ok(k.vector.rms(Grid::of([1, 1, t], [256, 1, 1]), &x, &mut inv, n / 4, t, eps)?)
                });
            }
            let (src, msg) =
                (cur(&m.stack, &m.ins_y, &m.q_ffn, tn, at, ins), m.msgs.part(first * tn..(first + 1) * tn));
            let invs =
                (m.inv.part(row * t..(row + 1) * t), m.inv.part((Inv::MSGS + first) * t..(Inv::MSGS + first + 1) * t));
            gpu.call(
                g,
                ((src, msg), invs, m.gates.part_mut(..t * GATES)),
                move |((x, msg), (ix, im), mut y)| -> Done {
                    let c = w.layers[ip].controllers.as_ref().ok_or("no controllers")?;
                    let down = c.down.w.part(first * downs..(first + 1) * downs)?;
                    let grid = Grid::of([1, t.div_ceil(32), 1], [4, 8, 8]);
                    Ok(k.vector.gates::<8>(grid, &down, &x, &msg, &ix, &im, &mut y, GATES / 4, n / 8, t)?)
                },
            );
        }
        if !alone {
            // A batch's controller, of its sums of forget's and gain's rows times each token's gates, on the tensor
            // cores, of each 8 channels whole.
            let access = (
                (cur(&m.stack, &m.ins_y, &m.q_ffn, tn, at, ins), m.msgs.part(first * tn..(first + 1) * tn)),
                m.gates.part(..t * GATES),
                m.ctl.part_mut(first * tn..(first + 1) * tn),
            );
            gpu.call(g, access, move |((cur, msg), gates, mut out)| -> Done {
                if !n.is_multiple_of(8) {
                    return Err(format!("a controller of {n} channels, not of 8 each").into());
                }
                let c = w.layers[ip].controllers.as_ref().ok_or("no controllers")?;
                let fg = c.fg.part(first * fgs..(first + 1) * fgs)?;
                let g = Grid::of([n.div_ceil(64), t.div_ceil(16), 1], [4, 8, 1]);
                Ok(k.vector.control_batch(g, &cur, &msg, &gates, &fg, &mut out, n / 4, t)?)
            });
            return;
        }
        let access = (
            cur(&m.stack, &m.ins_y, &m.q_ffn, tn, at, ins),
            m.msgs.part(first * tn..(first + count) * tn),
            m.gates.part(..t * count * GATES),
            m.ctl.part_mut(first * tn..(first + count) * tn),
        );
        // The tokens along y and the controllers along z, each its own input and rows of `fg`.
        let (cs, fs) = (step * tn, fgs / 4);
        gpu.call(g, access, move |(cur, msg, gates, mut out)| -> Done {
            let c = w.layers[ip].controllers.as_ref().ok_or("no controllers")?;
            let fg = c.fg.part(first * fgs..(first + count) * fgs)?;
            // Blocks of 64, so that a controller's rows of `fg` are read by 36 SMs rather than 9.
            let g = Grid::of([n.div_ceil(64), t, count], [64, 1, 1]);
            Ok(k.vector.control(g, &cur, &msg, &gates, &fg, &mut out, n, t, count, cs, fs)?)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `group` lays the pairs out by section and slot, each slot's in the order of the batch, as sorting the pairs
    /// does: of batches at random, of slots that hold all experts, some, none, and of the rounds after of streamed
    /// experts, 4 a round, whose rows of `toks` are `u32::MAX` where an item has fewer than 32 pairs.
    #[test]
    fn group_lays_the_pairs_out_by_slot_as_a_sort_does() {
        let mut r = ik_model::reference::Numbers::new(5);
        for (tokens, slots, streamed) in [(1, 128, 0), (7, 40, 5), (300, 100, 8), (2048, 6, 13), (64, 0, 0)] {
            let ids: Vec<u32> = (0..tokens * USED).map(|_| (r.word() >> 40) as u32 % 128).collect();
            let mut places = [(NONE, NONE); EXPERTS];
            for (e, place) in places.iter_mut().enumerate().filter(|(e, _)| e % 3 != 1 && (e * 7) % 128 < slots) {
                *place = (0, ((e * 7) % 128) as u32);
            }
            let others: Vec<usize> = (0..EXPERTS).filter(|&e| places[e].0 == NONE).take(streamed).collect();
            for (k, e) in others.into_iter().enumerate() {
                places[e] = (1 + k as u32 / 4, 3 - k as u32 % 4);
            }
            let room = 2 * tokens * USED + 64;
            let (mut items, mut toks, mut rows) = (vec![7; 2 * room], vec![7; 32 * room], vec![NONE; ids.len()]);
            let mut counts = vec![9; 1 + EXPERTS];
            group(&ids, (&places, &picked(&ids)), (&mut items, &mut toks, &mut rows), &mut counts).unwrap();
            let mut sorted: Vec<((u32, u32), u32)> = (0..ids.len())
                .map(|p| (places[ids[p] as usize], p as u32))
                .filter(|(place, _)| place.0 != NONE)
                .collect();
            sorted.sort_unstable();
            let (mut first, sections) = (0, 1 + streamed.div_ceil(4));
            for (section, count) in counts.iter().enumerate() {
                let of: Vec<_> = sorted.iter().filter(|(place, _)| place.0 == section as u32).collect();
                let chunks: Vec<&[&((u32, u32), u32)]> =
                    of.chunk_by(|a, b| a.0 == b.0).flat_map(|run| run.chunks(32)).collect();
                assert_eq!(*count as usize, chunks.len(), "section {section}");
                assert!(section < sections || *count == 0);
                let count = chunks.len();
                for (y, chunk) in chunks.iter().enumerate() {
                    let ((_, slot), p) = *chunk[0];
                    assert_eq!(items[2 * (first + y)..2 * (first + y) + 2], [slot, ids[p as usize]]);
                    for i in 0..32 {
                        let row = 32 * first + 8 * (y + i / 8 * count) + i % 8;
                        let want = chunk.get(i).map_or(u32::MAX, |&&(_, p)| p / USED as u32);
                        assert_eq!(toks[row], want, "item {y}, pair {i}");
                        if let Some(&&(_, p)) = chunk.get(i) {
                            assert_eq!(rows[p as usize], row as u32);
                        }
                    }
                }
                first += count;
            }
            let unplaced = (0..ids.len()).filter(|&p| places[ids[p] as usize].0 == NONE);
            assert!(unplaced.into_iter().all(|p| rows[p] == NONE));
        }
    }

    /// The screened vocabulary head gives each token the most likely token of the full head's logits soft capped, as
    /// `argmax` gives it, bit for bit: of 8 tokens, 3 and 1; of inputs at random, of one of the head's rows, which a
    /// later row has again, of the last of the vocabulary, of 0s and of a NaN; and of the norm's weights near 1 and
    /// 200 times those, whose logits are past the cap, many equal there. Each tile's bounds hold its rows' logits; and
    /// of a token whose input is a row's, of weights near 1, the screen keeps a few tiles. It runs where a GPU is.
    #[test]
    fn the_screened_head_gives_the_most_likely_token_of_the_full_head() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (rows, vocab, n, cap, eps) = (4096, 3990, 2304, 30.0f32, 1e-5f32);
        let tiles = rows / 16;
        let mut seed = 7u64;
        let mut u = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let mut values: Vec<u16> = (0..rows * n).map(|_| ((0.05 * u()).to_bits() >> 16) as u16).collect();
        let (twin, again) = (2900, 3100);
        values.copy_within(twin * n..(twin + 1) * n, again * n);
        let words: Vec<u32> = values.chunks(2).map(|p| u32::from(p[0]) | u32::from(p[1]) << 16).collect();
        let head = Dense { w: cuda.upload(&words).unwrap(), rows, k: n, parts: std::iter::once(0..rows).collect() };
        let sketch = Sketch::of(&cuda, &k.dense, &head).unwrap();
        let near: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * u()).collect();
        let value = |r: usize, j: usize| f32::from_bits(u32::from(values[r * n + j]) << 16);
        enum Input {
            Random,
            Row(usize),
            Zero,
            Nan,
        }
        use Input::*;
        let cases = [
            vec![Random, Row(twin), Random, Zero, Random, Row(17), Nan, Random],
            vec![Row(vocab - 1), Random, Row(again)],
            vec![Row(1234)],
            vec![Random],
        ];
        for (times, case) in [1.0, 200.0].into_iter().flat_map(|t| cases.iter().map(move |c| (t, c))) {
            let count = case.len();
            let g: Vec<f32> = near.iter().map(|g| times * g).collect();
            let x: Vec<f32> = case
                .iter()
                .flat_map(|input| -> Vec<f32> {
                    match *input {
                        Random => (0..n).map(|_| u()).collect(),
                        Row(r) => (0..n).map(|j| value(r, j) / g[j]).collect(),
                        Zero => vec![0.0; n],
                        Nan => (0..n).map(|j| if j == 5 { f32::NAN } else { 1.0 }).collect(),
                    }
                })
                .collect();
            let (x, g) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let tokens = Tokens::of(count, n, rows);
            let (mut y, mut most) = (cuda.alloc::<f32>(count * rows).unwrap(), cuda.alloc::<u32>(count).unwrap());
            gemv_normed(&k, &head, &x, &g, &mut y, eps, tokens).unwrap();
            let logits = y.read().unwrap();
            k.dense.softcap(each(count * rows, 1), &mut y, count * rows, cap).unwrap();
            let block = Grid::of([count, 1, 1], [1024, 1, 1]);
            k.dense.argmax(block, &y, rows / 4, vocab, &mut most).unwrap();
            let want = most.read().unwrap();
            let (mut xq, mut xs) = (cuda.alloc::<u32>(ALONE * n / 2).unwrap(), cuda.alloc::<f32>(ALONE * 4).unwrap());
            let (mut lo, mut hi) =
                (cuda.alloc::<f32>(ALONE * tiles).unwrap(), cuda.alloc::<f32>(ALONE * tiles).unwrap());
            let (mut keep, mut y) = (cuda.alloc::<u32>(tiles).unwrap(), cuda.alloc::<f32>(count * rows).unwrap());
            let screen = (&mut xq, &mut xs, &mut lo, &mut hi, &mut keep);
            let draw = None::<(&Buffer<u32>, &mut Buffer<f32>, f32, f32)>;
            screened_head(&k, &head, &sketch, (&x, &g), screen, &mut y, (eps, cap, vocab), tokens, draw).unwrap();
            let q32 = rows / 4;
            k.dense.best(block, &y, &keep, &mut most, tiles, q32, vocab, cap).unwrap();
            assert_eq!(most.read().unwrap(), want, "{count} tokens, the norm's weights {times} times");
            let (lo, hi, kept) = (lo.read().unwrap(), hi.read().unwrap(), keep.read().unwrap());
            for (t, input) in case.iter().enumerate().filter(|(_, input)| !matches!(input, Nan)) {
                for i in 0..vocab.div_ceil(16) {
                    let of = &logits[t * rows + 16 * i..(t * rows + 16 * (i + 1)).min(t * rows + vocab)];
                    let greatest = of.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let (low, high) = (lo[t * tiles + i], hi[t * tiles + i]);
                    assert!(
                        low <= greatest && of.iter().all(|&v| v <= high),
                        "token {t}, tile {i}: {low} {high} {of:?}"
                    );
                }
                if let (1, Row(r)) = (count, input)
                    && times < 2.0
                {
                    let of = kept.iter().filter(|&&k| k != 0).count();
                    assert!(of < tiles / 16 && kept[r / 16] != 0, "{of} tiles of {tiles} kept of row {r}");
                }
            }
        }
    }

    /// The states that each mix of a step takes, as the reference's streams have them, by names: of the attention's
    /// inputs, of the messages of the pass before, and of the experts' input, at each visit; and the output's.
    fn reference(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (mut x, mut blocks) = ("e".to_string(), Vec::<String>::new());
        let (mut prelude, mut prelude_blocks, mut bank, mut pass_out) = (String::new(), 0, vec![], vec![]);
        let mut out = vec![];
        for (k, st) in hp.schedule().into_iter().enumerate() {
            if st.ip == hp.loop_start {
                if st.pass == 0 {
                    prelude = x.clone();
                    prelude_blocks = blocks.len();
                } else {
                    bank = blocks[prelude_blocks + 1..].to_vec();
                    pass_out = vec![std::mem::replace(&mut x, prelude.clone())];
                    blocks.truncate(prelude_blocks);
                }
            }
            let msgs = match st.pass > 0 {
                true => [bank.clone(), pass_out.clone()].concat(),
                false => vec![],
            };
            let attn = [blocks.clone(), vec![x.clone()]].concat();
            let a = format!("a{k}");
            if st.ip.is_multiple_of(hp.block_size) {
                blocks.push(x);
                x = a;
            } else {
                x = format!("({x}+{a})");
            }
            let ffn = [blocks.clone(), vec![x.clone()]].concat();
            x = format!("({x}+f{k})");
            out.push([attn, msgs, ffn]);
        }
        (out, [blocks, vec![x]].concat())
    }

    /// The same, as the step's rows of `stack` and `bank` have them.
    fn rows(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (visits, rows, last) = visits(hp).unwrap();
        let (mut stack, mut bank, mut prelude) = (vec![String::new(); rows], vec![String::new(); rows], String::new());
        stack[0] = "e".into();
        let mut out = vec![];
        for (k, v) in visits.iter().enumerate() {
            if v.keep {
                prelude = stack[v.x].clone();
            }
            if let Some((from, count, to)) = v.pass {
                bank[..count].clone_from_slice(&stack[from..from + count]);
                stack[to] = prelude.clone();
            }
            let msgs = match v.looped {
                true => bank[..v.bank].to_vec(),
                false => vec![],
            };
            let attn = stack[..=v.x].to_vec();
            let a = format!("a{k}");
            let x = match v.starts {
                true => {
                    stack[v.x + 1] = a;
                    v.x + 1
                }
                false => {
                    stack[v.x] = format!("({}+{a})", stack[v.x]);
                    v.x
                }
            };
            let ffn = stack[..=x].to_vec();
            stack[x] = format!("({}+f{k})", stack[x]);
            out.push([attn, msgs, ffn]);
        }
        (out, stack[..=last].to_vec())
    }

    /// Each mix of the step takes the states that the reference's takes, of the small model and of others of its
    /// shape, the loop's core at other layers and blocks of other sizes.
    #[test]
    fn the_rows_of_the_streams_are_the_references_streams() {
        let mut models = vec![Hp::small()];
        for (loop_start, loop_end, block_size) in [(1, 5, 2), (2, 6, 3), (3, 7, 4), (0, 4, 2), (2, 8, 2)] {
            models.push(Hp { loop_start, loop_end, block_size, ..Hp::small() });
        }
        for hp in models {
            let (want, got) = (reference(&hp), rows(&hp));
            assert_eq!(got, want, "loop {}..{}, blocks of {}", hp.loop_start, hp.loop_end, hp.block_size);
        }
    }

    #[test]
    fn the_keys_of_a_ring_are_its_rows_from_the_token_on() {
        // A full cache: one run.
        assert_eq!(keys(0, 1000, usize::MAX), [(999, 1), (0, 0)]);
        assert_eq!(keys(300, 1000, usize::MAX), [(699, 301), (0, 0)]);
        // A window of 5 in a ring of 5: position 7 is row 2, then rows 3 and 4, then 0 and 1.
        assert_eq!(keys(7, 5, 5), [(2, 3), (0, 2)]);
        assert_eq!(keys(4, 5, 5), [(0, 5), (0, 0)]);
        assert_eq!(keys(1, 5, 5), [(3, 2), (0, 0)]);
    }

    /// The chunks of `partials` of keys that the ring's end does not part end where the keys do, or start at row 0;
    /// of keys that it parts they are the ring's, from the one of the last token's row on, as many as hold any keys.
    #[test]
    fn the_chunks_of_the_partials_end_with_the_keys_or_are_the_ring_s() {
        // Position 0 of 1024 rows: row 1023, of the last chunk.
        assert_eq!(chunks(0, 1, 1024, usize::MAX), (896, 1));
        // Positions 0 to 299: rows 1023 to 724, of the last 3 chunks.
        assert_eq!(chunks(0, 300, 1024, usize::MAX), (640, 3));
        // A window of 1024 in a ring of 1280 rows: position 5000 at row 1279 - 5000 % 1280 = 119, rows 119 to 1142,
        // 8 chunks from row 119; position 4819 at row 300, rows 300 to 1279 and 0 to 43, the ring's chunks 2 to 9 and
        // 0; position 5180 at row 1219, rows 1219 to 1279 and 0 to 962, chunks 9 and 0 to 7.
        assert_eq!(chunks(5000, 1, 1280, 1024), (119, 8));
        assert_eq!(chunks(4819, 1, 1280, 1024), (256, 9));
        assert_eq!(chunks(5180, 1, 1280, 1024), (1152, 9));
        // Tokens at 5179 and 5180: from the last's row on, to the first's last key's, a row further.
        assert_eq!(chunks(5179, 2, 1280, 1024), (1152, 9));
        // A window as long as the ring, which its keys fill: all its chunks, each once.
        assert_eq!(chunks(2000, 1, 1024, 1024), (0, 8));
        // Position 1270 at row 9, of a window of 1000: rows 9 to 1008, which 8 chunks from row 0 hold.
        assert_eq!(chunks(1270, 1, 1280, 1000), (0, 8));
    }

    /// A batch's tokens go into a cache's rows down from the first one's, and on from the cache's last row where they
    /// reach its first.
    #[test]
    fn the_runs_of_a_batch_go_down_its_rows() {
        // Positions 3 to 6 of 10 rows: rows 6 to 3, one run, of which the last token's row is 3.
        assert_eq!(runs(3, 4, 10), [(0, 4, 3), (4, 0, 3)]);
        // Positions 8 to 12: rows 1 and 0, then 9, 8 and 7.
        assert_eq!(runs(8, 5, 10), [(0, 2, 0), (2, 3, 7)]);
        // Positions 10 to 19: rows 9 to 0.
        assert_eq!(runs(10, 10, 10), [(0, 10, 0), (10, 0, 0)]);
        for (pos, tokens, cap) in [(0, 1, 5), (7, 3, 9), (1000, 256, 1280), (1279, 256, 1280)] {
            let mut rows = vec![];
            for (first, count, low) in runs(pos, tokens, cap) {
                assert!(first + count <= tokens);
                rows.extend((0..count).rev().map(|r| (first + count - 1 - r, low + r)));
            }
            rows.sort();
            let want: Vec<_> = (0..tokens).map(|i| (i, cap - 1 - (pos + i) % cap)).collect();
            assert_eq!(rows, want, "{pos} {tokens} {cap}");
        }
    }

    /// Each pair of a held expert has a row of its own, of its slot's item, whose token is the pair's; and so each pair
    /// of an expert that the GPU streams, of the items after: the pairs of the others, and the rows past an item's
    /// pairs, none.
    #[test]
    fn the_pairs_of_experts_in_slots_are_items_of_32_of_a_slot() {
        let tokens = 20;
        let (mut held, mut streamed) = (vec![NONE; 128], vec![NONE; 128]);
        (held[3], held[7], held[100]) = (0, 1, 2);
        (streamed[50], streamed[60]) = (1, 0);
        // Expert 3 of every token, 7 of every other, 100 of none, the others 60; the rest not held.
        let mut ids = vec![];
        for t in 0..tokens as u32 {
            ids.extend([3, 7, 50, 51, 52, 53, 54, 55].map(|e| if e == 7 && t % 2 == 1 { 60 } else { e }));
            ids.rotate_right(t as usize % 3);
        }
        let (mut items, mut toks, mut rows) = (vec![0; 20], vec![0; 320], vec![NONE; 8 * tokens]);
        let places: [(u32, u32); EXPERTS] = std::array::from_fn(|e| match (held[e], streamed[e]) {
            (NONE, NONE) => (NONE, NONE),
            (NONE, slot) => (1, slot),
            (slot, _) => (0, slot),
        });
        let (picked, mut counts) = (picked(&ids), [0; 3]);
        let outs = (&mut items[..], &mut toks[..], &mut rows[..]);
        group(&ids, (&places, &picked), outs, &mut counts).unwrap();
        // 20 pairs of slot 0 and 10 of slot 1: an item each; and of the stream's, 10 of slot 0 and 20 of slot 1.
        let [count, more, none] = counts.map(|c| c as usize);
        assert_eq!((count, more, none), (2, 2, 0));
        assert_eq!(items[..8], [0, 3, 1, 7, 0, 60, 1, 50]);
        let mut seen = vec![false; 32 * (count + more)];
        for (p, &id) in ids.iter().enumerate() {
            let row = rows[p];
            let (slot, first, count) = match (held[id as usize], streamed[id as usize]) {
                (NONE, NONE) => {
                    assert_eq!(row, NONE);
                    continue;
                }
                (NONE, slot) => (slot, count, more),
                (slot, _) => (slot, 0, count),
            };
            let row = row as usize;
            assert!(!seen[row]);
            seen[row] = true;
            let r = row - 32 * first;
            let (y, i) = (first + r / 8 % count, r % 8 + 8 * (r / 8 / count));
            assert_eq!((items[2 * y], items[2 * y + 1]), (slot, id));
            assert!(i < 32);
            assert_eq!(toks[row], (p / USED) as u32);
        }
        for (row, seen) in seen.iter().enumerate() {
            assert_eq!(!seen, toks[row] == u32::MAX, "row {row}");
        }
        // No room for the items: an error.
        let outs = (&mut items[..2], &mut toks[..], &mut rows[..]);
        assert!(group(&ids, (&places, &picked), outs, &mut counts).is_err());
    }

    /// A sliding window's ring made again of another size has the window's positions before the sequence's end at the
    /// rows of the new ring that they go to, `cap - 1 - p % cap`, where either ring wraps, and nothing else; and the
    /// other windows', after it. It runs where a GPU is.
    #[test]
    fn a_ring_made_again_has_the_windows_positions_at_their_rows_in_the_new() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the ring is not made");
            return;
        };
        // What row `p` of window `k` holds, of K and of V: a number for each.
        let value = |k: usize, p: usize, v: usize| (1 + p + 100 * k + 1000 * v) as u16;
        let window = 5;
        for (old, cap, pos) in [(8, 12, 30usize), (12, 8, 30), (8, 12, 3), (12, 8, 11), (8, 12, 0), (8, 8, 21)] {
            let rings = |cap: usize, v: usize| {
                let mut rows = vec![0u16; 2 * cap * KV];
                for k in 0..2 {
                    for p in pos.saturating_sub(window)..pos {
                        let row = k * cap + cap - 1 - p % cap;
                        rows[row * KV..(row + 1) * KV].fill(value(k, p, v));
                    }
                }
                rows
            };
            let upload = |v| RefCell::new(cuda.upload(&rings(old, v)).unwrap());
            let at = vec![At::Window(0), At::Full(0), At::Window(old)];
            let mut kv =
                Kv { windows: [upload(0), upload(1)], fulls: vec![], rows: vec![old, 64, old], at, full: vec![1] };
            kv.rewindow(&cuda, cap, pos, window).unwrap();
            for (v, buffer) in kv.windows.iter().enumerate() {
                assert_eq!(buffer.borrow().read().unwrap(), rings(cap, v), "{old} rows to {cap} at {pos}");
            }
            assert_eq!(kv.rows, [cap, 64, cap]);
            assert!(matches!(kv.at[..], [At::Window(0), At::Full(0), At::Window(row)] if row == cap));
        }
    }
}
