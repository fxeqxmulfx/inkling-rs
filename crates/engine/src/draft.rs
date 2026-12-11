//! The drafter on the GPU: DSpark's, which `ik_model::draft` has in plain Rust, by the kernels of [`ik_gpu::draft`]
//! and the dense products of `gemv`. Its context, of each position the model has run, is each layer's key and value,
//! f16 in caches of its own, and the head's mix of the last; a block's guesses come of the layers' attention over it,
//! and of the head's steps, a token after another, each that of the greatest logit of the model's vocabulary head of
//! the tokens a guess may be.
//!
//! The calls at the GPU borrow the drafter's memory as they run, which only they reach: the GPU runs its calls in the
//! order they are written.

use std::cell::RefCell;
use std::rc::Rc;

use ik_model::reference::Mat;
use ik_model::{DraftHp, DraftWeights};
use kernite_cuda::{Buffer, Cuda, Grid, Memory as Reads, MemoryMut as Writes, Part};

use crate::step::{Kernels, MMA_ROWS, mma_warps, set_words};
use crate::weights::Sketch;
use crate::{Result, text};

/// Of Inkling-2's vocabulary, padded, a bit of each token, the `t % 8`th of byte `t / 8`: those of the 32768 the most
/// frequent in text of the model's, of each the sum of its shares of the tokens of each source. The sources: the
/// model's greedy answers to 250 prompts of many kinds and 12 languages, and code, its documentation and manual pages,
/// and, as a quarter as much, other languages' messages and manual pages. They are of almost all the tokens the model
/// writes: of its answers to other prompts, 9 of 10 at least.
const GUESSED: &[u8] = include_bytes!("guessed.bits");

/// The tokens that a drafter's guesses of a model of `vocab` tokens, `padded` with those of none, are: of Inkling-2's
/// vocabulary, those of [`GUESSED`]; of another, all.
pub fn guessed(vocab: usize, padded: usize) -> Vec<u32> {
    let all = (0..vocab as u32).collect();
    if padded != 8 * GUESSED.len() {
        return all;
    }
    let of = |t: &u32| GUESSED.get(*t as usize / 8).is_some_and(|b| b >> (t % 8) & 1 == 1);
    all.into_iter().filter(of).collect()
}

/// The values of a query or key head, which the drafter's kernels take: 128.
const DIM: usize = 128;

/// The query heads of a kv head, which `attend` takes: 3.
const GROUP: usize = 3;

/// The keys of the block's attention that a block of `attend` takes at most, of the chunks of a launch: some 64
/// chunks, which keep the partials small and the GPU's SMs busy.
const CHUNKS: usize = 64;

/// The most tokens of a piece of a commit: a step's tokens are committed in pieces of as many.
const PIECE: usize = 64;

/// The BF16 value nearest `x`, of ties the even, as its bits.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The words of `m`'s rows as BF16, two values each, the first in the low half.
fn words(m: &Mat) -> Vec<u32> {
    m.w.as_chunks::<2>().0.iter().map(|&[a, b]| u32::from(bf16(a)) | u32::from(bf16(b)) << 16).collect()
}

/// The BF16 matrix on the GPU of the rows of `parts` one after another, as words.
fn matrix(cuda: &Cuda, parts: &[&Mat]) -> Result<Buffer<u32>> {
    let cols = parts.first().map_or(0, |m| m.cols);
    if parts.iter().any(|m| m.cols != cols) {
        return Err("the parts of a matrix of rows of more than one length".into());
    }
    let w: Vec<u32> = parts.iter().flat_map(|m| words(m)).collect();
    cuda.upload(&w).map_err(text)
}

/// A drafter's layer on the GPU.
struct Layer {
    /// The projections of the block's rows normed, q's, k's and v's, `[nh + 2 kv][n]`; of their output, `[n][nh]`;
    /// and the SwiGLU's, gate's then up's, `[2 ff][n]`, and down's, `[n][ff]`.
    qkv: Buffer<u32>,
    wo: Buffer<u32>,
    gu: Buffer<u32>,
    down: Buffer<u32>,
    attn_norm: Buffer<f32>,
    ffn_norm: Buffer<f32>,
    q_norm: Buffer<f32>,
    k_norm: Buffer<f32>,
}

/// The drafter's weights on the GPU.
struct Weights {
    layers: Vec<Layer>,
    /// The projections of the layers' mixes to their keys and values, `[layers][2 kv][n]`; the norms of the mixes,
    /// the layers' and then the head's, `[layers + 1][n]`; and of the context's keys, `[layers][128]`.
    kv_ctx: Buffer<u32>,
    mix_norms: Buffer<f32>,
    k_ctx_norms: Buffer<f32>,
    /// The mixes' weights of the taps, `[layers + 1][targets]`.
    fuse: Buffer<f32>,
    /// The rows of a block after its token, `[block - 1][n]`, and the norm of its states.
    mask: Buffer<f32>,
    norm: Buffer<f32>,
    /// The head: the projection of its latent, `[n][rank]`, and its bias; the rows of the tokens, BF16 `[vocab]
    /// [rank]` as words; the recurrence, `[3 rank][4 n]`, each of its 4 inputs `n` columns, of the state and the row
    /// of the token `rank` of them and 0 after, and its bias.
    hidden_out: Buffer<u32>,
    hidden_out_b: Buffer<f32>,
    w1: Buffer<u32>,
    vocab: usize,
    /// The tokens a guess may be, `[count]`.
    tokens: Buffer<u32>,
    count: usize,
    rnn: Buffer<u32>,
    rnn_b: Buffer<f32>,
    /// Of value `i` of a head's first half, the turn of a position, `theta^(-2i / 128)`.
    inv: Buffer<f32>,
}

/// A layer's caches of keys and values, `[cap][kv][128]` f16, the row of position `p` `p % cap`.
struct Caches {
    k: Buffer<u16>,
    v: Buffer<u16>,
    cap: usize,
}

/// The drafter's memory on the GPU.
struct State {
    caches: Vec<Caches>,
    /// The block's rows, `[block][n]`; their projections, `[block][nh + 2 kv]`; their queries normed and turned,
    /// `[block][nh]`; the attention's partials, `[CHUNKS][kv][block][128]` each of the 3 heads of a kv head, and
    /// their most scores and sums, `[CHUNKS][kv][block][3]`; its output, `[block][nh]`; a product onto the rows,
    /// `[block][n]`; the SwiGLU's products, `[block][2 ff]`, and its output, `[block][ff]`; and the states, `[block]
    /// [n]`.
    x: Buffer<f32>,
    qkv: Buffer<f32>,
    q: Buffer<f32>,
    acc: [Buffer<f32>; 3],
    ms: Buffer<f32>,
    ls: Buffer<f32>,
    att: Buffer<f32>,
    o: Buffer<f32>,
    gu: Buffer<f32>,
    act: Buffer<f32>,
    states: Buffer<f32>,
    /// The head's: the input of its recurrence, `[4][n]`; its products, `[3 rank]`; its state and latent, `[rank]`;
    /// the latent's projection and the vocabulary head's input, `[n]`; and the logits.
    input: Buffer<f32>,
    raw: Buffer<f32>,
    state: Buffer<f32>,
    latent: Buffer<f32>,
    hout: Buffer<f32>,
    hidden: Buffer<f32>,
    logits: Buffer<f32>,
    /// The screen of the logits, where the head has a sketch: the input in two parts, `[n / 2]` words, and its scales
    /// and norm, `[4]`; each tile of 16 logits' bounds, `[tiles]` each; and which tiles the head makes, `[tiles]`. Of
    /// the first three, room for 8 tokens', as `screen` and `limit` take them, of which only the first is the input.
    xq: Buffer<u32>,
    xs: Buffer<f32>,
    lo: Buffer<f32>,
    hi: Buffer<f32>,
    keep: Buffer<u32>,
    /// The token of the block and its guesses, `[block]`, and how sure the drafter is of each guess, `[block]`, and
    /// of the guesses so far, `[1]`.
    picks: Buffer<u32>,
    sure: Buffer<f32>,
    so_far: Buffer<f32>,
    /// A piece of a commit: the mixes of its taps, `[layers + 1][PIECE][n]`, normed, and a row of zeros after; and the
    /// layers' keys and values of its mixes, `[PIECE][layers][2 kv]`.
    mixes: Buffer<f32>,
    normed: Buffer<f32>,
    kv_ctx: Buffer<f32>,
    /// The position of the first token of the last piece committed, whose head's mixes `normed` has, of how many.
    base: usize,
    pieced: usize,
}

/// The drafter on the GPU.
pub struct Drafter {
    pub hp: DraftHp,
    w: Rc<Weights>,
    s: Rc<RefCell<State>>,
}

/// A grid of a thread for each of `n` elements of each of `tokens`, in blocks of 256, the token along y.
fn each(n: usize, tokens: usize) -> Grid {
    Grid { blocks: [n.div_ceil(256) as u32, tokens as u32, 1], threads: [256, 1, 1], shared: 0 }
}

/// The product of tokens, as `gemv` makes it: `y = w x` of `tokens` along x, their inputs `tx` floats apart in `x` and
/// their products `ty` apart in `y`, of which no row past `ty` is written; of `products` along z, of `rows` rows each,
/// `zx` floats apart in `x` and `zg` in `g`. Of `P = 1`, each input is normed by its rms with `eps` and times `g`
/// first; of `P = 0`, `g` is not read. Of 3 tokens or more, of [`MMA_ROWS`] rows or more, it is `gemv_mma`'s, which
/// takes 8 tokens as fast as one; else `gemv`'s, of a block for each 2, 8 or 32 rows and token, which takes one in less
/// time. A token's products are then not those of it alone, bit for bit, as the model's are, nor need they be: what
/// the drafter guesses, the model checks.
#[allow(clippy::too_many_arguments)]
fn gemv<const P: usize>(
    k: &Kernels,
    w: &impl Reads<u32>,
    (rows, cols): (usize, usize),
    x: &impl Reads<f32>,
    (g, eps, zg): (&impl Reads<f32>, f32, usize),
    y: &mut impl Writes<f32>,
    (tokens, tx, ty): (usize, usize, usize),
    (products, zx): (usize, usize),
) -> Result<()> {
    let quads = (cols / 8) as u32;
    let xs = ((products - 1) * zx + (tokens - 1) * tx + cols) / 8;
    let r = match rows {
        8192.. => 32,
        4096.. => 8,
        _ => 2,
    };
    if !rows.is_multiple_of(r) || !cols.is_multiple_of(8) {
        return Err(format!("a product of {rows} rows of {cols}, which `gemv` does not take"));
    }
    let (zx, tx, xs, r32, ty) = ((zx / 8) as u32, (tx / 8) as u32, xs as u32, rows as u32, ty as u32);
    let (zg, gs, p, one) = ((zg / 8) as u32, (((products - 1) * zg + cols) / 8) as u32, products as u32, u32::MAX);
    let (d, n) = (&k.dense, tokens as u32);
    if tokens >= 3 && rows >= MMA_ROWS {
        let blocks = [rows.div_ceil(16), tokens.div_ceil(8), products].map(|n| n as u32);
        let grid = Grid { blocks, threads: [4, 8, mma_warps(cols) as u32], shared: 0 };
        return match mma_warps(cols) {
            8 => d.gemv_mma::<8, P, 0>(
                grid, w, x, x, g, y, r32, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n, w,
            ),
            _ => d.gemv_mma::<16, P, 0>(
                grid, w, x, x, g, y, r32, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n, w,
            ),
        }
        .map_err(text);
    }
    let threads = 32 * cols.div_ceil(256).clamp(1, 16);
    let grid = Grid {
        blocks: [tokens as u32, (rows / r) as u32, products as u32],
        threads: [threads as u32, 1, 1],
        shared: 0,
    };
    match r {
        32 => d.gemv::<32, P>(grid, w, x, x, g, y, r32, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
        8 => d.gemv::<8, P>(grid, w, x, x, g, y, r32, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
        _ => d.gemv::<2, P>(grid, w, x, x, g, y, r32, quads, eps, zx, 0, xs, 0, p, one, one, zg, gs, tx, 0, ty, n),
    }
    .map_err(text)
}

/// Rows `range` of `b`, or an error that names them.
fn part<T: kernite_cuda::Plain>(b: &Buffer<T>, range: std::ops::Range<usize>) -> Result<Part<&Buffer<T>>> {
    let len = b.len();
    b.part(range.clone()).ok_or_else(|| format!("elements {range:?} of a buffer of {len}"))
}

/// Rows `range` of `b` to write, or an error that names them.
fn part_mut<T: kernite_cuda::Plain>(b: &mut Buffer<T>, range: std::ops::Range<usize>) -> Result<Part<&mut Buffer<T>>> {
    let len = b.len();
    b.part_mut(range.clone()).ok_or_else(|| format!("elements {range:?} of a buffer of {len}"))
}

/// The rows of `count` positions from `pos` on of a ring of `cap` rows, as runs that do not wrap: each its first
/// position's offset from `pos`, its first row and how many.
fn runs(pos: usize, count: usize, cap: usize) -> Vec<(usize, usize, usize)> {
    let row = pos % cap;
    let first = count.min(cap - row);
    let mut runs = vec![(0, row, first)];
    if count > first {
        runs.push((first, 0, count - first));
    }
    runs
}

impl Drafter {
    /// The drafter of `hp` and `dw` on the GPU of `cuda`, for sequences of `ctx` tokens at most, whose guesses are of
    /// `tokens`, those of the most likely in the model's text, which the fewer, the faster the guesses.
    pub fn new(cuda: &Cuda, hp: &DraftHp, dw: &DraftWeights, ctx: usize, tokens: &[u32]) -> Result<Drafter> {
        let (n, nh, kv, ff, rank, b) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.n_ff, hp.rank, hp.block);
        if hp.head_dim != DIM || hp.n_head != GROUP * hp.n_head_kv || !n.is_multiple_of(8) || rank % 16 != 0 || rank > n
        {
            return Err(format!("a drafter of a shape that the GPU's kernels do not take: {hp:?}"));
        }
        if tokens.is_empty() {
            return Err("a drafter of no tokens to guess".into());
        }
        let up = |x: &[f32]| cuda.upload(x).map_err(text);
        let layers = dw
            .layers
            .iter()
            .map(|l| {
                Ok(Layer {
                    qkv: matrix(cuda, &[&l.wq, &l.wk, &l.wv])?,
                    wo: matrix(cuda, &[&l.wo])?,
                    gu: matrix(cuda, &[&l.gate, &l.up])?,
                    down: matrix(cuda, &[&l.down])?,
                    attn_norm: up(&l.attn_norm)?,
                    ffn_norm: up(&l.ffn_norm)?,
                    q_norm: up(&l.q_norm)?,
                    k_norm: up(&l.k_norm)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ctx_parts: Vec<&Mat> = dw.layers.iter().flat_map(|l| [&l.wk_ctx, &l.wv_ctx]).collect();
        let mut mix_norms: Vec<f32> = dw.layers.iter().flat_map(|l| l.mix_norm.clone()).collect();
        mix_norms.extend(&dw.markov_norm);
        let k_ctx_norms: Vec<f32> = dw.layers.iter().flat_map(|l| l.k_ctx_norm.clone()).collect();
        let fuse: Vec<f32> = dw.fuse.iter().flatten().copied().collect();
        let mask: Vec<f32> = (1..b).flat_map(|_| dw.mask.clone()).collect();
        // The recurrence's columns of each input `n` apart.
        let mut rnn = vec![0.0; 3 * rank * 4 * n];
        for (r, row) in dw.rnn.w.chunks_exact(dw.rnn.cols).enumerate() {
            let to = &mut rnn[r * 4 * n..(r + 1) * 4 * n];
            to[..rank].copy_from_slice(&row[..rank]);
            to[n..n + rank].copy_from_slice(&row[rank..2 * rank]);
            to[2 * n..4 * n].copy_from_slice(&row[2 * rank..]);
        }
        let inv: Vec<f32> =
            (0..DIM / 2).map(|i| f64::from(hp.theta).powf(-2.0 * i as f64 / DIM as f64) as f32).collect();
        let w = Weights {
            layers,
            kv_ctx: matrix(cuda, &ctx_parts)?,
            mix_norms: up(&mix_norms)?,
            k_ctx_norms: up(&k_ctx_norms)?,
            fuse: up(&fuse)?,
            mask: up(&mask)?,
            norm: up(&dw.norm)?,
            hidden_out: matrix(cuda, &[&dw.hidden_out])?,
            hidden_out_b: up(&dw.hidden_out_b)?,
            w1: cuda.upload(&words(&dw.w1)).map_err(text)?,
            vocab: dw.w1.rows,
            tokens: cuda.upload(tokens).map_err(text)?,
            count: tokens.len(),
            rnn: matrix(cuda, &[&Mat::new(3 * rank, 4 * n, rnn)])?,
            rnn_b: up(&dw.rnn_b)?,
            inv: up(&inv)?,
        };
        let f = |len: usize| cuda.alloc::<f32>(len.max(1)).map_err(text);
        let caches = hp
            .local
            .iter()
            .map(|&local| {
                let cap = if local { hp.window + b } else { ctx + b };
                Ok(Caches {
                    k: cuda.alloc::<u16>(cap * kv).map_err(text)?,
                    v: cuda.alloc::<u16>(cap * kv).map_err(text)?,
                    cap,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (layers, kvh) = (hp.local.len(), hp.n_head_kv);
        let s = State {
            caches,
            x: f(b * n)?,
            qkv: f(b * (nh + 2 * kv))?,
            q: f(b * nh)?,
            acc: [f(CHUNKS * kvh * b * DIM)?, f(CHUNKS * kvh * b * DIM)?, f(CHUNKS * kvh * b * DIM)?],
            ms: f(CHUNKS * kvh * b * GROUP)?,
            ls: f(CHUNKS * kvh * b * GROUP)?,
            att: f(b * nh)?,
            o: f(b * n)?,
            gu: f(b * 2 * ff)?,
            act: f(b * ff)?,
            states: f(b * n)?,
            input: f(4 * n)?,
            raw: f(3 * rank)?,
            state: f(rank)?,
            latent: f(rank)?,
            hout: f(n)?,
            hidden: f(n)?,
            logits: f(tokens.len().next_multiple_of(4))?,
            xq: cuda.alloc::<u32>(8 * n / 2).map_err(text)?,
            xs: f(8 * 4)?,
            lo: f(8 * tokens.len().div_ceil(16))?,
            hi: f(8 * tokens.len().div_ceil(16))?,
            keep: cuda.alloc::<u32>(tokens.len().div_ceil(16)).map_err(text)?,
            picks: cuda.alloc::<u32>(b).map_err(text)?,
            sure: f(b)?,
            so_far: f(1)?,
            mixes: f((layers + 1) * PIECE * n)?,
            normed: f(((layers + 1) * PIECE + 1) * n)?,
            kv_ctx: f(PIECE * layers * 2 * kv)?,
            base: 0,
            pieced: 0,
        };
        Ok(Drafter { hp: hp.clone(), w: Rc::new(w), s: Rc::new(RefCell::new(s)) })
    }

    /// Commits the first `t` tokens of a step's at positions `pos..`, of the taps of the model's runs of them, `taps`
    /// `[targets][stride][n]`: the launches of a call at the GPU of a graph's.
    pub fn commit(
        &self,
        k: &Kernels,
        taps: &Part<&Buffer<f32>>,
        pos: usize,
        (t, stride): (usize, usize),
    ) -> Result<()> {
        let (hp, w) = (&self.hp, &*self.w);
        let mut s = self.s.borrow_mut();
        let s = &mut *s;
        let (n, kv, layers, targets) = (hp.n_embd, hp.kv_dim(), hp.local.len(), hp.targets.len());
        let (kvh, eps, mixes, (n32, kv2)) = (hp.n_head_kv, hp.eps, layers + 1, (n as u32, 2 * kv));
        if t > stride || taps.len() < targets * stride * n {
            return Err(format!("taps of {} floats, of {t} tokens of {stride}", taps.len()));
        }
        for first in (0..t).step_by(PIECE) {
            let count = PIECE.min(t - first);
            // The mixes of the piece's taps, normed, each its own: the layers' and the head's.
            let grid =
                Grid { blocks: [n.div_ceil(256) as u32, count as u32, mixes as u32], threads: [256, 1, 1], shared: 0 };
            let at = first * n..(targets - 1) * stride * n + (first + count) * n;
            let taps = taps.part(at.clone()).ok_or_else(|| format!("taps {at:?} of {}", taps.len()))?;
            let (c32, t32) = (count as u32, stride as u32);
            let out = &mut part_mut(&mut s.mixes, 0..mixes * count * n)?;
            k.draft.fuse(grid, &taps, &w.fuse, out, n32, c32, t32, targets as u32).map_err(text)?;
            for z in 0..mixes {
                let grid = Grid { blocks: [1, 1, count as u32], threads: [1024, 1, 1], shared: 0 };
                let at = z * count * n..(z + 1) * count * n;
                let (x, g) = (part(&s.mixes, at.clone())?, part(&w.mix_norms, z * n..(z + 1) * n)?);
                k.vector.rms_norm(grid, &x, &g, &mut part_mut(&mut s.normed, at)?, n32, c32, n32, eps).map_err(text)?;
            }
            // Each layer's keys and values of its mix, into its caches at the positions' rows.
            for (l, c) in s.caches.iter_mut().enumerate() {
                let x = part(&s.normed, l * count * n..(l + 1) * count * n)?;
                let wl = part(&w.kv_ctx, l * kv2 * n / 2..(l + 1) * kv2 * n / 2)?;
                let y = &mut part_mut(&mut s.kv_ctx, 0..count * kv2)?;
                match count {
                    ..=8 => gemv::<0>(k, &wl, (kv2, n), &x, (&x, 0.0, 0), y, (count, n, kv2), (1, 0))?,
                    _ => {
                        let grid = Grid {
                            blocks: [kv2.div_ceil(64) as u32, count.div_ceil(32) as u32, 1],
                            threads: [4, 8, 1],
                            shared: 0,
                        };
                        k.prefill.gemm(grid, &wl, &x, y, (kv2 / 4) as u32, (n / 2) as u32, c32).map_err(text)?;
                    }
                }
                // Of more positions than its ring's rows, the last of them.
                let kn = part(&w.k_ctx_norms, l * DIM..(l + 1) * DIM)?;
                let skip = count.saturating_sub(c.cap);
                for (off, row, cnt) in runs(pos + first + skip, count - skip, c.cap) {
                    let off = skip + off;
                    let x = part(&s.kv_ctx, off * kv2..count * kv2)?;
                    let grid = Grid { blocks: [kvh as u32, cnt as u32, 1], threads: [DIM as u32, 1, 1], shared: 0 };
                    let (p32, kvh32) = ((pos + first + off) as u32, kvh as u32);
                    let q = &mut part_mut(&mut s.q, 0..DIM)?;
                    for kind in 1..3u32 {
                        let at = (kind - 1) * kvh32;
                        k.draft
                            .rows(
                                grid, &x, &kn, &kn, &w.inv, q, &mut c.k, &mut c.v, kv2 as u32, cnt as u32, kind, at, 0,
                                kvh32, p32, row as u32, eps,
                            )
                            .map_err(text)?;
                    }
                }
            }
            s.base = pos + first;
            s.pieced = count;
        }
        Ok(())
    }

    /// Guesses `guesses` tokens after `anchor`, the token at position `pos` after those committed, whose embedding
    /// is `embedded` `[n]`, into `out`: each the token of the greatest logit of the vocabulary head `head`, BF16
    /// `[head_rows][n]` as words, of those of its tokens, a token past the rows of none; and how sure the drafter is of
    /// each, its probability by the softmax of the logits, into `sure`, those after the first after which the product
    /// of how sure it is of them is below `least` as they are, of logits that none wants: the head does not make them.
    /// The model's first state of a token is its embedding normed, by `tok_norm` and `eps`. The launches of a call at
    /// the GPU of a graph's.
    ///
    /// Where `screen` has a sketch of the head's rows of the drafter's tokens, in their order, each token below
    /// `head_rows`, and the soft cap of the model's logits, the head makes only the logits of the tiles of 16 whose
    /// bounds, as `screen` and `limit` give them, leave room for the greatest; of the others it takes the sketch's
    /// products, which are below the greatest: the guess is the same, and how sure the drafter is of it near.
    #[allow(clippy::too_many_arguments)]
    pub fn guess(
        &self,
        k: &Kernels,
        cuda: &Cuda,
        (tok_norm, eps): (&impl Reads<f32>, f32),
        embedded: &impl Reads<f32>,
        (head, head_rows, screen): (&impl Reads<u32>, usize, Option<(&Sketch, f32)>),
        anchor: u32,
        (out, sure, least): (&mut impl Writes<u32>, &mut impl Writes<f32>, f32),
        pos: usize,
        guesses: usize,
    ) -> Result<()> {
        let (hp, w) = (&self.hp, &*self.w);
        let mut s = self.s.borrow_mut();
        let s = &mut *s;
        let (n, nh, kv, ff, rank, b) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.n_ff, hp.rank, hp.block);
        let (kvh, heps, n32, b32) = (hp.n_head_kv, hp.eps, n as u32, b as u32);
        let qkv = nh + 2 * kv;
        if guesses == 0 || guesses >= b {
            return Err(format!("{guesses} guesses of a block of {b}"));
        }
        set_words(k, &mut part_mut(&mut s.picks, 0..1)?, 1, &[[0, anchor]]).map_err(text)?;
        // The block's rows: the token's first state, and the mask.
        let one = Grid { blocks: [1, 1, 1], threads: [1024, 1, 1], shared: 0 };
        k.vector.rms_norm(one, embedded, tok_norm, &mut part_mut(&mut s.x, 0..n)?, n32, 1, n32, eps).map_err(text)?;
        cuda.copy(&mut part_mut(&mut s.x, n..b * n)?, &w.mask).map_err(text)?;
        for (l, (lw, c)) in w.layers.iter().zip(&mut s.caches).enumerate() {
            // q, k and v of the rows normed; q and k normed by head and turned, k and v into the caches.
            gemv::<1>(k, &lw.qkv, (qkv, n), &s.x, (&lw.attn_norm, heps, 0), &mut s.qkv, (b, n, qkv), (1, 0))?;
            for (off, row, cnt) in runs(pos, b, c.cap) {
                let x = part(&s.qkv, off * qkv..b * qkv)?;
                let q = &mut part_mut(&mut s.q, off * nh..b * nh)?;
                let (heads, kvh32, p32) = ((nh / DIM) as u32, kvh as u32, (pos + off) as u32);
                for (kind, at, count) in [(0, 0, heads), (1, heads, kvh32), (2, heads + kvh32, kvh32)] {
                    let grid = Grid { blocks: [count, cnt as u32, 1], threads: [DIM as u32, 1, 1], shared: 0 };
                    k.draft
                        .rows(
                            grid, &x, &lw.q_norm, &lw.k_norm, &w.inv, q, &mut c.k, &mut c.v, qkv as u32, cnt as u32,
                            kind, at, heads, kvh32, p32, row as u32, heps,
                        )
                        .map_err(text)?;
                }
            }
            // The attention of the rows over the context's keys before them, of the window on a local layer, and
            // the block's; of the rows its ring holds on another.
            let from = if hp.local[l] { pos.saturating_sub(hp.window) } else { (pos + b).saturating_sub(c.cap) };
            let count = pos + b - from;
            let per = count.div_ceil(CHUNKS).next_multiple_of(32);
            let mut chunks = 0;
            for (_, row, cnt) in runs(from, count, c.cap) {
                let grid = Grid { blocks: [kvh as u32, cnt.div_ceil(per) as u32, 1], threads: [32, b32, 1], shared: 0 };
                let [a0, a1, a2] = &mut s.acc;
                let scale = 1.0 / (DIM as f32).sqrt();
                k.draft
                    .attend(
                        grid, &s.q, &c.k, &c.v, a0, a1, a2, &mut s.ms, &mut s.ls, kvh as u32, b32, row as u32,
                        cnt as u32, per as u32, chunks, scale,
                    )
                    .map_err(text)?;
                chunks += cnt.div_ceil(per) as u32;
            }
            let grid = Grid { blocks: [kvh as u32, b32, GROUP as u32], threads: [DIM as u32, 1, 1], shared: 0 };
            let [a0, a1, a2] = &s.acc;
            k.draft.merge(grid, a0, a1, a2, &s.ms, &s.ls, &mut s.att, kvh as u32, b32, chunks).map_err(text)?;
            gemv::<0>(k, &lw.wo, (n, nh), &s.att, (&s.att, 0.0, 0), &mut s.o, (b, nh, n), (1, 0))?;
            k.draft.add(each(b * n, 1), &mut s.x, &s.o, (b * n) as u32).map_err(text)?;
            // The SwiGLU of the rows normed.
            gemv::<1>(k, &lw.gu, (2 * ff, n), &s.x, (&lw.ffn_norm, heps, 0), &mut s.gu, (b, n, 2 * ff), (1, 0))?;
            k.draft.swiglu(each(ff, b), &s.gu, &mut s.act, ff as u32, b32).map_err(text)?;
            gemv::<0>(k, &lw.down, (n, ff), &s.act, (&s.act, 0.0, 0), &mut s.o, (b, ff, n), (1, 0))?;
            k.draft.add(each(b * n, 1), &mut s.x, &s.o, (b * n) as u32).map_err(text)?;
        }
        let grid = Grid { blocks: [1, 1, b32], threads: [1024, 1, 1], shared: 0 };
        k.vector.rms_norm(grid, &s.x, &w.norm, &mut s.states, n32, b32, n32, heps).map_err(text)?;
        // The head, a guess after another, of the mix of the last position committed.
        s.state.zero().map_err(text)?;
        // Of a position that the last piece committed does not hold, as after the sequence went back, and of none, 0.
        let mix = match pos.checked_sub(1) {
            Some(last) if last >= s.base && last - s.base < s.pieced => (hp.local.len() * s.pieced + last - s.base) * n,
            _ => {
                let at = (hp.local.len() + 1) * PIECE * n;
                part_mut(&mut s.normed, at..at + n)?.write(&vec![0.0; n]).map_err(text)?;
                at
            }
        };
        let (rank32, half) = (rank as u32, (rank / 2) as u32);
        for guess in 1..=guesses {
            let grid = Grid { blocks: [n.div_ceil(256) as u32, 4, 1], threads: [256, 1, 1], shared: 0 };
            let (g32, vocab) = (guess as u32, w.vocab as u32);
            let mix = part(&s.normed, mix..mix + n)?;
            k.draft
                .markov_in(grid, &s.state, &w.w1, &s.picks, &s.states, &mix, &mut s.input, g32, vocab, half, n32)
                .map_err(text)?;
            gemv::<0>(
                k,
                &w.rnn,
                (3 * rank, 4 * n),
                &s.input,
                (&s.input, 0.0, 0),
                &mut s.raw,
                (1, 0, 3 * rank),
                (1, 0),
            )?;
            k.draft.markov(each(rank, 1), &s.raw, &w.rnn_b, &mut s.state, &mut s.latent, rank32).map_err(text)?;
            gemv::<0>(k, &w.hidden_out, (n, rank), &s.latent, (&s.latent, 0.0, 0), &mut s.hout, (1, 0, n), (1, 0))?;
            k.draft.hidden(each(n, 1), &s.states, &s.hout, &w.hidden_out_b, &mut s.hidden, g32, n32).map_err(text)?;
            let (count, rows, quads) = (w.count as u32, head_rows as u32, (n / 8) as u32);
            let grid = Grid { blocks: [w.count.div_ceil(8) as u32, 1, 1], threads: [32, 8, 1], shared: 0 };
            // Of the first guess, whatever the drafter's last guesses left.
            let least = if guess == 1 { f32::NEG_INFINITY } else { least };
            let mut tiles = 0;
            if let Some((sketch, cap)) = screen {
                tiles = w.count.div_ceil(16) as u32;
                let one = Grid { blocks: [1, 1, 1], threads: [quads.next_multiple_of(32), 1, 1], shared: 0 };
                k.dense.sketch_input(one, &s.hidden, &s.hidden, &mut s.xq, &mut s.xs, quads, 0.0, 0).map_err(text)?;
                let block = Grid { blocks: [tiles, 1, 1], threads: [4, 8, 9], shared: 0 };
                let (codes, supers) = (&sketch.codes, (n / 128) as u32);
                let bounds = (&mut s.lo, &mut s.hi);
                k.dense
                    .screen::<1>(
                        block,
                        codes,
                        &sketch.s,
                        &sketch.e,
                        &s.xq,
                        &s.xs,
                        bounds.0,
                        bounds.1,
                        count,
                        count,
                        supers,
                        supers / 9,
                        tiles,
                        1,
                        &mut s.logits,
                        &s.so_far,
                        least,
                    )
                    .map_err(text)?;
                let one = Grid { blocks: [1, 1, 1], threads: [1024, 1, 1], shared: 0 };
                k.vector.limit(one, &s.lo, &s.hi, &s.xs, &mut s.keep, tiles, 1, cap).map_err(text)?;
            }
            let logits = &mut s.logits;
            k.draft
                .head(grid, head, &w.tokens, &s.hidden, logits, &s.so_far, least, count, rows, quads, &s.keep, tiles)
                .map_err(text)?;
            let best = &mut part_mut(&mut s.picks, guess..guess + 1)?;
            k.vector.argmax(one, &s.logits, w.count.div_ceil(4) as u32, count, best).map_err(text)?;
            let quads = w.count.div_ceil(4) as u32;
            k.draft.sure(one, &s.logits, &s.picks, &mut s.sure, &mut s.so_far, quads, count, g32).map_err(text)?;
            let single = Grid { blocks: [1, 1, 1], threads: [1, 1, 1], shared: 0 };
            k.draft.pick(single, &w.tokens, &mut s.picks, count, g32).map_err(text)?;
        }
        cuda.copy(out, &part(&s.picks, 1..1 + guesses)?).map_err(text)?;
        cuda.copy(sure, &part(&s.sure, 1..1 + guesses)?).map_err(text)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ik_model::reference::{Mat, Numbers, rms_norm};
    use ik_model::{Draft, DraftHp, DraftWeights};
    use kernite_cuda::{Cuda, Grid};

    use super::{Drafter, Sketch, bf16};
    use crate::step::Kernels;

    /// A drafter of the GPU's kernels' heads at small sizes: 2 kv heads of 3 queries each, of 128 values.
    fn hp() -> DraftHp {
        DraftHp {
            n_embd: 256,
            n_head: 6,
            n_head_kv: 2,
            head_dim: 128,
            n_ff: 512,
            eps: 1e-6,
            theta: 10000.0,
            local: vec![true, false, true],
            window: 6,
            block: 8,
            rank: 32,
            targets: vec![1, 2, 3, 4],
        }
    }

    /// `m`'s values made BF16 values, as the GPU has them.
    fn round(m: &mut Mat) {
        m.w.iter_mut().for_each(|x| *x = f32::from_bits(u32::from(bf16(*x)) << 16));
    }

    /// Of Inkling-2's vocabulary, the guesses are of the table's tokens, those below its size unpadded, in order; of
    /// another, of all its tokens.
    #[test]
    fn the_guesses_are_of_the_tables_tokens() {
        let tokens = super::guessed(200058, 201024);
        assert!(tokens.len() > 32000 && tokens.len() <= 32768, "{} tokens", tokens.len());
        assert!(tokens.is_sorted() && tokens.iter().all(|&t| t < 200058));
        assert_eq!(super::guessed(50, 64), (0..50).collect::<Vec<u32>>());
    }

    /// The GPU's guesses of a context committed in pieces and as a step's tokens, of a ring that wraps, are the
    /// reference's: each the token whose logit the reference gives is the greatest, but for what the caches' halves
    /// change. It runs where a GPU is.
    #[test]
    fn the_gpus_guesses_are_the_references() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the drafter is not run");
            return;
        };
        let (hp, vocab) = (hp(), 1024);
        let mut dw = DraftWeights::random(&hp, vocab, 5);
        for l in &mut dw.layers {
            for m in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wk_ctx, &mut l.wv_ctx, &mut l.wo] {
                round(m);
            }
            for m in [&mut l.gate, &mut l.up, &mut l.down] {
                round(m);
            }
        }
        for m in [&mut dw.hidden_out, &mut dw.w1, &mut dw.rnn] {
            round(m);
        }
        let n = hp.n_embd;
        let mut r = Numbers::new(9);
        let mut head = Mat::new(vocab, n, r.floats(vocab * n, 1.0 / (n as f32).sqrt()));
        round(&mut head);
        let (embedded, tok_norm) = (r.floats(n, 1.0), r.floats(n, 0.25).iter().map(|x| 1.0 + x).collect::<Vec<_>>());
        let k = Kernels::load(&cuda).unwrap();
        // Guesses of two tokens of each three, and of one past the head's rows, which none is.
        let tokens: Vec<u32> = (0..vocab as u32).filter(|t| t % 3 != 1).chain([vocab as u32]).collect();
        let gpu = Drafter::new(&cuda, &hp, &dw, 256, &tokens).unwrap();
        let mut reference = Draft::new(hp.clone(), &dw);
        let targets = hp.targets.len();
        // A prompt's 70 positions in a step, then a step of 3.
        let mut pos = 0;
        for t in [70, 3] {
            let taps = r.floats(targets * t * n, 1.0);
            for i in 0..t {
                let tap: Vec<&[f32]> = (0..targets).map(|j| &taps[(j * t + i) * n..(j * t + i + 1) * n]).collect();
                reference.commit(pos + i, &tap).unwrap();
            }
            let buf = cuda.upload(&taps).unwrap();
            gpu.commit(&k, &buf.part(..).unwrap(), pos, (t, t)).unwrap();
            pos += t;
        }
        let (words, token, guesses) = (super::words(&head), 17u32, 7);
        let head_gpu = cuda.upload(&words).unwrap();
        let (mut out, mut sures) = (cuda.alloc::<u32>(guesses).unwrap(), cuda.alloc::<f32>(guesses).unwrap());
        let e = cuda.upload(&embedded).unwrap();
        let norm = cuda.upload(&tok_norm).unwrap();
        let mut guess = |least| {
            let outs = (&mut out, &mut sures, least);
            gpu.guess(&k, &cuda, (&norm, 1e-6), &e, (&head_gpu, vocab, None), token, outs, pos, guesses).unwrap();
            (out.read().unwrap(), sures.read().unwrap())
        };
        let (picks, sure) = guess(0.0);
        // Where the product of how sure the drafter is of the guesses is below the least wanted from the first on, the
        // head makes no logits after the first's: each guess after it is the first again, of the first's logits.
        let (first, first_sure) = guess(2.0);
        assert_eq!((first, first_sure), (vec![picks[0]; guesses], vec![sure[0]; guesses]));
        let x = rms_norm(&embedded, Some(&tok_norm), 1e-6);
        let (want, logits) =
            reference.guesses(pos, &x, token, &head, &tokens[..tokens.len() - 1], Some(&picks)).unwrap();
        for (g, (l, &pick)) in logits.iter().zip(&picks).enumerate() {
            assert!(pick % 3 != 1 && (pick as usize) < vocab, "guess {g}: {pick}, not of the tokens");
            let most = tokens.iter().filter_map(|&t| l.get(t as usize)).copied().fold(f32::NEG_INFINITY, f32::max);
            let spread = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
            assert!(
                l[pick as usize] >= most - 0.01 * spread,
                "guess {g}: the GPU's {pick} of logit {}, the reference's {} of {most}; picks {picks:?}, {want:?}",
                l[pick as usize],
                want[g]
            );
            // How sure the drafter is of it: its probability by the softmax of the logits of the head's tokens.
            let of = |&t: &u32| l.get(t as usize).map(|x| f64::from(x - l[pick as usize]).exp());
            let p = 1.0 / tokens.iter().filter_map(of).sum::<f64>();
            assert!((f64::from(sure[g]) - p).abs() <= 0.02 * p, "guess {g}: sure {}, the reference's {p}", sure[g]);
        }
        eprintln!("picks {picks:?}, the reference's {want:?}");
    }

    /// The head screened by a sketch of its rows of the drafter's tokens makes the logits of the tiles the screen
    /// keeps as the whole head does, bit for bit, and of the others the sketch's, each below the greatest: the guess
    /// is the same. Where the drafter is not sure enough, neither writes any logit. It runs where a GPU is.
    #[test]
    fn the_screened_head_guesses_as_the_whole() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the head is not screened");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (vocab, n, cap) = (4096, crate::weights::SKETCH_STEP, 30.0f32);
        let mut r = Numbers::new(11);
        let mut head = Mat::new(vocab, n, r.floats(vocab * n, 0.05));
        round(&mut head);
        // Two rows alike, of tokens 3000 and 3002, both guesses.
        let row = head.w[3000 * n..3001 * n].to_vec();
        head.w[3002 * n..3003 * n].copy_from_slice(&row);
        let tokens: Vec<u32> = (0..vocab as u32).filter(|t| t % 3 != 1).collect();
        let (count, quads) = (tokens.len(), n / 8);
        let tiles = count.div_ceil(16);
        let picked: Vec<f32> =
            tokens.iter().flat_map(|&t| &head.w[t as usize * n..(t as usize + 1) * n]).copied().collect();
        let picked = Mat::new(count, n, picked);
        let rows = crate::weights::Dense {
            w: cuda.upload(&super::words(&picked)).unwrap(),
            rows: count,
            k: n,
            parts: std::iter::once(0..count).collect(),
        };
        let sketch = Sketch::of(&cuda, &k.dense, &rows).unwrap();
        let (head_gpu, tokens_gpu) = (cuda.upload(&super::words(&head)).unwrap(), cuda.upload(&tokens).unwrap());
        let (mut xq, mut xs) = (cuda.alloc::<u32>(8 * n / 2).unwrap(), cuda.alloc::<f32>(8 * 4).unwrap());
        let (mut lo, mut hi, mut keep) = (
            cuda.alloc::<f32>(8 * tiles).unwrap(),
            cuda.alloc::<f32>(8 * tiles).unwrap(),
            cuda.alloc::<u32>(tiles).unwrap(),
        );
        let (c32, q32, t32, v32) = (count as u32, quads as u32, tiles as u32, vocab as u32);
        let heads = Grid { blocks: [count.div_ceil(8) as u32, 1, 1], threads: [32, 8, 1], shared: 0 };
        let first = |y: &[f32]| (0..count).fold(0, |b, i| if y[i] > y[b] { i } else { b });
        for (case, sure) in [(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (0, 0.25)] {
            // A random input, one near a row's, one near both alike's, and 0s, each as a drafter's state is, not normed.
            let x: Vec<f32> = match case {
                0 => r.floats(n, 3.0),
                1 => head.w[701 * n..702 * n].iter().zip(r.floats(n, 0.5)).map(|(w, e)| 40.0 * w + e).collect(),
                2 => row.iter().map(|w| 60.0 * w).collect(),
                _ => vec![0.0; n],
            };
            let (x, so_far) = (cuda.upload(&x).unwrap(), cuda.upload(&[sure]).unwrap());
            let (mut whole, mut y) =
                (cuda.upload(&vec![-7.0f32; count]).unwrap(), cuda.upload(&vec![-7.0f32; count]).unwrap());
            k.draft.head(heads, &head_gpu, &tokens_gpu, &x, &mut whole, &so_far, 0.5, c32, v32, q32, &keep, 0).unwrap();
            let one = Grid { blocks: [1, 1, 1], threads: [q32.next_multiple_of(32), 1, 1], shared: 0 };
            k.dense.sketch_input(one, &x, &x, &mut xq, &mut xs, q32, 0.0, 0).unwrap();
            let block = Grid { blocks: [t32, 1, 1], threads: [4, 8, 9], shared: 0 };
            let supers = (n / 128) as u32;
            let sk = (&sketch.codes, &sketch.s, &sketch.e);
            k.dense
                .screen::<1>(
                    block,
                    sk.0,
                    sk.1,
                    sk.2,
                    &xq,
                    &xs,
                    &mut lo,
                    &mut hi,
                    c32,
                    c32,
                    supers,
                    supers / 9,
                    t32,
                    1,
                    &mut y,
                    &so_far,
                    0.5,
                )
                .unwrap();
            let one = Grid { blocks: [1, 1, 1], threads: [1024, 1, 1], shared: 0 };
            if sure >= 0.5 {
                k.vector.limit(one, &lo, &hi, &xs, &mut keep, t32, 1, cap).unwrap();
            }
            k.draft.head(heads, &head_gpu, &tokens_gpu, &x, &mut y, &so_far, 0.5, c32, v32, q32, &keep, t32).unwrap();
            let (whole, y, kept) = (whole.read().unwrap(), y.read().unwrap(), keep.read().unwrap());
            if sure < 0.5 {
                assert!(whole.iter().chain(&y).all(|&v| v == -7.0), "logits of a drafter not sure enough");
                continue;
            }
            let most = whole[first(&whole)];
            for i in 0..count {
                match kept[i / 16] {
                    0 => assert!(y[i] < most, "case {case}, logit {i}: {} of a tile left, of {most}", y[i]),
                    _ => assert_eq!(y[i].to_bits(), whole[i].to_bits(), "case {case}, logit {i}"),
                }
            }
            assert_eq!(first(&y), first(&whole), "case {case}");
            // How sure the drafter is of the guess, by the softmax of the logits: of the screen's, near the whole's.
            let sure = |y: &[f32]| 1.0 / y.iter().map(|&v| f64::from(v - most).exp()).sum::<f64>();
            let (near, exact) = (sure(&y), sure(&whole));
            assert!((near - exact).abs() <= 1e-2 * exact, "case {case}: sure {near}, of the whole head {exact}");
            let left = kept.iter().filter(|&&k| k == 0).count();
            eprintln!(
                "case {case}: {left} of {tiles} tiles left, the guess {}, sure {near} for {exact}",
                tokens[first(&y)]
            );
        }
    }
}
