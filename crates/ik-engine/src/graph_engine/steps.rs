//! The calls of the graph: what a place does of each layer visit, given the memory that it reads and writes.
//!
//! The channels of a token's vectors are in halves at the two places, and a thread of a place has the same of them in
//! each call, so that it finds them in its own cache. What a call needs of all channels, a norm or the score of a mix, is
//! a sum over them: each place makes its part, and both read the two. A vector that a matrix takes whole is gathered at
//! each place that has rows of the matrix.

use std::ops::{Deref, Range};

use kernite_cpu::{Grid, Items, Rows, launch, launch_parts};

use super::gpu::Share;
use super::math::{self, CTRL, CTRL_BLOCK, GATES, To};
use super::place::{Looped, Product, Ring, Sums, at_columns, by_channels, products, summed};
use super::weights::{Experts, LayerW, LoopW, Weights};
use super::{ATT_BATCH, Dims, KC, SEG};
use crate::cpu_attn::{DIM, HEADS, KV_HEADS, N_REL, Partial, ROW, Scored, rows_scored};
use crate::cpu_batch::dot_rows;
use crate::cpu_engine::finish_head;
use crate::cpu_math::Simd;
use crate::experts::Mat;
use crate::g4;
use crate::hp::Hp;

/// What a run is of: how many tokens, the position of the first, the first row of the convolutions' rings, and the logits
/// that are wanted.
#[derive(Clone, Copy)]
pub struct Run {
    pub tokens: usize,
    pub pos: usize,
    pub start: usize,
    pub want: Want,
}

/// Which tokens' logits a run gives.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Want {
    /// none
    None,
    /// the last token's
    Last,
    /// each token's
    All,
}

impl Run {
    /// The first of the tokens whose logits are wanted, and how many they are.
    pub fn wanted(&self) -> (usize, usize) {
        match self.want {
            Want::None => (self.tokens, 0),
            Want::Last => (self.tokens - 1, 1),
            Want::All => (0, self.tokens),
        }
    }
}

/// What the calls at a place need besides the vectors.
pub struct Env {
    /// The place: 0 or 1.
    pub p: usize,
    pub grid: Grid<'static>,
    /// The threads of the grid.
    pub threads: usize,
    pub simd: Simd,
    pub hp: Hp,
    pub d: Dims,
    /// The weights that are there.
    pub w: Weights,
    /// What the GPU makes of a run of one token.
    pub share: Share,
    /// The run, which the host writes before it.
    pub run: Run,
}

impl Env {
    /// What the GPU makes of this run.
    fn gpu(&self) -> Share {
        if self.run.tokens == 1 { self.share } else { Share::default() }
    }

    /// Row i of a ring: 0..3 are the state of the token before the run's first, and 3 + t the input of its token t.
    fn ring(&self, i: usize) -> usize {
        (self.run.start + i) % self.d.cap
    }

    /// The rows of a ring that the tokens' inputs go to.
    fn inputs(&self) -> Ring {
        Ring { first: self.run.start + 3, of: self.d.cap }
    }
}

/// Blocks of residual streams, by their numbers.
#[derive(Clone, Copy, Default)]
pub struct Blocks {
    n: usize,
    ids: [u8; 24],
}

impl Blocks {
    pub fn of(ids: &[usize]) -> Blocks {
        let mut b = Blocks { n: ids.len(), ids: [0; 24] };
        for (to, id) in b.ids.iter_mut().zip(ids) {
            *to = *id as u8;
        }
        assert!(ids.len() <= 24 && ids.iter().all(|i| *i < 256));
        b
    }
}

/// A visit of a layer.
#[derive(Clone, Copy)]
pub struct Visit {
    pub layer: usize,
    /// Whether it has controllers, and, of them, which pass's output is the last of the messages' states.
    pub looped: bool,
    pub pass: usize,
    /// The block that it starts, if it starts one.
    pub starts: Option<usize>,
    /// The blocks that the attention's inputs are mixed of, those that the experts' input is, and those that the
    /// messages are.
    pub blocks: Blocks,
    pub after: Blocks,
    pub bank: Blocks,
}

/// A visit at a place.
#[derive(Clone, Copy)]
struct At<'e> {
    at: &'e Env,
    l: &'e LayerW,
    visit: Visit,
}

impl Deref for At<'_> {
    type Target = Visit;

    fn deref(&self) -> &Visit {
        &self.visit
    }
}

impl Visit {
    fn at(self, env: &[Env]) -> At<'_> {
        At { at: &env[0], l: &env[0].w.layers[self.layer], visit: self }
    }
}

/// Floats a token of each call's partial sums.
pub const MIX_SUMS: usize = 128;
pub const MIX_PARTS: usize = 8 + 6 * GATES;
pub const CONTROL_SUMS: usize = 4;
pub const FFN_SUMS: usize = 64;
pub const FFN_PARTS: usize = 8 + 2 * GATES;

/// The message that each controller takes (q, k, v, the experts' input), by the order of their queries.
const MSG: [usize; 4] = [0, 2, 3, 1];

impl<'e> At<'e> {
    /// The states of the messages, and of the attention's inputs, and the queries of these.
    fn states(&self) -> (usize, usize, usize) {
        let nq = self.l.attn_q.len();
        (if self.looped { self.bank.n + 1 } else { 0 }, if nq > 0 { self.blocks.n + 1 } else { 0 }, nq)
    }

    /// Partial sums of a token that `mix_sums` makes.
    fn mix_width(&self) -> usize {
        let (m, a, nq) = self.states();
        m * 5 + a * (1 + nq)
    }

    fn lp(&self) -> &'e LoopW {
        self.l.lp.as_ref().expect("a layer of the loop")
    }
}

/// The coefficients of a residual mix by a query, as `Simd::mix_weights`: of each state x_j its rms's inverse rs_j, the
/// softmax of the scores (x_j . q) rs_j / sqrt(n), times rs_j. `sums(j)` gives x_j . x_j and x_j . q.
fn mix_weights(n: usize, sums: impl Fn(usize) -> (f32, f32), c: &mut [f32]) {
    let mut rs = [0f32; 32];
    let mut best = f32::NEG_INFINITY;
    let root = (n as f32).sqrt();
    for (j, c) in c.iter_mut().enumerate() {
        let (ss, dq) = sums(j);
        rs[j] = 1.0 / (ss / n as f32 + 1e-6).sqrt();
        *c = dq * rs[j] / root;
        best = best.max(*c);
    }
    let mut sum = 0.0;
    for c in c.iter_mut() {
        *c = (*c - best).exp();
        sum += *c;
    }
    for (c, rs) in c.iter_mut().zip(&rs) {
        *c = *c / sum * rs;
    }
}

/// What a thread has of a row.
fn mine<'a>(x: &'a mut Rows<f32>, row: usize) -> &'a mut [f32] {
    x.row_mut(row).expect("a row of the vectors")
}

/// What a thread has of a row, to read.
fn held<'a>(x: &'a Rows<f32>, row: usize) -> &'a [f32] {
    x.row(row).expect("a row of the vectors")
}

/// The partial sums of the visit's mixes, for its messages and the attention's inputs; and the layer's input kept, for
/// the residual or as a block's.
#[allow(clippy::too_many_arguments)]
pub fn mix_sums(
    env: &[Env], v: Visit, x: &[f32], pass_out: &[f32], arena: &mut [f32], inp: &mut [f32], scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let v = v.at(env);
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd);
    let (m, a, _) = v.states();
    let width = v.mix_width();
    assert!(width <= MIX_SUMS);
    let of = (by_channels(arena, h), by_channels(inp, h));
    summed(v.at.grid, Sums::new(scratch, v.at.threads, nt * width), out, of, |_, sums, (mut arena, mut inp)| {
        let r = arena.columns();
        for (tok, sums) in sums.chunks_exact_mut(width.max(1)).enumerate().take(nt) {
            let x = part(x, tok * h, &r);
            let block = |id: u8| held(&arena, id as usize * b + tok);
            let mut at = 0;
            if v.looped {
                let q: [&[f32]; 4] = std::array::from_fn(|q| &v.lp().msg_q[q][r.clone()]);
                for j in 0..m {
                    let s = if j < v.bank.n { block(v.bank.ids[j]) } else { part(pass_out, (v.pass * b + tok) * h, &r) };
                    math::dots(simd, s, &q, &mut sums[at..at + 5]);
                    at += 5;
                }
            }
            let mut q: [&[f32]; 3] = [&[]; 3];
            for (to, q) in q.iter_mut().zip(&v.l.attn_q) {
                *to = &q[r.clone()];
            }
            let q = &q[..v.l.attn_q.len()];
            for j in 0..a {
                let s = if j < v.blocks.n { block(v.blocks.ids[j]) } else { x };
                math::dots(simd, s, q, &mut sums[at..at + 1 + q.len()]);
                at += 1 + q.len();
            }
        }
        for tok in 0..nt {
            let to = match v.starts {
                Some(id) => mine(&mut arena, id * b + tok),
                None => mine(&mut inp, tok),
            };
            to.copy_from_slice(part(x, tok * h, &r));
        }
    })
}

/// The mixes: the visit's messages, and the attention's inputs; and the partial sums that come of them: of the squares of
/// each, for its norm, and, of a visit that has controllers, of the q, k and v controllers' down products.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    env: &[Env], v: Visit, s0: &[f32], s1: &[f32], x: &[f32], pass_out: &[f32], arena: &[f32], msgs: &mut [f32], mixed: &mut [f32],
    scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let v = v.at(env);
    let (h, b, nt, simd, n) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd, v.at.d.n);
    let (m, a, nq) = v.states();
    let width = v.mix_width();
    // the coefficients, 32 a mix: the 4 messages' and the inputs' of a token
    let (coefs, scratch) = scratch.split_at_mut(nt * 7 * 32);
    for tok in 0..nt {
        let coefs = &mut coefs[tok * 7 * 32..(tok + 1) * 7 * 32];
        let s = |i: usize| s0[tok * width + i] + s1[tok * width + i];
        if v.looped {
            for q in 0..4 {
                mix_weights(n, |j| (s(5 * j), s(5 * j + 1 + q)), &mut coefs[q * 32..q * 32 + m]);
            }
        }
        for q in 0..nq {
            mix_weights(n, |j| (s(m * 5 + j * (1 + nq)), s(m * 5 + j * (1 + nq) + 1 + q)), &mut coefs[(4 + q) * 32..(4 + q) * 32 + a]);
        }
    }
    let coefs = &*coefs;
    // all threads read the inputs and the messages of controllers
    let kept = if v.looped { To::Memory } else { To::Cache };
    let mut total = [0f32; 8 * 96];
    let of = (by_channels(msgs, h), by_channels(mixed, h));
    summed(v.at.grid, Sums::new(scratch, v.at.threads, nt * 8), &mut total, of, |_, sums, (mut msgs, mut mixed)| {
        let r = msgs.columns();
        for (tok, sums) in sums.chunks_exact_mut(8).enumerate() {
            let coefs = &coefs[tok * 7 * 32..];
            let mut list: [&[f32]; 25] = [&[]; 25];
            if v.looped {
                for j in 0..v.bank.n {
                    list[j] = part(arena, (v.bank.ids[j] as usize * b + tok) * h, &r);
                }
                list[m - 1] = part(pass_out, (v.pass * b + tok) * h, &r);
                for q in 0..4 {
                    sums[3 + q] = math::combine(simd, &list[..m], &coefs[q * 32..], To::Memory, mine(&mut msgs, q * b + tok));
                }
            }
            if nq == 0 {
                sums[0] = math::sum_sq(simd, part(x, tok * h, &r));
                continue;
            }
            for j in 0..v.blocks.n {
                list[j] = part(arena, (v.blocks.ids[j] as usize * b + tok) * h, &r);
            }
            list[a - 1] = part(x, tok * h, &r);
            for q in 0..nq {
                sums[q] = math::combine(simd, &list[..a], &coefs[(4 + q) * 32..], kept, mine(&mut mixed, q * b + tok));
            }
        }
        math::fence(simd);
    })?;
    for (out, total) in out.chunks_exact_mut(MIX_PARTS).zip(total.chunks_exact(8)).take(nt) {
        out[..8].copy_from_slice(total);
    }
    if !v.looped {
        return Ok(());
    }
    // the controllers' down products, of the input and of the message
    let (lp, mut rest) = (v.lp(), Rows::new(&mut out[..nt * MIX_PARTS], MIX_PARTS).split_at_column(8).1);
    let of: [Product; 6] = std::array::from_fn(|i| {
        let (c, part) = (i / 2, i % 2);
        let x: &[f32] = if part == 0 { &mixed[cur_of(&v, c) * b * h..] } else { &msgs[MSG[c] * b * h..] };
        let (y, after) = std::mem::replace(&mut rest, Rows::new(&mut [], 0)).split_at_column(8 + (i + 1) * GATES);
        rest = after;
        Product { m: lp.down[c][part].but(0), x, xw: h, y, ring: Ring::PLAIN }
    });
    products(v.at.grid, simd, nt, of)
}

/// The elements `r` of those from `from` on.
#[inline]
fn part<'a>(of: &'a [f32], from: usize, r: &Range<usize>) -> &'a [f32] {
    &of[from + r.start..from + r.end]
}

/// Which of the mixed vectors controller `c`'s input is, or the c-th of the attention's inputs with no controllers.
fn cur_of(v: &At, c: usize) -> usize {
    if v.l.swa || v.l.attn_q.is_empty() { 0 } else { c }
}

/// 1 / sqrt(ss / n + eps), the factor of an rms norm.
fn norm_of(v: &At, ss: f32) -> f32 {
    1.0 / (ss / v.at.d.n as f32 + v.at.hp.eps).sqrt()
}

/// The outputs of the q, k and v controllers, and the partial sums of their squares.
#[allow(clippy::too_many_arguments)]
pub fn control(env: &[Env], v: Visit, s0: &[f32], s1: &[f32], msgs: &[f32], mixed: &[f32], ctl: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let v = v.at(env);
    let nt = v.at.run.tokens;
    let (gates, scratch) = scratch.split_at_mut(nt * 3 * GATES);
    for tok in 0..nt {
        let s = |i: usize| s0[tok * MIX_PARTS + i] + s1[tok * MIX_PARTS + i];
        for c in 0..3 {
            let (fc, fm) = (norm_of(&v, s(cur_of(&v, c))), norm_of(&v, s(3 + MSG[c])));
            for (g, to) in gates[(tok * 3 + c) * GATES..][..GATES].iter_mut().enumerate() {
                *to = s(8 + 2 * c * GATES + g) * fc + s(8 + (2 * c + 1) * GATES + g) * fm;
            }
        }
    }
    let b = v.at.d.b * v.at.d.h;
    let of: [Controller; 3] = std::array::from_fn(|c| Controller { w: &v.lp().out[c], cur: &mixed[cur_of(&v, c) * b..], msg: &msgs[MSG[c] * b..] });
    controllers(&v, &of, gates, ctl, scratch, out)
}

/// A controller's output weights at the place's channels, and its input and its message there.
struct Controller<'a> {
    w: &'a [u16],
    cur: &'a [f32],
    msg: &'a [f32],
}

/// The outputs of the controllers, one after another at `to`, each for all tokens, by `gates` [token][controller], and the
/// partial sums of their squares [token][CONTROL_SUMS].
fn controllers(v: &At, of: &[Controller], gates: &[f32], to: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd);
    let blocks = h / CTRL;
    // an item is a block of channels of a controller's, of all tokens
    let items = Items::new(of.len() * blocks, Rows::new(&mut to[..of.len() * b * h], h).by_tiles(b, CTRL));
    summed(v.at.grid, Sums::new(scratch, v.at.threads, nt * CONTROL_SUMS), out, (), |_, sums, ()| {
        for (i, mut to) in &items {
            let (c, k) = (i / blocks, i % blocks);
            let (it, w) = (&of[c], &of[c].w[k * CTRL_BLOCK..(k + 1) * CTRL_BLOCK]);
            for tok in 0..nt {
                let r = tok * h + k * CTRL..tok * h + (k + 1) * CTRL;
                let gate = &gates[(tok * of.len() + c) * GATES..][..GATES];
                let to = mine(&mut to, c * b + tok);
                math::ctrl_out(simd, w, gate, &it.cur[r.clone()], &it.msg[r], to);
                sums[tok * CONTROL_SUMS + c] += math::sum_sq(simd, to);
            }
        }
    })
}

/// Which of the attention's inputs the place takes: one of all three, or the q's and the k's or v's.
fn taken(v: &At) -> ([usize; 2], usize) {
    ([0, 1 + v.at.p], if v.l.swa && !v.looped { 1 } else { 2 })
}

/// The inputs of the attention that the place takes, normalized, whole, into `ins`, and the q's of the first token into
/// `shared` too, if that has room. `s0` and `s1` have the partial sums of the inputs' squares, `width` apart, and `a0` and
/// `a1` the inputs' halves.
#[allow(clippy::too_many_arguments)]
pub fn inputs(env: &[Env], v: Visit, width: usize, s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], ins: &mut [f32], shared: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd);
    let (kinds, count) = taken(&v);
    let source = |j: usize| if v.looped { j } else { cur_of(&v, j) };
    // the halves of a vector are two rows, of which a thread has the same channels
    launch_parts(v.at.grid, (by_channels(ins, h), by_channels(shared, h)), |_, (mut to, mut also)| {
        let r = to.columns();
        for (i, &j) in kinds[..count].iter().enumerate() {
            let norm = &v.l.in_norms[if v.l.swa { 0 } else { j }];
            for tok in 0..nt {
                let f = norm_of(&v, s0[tok * width + source(j)] + s1[tok * width + source(j)]);
                for (half, a) in [a0, a1].into_iter().enumerate() {
                    let from = part(a, (source(j) * b + tok) * h, &r);
                    let w = part(norm, half * h, &r);
                    math::scaled_nt(simd, from, f, w, mine(&mut to, 2 * (i * b + tok) + half));
                    if let (0, Some(also)) = (i + tok, also.row_mut(half)) {
                        math::scaled_nt(simd, from, f, w, also);
                    }
                }
            }
        }
        math::fence(simd);
    })
}

/// The projections of the attention's inputs: q, the output gate, the relative states and the sinks of the place's heads
/// into `g`, and K at place 0 or V at place 1 into their convolution's ring. Where the GPU makes a share, of `g` the
/// queries of the first heads alone.
pub fn project(env: &[Env], v: Visit, ins: &[f32], g: &mut [f32], ring: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (n, d, nt) = (v.at.d.n, v.at.d, v.at.run.tokens);
    let (_, count) = taken(&v);
    let share = v.at.gpu();
    let m = v.l.g.but(if share.on { v.l.g.rows() - (d.hq - share.heads * DIM) } else { 0 });
    let kv = v.l.kv.but(0);
    let (g, kv_of) = (at_columns(g, d.gw, 0..m.rows()), at_columns(ring, d.kw, 0..kv.rows()));
    let of = [
        Product { m, x: ins, xw: n, y: g, ring: Ring::PLAIN },
        Product { m: kv, x: &ins[(count - 1) * d.b * n..], xw: n, y: kv_of, ring: v.at.inputs() },
    ];
    products(v.at.grid, v.at.simd, nt, of)
}

/// The place that has the K and V rows of position `pos`, and which of the rows of a slot there it is.
fn kv_row(pos: usize) -> (usize, usize) {
    let c = pos / KC;
    (c % 2, c / 2 * KC + pos % KC)
}

/// The position of the K and V row `row` of a slot at place `p`.
fn kv_pos(p: usize, row: usize) -> usize {
    (row / KC * 2 + p) * KC + row % KC
}

/// The rows of a slot at place `p` that the positions `pos` have: they are one after another.
fn kv_rows(p: usize, pos: Range<usize>) -> Range<usize> {
    let mut rows = pos.filter_map(|pos| Some(kv_row(pos)).filter(|(at, _)| *at == p)).map(|(_, row)| row);
    rows.next().map_or(0..0, |first| first..rows.last().unwrap_or(first) + 1)
}

/// The clips of the place's queries and relative states, as the scoring takes them, the queries times its scale; and the
/// short convolution, the clip or norm, and the f16 rows of K at place 0, of V at place 1, which go to the two places.
/// `early` has what the GPU made for the place: the last heads' queries, and the relative states.
#[allow(clippy::too_many_arguments)]
pub fn heads(env: &[Env], v: Visit, g: &[f32], early: &[f32], ring: &[f32], qs: &mut [f32], rs: &mut [f32], kv0: &mut [u16], kv1: &mut [u16]) -> Looped {
    let v = v.at(env);
    let (d, hp, nt, simd, pos0) = (v.at.d, &v.at.hp, v.at.run.tokens, v.at.simd, v.at.run.pos);
    let taps = !v.l.swa;
    let cscale = 1.0 / (((if taps { 2 } else { 1 }) * hp.n_conv + 1) as f32).sqrt();
    let scale = 1.0 / (DIM as f32).sqrt();
    let share = v.at.gpu();
    // the heads of the tokens, and the KV heads of the tokens whose rows are at each place
    let of_heads = (Rows::new(&mut qs[..nt * d.hq], DIM).by_rows(1), Rows::new(&mut rs[..nt * d.hr], N_REL).by_rows(1));
    let of_heads = Items::new(nt * d.hh, of_heads);
    let mut p = 0;
    let of_rows = [kv0, kv1].map(|kv| {
        let rows = kv_rows(p, pos0..pos0 + nt);
        let to = Rows::new(&mut kv[rows.start * ROW..rows.end * ROW], ROW).by_tiles(1, DIM);
        let of = (p, rows.start, Items::new(rows.len() * KV_HEADS, to));
        p += 1;
        of
    });
    launch(v.at.grid, |_| {
        for (i, (mut q, mut r)) in &of_heads {
            let (tok, head) = (i / d.hh, i % d.hh);
            let post = if v.l.swa { 1.0 } else { hp.tau(pos0 + tok) };
            let g = &g[tok * d.gw..(tok + 1) * d.gw];
            // the first heads' queries are here, and those after them the GPU's
            let of_q = match head.checked_sub(d.hh - share.heads) {
                None => &g[head * DIM..(head + 1) * DIM],
                Some(i) => &early[i * DIM..(i + 1) * DIM],
            };
            let of_r = if share.on { &early[share.heads * DIM..] } else { &g[2 * d.hq..] };
            clip(simd, of_q, &v.l.q_clip[head * DIM..(head + 1) * DIM], hp.qk_clip, post * scale, mine(&mut q, i));
            clip(simd, &of_r[head * N_REL..][..N_REL], &v.l.rel_clip[head * N_REL..(head + 1) * N_REL], hp.rel_clip, post, mine(&mut r, i));
        }
        for (p, first, items) in &of_rows {
            for (i, mut to) in items {
                let (row, head) = (i / KV_HEADS, i % KV_HEADS);
                let tok = kv_pos(*p, first + row) - pos0;
                let c = head * DIM..(head + 1) * DIM;
                let of = |j: usize| &ring[v.at.ring(tok + j) * d.kw..][..d.kw];
                let w: [&[f32]; 4] = std::array::from_fn(|j| part(&v.l.kv_conv, j * d.kv, &c));
                let (h, x) = ([&of(0)[c.clone()], &of(1)[c.clone()], &of(2)[c.clone()]], of(3));
                let mut o = [0f32; DIM];
                let t: Option<&[f32; 4]> = if taps { x[d.kv + 4 * head..].first_chunk() } else { None };
                math::conv(simd, h, &x[c.clone()], w, t, cscale, &mut o);
                let ss = math::sum_sq(simd, &o);
                let f = match v.at.p {
                    0 => (hp.qk_clip / (ss.sqrt() + 1e-6)).clamp(0.0, 1.0),
                    _ => 1.0 / (ss / DIM as f32 + hp.eps).sqrt(),
                };
                math::scale(simd, &mut o, f);
                math::to_f16(simd, &o, to.row_mut(row).expect("a KV row"));
            }
        }
    })
}

/// y = x s f post, f what clips x s to the norm thr.
fn clip(simd: Simd, x: &[f32], s: &[f32], thr: f32, post: f32, y: &mut [f32]) {
    math::scaled(simd, x, 1.0, s, y);
    let f = (thr / (math::sum_sq(simd, y).sqrt() + 1e-6)).clamp(0.0, 1.0) * post;
    math::scale(simd, y, f);
}

/// Floats of a token's queries as the scoring takes them: [24][128], the relative weights [16][24], the sinks [24].
pub const QUERY: usize = (HEADS * DIM + N_REL * HEADS + HEADS).next_multiple_of(16);

/// The attention of the tokens over the KV rows that are at the place: each token's partials [24 heads] into `out`.
/// `all` takes the queries, whole, and `parts` the threads' partials. `early` has what the GPU made for place 0 and then
/// for place 1.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    env: &[Env], v: Visit, q0: &[f32], q1: &[f32], r0: &[f32], r1: &[f32], g0: &[f32], g1: &[f32], early: &[f32], kr: &[u16], vr: &[u16],
    all: &mut [f32], parts: &mut [Partial], out: &mut [Partial],
) -> Looped {
    let v = v.at(env);
    let (d, hp, nt, pos0, simd) = (v.at.d, &v.at.hp, v.at.run.tokens, v.at.run.pos, v.at.simd);
    let (hh, share) = (d.hh, v.at.gpu());
    {
        // the queries of the two places' heads, gathered; the relative weights and the sinks by the first thread
        let (queries, rest) = Rows::new(&mut *all, QUERY).split_at_column(HEADS * DIM);
        launch_parts(v.at.grid, (queries.by_columns(DIM), rest.by_rows(usize::MAX)), |_, (mut queries, mut rest)| {
            let mine = queries.columns();
            for tok in 0..nt {
                for (head, to) in (mine.start / DIM..).zip(queries.row_mut(tok).unwrap_or_default().chunks_exact_mut(DIM)) {
                    let q = if head < hh { q0 } else { q1 };
                    math::copy_nt(simd, &q[tok * d.hq + head % hh * DIM..][..DIM], to);
                }
                let Some(rest) = rest.row_mut(tok) else { continue };
                let (rt, sinks) = rest.split_at_mut(N_REL * HEADS);
                for head in 0..HEADS {
                    let (r, g) = if head < hh { (r0, g0) } else { (r1, g1) };
                    let r = &r[tok * d.hr + head % hh * N_REL..][..N_REL];
                    for (k, r) in r.iter().enumerate() {
                        rt[k * HEADS + head] = *r;
                    }
                    sinks[head] = match share.on {
                        true => early[head / hh * share.early(&d) + share.heads * DIM + d.hr + head % hh],
                        false => g[tok * d.gw + 2 * d.hq + d.hr + head % hh],
                    };
                }
            }
            math::fence(simd);
        })?;
    }
    let all = &*all;
    let extent = if v.l.swa { hp.n_swa } else { hp.rel_extent };
    let window = if v.l.swa { hp.n_swa } else { usize::MAX };
    let scored = |tok: usize| {
        let q = &all[tok * QUERY..(tok + 1) * QUERY];
        let (qs, rest) = q.split_at(HEADS * DIM);
        Scored { qs, rt: &rest[..N_REL * HEADS], sink: &rest[N_REL * HEADS..], proj: &v.l.rel_proj, extent, pos: pos0 + tok }
    };
    let width = ATT_BATCH * HEADS;
    let parts = &mut parts[..v.at.threads * width];
    for sub in (0..nt).step_by(ATT_BATCH) {
        let tn = (nt - sub).min(ATT_BATCH);
        // the chunks of the rows that the tokens attend to, every other of which is here
        let (first, last) = ((pos0 + sub + 1).saturating_sub(window), pos0 + sub + tn - 1);
        let c0 = first / KC + usize::from(first / KC % 2 != v.at.p);
        let chunks = if c0 > last / KC { 0 } else { (last / KC - c0) / 2 + 1 };
        let segments = Items::new(chunks * (KC / SEG), ());
        launch_parts(v.at.grid, Rows::new(&mut *parts, width).by_rows(1), |at, mut mine| {
            let mine = &mut mine.row_mut(at.thread() as usize).expect("the thread's row")[..tn * HEADS];
            mine.fill(Partial::EMPTY);
            for (i, ()) in &segments {
                let c = c0 + 2 * (i / (KC / SEG));
                let (p0, p1) = (c * KC + i % (KC / SEG) * SEG, c * KC + (i % (KC / SEG) + 1) * SEG);
                assert!(kr.len().min(vr.len()) >= (c / 2 + 1) * KC * ROW, "chunk {c} of the KV rows");
                // what the chunk's rows are at from, as if all rows were there
                let from = |rows: &[u16]| rows.as_ptr().wrapping_add(c / 2 * KC * ROW).wrapping_sub(c * KC * ROW);
                for (k, mine) in mine.chunks_exact_mut(HEADS).enumerate() {
                    let s = scored(sub + k);
                    let (lo, hi) = (p0.max((s.pos + 1).saturating_sub(window)), p1.min(s.pos + 1));
                    if lo < hi {
                        let mine: &mut [Partial; HEADS] = mine.try_into().expect("24 heads");
                        // SAFETY: the rows lo..hi are in the chunk, which is here, and written: they are at most pos
                        unsafe { rows_scored(simd, &s, from(kr), from(vr), s.pos + 1 - hi, s.pos - lo + 1, mine) };
                    }
                }
            }
        })?;
        // the threads' partials of each head, merged
        let parts = &*parts;
        let out = &mut out[sub * HEADS..][..tn * HEADS];
        launch_parts(v.at.grid, Rows::new(out, 1).by_rows(1), |_, mut out| {
            for i in out.rows() {
                let mut total = Partial::EMPTY;
                for of_thread in parts.chunks_exact(width) {
                    total.merge(&of_thread[i]);
                }
                out.row_mut(i).expect("a head")[0] = total;
            }
        })?;
    }
    Ok(())
}

/// The attention's outputs of the place's heads, times their gates, into `att`: from the two places' partials. `gates` has
/// the gates that the GPU made for the place.
pub fn gate(env: &[Env], v: Visit, p0: &[Partial], p1: &[Partial], g: &[f32], gates: &[f32], att: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (d, nt, share) = (v.at.d, v.at.run.tokens, v.at.gpu());
    launch_parts(v.at.grid, Rows::new(&mut att[..nt * d.hq], DIM).by_rows(1), |_, mut att| {
        for i in att.rows() {
            let (tok, head) = (i / d.hh, i % d.hh);
            let at = tok * HEADS + v.at.p * d.hh + head;
            let mut total = p0[at];
            total.merge(&p1[at]);
            let to = mine(&mut att, i);
            finish_head(&total, to);
            let of = if share.on { gates } else { &g[tok * d.gw + d.hq..] };
            math::mul_sigmoid(v.at.simd, to, &of[head * DIM..][..DIM]);
        }
    })
}

/// The attention's outputs of all heads, gathered, into `all`, and those of the first token into `shared` too, if that has
/// room.
pub fn gather(env: &[Env], v: Visit, a0: &[f32], a1: &[f32], all: &mut [f32], shared: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (d, nt) = (v.at.d, v.at.run.tokens);
    // the halves of the outputs are two rows
    launch_parts(v.at.grid, (by_channels(all, d.hq), by_channels(shared, d.hq)), |_, (mut to, mut also)| {
        let r = to.columns();
        for tok in 0..nt {
            for (half, a) in [a0, a1].into_iter().enumerate() {
                let from = part(a, tok * d.hq, &r);
                math::copy_nt(v.at.simd, from, mine(&mut to, 2 * tok + half));
                if let (0, Some(also)) = (tok, also.row_mut(half)) {
                    math::copy_nt(v.at.simd, from, also);
                }
            }
        }
        math::fence(v.at.simd);
    })
}

/// The attention's output projection at the place's channels, into the ring of the convolution after it; but for the
/// last, which the GPU makes.
pub fn output(env: &[Env], v: Visit, all: &[f32], ring: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (d, nt) = (v.at.d, v.at.run.tokens);
    let m = v.l.wo.but(v.at.gpu().output);
    let y = at_columns(ring, d.h, 0..m.rows());
    products(v.at.grid, v.at.simd, nt, [Product { m, x: all, xw: d.nh, y, ring: v.at.inputs() }])
}

/// The weights of a convolution of the place's channels, at the channels `r`.
fn conv_weights<'a>(v: &At, w: &'a [f32], r: &Range<usize>) -> [&'a [f32]; 4] {
    let h = v.at.d.h;
    std::array::from_fn(|j| part(w, j * h, r))
}

/// The short convolution after the attention, and the residual: the residual stream, and the partial sums of the mix that
/// the experts' input is. `of_gpu` has the last channels of the convolution's input, where the GPU makes them.
#[allow(clippy::too_many_arguments)]
pub fn post(
    env: &[Env], v: Visit, ring: &mut [f32], of_gpu: &[f32], inp: &[f32], arena: &[f32], x: &mut [f32], scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let v = v.at(env);
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd);
    let scale = 1.0 / ((v.at.hp.n_conv + 1) as f32).sqrt();
    let width = 2 * (v.after.n + 1);
    assert!(width <= FFN_SUMS);
    // the first of the channels that the GPU has made, if it has, for the row of the ring that the token's are in
    let of_gpu_from = h - v.at.gpu().output;
    let of = (by_channels(ring, h), by_channels(x, h));
    summed(v.at.grid, Sums::new(scratch, v.at.threads, nt * width), out, of, |_, sums, (mut ring, mut x)| {
        let r = x.columns();
        let w = conv_weights(&v, &v.l.post_conv, &r);
        let q = [&v.l.ffn_q[r.clone()]];
        let first = r.start.max(of_gpu_from);
        if first < r.end {
            mine(&mut ring, v.at.ring(3))[first - r.start..].copy_from_slice(&of_gpu[first - of_gpu_from..r.end - of_gpu_from]);
        }
        for (tok, sums) in sums.chunks_exact_mut(width).enumerate() {
            let [h0, h1, h2, a] = std::array::from_fn(|j| held(&ring, v.at.ring(tok + j)));
            let x = mine(&mut x, tok);
            match v.starts {
                None => math::conv_add(simd, [h0, h1, h2], a, w, scale, Some(part(inp, tok * h, &r)), x),
                Some(_) => math::conv(simd, [h0, h1, h2], a, w, None, scale, x),
            }
            for j in 0..v.after.n {
                math::dots(simd, part(arena, (v.after.ids[j] as usize * b + tok) * h, &r), &q, &mut sums[2 * j..2 * j + 2]);
            }
            math::dots(simd, x, &q, &mut sums[2 * v.after.n..]);
        }
    })
}

/// The mix that the experts' input is, and the partial sums that come of it: of its squares and its message's, and, of a
/// visit that has controllers, of the controller's down products.
#[allow(clippy::too_many_arguments)]
pub fn ffn_mix(
    env: &[Env], v: Visit, s0: &[f32], s1: &[f32], arena: &[f32], x: &[f32], msgs: &[f32], ffm: &mut [f32], scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let v = v.at(env);
    let (h, b, nt, simd, n) = (v.at.d.h, v.at.d.b, v.at.run.tokens, v.at.simd, v.at.d.n);
    let (states, width) = (v.after.n + 1, 2 * (v.after.n + 1));
    let (coefs, scratch) = scratch.split_at_mut(nt * 32);
    for tok in 0..nt {
        let s = |i: usize| s0[tok * width + i] + s1[tok * width + i];
        mix_weights(n, |j| (s(2 * j), s(2 * j + 1)), &mut coefs[tok * 32..tok * 32 + states]);
    }
    let coefs = &*coefs;
    // all threads read the input of a controller
    let kept = if v.looped { To::Memory } else { To::Cache };
    let mut total = [0f32; 2 * 96];
    summed(v.at.grid, Sums::new(scratch, v.at.threads, nt * 2), &mut total, by_channels(ffm, h), |_, sums, mut to| {
        let r = to.columns();
        for (tok, sums) in sums.chunks_exact_mut(2).enumerate() {
            let mut list: [&[f32]; 25] = [&[]; 25];
            for j in 0..v.after.n {
                list[j] = part(arena, (v.after.ids[j] as usize * b + tok) * h, &r);
            }
            list[states - 1] = part(x, tok * h, &r);
            sums[0] = math::combine(simd, &list[..states], &coefs[tok * 32..], kept, mine(&mut to, tok));
            if v.looped {
                sums[1] = math::sum_sq(simd, part(msgs, (MSG[3] * b + tok) * h, &r));
            }
        }
        math::fence(simd);
    })?;
    for (out, total) in out.chunks_exact_mut(FFN_PARTS).zip(total.chunks_exact(2)).take(nt) {
        out[..2].copy_from_slice(total);
    }
    if !v.looped {
        return Ok(());
    }
    let down = &v.lp().down[3];
    let (of_input, of_message) = Rows::new(&mut out[..nt * FFN_PARTS], FFN_PARTS).split_at_column(8).1.split_at_column(8 + GATES);
    let of = [
        Product { m: down[0].but(0), x: ffm, xw: h, y: of_input, ring: Ring::PLAIN },
        Product { m: down[1].but(0), x: &msgs[MSG[3] * b * h..], xw: h, y: of_message, ring: Ring::PLAIN },
    ];
    products(v.at.grid, simd, nt, of)
}

/// The output of the controller of the experts' input, and the partial sums of its squares.
#[allow(clippy::too_many_arguments)]
pub fn ffn_control(env: &[Env], v: Visit, s0: &[f32], s1: &[f32], ffm: &[f32], msgs: &[f32], ffc: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let v = v.at(env);
    let nt = v.at.run.tokens;
    let (gates, scratch) = scratch.split_at_mut(nt * GATES);
    for (tok, gates) in gates.chunks_exact_mut(GATES).enumerate() {
        let s = |i: usize| s0[tok * FFN_PARTS + i] + s1[tok * FFN_PARTS + i];
        let (fc, fm) = (norm_of(&v, s(0)), norm_of(&v, s(1)));
        for (g, to) in gates.iter_mut().enumerate() {
            *to = s(8 + g) * fc + s(8 + GATES + g) * fm;
        }
    }
    let of = [Controller { w: &v.lp().out[3], cur: ffm, msg: &msgs[MSG[3] * v.at.d.b * v.at.d.h..] }];
    controllers(&v, &of, gates, ffc, scratch, out)
}

/// Values of a group of a row of the experts', whose order in the layout is another (see `g4`).
const GROUP: usize = 128;

/// A group of an expert's input, past the caches, and `ordered` in the order of the rows, where that is another.
fn group(simd: Simd, g4: bool, x: &[f32; GROUP], to: &mut [f32]) {
    let mut ordered = [0f32; GROUP];
    if g4 {
        g4::order_x(x, &mut ordered);
    }
    math::copy_nt(simd, if g4 { &ordered } else { x }, to);
}

/// The experts' input, normalized, whole, into `xn`, and in the order of their rows into `xo`, where that is another; and
/// the place's half of the router's logits. `s0` and `s1` have the partial sums of the input's squares, `width` apart, and
/// `a0` and `a1` its halves.
#[allow(clippy::too_many_arguments)]
pub fn moe_input(
    env: &[Env], v: Visit, width: usize, s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], xn: &mut [f32], xo: &mut [f32], rl: &mut [f32],
) -> Looped {
    let v = v.at(env);
    let (h, n, nt, simd) = (v.at.d.h, v.at.d.n, v.at.run.tokens, v.at.simd);
    let groups = n / GROUP;
    let of = (Rows::new(&mut xn[..nt * n], GROUP).by_rows(1), Rows::new(&mut xo[..nt * n], GROUP).by_rows(1));
    launch_parts(v.at.grid, of, |_, (mut xn, mut xo)| {
        for i in xn.rows() {
            let (tok, c) = (i / groups, i % groups * GROUP);
            let f = norm_of(&v, s0[tok * width] + s1[tok * width]);
            let a = if c < h { &a0[tok * h + c..] } else { &a1[tok * h + c - h..] };
            let mut y = [0f32; GROUP];
            math::scaled(simd, &a[..GROUP], f, &v.l.ffn_norm[c..c + GROUP], &mut y);
            group(simd, false, &y, mine(&mut xn, i));
            if v.l.gate_up.g4 {
                group(simd, true, &y, mine(&mut xo, i));
            }
        }
        math::fence(simd);
    })?;
    let m = v.l.router.but(0);
    let y = Rows::new(rl, v.l.router.rows());
    products(v.at.grid, simd, nt, [Product { m, x: xn, xw: n, y, ring: Ring::PLAIN }])
}

/// The 8 experts with the largest sigmoid(logit) + bias, a tie to the lower index, and their weights: the sigmoids over
/// their sum, times `scale`.
fn route(simd: Simd, logits: [&[f32]; 2], bias: &[f32], scale: f32, ids: &mut [u32], wts: &mut [f32]) {
    let mut sig = [0f32; 256];
    let half = logits[0].len();
    let sig = &mut sig[..2 * half];
    sig[..half].copy_from_slice(logits[0]);
    sig[half..].copy_from_slice(logits[1]);
    math::sigmoid(simd, sig);
    // the best so far, the best first
    let mut best = [(f32::NEG_INFINITY, 0u32); 9];
    let mut n = 0;
    for (e, (s, b)) in sig.iter().zip(bias).enumerate() {
        let score = s + b;
        if n == 8 && best[7].0.total_cmp(&score).is_ge() {
            continue;
        }
        let mut at = n.min(7);
        while at > 0 && best[at - 1].0.total_cmp(&score).is_lt() {
            best[at] = best[at - 1];
            at -= 1;
        }
        best[at] = (score, e as u32);
        n = (n + 1).min(8);
    }
    let sum = best[..8].iter().map(|b| sig[b.1 as usize]).sum::<f32>() + 1e-20;
    for k in 0..8 {
        ids[k] = best[k].1;
        wts[k] = sig[best[k].1 as usize] / sum * scale;
    }
}

/// Words of a token's route: its experts, and the bits of their weights.
pub const ROUTE: usize = 16;

/// Rows of gate_up that a thread takes at once, for one token and for several.
const GU_CHUNK: usize = 32;
const GU_BATCH: usize = 48;
/// Rows of down that a thread takes at once, for one token and for several.
const DN_CHUNK: usize = 16;
const DN_BATCH: usize = 12;

/// The tokens of a run by their experts: the pairs of an expert and a token, those of an expert one after another.
struct Pairs {
    /// An expert, the first of its pairs, and how many they are.
    used: Vec<(usize, usize, usize)>,
    /// The token of each pair, and its weight.
    of: Vec<(usize, f32)>,
}

fn pairs(route: &[u32], nt: usize, experts: usize) -> Pairs {
    let mut by: Vec<Vec<(usize, f32)>> = vec![vec![]; experts];
    for (tok, r) in route.chunks_exact(ROUTE).enumerate().take(nt) {
        for k in 0..8 {
            by[r[k] as usize].push((tok, f32::from_bits(r[8 + k])));
        }
    }
    let mut p = Pairs { used: vec![], of: vec![] };
    for (e, of) in by.iter().enumerate().filter(|(_, of)| !of.is_empty()) {
        p.used.push((e, p.of.len(), of.len()));
        p.of.extend(of);
    }
    p
}

/// The dots of rows r0..r0 + rows of `m` with one vector, in the order of its rows: out [rows].
fn dots_of_one(simd: Simd, w: &Experts, m: &Mat, r0: usize, rows: usize, x: &[f32], out: &mut [f32]) {
    if w.g4 {
        g4_rows(simd, m, r0, rows, &[x], out);
    } else {
        for (j, o) in out[..rows].iter_mut().enumerate() {
            *o = crate::cpu::dot_row(m, r0 + j, x);
        }
    }
}

/// The dots of rows r0..r0 + rows of `m` with up to 4 vectors in the layout's order: out [rows][vectors].
fn g4_rows(_: Simd, m: &Mat, r0: usize, rows: usize, xs: &[&[f32]], out: &mut [f32]) {
    let (qw, sw) = (m.k / 2, m.k / 16);
    assert!(m.q.len() >= (r0 + rows) * qw && m.s.len() >= (r0 + rows) * sw && out.len() >= rows * xs.len());
    assert!(xs.len() <= 4 && xs.iter().all(|x| x.len() >= m.k));
    let xp: [*const f32; 4] = std::array::from_fn(|t| xs.get(t).map_or(std::ptr::null(), |x| x.as_ptr()));
    // SAFETY: the slices hold what the rows need (checked), and each vector k floats; Simd proves the features
    unsafe { g4::rows(m.k, m.q.as_ptr().add(r0 * qw), m.s.as_ptr().add(r0 * sw), rows, &xp[..xs.len()], &mut out[..rows * xs.len()]) };
}

/// The dots of rows r0..r0 + rows of `m` with `np` vectors, x(s) the s-th in the order of its rows: out [rows][np].
fn dots_of_many<'a>(simd: Simd, w: &Experts, m: &Mat, r0: usize, rows: usize, x: impl Fn(usize) -> &'a [f32], np: usize, out: &mut [f32]) {
    if !w.g4 {
        let xs: Vec<&[f32]> = (0..np).map(x).collect();
        return dot_rows(m, r0, rows, &xs, &mut out[..rows * np]);
    }
    let mut tmp = [0f32; GU_BATCH * 4];
    for at in (0..np).step_by(4) {
        let nb = (np - at).min(4);
        let mut xs: [&[f32]; 4] = [&[]; 4];
        for (s, to) in xs[..nb].iter_mut().enumerate() {
            *to = x(at + s);
        }
        g4_rows(simd, m, r0, rows, &xs[..nb], &mut tmp);
        for j in 0..rows {
            out[j * np + at..][..nb].copy_from_slice(&tmp[j * nb..(j + 1) * nb]);
        }
    }
}

/// The route of each token, and the activations of its experts that the place's rows of gate_up give: `act`
/// [pair][n_ff], of one token a pair an expert.
#[allow(clippy::too_many_arguments)]
pub fn gate_up(env: &[Env], v: Visit, rl0: &[f32], rl1: &[f32], xn: &[f32], xo: &[f32], route_to: &mut [u32], act: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (hp, nt, simd, n, nff) = (&v.at.hp, v.at.run.tokens, v.at.simd, v.at.d.n, v.at.hp.n_ff_exp);
    let half = v.l.router.rows();
    for (tok, r) in route_to.chunks_exact_mut(ROUTE).enumerate().take(nt) {
        let (ids, bits) = r.split_at_mut(8);
        let mut wts = [0f32; 8];
        route(simd, [&rl0[tok * half..(tok + 1) * half], &rl1[tok * half..(tok + 1) * half]], &v.l.router_bias, hp.w_scale, ids, &mut wts);
        for (b, w) in bits.iter_mut().zip(wts) {
            *b = w.to_bits();
        }
    }
    let gu = &v.l.gate_up;
    let x = if gu.g4 { xo } else { xn };
    // the activations that the place's rows make: two make one
    let of_place = gu.first / 2..(gu.first + gu.rows) / 2;
    if nt == 1 {
        let ids = &route_to[..8];
        let chunks = gu.rows.div_ceil(GU_CHUNK);
        let items = Items::new(8 * chunks, at_columns(&mut act[..8 * nff], nff, of_place).by_tiles(1, GU_CHUNK / 2));
        return launch(v.at.grid, |_| {
            for (i, mut a) in &items {
                let (k, r0) = (i / chunks, i % chunks * GU_CHUNK);
                let e = ids[k] as usize;
                let a = mine(&mut a, k);
                let mut h = [0f32; GU_CHUNK];
                dots_of_one(simd, gu, &gu.of(e), r0, 2 * a.len(), &x[..n], &mut h);
                math::scale(simd, &mut h, gu.factor[e]);
                math::situ(simd, &h[..2 * a.len()], hp.situ_beta, hp.situ_lb, a);
            }
        });
    }
    let p = pairs(route_to, nt, hp.n_expert);
    let mut rest = &mut act[..8 * nt * nff];
    let experts: Vec<_> = p.used.iter().map(|&(e, p0, np)| {
        let (act, after) = std::mem::take(&mut rest).split_at_mut(np * nff);
        rest = after;
        let act = at_columns(act, nff, of_place.clone()).by_columns(GU_BATCH / 2);
        (e, &p.of[p0..p0 + np], Items::new(gu.rows.div_ceil(GU_BATCH), act))
    }).collect();
    launch(v.at.grid, |_| {
        for (e, pairs, items) in &experts {
            let (f, np) = (gu.factor[*e], pairs.len());
            for (i, mut a) in items {
                let (r0, rows) = (i * GU_BATCH, 2 * a.columns().len());
                let mut out = [0f32; GU_BATCH * 96];
                dots_of_many(simd, gu, &gu.of(*e), r0, rows, |s| &x[pairs[s].0 * n..][..n], np, &mut out);
                for s in 0..np {
                    let mut h = [0f32; GU_BATCH];
                    for j in 0..rows {
                        h[j] = out[j * np + s] * f;
                    }
                    math::situ(simd, &h[..rows], hp.situ_beta, hp.situ_lb, mine(&mut a, s));
                }
            }
        }
    })
}

/// The experts' outputs at the place's channels, into the ring of the convolution after them, from the two places'
/// activations, which `all` takes whole, in the order of the rows.
pub fn down(env: &[Env], v: Visit, a0: &[f32], a1: &[f32], route: &[u32], all: &mut [f32], ring: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (hp, nt, simd, nff) = (&v.at.hp, v.at.run.tokens, v.at.simd, v.at.hp.n_ff_exp);
    let dn = &v.l.down;
    let (groups, half) = (nff / GROUP, nff / 2);
    launch_parts(v.at.grid, Rows::new(&mut all[..8 * nt * nff], GROUP).by_rows(1), |_, mut to| {
        for i in to.rows() {
            let (c, at) = (i % groups * GROUP, i * GROUP);
            // the values of the group that place 0 has, and those that place 1 has
            let of_0 = half.saturating_sub(c).min(GROUP);
            let mut y = [0f32; GROUP];
            y[..of_0].copy_from_slice(&a0[at..at + of_0]);
            y[of_0..].copy_from_slice(&a1[at + of_0..at + GROUP]);
            group(simd, dn.g4, &y, mine(&mut to, i));
        }
        math::fence(simd);
    })?;
    let (all, to, h) = (&*all, v.at.inputs(), v.at.d.h);
    if nt == 1 {
        let mats: [Mat; 8] = std::array::from_fn(|k| dn.of(route[k] as usize));
        let fs: [f32; 8] = std::array::from_fn(|k| dn.factor[route[k] as usize] * f32::from_bits(route[8 + k]));
        let items = Items::new(dn.rows.div_ceil(DN_CHUNK), Rows::new(ring, h).by_columns(DN_CHUNK));
        return launch(v.at.grid, |_| {
            for (i, mut y) in &items {
                let y = mine(&mut y, to.at(0));
                y.fill(0.0);
                let mut h = [0f32; DN_CHUNK];
                for k in 0..8 {
                    dots_of_one(simd, dn, &mats[k], i * DN_CHUNK, y.len(), &all[k * nff..(k + 1) * nff], &mut h);
                    for (y, h) in y.iter_mut().zip(&h) {
                        *y += fs[k] * h;
                    }
                }
            }
        });
    }
    let p = pairs(route, nt, hp.n_expert);
    let items = Items::new(dn.rows.div_ceil(DN_BATCH), Rows::new(ring, h).by_columns(DN_BATCH));
    launch(v.at.grid, |_| {
        for (i, mut y) in &items {
            let (r0, rows) = (i * DN_BATCH, y.columns().len());
            let (mut acc, mut out) = ([0f32; DN_BATCH * 96], [0f32; DN_BATCH * 96]);
            for &(e, p0, np) in &p.used {
                dots_of_many(simd, dn, &dn.of(e), r0, rows, |s| &all[(p0 + s) * nff..][..nff], np, &mut out);
                for (s, &(tok, w)) in p.of[p0..p0 + np].iter().enumerate() {
                    let f = dn.factor[e] * w;
                    for j in 0..rows {
                        acc[j * nt + tok] += f * out[j * np + s];
                    }
                }
            }
            for tok in 0..nt {
                for (j, y) in mine(&mut y, to.at(tok)).iter_mut().enumerate() {
                    *y = acc[j * nt + tok];
                }
            }
        }
    })
}

/// The short convolution after the experts, onto the residual stream.
pub fn ffn_post(env: &[Env], v: Visit, ring: &[f32], x: &mut [f32]) -> Looped {
    let v = v.at(env);
    let (h, nt, simd) = (v.at.d.h, v.at.run.tokens, v.at.simd);
    let scale = 1.0 / ((v.at.hp.n_conv + 1) as f32).sqrt();
    launch_parts(v.at.grid, by_channels(x, h), |_, mut x| {
        let r = x.columns();
        let w = conv_weights(&v, &v.l.ffn_conv, &r);
        for tok in 0..nt {
            let [h0, h1, h2, m] = std::array::from_fn(|j| part(ring, v.at.ring(tok + j) * h, &r));
            math::conv_add(simd, [h0, h1, h2], m, w, scale, None, mine(&mut x, tok));
        }
    })
}

/// The tokens' embeddings, normalized, at the place's channels.
pub fn embed(env: &[Env], emb: &[f32], x: &mut [f32]) -> Looped {
    let at = &env[0];
    // BF16 weights under 1e-38 are subnormal, and an FMA with one takes a microcode assist
    launch(at.grid, |_| crate::team::flush_denormals())?;
    let (d, nt) = (at.d, at.run.tokens);
    let mut f = [0f32; 96];
    for (tok, f) in f[..nt].iter_mut().enumerate() {
        *f = 1.0 / (math::sum_sq(at.simd, &emb[tok * d.n..(tok + 1) * d.n]) / d.n as f32 + at.hp.eps).sqrt();
    }
    launch_parts(at.grid, by_channels(x, d.h), |_, mut x| {
        let r = x.columns();
        for (tok, f) in f[..nt].iter().enumerate() {
            let from = part(emb, tok * d.n + at.p * d.h, &r);
            math::scaled(at.simd, from, *f, &at.w.tok_norm[r.clone()], mine(&mut x, tok));
        }
    })
}

/// The loop's core begins: its first pass keeps the residual stream, and each other keeps that as the output of the pass
/// before, and goes back to the first one's.
pub fn turn(env: &[Env], pass: usize, x: &mut [f32], prelude: &mut [f32], pass_out: &mut [f32]) -> Looped {
    let at = &env[0];
    let (h, b, nt) = (at.d.h, at.d.b, at.run.tokens);
    let of = (by_channels(x, h), by_channels(prelude, h), by_channels(pass_out, h));
    launch_parts(at.grid, of, |_, (mut x, mut kept, mut pass_out)| {
        for tok in 0..nt {
            let x = mine(&mut x, tok);
            match pass.checked_sub(1) {
                None => mine(&mut kept, tok).copy_from_slice(x),
                Some(before) => {
                    mine(&mut pass_out, before * b + tok).copy_from_slice(x);
                    x.copy_from_slice(held(&kept, tok));
                }
            }
        }
    })
}

/// The partial sums of the mix that the output is.
pub fn final_sums(env: &[Env], blocks: Blocks, x: &[f32], arena: &[f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let at = &env[0];
    let (h, b, (first, count)) = (at.d.h, at.d.b, at.run.wanted());
    if count == 0 {
        return Ok(());
    }
    let width = 2 * (blocks.n + 1);
    // a thread has the same channels as where it writes some
    let channels = by_channels::<f32>(&mut [], h);
    summed(at.grid, Sums::new(scratch, at.threads, count * width), out, channels, |_, sums, channels| {
        let r = channels.columns();
        let q = [&at.w.out_q[r.clone()]];
        for (tok, sums) in (first..).zip(sums.chunks_exact_mut(width)) {
            for j in 0..blocks.n {
                math::dots(at.simd, part(arena, (blocks.ids[j] as usize * b + tok) * h, &r), &q, &mut sums[2 * j..2 * j + 2]);
            }
            math::dots(at.simd, part(x, tok * h, &r), &q, &mut sums[2 * blocks.n..]);
        }
    })
}

/// The mix that the output is, and the partial sums of its squares.
#[allow(clippy::too_many_arguments)]
pub fn final_mix(
    env: &[Env], blocks: Blocks, s0: &[f32], s1: &[f32], x: &[f32], arena: &[f32], to: &mut [f32], scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let at = &env[0];
    let (h, b, n, (first, count)) = (at.d.h, at.d.b, at.d.n, at.run.wanted());
    if count == 0 {
        return Ok(());
    }
    let (states, width) = (blocks.n + 1, 2 * (blocks.n + 1));
    let (coefs, scratch) = scratch.split_at_mut(count * 32);
    for i in 0..count {
        let s = |j: usize| s0[i * width + j] + s1[i * width + j];
        mix_weights(n, |j| (s(2 * j), s(2 * j + 1)), &mut coefs[i * 32..i * 32 + states]);
    }
    let coefs = &*coefs;
    summed(at.grid, Sums::new(scratch, at.threads, count), out, by_channels(to, h), |_, sums, mut to| {
        let r = to.columns();
        for (i, sum) in sums.iter_mut().enumerate() {
            let tok = first + i;
            let mut list: [&[f32]; 25] = [&[]; 25];
            for j in 0..blocks.n {
                list[j] = part(arena, (blocks.ids[j] as usize * b + tok) * h, &r);
            }
            list[states - 1] = part(x, tok * h, &r);
            *sum = math::combine(at.simd, &list[..states], &coefs[i * 32..], To::Cache, mine(&mut to, i));
        }
    })
}

/// The input of the unembedding, normalized, whole, of each wanted token into `all`, and the first's into `shared` too, if
/// that has room.
#[allow(clippy::too_many_arguments)]
pub fn final_in(env: &[Env], s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], all: &mut [f32], shared: &mut [f32]) -> Looped {
    let at = &env[0];
    let (h, n, (_, count)) = (at.d.h, at.d.n, at.run.wanted());
    if count == 0 {
        return Ok(());
    }
    // the halves of a token's are two rows
    launch_parts(at.grid, (by_channels(all, h), by_channels(shared, h)), |_, (mut to, mut also)| {
        let r = to.columns();
        for i in 0..count {
            let f = 1.0 / ((s0[i] + s1[i]) / n as f32 + at.hp.eps).sqrt();
            for (half, a) in [a0, a1].into_iter().enumerate() {
                let (from, w) = (part(a, i * h, &r), part(&at.w.out_norm, half * h, &r));
                math::scaled_nt(at.simd, from, f, w, mine(&mut to, 2 * i + half));
                if let (0, Some(also)) = (i, also.row_mut(half)) {
                    math::scaled_nt(at.simd, from, f, w, also);
                }
            }
        }
        math::fence(at.simd);
    })
}

/// Logits that a thread caps at a time.
const CAP: usize = 4096;

/// The logits of the wanted tokens that the place's rows of the unembedding give, capped; but for the last, which the GPU
/// makes.
pub fn unembed(env: &[Env], all: &[f32], logits: &mut [f32]) -> Looped {
    let at = &env[0];
    let (n, width, (_, count)) = (at.d.n, at.d.vocab, at.run.wanted());
    if count == 0 {
        return Ok(());
    }
    let m = at.w.unembed.but(at.gpu().vocab);
    // a token's a row
    let logits = &mut logits[..count * width];
    let y = at_columns(&mut *logits, width, 0..m.rows());
    products(at.grid, at.simd, count, [Product { m, x: all, xw: n, y, ring: Ring::PLAIN }])?;
    let chunks = m.rows().div_ceil(CAP);
    let items = Items::new(count * chunks, at_columns(logits, width, 0..m.rows()).by_tiles(1, CAP));
    launch(at.grid, |_| {
        for (i, mut logits) in &items {
            math::softcap(at.simd, mine(&mut logits, i / chunks), at.hp.softcap);
        }
    })
}

/// The logits that the GPU made for the place, capped, to their place after the others.
pub fn cap(env: &[Env], of_gpu: &[f32], logits: &mut [f32]) -> Looped {
    let at = &env[0];
    let (of, (_, count)) = (at.gpu().vocab, at.run.wanted());
    if count == 0 || of == 0 {
        return Ok(());
    }
    let logits = &mut logits[at.w.unembed.rows() - of..][..of];
    let items = Items::new(of.div_ceil(CAP), Rows::new(logits, of).by_columns(CAP));
    launch(at.grid, |_| {
        for (_, mut logits) in &items {
            let r = logits.columns();
            let to = mine(&mut logits, 0);
            to.copy_from_slice(&of_gpu[r]);
            math::softcap(at.simd, to, at.hp.softcap);
        }
    })
}
