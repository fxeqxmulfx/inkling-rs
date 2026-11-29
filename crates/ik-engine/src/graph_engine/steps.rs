//! The calls of the graph: what a place does of each layer visit, given the memory that it reads and writes.
//!
//! The channels of a token's vectors are in halves at the two places, and a thread of a place has the same of them in
//! each call, so that it finds them in its own cache. What a call needs of all channels, a norm or the score of a mix, is
//! a sum over them: each place makes its part, and both read the two. A vector that a matrix takes whole is gathered at
//! each place that has rows of the matrix.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use kernite_cpu::{Grid, launch};

use super::gpu::Share;
use super::math::{self, CTRL, CTRL_BLOCK, GATES, To};
use super::place::{Count, Looped, Out, Product, Ring, Sums, items, products, split};
use super::weights::{Experts, LayerW, Weights};
use super::{ATT_BATCH, Dims, KC, SEG};
use crate::cpu_attn::{DIM, HEADS, KV_HEADS, N_REL, Partial, ROW, Scored, rows_scored};
use crate::cpu_batch::dot_rows;
use crate::cpu_engine::finish_head;
use crate::cpu_math::Simd;
use crate::experts::Mat;
use crate::g4;
use crate::hp::Hp;

/// What a run is of, which the host writes before it: how many tokens, the position of the first, the first row of the
/// convolutions' rings, and the logits that are wanted.
#[derive(Default)]
pub struct Ctl {
    tokens: AtomicUsize,
    pos: AtomicUsize,
    start: AtomicUsize,
    want: AtomicUsize,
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

impl Ctl {
    /// The next run is of `tokens` tokens from position `pos` on, with the rings' first rows at `start`.
    pub fn set(&self, tokens: usize, pos: usize, start: usize, want: Want) {
        self.tokens.store(tokens, Relaxed);
        self.pos.store(pos, Relaxed);
        self.start.store(start, Relaxed);
        self.want.store(want as usize, Relaxed);
    }
    pub fn tokens(&self) -> usize {
        self.tokens.load(Relaxed)
    }
    fn pos(&self) -> usize {
        self.pos.load(Relaxed)
    }
    fn start(&self) -> usize {
        self.start.load(Relaxed)
    }
    /// The first of the tokens whose logits are wanted, and how many they are.
    pub fn wanted(&self) -> (usize, usize) {
        let nt = self.tokens();
        match self.want.load(Relaxed) {
            0 => (nt, 0),
            1 => (nt - 1, 1),
            _ => (0, nt),
        }
    }
}

/// A place, and what a call there needs besides memory.
#[derive(Clone, Copy)]
pub struct Here<'e> {
    /// The place: 0 or 1.
    pub p: usize,
    pub grid: Grid<'e>,
    /// The threads of the grid.
    pub threads: usize,
    pub simd: Simd,
    pub hp: &'e Hp,
    pub d: Dims,
    pub ctl: &'e Ctl,
    pub w: &'e Weights<'e>,
    /// What the GPU makes of a run of one token.
    pub share: Share,
}

impl<'e> Here<'e> {
    /// What the GPU makes of this run.
    fn gpu(&self) -> Share {
        if self.ctl.tokens() == 1 { self.share } else { Share::default() }
    }

    /// Runs f(thread, its channels of the place's) on each thread.
    fn each(&self, f: impl Fn(usize, std::ops::Range<usize>) + Sync) -> Looped {
        split(self.grid, self.d.h, 16, f)
    }

    /// Row i of a ring of rows `width` wide: 0..3 are the state of the token before the run's first, and 3 + t the input
    /// of its token t.
    fn ring(&self, i: usize, width: usize) -> std::ops::Range<usize> {
        let r = (self.ctl.start() + i) % self.d.cap;
        r * width..(r + 1) * width
    }

    /// The rows of a ring that the tokens' inputs go to.
    fn inputs(&self, width: usize) -> Ring {
        Ring { first: self.ctl.start() + 3, of: self.d.cap, width }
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

/// A visit of a layer, at a place.
#[derive(Clone, Copy)]
pub struct Visit<'e> {
    pub at: Here<'e>,
    pub l: &'e LayerW<'e>,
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

/// Floats a token of each call's partial sums.
pub const MIX_SUMS: usize = 128;
pub const MIX_PARTS: usize = 8 + 6 * GATES;
pub const CONTROL_SUMS: usize = 4;
pub const FFN_SUMS: usize = 64;
pub const FFN_PARTS: usize = 8 + 2 * GATES;

/// The message that each controller takes (q, k, v, the experts' input), by the order of their queries.
const MSG: [usize; 4] = [0, 2, 3, 1];

impl<'e> Visit<'e> {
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

    fn lp(&self) -> &'e super::weights::LoopW<'e> {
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

/// The partial sums of the visit's mixes, for its messages and the attention's inputs; and the layer's input kept, for
/// the residual or as a block's.
pub fn mix_sums(v: Visit, x: &[f32], pass_out: &[f32], arena: &mut [f32], inp: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.ctl.tokens(), v.at.simd);
    let (m, a, _) = v.states();
    let width = v.mix_width();
    assert!(width <= MIX_SUMS);
    let sums = Sums::new(scratch, v.at.threads, nt * width);
    let (arena, inp) = (Out::new(arena), Out::new(inp));
    v.at.each(|t, r| {
        // SAFETY: the thread's own sums; and of the arena and of inp, it reaches its own channels alone
        let mine = unsafe { sums.mine(t) };
        let block = |id: u8, tok: usize| unsafe { arena.part((id as usize * b + tok) * h + r.start, r.len()) };
        for (tok, mine) in mine.chunks_exact_mut(width.max(1)).enumerate().take(nt) {
            let x = part(x, tok * h, &r);
            let mut at = 0;
            if v.looped {
                let q: [&[f32]; 4] = v.lp().msg_q.map(|q| &q[r.clone()]);
                for j in 0..m {
                    let s = if j < v.bank.n { &*block(v.bank.ids[j], tok) } else { part(pass_out, (v.pass * b + tok) * h, &r) };
                    math::dots(simd, s, &q, &mut mine[at..at + 5]);
                    at += 5;
                }
            }
            let mut q: [&[f32]; 3] = [&[]; 3];
            for (to, q) in q.iter_mut().zip(&v.l.attn_q) {
                *to = &q[r.clone()];
            }
            let q = &q[..v.l.attn_q.len()];
            for j in 0..a {
                let s = if j < v.blocks.n { &*block(v.blocks.ids[j], tok) } else { x };
                math::dots(simd, s, q, &mut mine[at..at + 1 + q.len()]);
                at += 1 + q.len();
            }
        }
        for tok in 0..nt {
            let x = part(x, tok * h, &r);
            match v.starts {
                Some(id) => block(id as u8, tok).copy_from_slice(x),
                // SAFETY: as above
                None => unsafe { inp.part(tok * h + r.start, r.len()) }.copy_from_slice(x),
            }
        }
    })?;
    if width > 0 {
        sums.total(&mut out[..nt * width]);
    }
    Ok(())
}

/// The mixes: the visit's messages, and the attention's inputs; and the partial sums that come of them: of the squares of
/// each, for its norm, and, of a visit that has controllers, of the q, k and v controllers' down products.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    v: Visit, s0: &[f32], s1: &[f32], x: &[f32], pass_out: &[f32], arena: &[f32], msgs: &mut [f32], mixed: &mut [f32], scratch: &mut [f32], out: &mut [f32],
) -> Looped {
    let (h, b, nt, simd, n) = (v.at.d.h, v.at.d.b, v.at.ctl.tokens(), v.at.simd, v.at.d.n);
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
    {
        let sums = Sums::new(scratch, v.at.threads, nt * 8);
        let (msgs, mixed) = (Out::new(&mut *msgs), Out::new(&mut *mixed));
        v.at.each(|t, r| {
            // SAFETY: the thread's own sums; and of msgs and mixed, it reaches its own channels alone
            let mine = unsafe { sums.mine(t) };
            for tok in 0..nt {
                let (coefs, mine) = (&coefs[tok * 7 * 32..], &mut mine[tok * 8..tok * 8 + 8]);
                let mut list: [&[f32]; 25] = [&[]; 25];
                if v.looped {
                    for j in 0..v.bank.n {
                        list[j] = part(arena, (v.bank.ids[j] as usize * b + tok) * h, &r);
                    }
                    list[m - 1] = part(pass_out, (v.pass * b + tok) * h, &r);
                    for q in 0..4 {
                        // SAFETY: as above
                        let to = unsafe { msgs.part((q * b + tok) * h + r.start, r.len()) };
                        mine[3 + q] = math::combine(simd, &list[..m], &coefs[q * 32..], To::Memory, to);
                    }
                }
                if nq == 0 {
                    mine[0] = math::sum_sq(simd, part(x, tok * h, &r));
                    continue;
                }
                for j in 0..v.blocks.n {
                    list[j] = part(arena, (v.blocks.ids[j] as usize * b + tok) * h, &r);
                }
                list[a - 1] = part(x, tok * h, &r);
                for q in 0..nq {
                    // SAFETY: as above
                    let to = unsafe { mixed.part((q * b + tok) * h + r.start, r.len()) };
                    mine[q] = math::combine(simd, &list[..a], &coefs[(4 + q) * 32..], kept, to);
                }
            }
            math::fence(simd);
        })?;
        let mut total = [0f32; 8 * 96];
        sums.total(&mut total[..nt * 8]);
        for tok in 0..nt {
            out[tok * MIX_PARTS..tok * MIX_PARTS + 8].copy_from_slice(&total[tok * 8..tok * 8 + 8]);
        }
    }
    if !v.looped {
        return Ok(());
    }
    // the controllers' down products, of the input and of the message
    let (lp, out) = (v.lp(), Out::new(out));
    let of: [Product; 6] = std::array::from_fn(|i| {
        let (c, part) = (i / 2, i % 2);
        let x: &[f32] = if part == 0 { &mixed[cur_of(&v, c) * b * h..] } else { &msgs[MSG[c] * b * h..] };
        Product { m: lp.down[c][part], x, xw: h, y: out.from(8 + i * GATES), yr: Ring::plain(MIX_PARTS) }
    });
    products(v.at.grid, simd, nt, &of)
}

/// The elements `r` of those from `from` on.
#[inline]
fn part<'a>(of: &'a [f32], from: usize, r: &std::ops::Range<usize>) -> &'a [f32] {
    &of[from + r.start..from + r.end]
}

/// Which of the mixed vectors controller `c`'s input is, or the c-th of the attention's inputs with no controllers.
fn cur_of(v: &Visit, c: usize) -> usize {
    if v.l.swa || v.l.attn_q.is_empty() { 0 } else { c }
}

/// 1 / sqrt(ss / n + eps), the factor of an rms norm.
fn norm_of(v: &Visit, ss: f32) -> f32 {
    1.0 / (ss / v.at.d.n as f32 + v.at.hp.eps).sqrt()
}

/// The outputs of the q, k and v controllers, and the partial sums of their squares.
#[allow(clippy::too_many_arguments)]
pub fn control(v: Visit, s0: &[f32], s1: &[f32], msgs: &[f32], mixed: &[f32], ctl: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let nt = v.at.ctl.tokens();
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
    let of: [Controller; 3] = std::array::from_fn(|c| Controller {
        w: v.lp().out[c],
        cur: &mixed[cur_of(&v, c) * b..],
        msg: &msgs[MSG[c] * b..],
    });
    controllers(&v, &of, gates, ctl, scratch, &mut out[..nt * CONTROL_SUMS])
}

/// A controller's output weights at the place's channels, and its input and its message there.
struct Controller<'a> {
    w: &'a [u16],
    cur: &'a [f32],
    msg: &'a [f32],
}

/// The outputs of the controllers, one after another at `to`, each for all tokens, by `gates` [token][controller], and the
/// partial sums of their squares [token][CONTROL_SUMS].
fn controllers(v: &Visit, of: &[Controller], gates: &[f32], to: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.ctl.tokens(), v.at.simd);
    let sums = Sums::new(scratch, v.at.threads, nt * CONTROL_SUMS);
    let (blocks, to, next) = (h / CTRL, Out::new(to), Count::default());
    launch(v.at.grid, |at| {
        // SAFETY: the thread's own
        let mine = unsafe { sums.mine(at.thread() as usize) };
        while let Some(i) = next.take(of.len() * blocks) {
            let (c, k) = (i / blocks, i % blocks);
            let (it, w) = (&of[c], &of[c].w[k * CTRL_BLOCK..(k + 1) * CTRL_BLOCK]);
            for tok in 0..nt {
                let r = tok * h + k * CTRL..tok * h + (k + 1) * CTRL;
                let gate = &gates[(tok * of.len() + c) * GATES..][..GATES];
                // SAFETY: the block of the controller and token is this item's alone
                let to = unsafe { to.part(c * b * h + r.start, CTRL) };
                math::ctrl_out(simd, w, gate, &it.cur[r.clone()], &it.msg[r], to);
                mine[tok * CONTROL_SUMS + c] += math::sum_sq(simd, to);
            }
        }
    })?;
    sums.total(out);
    Ok(())
}

/// Which of the attention's inputs the place takes: one of all three, or the q's and the k's or v's.
fn taken(v: &Visit) -> ([usize; 2], usize) {
    ([0, 1 + v.at.p], if v.l.swa && !v.looped { 1 } else { 2 })
}

/// The inputs of the attention that the place takes, normalized, whole, into `ins`, and the q's of the first token into
/// `shared` too, if that has room. `s0` and `s1` have the partial sums of the inputs' squares, `width` apart, and `a0` and
/// `a1` the inputs' halves.
#[allow(clippy::too_many_arguments)]
pub fn inputs(v: Visit, width: usize, s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], ins: &mut [f32], shared: &mut [f32]) -> Looped {
    let (h, n, b, nt, simd) = (v.at.d.h, v.at.d.n, v.at.d.b, v.at.ctl.tokens(), v.at.simd);
    let (kinds, count) = taken(&v);
    let source = |j: usize| if v.looped { j } else { cur_of(&v, j) };
    let (to, also) = (Out::new(ins), Out::new(shared));
    v.at.each(|_, r| {
        for (i, &j) in kinds[..count].iter().enumerate() {
            let norm = v.l.in_norms[if v.l.swa { 0 } else { j }];
            for tok in 0..nt {
                let f = norm_of(&v, s0[tok * width + source(j)] + s1[tok * width + source(j)]);
                for (half, a) in [a0, a1].into_iter().enumerate() {
                    let from = part(a, (source(j) * b + tok) * h, &r);
                    let w = part(norm, half * h, &r);
                    // SAFETY: the thread's own channels of the half
                    let to = unsafe { to.part((i * b + tok) * n + half * h + r.start, r.len()) };
                    math::scaled_nt(simd, from, f, w, to);
                    if i + tok == 0 && also.len() > 0 {
                        // SAFETY: as above
                        math::scaled_nt(simd, from, f, w, unsafe { also.part(half * h + r.start, r.len()) });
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
pub fn project(v: Visit, ins: &[f32], g: &mut [f32], ring: &mut [f32]) -> Looped {
    let (n, d, nt) = (v.at.d.n, v.at.d, v.at.ctl.tokens());
    let (_, count) = taken(&v);
    let share = v.at.gpu();
    let m = if share.on { v.l.g.but(v.l.g.rows() - (d.hq - share.heads * DIM)) } else { v.l.g };
    products(
        v.at.grid,
        v.at.simd,
        nt,
        &[
            Product { m, x: ins, xw: n, y: Out::new(g), yr: Ring::plain(d.gw) },
            Product { m: v.l.kv, x: &ins[(count - 1) * d.b * n..], xw: n, y: Out::new(ring), yr: v.at.inputs(d.kw) },
        ],
    )
}

/// The place that has the K and V rows of position `pos`, and which of the rows of a slot there it is.
fn kv_row(pos: usize) -> (usize, usize) {
    let c = pos / KC;
    (c % 2, c / 2 * KC + pos % KC)
}

/// The clips of the place's queries and relative states, as the scoring takes them, the queries times its scale; and the
/// short convolution, the clip or norm, and the f16 rows of K at place 0, of V at place 1, which go to the two places.
/// `early` has what the GPU made for the place: the last heads' queries, and the relative states.
#[allow(clippy::too_many_arguments)]
pub fn heads(v: Visit, g: &[f32], early: &[f32], ring: &[f32], qs: &mut [f32], rs: &mut [f32], kv0: &mut [u16], kv1: &mut [u16]) -> Looped {
    let (d, hp, nt, simd, pos0) = (v.at.d, v.at.hp, v.at.ctl.tokens(), v.at.simd, v.at.ctl.pos());
    let (qs, rs, kv) = (Out::new(qs), Out::new(rs), [Out::new(kv0), Out::new(kv1)]);
    let taps = !v.l.swa;
    let cscale = 1.0 / (((if taps { 2 } else { 1 }) * hp.n_conv + 1) as f32).sqrt();
    let scale = 1.0 / (DIM as f32).sqrt();
    let each = d.hh + KV_HEADS;
    let share = v.at.gpu();
    items(v.at.grid, nt * each, |i| {
        let (tok, i) = (i / each, i % each);
        if i < d.hh {
            let post = if v.l.swa { 1.0 } else { hp.tau(pos0 + tok) };
            let g = &g[tok * d.gw..(tok + 1) * d.gw];
            // SAFETY: the head of the token is this item's alone
            let (q, r) = unsafe { (qs.part(tok * d.hq + i * DIM, DIM), rs.part(tok * d.hr + i * N_REL, N_REL)) };
            // the first heads' queries are here, and those after them the GPU's
            let of_q = match i.checked_sub(d.hh - share.heads) {
                None => &g[i * DIM..(i + 1) * DIM],
                Some(i) => &early[i * DIM..(i + 1) * DIM],
            };
            let of_r = if share.on { &early[share.heads * DIM..] } else { &g[2 * d.hq..] };
            clip(simd, of_q, &v.l.q_clip[i * DIM..(i + 1) * DIM], hp.qk_clip, post * scale, q);
            clip(simd, &of_r[i * N_REL..][..N_REL], &v.l.rel_clip[i * N_REL..(i + 1) * N_REL], hp.rel_clip, post, r);
            return;
        }
        let i = i - d.hh;
        let c = i * DIM..(i + 1) * DIM;
        let row = |j: usize| &ring[v.at.ring(tok + j, d.kw)];
        let w: [&[f32]; 4] = std::array::from_fn(|j| part(v.l.kv_conv, j * d.kv, &c));
        let (h, x) = ([&row(0)[c.clone()], &row(1)[c.clone()], &row(2)[c.clone()]], row(3));
        let mut o = [0f32; DIM];
        let t: Option<&[f32; 4]> = if taps { x[d.kv + 4 * i..].first_chunk() } else { None };
        math::conv(simd, h, &x[c.clone()], w, t, cscale, &mut o);
        let ss = math::sum_sq(simd, &o);
        let f = match v.at.p {
            0 => (hp.qk_clip / (ss.sqrt() + 1e-6)).clamp(0.0, 1.0),
            _ => 1.0 / (ss / DIM as f32 + hp.eps).sqrt(),
        };
        math::scale(simd, &mut o, f);
        let (place, r) = kv_row(pos0 + tok);
        // SAFETY: the KV head of the token's row is this item's alone
        let to = unsafe { kv[place].part(r * ROW + c.start, DIM) };
        math::to_f16(simd, &o, to);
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
    v: Visit, q0: &[f32], q1: &[f32], r0: &[f32], r1: &[f32], g0: &[f32], g1: &[f32], early: &[f32], kr: &[u16], vr: &[u16], all: &mut [f32],
    parts: &mut [Partial], out: &mut [Partial],
) -> Looped {
    let (d, hp, nt, pos0, simd) = (v.at.d, v.at.hp, v.at.ctl.tokens(), v.at.ctl.pos(), v.at.simd);
    let (hh, share) = (d.hh, v.at.gpu());
    {
        // the queries of the two places' heads, gathered
        let to = Out::new(&mut *all);
        split(v.at.grid, HEADS, 1, |t, heads| {
            for tok in 0..nt {
                for head in heads.clone() {
                    let q = if head < hh { q0 } else { q1 };
                    // SAFETY: the head of the token is this thread's alone
                    let to = unsafe { to.part(tok * QUERY + head * DIM, DIM) };
                    math::copy_nt(simd, &q[tok * d.hq + head % hh * DIM..][..DIM], to);
                }
                if t == 0 {
                    // SAFETY: they are the first thread's alone
                    let (rt, sinks) = unsafe { to.part(tok * QUERY + HEADS * DIM, (N_REL + 1) * HEADS) }.split_at_mut(N_REL * HEADS);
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
        Scored { qs, rt: &rest[..N_REL * HEADS], sink: &rest[N_REL * HEADS..], proj: v.l.rel_proj, extent, pos: pos0 + tok }
    };
    let width = ATT_BATCH * HEADS;
    let parts = Out::new(parts);
    assert!(out.len() >= nt * HEADS);
    let out = Out::new(out);
    for sub in (0..nt).step_by(ATT_BATCH) {
        let tn = (nt - sub).min(ATT_BATCH);
        // the chunks of the rows that the tokens attend to, every other of which is here
        let (first, last) = ((pos0 + sub + 1).saturating_sub(window), pos0 + sub + tn - 1);
        let c0 = first / KC + usize::from(first / KC % 2 != v.at.p);
        let chunks = if c0 > last / KC { 0 } else { (last / KC - c0) / 2 + 1 };
        let next = Count::default();
        launch(v.at.grid, |at| {
            // SAFETY: the thread's own partials
            let mine = unsafe { parts.part(at.thread() as usize * width, tn * HEADS) };
            mine.fill(Partial::EMPTY);
            while let Some(i) = next.take(chunks * (KC / SEG)) {
                let c = c0 + 2 * (i / (KC / SEG));
                let (p0, p1) = (c * KC + i % (KC / SEG) * SEG, c * KC + (i % (KC / SEG) + 1) * SEG);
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
        split(v.at.grid, tn * HEADS, 1, |_, r| {
            for i in r {
                let mut total = Partial::EMPTY;
                for t in 0..v.at.threads {
                    // SAFETY: the loop that writes them has ended
                    total.merge(&unsafe { parts.part(t * width + i, 1) }[0]);
                }
                // SAFETY: the head of the token is this thread's alone, and inside `out`, which has all of them
                unsafe { out.set(sub * HEADS + i, total) };
            }
        })?;
    }
    Ok(())
}

/// The attention's outputs of the place's heads, times their gates, into `att`: from the two places' partials. `gates` has
/// the gates that the GPU made for the place.
pub fn gate(v: Visit, p0: &[Partial], p1: &[Partial], g: &[f32], gates: &[f32], att: &mut [f32]) -> Looped {
    let (d, nt, share) = (v.at.d, v.at.ctl.tokens(), v.at.gpu());
    let att = Out::new(att);
    split(v.at.grid, nt * d.hh, 1, |_, r| {
        for i in r {
            let (tok, head) = (i / d.hh, i % d.hh);
            let at = tok * HEADS + v.at.p * d.hh + head;
            let mut total = p0[at];
            total.merge(&p1[at]);
            // SAFETY: the head of the token is this thread's alone
            let to = unsafe { att.part(tok * d.hq + head * DIM, DIM) };
            finish_head(&total, to);
            let of = if share.on { gates } else { &g[tok * d.gw + d.hq..] };
            math::mul_sigmoid(v.at.simd, to, &of[head * DIM..][..DIM]);
        }
    })
}

/// The attention's outputs of all heads, gathered, into `all`, and those of the first token into `shared` too, if that has
/// room.
pub fn gather(v: Visit, a0: &[f32], a1: &[f32], all: &mut [f32], shared: &mut [f32]) -> Looped {
    let (d, nt) = (v.at.d, v.at.ctl.tokens());
    let (to, also) = (Out::new(all), Out::new(shared));
    split(v.at.grid, d.hq, 16, |_, r| {
        for tok in 0..nt {
            for (half, a) in [a0, a1].into_iter().enumerate() {
                // SAFETY: the thread's own floats of the half
                let to = unsafe { to.part(tok * d.nh + half * d.hq + r.start, r.len()) };
                math::copy_nt(v.at.simd, part(a, tok * d.hq, &r), to);
                if tok == 0 && also.len() > 0 {
                    // SAFETY: as above
                    math::copy_nt(v.at.simd, part(a, 0, &r), unsafe { also.part(half * d.hq + r.start, r.len()) });
                }
            }
        }
        math::fence(v.at.simd);
    })
}

/// The attention's output projection at the place's channels, into the ring of the convolution after it; but for the
/// last, which the GPU makes.
pub fn output(v: Visit, all: &[f32], ring: &mut [f32]) -> Looped {
    let (d, nt) = (v.at.d, v.at.ctl.tokens());
    let m = v.l.wo.but(v.at.gpu().output);
    products(v.at.grid, v.at.simd, nt, &[Product { m, x: all, xw: d.nh, y: Out::new(ring), yr: v.at.inputs(d.h) }])
}

/// The rows of a convolution's ring that token `tok` reads, at the channels `r`: the 3 before it, and its own.
fn conv_rows<'a>(v: &Visit, ring: &'a [f32], tok: usize, r: &std::ops::Range<usize>) -> ([&'a [f32]; 3], &'a [f32]) {
    let row = |j: usize| part(ring, v.at.ring(tok + j, v.at.d.h).start, r);
    ([row(0), row(1), row(2)], row(3))
}

/// The outputs of the attention that the GPU made, at the place's last channels, come to the row of the ring that the
/// token's are in: those of the channels `r`.
fn take(v: &Visit, ring: &Out<f32>, from: &[f32], r: &std::ops::Range<usize>) {
    let first = v.at.d.h - v.at.gpu().output;
    let (a, b) = (r.start.max(first), r.end.max(first));
    // SAFETY: the thread's own channels
    unsafe { ring.part(v.at.ring(3, v.at.d.h).start + a, b - a) }.copy_from_slice(&from[a - first..b - first]);
}

/// The weights of a convolution of the place's channels, at the channels `r`.
fn conv_weights<'a>(v: &Visit, w: &'a [f32], r: &std::ops::Range<usize>) -> [&'a [f32]; 4] {
    let h = v.at.d.h;
    std::array::from_fn(|j| part(w, j * h, r))
}

/// The short convolution after the attention, and the residual: the residual stream, and the partial sums of the mix that
/// the experts' input is. `of_gpu` has the last channels of the convolution's input, where the GPU makes them.
#[allow(clippy::too_many_arguments)]
pub fn post(v: Visit, ring: &mut [f32], of_gpu: &[f32], inp: &[f32], arena: &[f32], x: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, nt, simd) = (v.at.d.h, v.at.d.b, v.at.ctl.tokens(), v.at.simd);
    let scale = 1.0 / ((v.at.hp.n_conv + 1) as f32).sqrt();
    let width = 2 * (v.after.n + 1);
    assert!(width <= FFN_SUMS);
    let sums = Sums::new(scratch, v.at.threads, nt * width);
    let (x, ring) = (Out::new(x), Out::new(ring));
    let takes = v.at.gpu().output > 0;
    v.at.each(|t, r| {
        // SAFETY: the thread's own sums and channels
        let mine = unsafe { sums.mine(t) };
        let w = conv_weights(&v, v.l.post_conv, &r);
        let q = [&v.l.ffn_q[r.clone()]];
        if takes {
            take(&v, &ring, of_gpu, &r);
        }
        for (tok, mine) in mine.chunks_exact_mut(width).enumerate() {
            let row = |j: usize| -> &[f32] {
                // SAFETY: the thread's own channels, which nothing writes now
                unsafe { ring.part(v.at.ring(tok + j, h).start + r.start, r.len()) }
            };
            let (hist, a) = ([row(0), row(1), row(2)], row(3));
            // SAFETY: as above
            let x = unsafe { x.part(tok * h + r.start, r.len()) };
            match v.starts {
                None => math::conv_add(simd, hist, a, w, scale, Some(part(inp, tok * h, &r)), x),
                Some(_) => math::conv(simd, hist, a, w, None, scale, x),
            }
            for j in 0..v.after.n {
                math::dots(simd, part(arena, (v.after.ids[j] as usize * b + tok) * h, &r), &q, &mut mine[2 * j..2 * j + 2]);
            }
            math::dots(simd, x, &q, &mut mine[2 * v.after.n..]);
        }
    })?;
    sums.total(&mut out[..nt * width]);
    Ok(())
}

/// The mix that the experts' input is, and the partial sums that come of it: of its squares and its message's, and, of a
/// visit that has controllers, of the controller's down products.
#[allow(clippy::too_many_arguments)]
pub fn ffn_mix(v: Visit, s0: &[f32], s1: &[f32], arena: &[f32], x: &[f32], msgs: &[f32], ffm: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, nt, simd, n) = (v.at.d.h, v.at.d.b, v.at.ctl.tokens(), v.at.simd, v.at.d.n);
    let (states, width) = (v.after.n + 1, 2 * (v.after.n + 1));
    let (coefs, scratch) = scratch.split_at_mut(nt * 32);
    for tok in 0..nt {
        let s = |i: usize| s0[tok * width + i] + s1[tok * width + i];
        mix_weights(n, |j| (s(2 * j), s(2 * j + 1)), &mut coefs[tok * 32..tok * 32 + states]);
    }
    let coefs = &*coefs;
    // all threads read the input of a controller
    let kept = if v.looped { To::Memory } else { To::Cache };
    {
        let sums = Sums::new(scratch, v.at.threads, nt * 2);
        let to = Out::new(&mut *ffm);
        v.at.each(|t, r| {
            // SAFETY: the thread's own sums and channels
            let mine = unsafe { sums.mine(t) };
            for (tok, mine) in mine.chunks_exact_mut(2).enumerate() {
                let mut list: [&[f32]; 25] = [&[]; 25];
                for j in 0..v.after.n {
                    list[j] = part(arena, (v.after.ids[j] as usize * b + tok) * h, &r);
                }
                list[states - 1] = part(x, tok * h, &r);
                // SAFETY: as above
                let to = unsafe { to.part(tok * h + r.start, r.len()) };
                mine[0] = math::combine(simd, &list[..states], &coefs[tok * 32..], kept, to);
                if v.looped {
                    mine[1] = math::sum_sq(simd, part(msgs, (MSG[3] * b + tok) * h, &r));
                }
            }
            math::fence(simd);
        })?;
        let mut total = [0f32; 2 * 96];
        sums.total(&mut total[..nt * 2]);
        for tok in 0..nt {
            out[tok * FFN_PARTS..tok * FFN_PARTS + 2].copy_from_slice(&total[tok * 2..tok * 2 + 2]);
        }
    }
    if !v.looped {
        return Ok(());
    }
    let (down, out) = (&v.lp().down[3], Out::new(out));
    let of = [
        Product { m: down[0], x: ffm, xw: h, y: out.from(8), yr: Ring::plain(FFN_PARTS) },
        Product { m: down[1], x: &msgs[MSG[3] * b * h..], xw: h, y: out.from(8 + GATES), yr: Ring::plain(FFN_PARTS) },
    ];
    products(v.at.grid, simd, nt, &of)
}

/// The output of the controller of the experts' input, and the partial sums of its squares.
#[allow(clippy::too_many_arguments)]
pub fn ffn_control(v: Visit, s0: &[f32], s1: &[f32], ffm: &[f32], msgs: &[f32], ffc: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let nt = v.at.ctl.tokens();
    let (gates, scratch) = scratch.split_at_mut(nt * GATES);
    for (tok, gates) in gates.chunks_exact_mut(GATES).enumerate() {
        let s = |i: usize| s0[tok * FFN_PARTS + i] + s1[tok * FFN_PARTS + i];
        let (fc, fm) = (norm_of(&v, s(0)), norm_of(&v, s(1)));
        for (g, to) in gates.iter_mut().enumerate() {
            *to = s(8 + g) * fc + s(8 + GATES + g) * fm;
        }
    }
    let of = [Controller { w: v.lp().out[3], cur: ffm, msg: &msgs[MSG[3] * v.at.d.b * v.at.d.h..] }];
    controllers(&v, &of, gates, ffc, scratch, &mut out[..nt * CONTROL_SUMS])
}

/// The experts' input, normalized, whole, into `xn`, and in the order of their rows into `xo`, where that is another; and
/// the place's half of the router's logits. `s0` and `s1` have the partial sums of the input's squares, `width` apart, and
/// `a0` and `a1` its halves.
#[allow(clippy::too_many_arguments)]
pub fn moe_input(v: Visit, width: usize, s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], xn: &mut [f32], xo: &mut [f32], rl: &mut [f32]) -> Looped {
    const G: usize = 128;
    let (h, n, nt, simd) = (v.at.d.h, v.at.d.n, v.at.ctl.tokens(), v.at.simd);
    {
        let (xn, xo) = (Out::new(&mut *xn), Out::new(xo));
        let groups = n / G;
        split(v.at.grid, nt * groups, 1, |_, r| {
            for i in r {
                let (tok, c) = (i / groups, i % groups * G);
                let f = norm_of(&v, s0[tok * width] + s1[tok * width]);
                let a = if c < h { &a0[tok * h + c..] } else { &a1[tok * h + c - h..] };
                // SAFETY: the group of the token is this thread's alone
                let (to, ordered) = unsafe { (xn.part(tok * n + c, G), xo.part(tok * n + c, G)) };
                let (mut y, mut o) = ([0f32; G], [0f32; G]);
                math::scaled(simd, &a[..G], f, &v.l.ffn_norm[c..c + G], &mut y);
                math::copy_nt(simd, &y, to);
                if v.l.gate_up.g4 {
                    g4::order_x(&y, &mut o);
                    math::copy_nt(simd, &o, ordered);
                }
            }
            math::fence(simd);
        })?;
    }
    products(v.at.grid, simd, nt, &[Product { m: v.l.router, x: xn, xw: n, y: Out::new(rl), yr: Ring::plain(v.l.router.rows()) }])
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
        g4_rows(simd, m, r0, rows, &[x.as_ptr()], &[x], out);
    } else {
        for (j, o) in out[..rows].iter_mut().enumerate() {
            *o = crate::cpu::dot_row(m, r0 + j, x);
        }
    }
}

/// The dots of rows r0..r0 + rows of `m` with up to 4 vectors in the layout's order: out [rows][vectors].
fn g4_rows(_: Simd, m: &Mat, r0: usize, rows: usize, xp: &[*const f32], xs: &[&[f32]], out: &mut [f32]) {
    let (qw, sw) = (m.k / 2, m.k / 16);
    assert!(m.q.len() >= (r0 + rows) * qw && m.s.len() >= (r0 + rows) * sw && out.len() >= rows * xp.len() && xs.iter().all(|x| x.len() >= m.k));
    // SAFETY: the slices hold what the rows need (checked), and each vector k floats; Simd proves the features
    unsafe { g4::rows(m.k, m.q.as_ptr().add(r0 * qw), m.s.as_ptr().add(r0 * sw), rows, xp, &mut out[..rows * xp.len()]) };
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
        let xp = xs.map(|x| x.as_ptr());
        g4_rows(simd, m, r0, rows, &xp[..nb], &xs[..nb], &mut tmp);
        for j in 0..rows {
            out[j * np + at..][..nb].copy_from_slice(&tmp[j * nb..(j + 1) * nb]);
        }
    }
}

/// Where value `i` of an expert's activations goes in the order of the rows of `down`.
#[inline]
fn act_pos(down: &Experts, i: usize) -> usize {
    if down.g4 { g4::x_pos(i) } else { i }
}

/// The route of each token, and the activations of its experts that the place's rows of gate_up give, at their places in
/// the order of down's rows: `act` [pair][n_ff], of one token a pair an expert.
pub fn gate_up(v: Visit, rl0: &[f32], rl1: &[f32], xn: &[f32], xo: &[f32], route_to: &mut [u32], act: &mut [f32]) -> Looped {
    let (hp, nt, simd, n, nff) = (v.at.hp, v.at.ctl.tokens(), v.at.simd, v.at.d.n, v.at.hp.n_ff_exp);
    let half = v.l.router.rows();
    for (tok, r) in route_to.chunks_exact_mut(ROUTE).enumerate().take(nt) {
        let (ids, bits) = r.split_at_mut(8);
        let mut wts = [0f32; 8];
        route(simd, [&rl0[tok * half..(tok + 1) * half], &rl1[tok * half..(tok + 1) * half]], v.l.router_bias, hp.w_scale, ids, &mut wts);
        for (b, w) in bits.iter_mut().zip(wts) {
            *b = w.to_bits();
        }
    }
    let (gu, dn) = (&v.l.gate_up, &v.l.down);
    let x = if gu.g4 { xo } else { xn };
    let act = Out::new(act);
    if nt == 1 {
        let ids = &route_to[..8];
        let chunks = gu.rows.div_ceil(GU_CHUNK);
        return items(v.at.grid, 8 * chunks, |i| {
            let (k, r0) = (i / chunks, i % chunks * GU_CHUNK);
            let e = ids[k] as usize;
            let rows = GU_CHUNK.min(gu.rows - r0);
            let (mut h, mut a) = ([0f32; GU_CHUNK], [0f32; GU_CHUNK / 2]);
            dots_of_one(simd, gu, &gu.of(e), r0, rows, &x[..n], &mut h);
            math::scale(simd, &mut h, gu.factor[e]);
            math::situ(simd, &h[..rows], hp.situ_beta, hp.situ_lb, &mut a[..rows / 2]);
            for (j, a) in a[..rows / 2].iter().enumerate() {
                // SAFETY: the pair of rows is this item's alone, and its place is inside the expert's activations
                unsafe { act.set(k * nff + act_pos(dn, (gu.first + r0) / 2 + j), *a) };
            }
        });
    }
    let p = pairs(route_to, nt, hp.n_expert);
    let chunks = gu.rows.div_ceil(GU_BATCH);
    items(v.at.grid, p.used.len() * chunks, |i| {
        let ((e, p0, np), r0) = (p.used[i / chunks], i % chunks * GU_BATCH);
        let rows = GU_BATCH.min(gu.rows - r0);
        let mut out = [0f32; GU_BATCH * 96];
        dots_of_many(simd, gu, &gu.of(e), r0, rows, |s| &x[p.of[p0 + s].0 * n..][..n], np, &mut out);
        for s in 0..np {
            let (mut h, mut a) = ([0f32; GU_BATCH], [0f32; GU_BATCH / 2]);
            for j in 0..rows {
                h[j] = out[j * np + s] * gu.factor[e];
            }
            math::situ(simd, &h[..rows], hp.situ_beta, hp.situ_lb, &mut a[..rows / 2]);
            for (j, a) in a[..rows / 2].iter().enumerate() {
                // SAFETY: as above
                unsafe { act.set((p0 + s) * nff + act_pos(dn, (gu.first + r0) / 2 + j), *a) };
            }
        }
    })
}

/// The experts' outputs at the place's channels, into the ring of the convolution after them, from the two places'
/// activations, which `all` takes whole.
pub fn down(v: Visit, a0: &[f32], a1: &[f32], route: &[u32], all: &mut [f32], ring: &mut [f32]) -> Looped {
    const G: usize = 128;
    let (hp, nt, simd, nff) = (v.at.hp, v.at.ctl.tokens(), v.at.simd, v.at.hp.n_ff_exp);
    let dn = &v.l.down;
    let (groups, half) = (nff / G, nff / 2);
    {
        let to = Out::new(&mut *all);
        split(v.at.grid, 8 * nt * groups, 1, |_, r| {
            for i in r {
                let (c, at) = (i % groups * G, i * G);
                // SAFETY: the group of the pair is this thread's alone
                let to = unsafe { to.part(at, G) };
                // the values of the group that place 0 has
                let mine = half.saturating_sub(c).min(G);
                if mine == 0 || mine == G {
                    math::copy_nt(simd, &if mine > 0 { a0 } else { a1 }[at..at + G], to);
                    continue;
                }
                let mut y = [0f32; G];
                y.copy_from_slice(&a0[at..at + G]);
                if dn.g4 {
                    // 8 blocks of 16 are the 8 lanes of 16 vectors
                    for (o, a) in y.chunks_exact_mut(8).zip(a1[at..at + G].chunks_exact(8)) {
                        o[mine / 16..].copy_from_slice(&a[mine / 16..]);
                    }
                } else {
                    y[mine..].copy_from_slice(&a1[at + mine..at + G]);
                }
                math::copy_nt(simd, &y, to);
            }
            math::fence(simd);
        })?;
    }
    let all = &*all;
    let (ring, rows_to) = (Out::new(ring), v.at.inputs(v.at.d.h));
    assert!((0..nt).all(|t| rows_to.at(t) + dn.rows <= ring.len()));
    if nt == 1 {
        let mats: [Mat; 8] = std::array::from_fn(|k| dn.of(route[k] as usize));
        let fs: [f32; 8] = std::array::from_fn(|k| dn.factor[route[k] as usize] * f32::from_bits(route[8 + k]));
        return items(v.at.grid, dn.rows.div_ceil(DN_CHUNK), |i| {
            let r0 = i * DN_CHUNK;
            let rows = DN_CHUNK.min(dn.rows - r0);
            let (mut acc, mut h) = ([0f32; DN_CHUNK], [0f32; DN_CHUNK]);
            for k in 0..8 {
                dots_of_one(simd, dn, &mats[k], r0, rows, &all[k * nff..(k + 1) * nff], &mut h);
                for (a, h) in acc[..rows].iter_mut().zip(&h) {
                    *a += fs[k] * h;
                }
            }
            // SAFETY: the rows are this item's alone
            unsafe { ring.part(rows_to.at(0) + r0, rows) }.copy_from_slice(&acc[..rows]);
        });
    }
    let p = pairs(route, nt, hp.n_expert);
    items(v.at.grid, dn.rows.div_ceil(DN_BATCH), |i| {
        let r0 = i * DN_BATCH;
        let rows = DN_BATCH.min(dn.rows - r0);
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
            for j in 0..rows {
                // SAFETY: as above, and inside the ring, as is checked
                unsafe { ring.set(rows_to.at(tok) + r0 + j, acc[j * nt + tok]) };
            }
        }
    })
}

/// The short convolution after the experts, onto the residual stream.
pub fn ffn_post(v: Visit, ring: &[f32], x: &mut [f32]) -> Looped {
    let (h, nt, simd) = (v.at.d.h, v.at.ctl.tokens(), v.at.simd);
    let scale = 1.0 / ((v.at.hp.n_conv + 1) as f32).sqrt();
    let x = Out::new(x);
    v.at.each(|_, r| {
        let w = conv_weights(&v, v.l.ffn_conv, &r);
        for tok in 0..nt {
            let (hist, m) = conv_rows(&v, ring, tok, &r);
            // SAFETY: the thread's own channels
            let x = unsafe { x.part(tok * h + r.start, r.len()) };
            math::conv_add(simd, hist, m, w, scale, None, x);
        }
    })
}

/// The tokens' embeddings, normalized, at the place's channels.
pub fn embed(at: Here, emb: &[f32], x: &mut [f32]) -> Looped {
    // BF16 weights under 1e-38 are subnormal, and an FMA with one takes a microcode assist
    launch(at.grid, |_| crate::team::flush_denormals())?;
    let (d, nt) = (at.d, at.ctl.tokens());
    let mut f = [0f32; 96];
    for (tok, f) in f[..nt].iter_mut().enumerate() {
        *f = 1.0 / (math::sum_sq(at.simd, &emb[tok * d.n..(tok + 1) * d.n]) / d.n as f32 + at.hp.eps).sqrt();
    }
    let x = Out::new(x);
    at.each(|_, r| {
        for (tok, f) in f[..nt].iter().enumerate() {
            let from = tok * d.n + at.p * d.h;
            // SAFETY: the thread's own channels
            let to = unsafe { x.part(tok * d.h + r.start, r.len()) };
            math::scaled(at.simd, part(emb, from, &r), *f, &at.w.tok_norm[r.clone()], to);
        }
    })
}

/// The loop's core begins: its first pass keeps the residual stream, and each other keeps that as the output of the pass
/// before, and goes back to the first one's.
pub fn turn(at: Here, pass: usize, x: &mut [f32], prelude: &mut [f32], pass_out: &mut [f32]) -> Looped {
    let (h, b, nt) = (at.d.h, at.d.b, at.ctl.tokens());
    let (x, prelude, pass_out) = (Out::new(x), Out::new(prelude), Out::new(pass_out));
    at.each(|_, r| {
        for tok in 0..nt {
            // SAFETY: the thread's own channels
            let (x, kept) = unsafe { (x.part(tok * h + r.start, r.len()), prelude.part(tok * h + r.start, r.len())) };
            if pass == 0 {
                kept.copy_from_slice(x);
            } else {
                // SAFETY: as above
                unsafe { pass_out.part(((pass - 1) * b + tok) * h + r.start, r.len()) }.copy_from_slice(x);
                x.copy_from_slice(kept);
            }
        }
    })
}

/// The partial sums of the mix that the output is.
pub fn final_sums(at: Here, blocks: Blocks, x: &[f32], arena: &[f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, (first, count)) = (at.d.h, at.d.b, at.ctl.wanted());
    if count == 0 {
        return Ok(());
    }
    let width = 2 * (blocks.n + 1);
    let sums = Sums::new(scratch, at.threads, count * width);
    at.each(|t, r| {
        // SAFETY: the thread's own
        let mine = unsafe { sums.mine(t) };
        let q = [&at.w.out_q[r.clone()]];
        for (i, mine) in mine.chunks_exact_mut(width).enumerate() {
            let tok = first + i;
            for j in 0..blocks.n {
                math::dots(at.simd, part(arena, (blocks.ids[j] as usize * b + tok) * h, &r), &q, &mut mine[2 * j..2 * j + 2]);
            }
            math::dots(at.simd, part(x, tok * h, &r), &q, &mut mine[2 * blocks.n..]);
        }
    })?;
    sums.total(&mut out[..count * width]);
    Ok(())
}

/// The mix that the output is, and the partial sums of its squares.
#[allow(clippy::too_many_arguments)]
pub fn final_mix(at: Here, blocks: Blocks, s0: &[f32], s1: &[f32], x: &[f32], arena: &[f32], to: &mut [f32], scratch: &mut [f32], out: &mut [f32]) -> Looped {
    let (h, b, n, (first, count)) = (at.d.h, at.d.b, at.d.n, at.ctl.wanted());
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
    let sums = Sums::new(scratch, at.threads, count);
    let to = Out::new(to);
    at.each(|t, r| {
        // SAFETY: the thread's own sums and channels
        let mine = unsafe { sums.mine(t) };
        for (i, mine) in mine.iter_mut().enumerate() {
            let tok = first + i;
            let mut list: [&[f32]; 25] = [&[]; 25];
            for j in 0..blocks.n {
                list[j] = part(arena, (blocks.ids[j] as usize * b + tok) * h, &r);
            }
            list[states - 1] = part(x, tok * h, &r);
            // SAFETY: as above
            let to = unsafe { to.part(i * h + r.start, r.len()) };
            *mine = math::combine(at.simd, &list[..states], &coefs[i * 32..], To::Cache, to);
        }
    })?;
    sums.total(&mut out[..count]);
    Ok(())
}

/// The input of the unembedding, normalized, whole, of each wanted token into `all`, and the first's into `shared` too, if
/// that has room.
#[allow(clippy::too_many_arguments)]
pub fn final_in(at: Here, s0: &[f32], s1: &[f32], a0: &[f32], a1: &[f32], all: &mut [f32], shared: &mut [f32]) -> Looped {
    let (h, n, (_, count)) = (at.d.h, at.d.n, at.ctl.wanted());
    if count == 0 {
        return Ok(());
    }
    let (to, also) = (Out::new(all), Out::new(shared));
    at.each(|_, r| {
        for i in 0..count {
            let f = 1.0 / ((s0[i] + s1[i]) / n as f32 + at.hp.eps).sqrt();
            for (half, a) in [a0, a1].into_iter().enumerate() {
                let w = part(at.w.out_norm, half * h, &r);
                // SAFETY: the thread's own channels of the half
                let to = unsafe { to.part(i * n + half * h + r.start, r.len()) };
                math::scaled_nt(at.simd, part(a, i * h, &r), f, w, to);
                if i == 0 && also.len() > 0 {
                    // SAFETY: as above
                    math::scaled_nt(at.simd, part(a, 0, &r), f, w, unsafe { also.part(half * h + r.start, r.len()) });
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
pub fn unembed(at: Here, all: &[f32], logits: &mut [f32]) -> Looped {
    let (n, width, (_, count)) = (at.d.n, at.d.vocab, at.ctl.wanted());
    if count == 0 {
        return Ok(());
    }
    let m = at.w.unembed.but(at.gpu().vocab);
    products(at.grid, at.simd, count, &[Product { m, x: all, xw: n, y: Out::new(&mut *logits), yr: Ring::plain(width) }])?;
    let chunks = m.rows().div_ceil(CAP);
    let logits = Out::new(logits);
    items(at.grid, count * chunks, |i| {
        let (t, from) = (i / chunks, i % chunks * CAP);
        // SAFETY: the chunk of the token's is this item's alone
        math::softcap(at.simd, unsafe { logits.part(t * width + from, CAP.min(m.rows() - from)) }, at.hp.softcap);
    })
}

/// The logits that the GPU made for the place, capped, to their place after the others.
pub fn cap(at: Here, of_gpu: &[f32], logits: &mut [f32]) -> Looped {
    let (of, (_, count)) = (at.gpu().vocab, at.ctl.wanted());
    if count == 0 || of == 0 {
        return Ok(());
    }
    let logits = Out::new(&mut logits[at.w.unembed.rows() - of..][..of]);
    items(at.grid, of.div_ceil(CAP), |i| {
        let r = i * CAP..((i + 1) * CAP).min(of);
        // SAFETY: the chunk is this item's alone
        let to = unsafe { logits.part(r.start, r.len()) };
        to.copy_from_slice(&of_gpu[r]);
        math::softcap(at.simd, to, at.hp.softcap);
    })
}
