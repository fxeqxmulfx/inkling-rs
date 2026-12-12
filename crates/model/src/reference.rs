//! The model's forward pass in plain Rust, one token at a time, with each weight as an f32: what the engine's kernels
//! compute, written as plainly as it can be, to test them against. It is the engine before this one's math, which was
//! checked against the reference code's. It is slow, and the checkpoint's weights take four times their memory in it,
//! so it runs on small models made up for tests, [`Weights::random`].
//!
//! A token's step: its embedding, normed; the layers' visits of [`Hp::schedule`], the prelude, three passes of the loop
//! core and the coda; then the mix of the residual streams by the output query, normed, the unembedding and the soft
//! cap. A visit:
//!
//! - The residual streams: a visit that starts a block (each 6th layer) keeps its input as a block's stream, and its
//!   output starts a new one. The attention's inputs, the experts' input and the output are mixes of the blocks' streams
//!   and the current one by a query each: a softmax over the streams of their scores, `x . q` over the root of `n`, of
//!   the streams normed, times the streams normed.
//! - A visit of the loop's second and third pass has controllers: each of the q, k and v inputs, and the experts'
//!   input, is mixed with a message of the pass before, by gates that a down product of both gives.
//! - Attention: the q, k and v inputs are normed (one input on a sliding-window layer that has no controllers), and
//!   projected. K and V go through a short convolution of the token's and the 3 before (with taps of the token's own on a
//!   full-attention layer), K is clipped to a norm by head, V normed by head, and both are kept in f16. Q and the
//!   relative states are scaled and clipped; on a full-attention layer they are times `tau(pos)`. A head's score of a
//!   key is `q . k / sqrt(128)`, plus the relative bias of its distance where it is under the extent, less the head's
//!   sink; the softmax has one more term, of score 0. The output is gated by the sigmoid of a projection of the q
//!   input, projected, and goes through a short convolution too.
//! - The experts: the router's sigmoids plus a bias pick 8 of 128; each expert's gate and up rows give the activation
//!   `β tanh(g / β) σ(g) λ tanh(u / λ)`, its down rows the output, weighted by its sigmoid over the 8's sum. Their sum
//!   goes through a short convolution and onto the stream.

use std::ops::Range;

use crate::config::{Hp, Step};
use crate::decoder::{self, Decoder, Reuse};
use crate::vision::{PICTURES, Picture, Pictures, VisionHp, VisionWeights, encode};

/// A matrix of f32, `rows` of `cols`.
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
}

impl Mat {
    pub fn new(rows: usize, cols: usize, w: Vec<f32>) -> Mat {
        assert_eq!(w.len(), rows * cols);
        Mat { rows, cols, w }
    }

    /// `y = W x`, each row's dot product summed in order.
    pub fn times(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.w.chunks_exact(self.cols).map(|row| dot(row, x)).collect()
    }

    pub fn row(&self, r: usize) -> &[f32] {
        &self.w[r * self.cols..(r + 1) * self.cols]
    }
}

/// An expert: its gate and up rows, interleaved (gate i is row 2i, up i row 2i + 1), and its down rows, each times its
/// factor.
#[derive(Clone, Debug)]
pub struct Expert {
    pub gate_up: Mat,
    pub down: Mat,
}

/// The controllers of a layer of the loop: of the q, k and v inputs and of the experts', in that order.
#[derive(Clone, Debug)]
pub struct LoopWeights {
    /// the down products, `[64][2n]` each
    pub down: [Mat; 4],
    /// the gain and forget products, `[n][64]` each
    pub gain: [Mat; 4],
    pub forget: [Mat; 4],
    /// the queries of the messages: of the q input and the experts', `[2][n]`, and of the k and v inputs, `[2][n]`
    pub q_mlp: Vec<f32>,
    pub k_v: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    /// the norms of the q, k and v inputs: one on a sliding-window layer
    pub in_norms: Vec<Vec<f32>>,
    /// the queries of the attention's inputs, `[1 or 3][n]`; none on layer 0
    pub attn_q: Option<Vec<f32>>,
    pub ffn_q: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// the projections of the q input: queries `[nh][n]`, the output gate `[nh][n]`, the relative states `[heads *
    /// 16][n]`, the sinks `[heads][n]`
    pub wq: Mat,
    pub gate: Mat,
    pub wr: Mat,
    pub sink: Mat,
    /// of the k and v inputs `[kv][n]`, and on a full-attention layer their convolutions' taps `[kv heads * 4][n]`
    pub wk: Mat,
    pub wv: Mat,
    pub taps: Option<[Mat; 2]>,
    /// the short convolutions' weights, `[4][c]`, the oldest input's first
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub post_conv: Vec<f32>,
    pub ffn_conv: Vec<f32>,
    pub wo: Mat,
    pub router: Mat,
    pub router_bias: Vec<f32>,
    /// the clips' scales, `[heads][128]` and `[heads][16]`
    pub q_clip: Vec<f32>,
    pub rel_clip: Vec<f32>,
    /// the relative bias profiles, `[16][extent]`
    pub rel_proj: Vec<f32>,
    pub experts: Vec<Expert>,
    pub lp: Option<LoopWeights>,
}

#[derive(Clone, Debug)]
pub struct Weights {
    pub layers: Vec<LayerWeights>,
    /// `[vocab (padded)][n]`
    pub embed: Mat,
    pub tok_norm: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub out_q: Vec<f32>,
    /// `[vocab][n]`
    pub unembed: Mat,
}

/// The message that each controller takes (q, k, v, the experts' input), by its row of the messages: the rows are of
/// the queries `q_mlp`, then `k_v`.
const MSG: [usize; 4] = [0, 2, 3, 1];

/// The 3 inputs before the token's of a short convolution, the oldest first.
#[derive(Clone, Debug)]
struct Ring {
    rows: [Vec<f32>; 3],
}

impl Ring {
    fn new(c: usize) -> Ring {
        Ring { rows: std::array::from_fn(|_| vec![0.0; c]) }
    }

    /// The convolution of the token's input `x`, which joins the ring: `(w0 h0 + w1 h1 + w2 h2 + w3 x + x) scale`, and
    /// with `taps` of each head of `dim` channels, `x t0 + h2 t1 + h1 t2 + h0 t3` more.
    fn conv(&mut self, x: &[f32], w: &[f32], taps: Option<(&[f32], usize)>, scale: f32) -> Vec<f32> {
        let c = x.len();
        let [h0, h1, h2] = &self.rows;
        let out = (0..c)
            .map(|i| {
                let mut r = w[i] * h0[i];
                r = w[c + i].mul_add(h1[i], r);
                r = w[2 * c + i].mul_add(h2[i], r);
                r = w[3 * c + i].mul_add(x[i], r);
                if let Some((t, dim)) = taps {
                    let t = &t[i / dim * 4..][..4];
                    r = x[i].mul_add(t[0], r);
                    r = h2[i].mul_add(t[1], r);
                    r = h1[i].mul_add(t[2], r);
                    r = h0[i].mul_add(t[3], r);
                }
                (r + x[i]) * scale
            })
            .collect();
        self.rows.rotate_left(1);
        self.rows[2].copy_from_slice(x);
        out
    }
}

/// What a sequence keeps of each of its layer visits: the convolutions' rings and the KV rows, in f16's values.
#[derive(Clone, Debug)]
struct Slot {
    k: Ring,
    v: Ring,
    post: Ring,
    ffn: Ring,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// A sequence: the tokens it has had, and what it keeps of them.
#[derive(Clone, Debug)]
pub struct Sequence {
    slots: Vec<Slot>,
    pub pos: usize,
}

impl Sequence {
    pub fn new(hp: &Hp) -> Sequence {
        let (n, kv) = (hp.n_embd, hp.kv_dim());
        let slot = Slot {
            k: Ring::new(kv),
            v: Ring::new(kv),
            post: Ring::new(n),
            ffn: Ring::new(n),
            keys: vec![],
            values: vec![],
        };
        Sequence { slots: vec![slot; hp.n_slots()], pos: 0 }
    }
}

/// The reference as a [`Decoder`]: a model's sequence, whose saves are copies of it.
pub struct Run<'w> {
    pub model: Model<'w>,
    seq: Sequence,
    tokens: Vec<u32>,
    ctx: usize,
    /// The end of the last prompt and the checkpoint, each its position and the sequence there.
    saved: [Option<(usize, Sequence)>; 2],
    /// The vision tower, where the model has one, and the rows of the pictures it worked out.
    vision: Option<(VisionHp, &'w VisionWeights)>,
    pictures: Pictures,
}

impl<'w> Run<'w> {
    /// A sequence of `model` of `ctx` tokens at most.
    pub fn new(model: Model<'w>, ctx: usize) -> Run<'w> {
        let (seq, pictures) = (Sequence::new(&model.hp), Pictures::new(model.hp.n_embd));
        Run { model, seq, tokens: vec![], ctx, saved: [None, None], vision: None, pictures }
    }

    /// The run, of a model whose vision tower is of shape `hp` and weights `w`.
    pub fn seeing(self, hp: VisionHp, w: &'w VisionWeights) -> Run<'w> {
        Run { vision: Some((hp, w)), ..self }
    }

    /// Goes back to `saved`: the sequence and its tokens there, and of what is saved past them, nothing.
    fn back(&mut self, (p, seq): (usize, Sequence)) {
        self.seq = seq;
        self.tokens.truncate(p);
        for s in &mut self.saved {
            if s.as_ref().is_some_and(|s| s.0 > p) {
                *s = None;
            }
        }
    }
}

impl Decoder for Run<'_> {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn n_ctx(&self) -> usize {
        self.ctx
    }

    fn decode(&mut self, token: u32) -> decoder::Result<Vec<f32>> {
        if self.tokens.len() >= self.ctx {
            return Err(format!("the sequence has {} tokens, the most it may", self.ctx).into());
        }
        let logits = match token {
            PICTURES.. => {
                let row = self.pictures.row(token).ok_or_else(|| format!("id {token} is of no picture held"))?;
                self.model.step_from(&mut self.seq, row.to_vec())
            }
            _ => self.model.step(&mut self.seq, token),
        };
        self.tokens.push(token);
        Ok(logits)
    }

    fn feed(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> decoder::Result<(Vec<f32>, usize)> {
        match Reuse::of(&self.tokens, self.saved[0].as_ref().map(|s| s.0), prompt) {
            Reuse::All => {}
            Reuse::Saved(_) => self.back(self.saved[0].clone().ok_or("no prompt saved")?),
            Reuse::None => self.reset()?,
        }
        let reused = self.tokens.len();
        let logits = self.extend(&prompt[reused..], &mut |fed| progress(fed, reused))?;
        self.saved[0] = Some((self.tokens.len(), self.seq.clone()));
        Ok((logits, reused))
    }

    fn extend(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> decoder::Result<Vec<f32>> {
        let mut logits = vec![];
        for &t in tokens {
            logits = self.decode(t)?;
            progress(self.tokens.len());
        }
        Ok(logits)
    }

    fn snapshot_pos(&self) -> Option<usize> {
        self.saved[0].as_ref().map(|s| s.0)
    }

    fn rollback(&mut self, _upcoming: usize) -> decoder::Result<usize> {
        let saved = self.saved[0].clone().ok_or("no prompt to roll back to")?;
        let p = saved.0;
        self.back(saved);
        self.saved[1] = None;
        Ok(p)
    }

    fn checkpoint(&mut self) -> decoder::Result<()> {
        self.saved[1] = Some((self.tokens.len(), self.seq.clone()));
        Ok(())
    }

    fn back_to_checkpoint(&mut self) -> decoder::Result<()> {
        let saved = self.saved[1].take().ok_or("no checkpoint")?;
        self.back(saved);
        Ok(())
    }

    fn reset(&mut self) -> decoder::Result<()> {
        self.seq = Sequence::new(&self.model.hp);
        self.tokens.clear();
        self.saved = [None, None];
        Ok(())
    }

    /// The ids of a picture's rows, which [`encode`] works out.
    fn picture(&mut self, bytes: &[u8]) -> decoder::Result<Range<u32>> {
        let (hp, w) = self.vision.clone().ok_or("this model takes no pictures")?;
        let key = Pictures::key(bytes);
        if let Some(ids) = self.pictures.find(key) {
            return Ok(ids);
        }
        let picture = Picture::decode(bytes)?.planned(&hp);
        let cells = picture.cells(&hp);
        Ok(self.pictures.put(key, encode(&hp, w, cells, &picture.patches(&hp)))?)
    }
}

/// `a . b`, summed in order.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |s, (a, b)| a.mul_add(*b, s))
}

/// `x / sqrt(mean(x²) + eps)`, times `w` where it is given.
pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let f = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(x, w)| x * f * w).collect(),
        None => x.iter().map(|x| x * f).collect(),
    }
}

/// The mix of `states` by query `q`: the softmax over the states of `(x_j . q) rs_j / sqrt(n)`, `rs_j` the inverse of
/// the rms of `x_j`, then the sum of the weights times `rs_j x_j`.
pub fn mix(states: &[&[f32]], q: &[f32]) -> Vec<f32> {
    let n = q.len();
    let rs: Vec<f32> = states.iter().map(|x| 1.0 / (dot(x, x) / n as f32 + 1e-6).sqrt()).collect();
    let scores: Vec<f32> = states.iter().zip(&rs).map(|(x, rs)| dot(x, q) * rs / (n as f32).sqrt()).collect();
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
    let sum: f32 = e.iter().sum();
    let mut out = vec![0.0; n];
    for ((x, e), rs) in states.iter().zip(&e).zip(&rs) {
        let c = e / sum * rs;
        for (o, x) in out.iter_mut().zip(*x) {
            *o = c.mul_add(*x, *o);
        }
    }
    out
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The activation of an expert's gate `g` and up `u`.
pub fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
    beta * (g / beta).tanh() * sigmoid(g) * lb * (u / lb).tanh()
}

/// Rows of `d` values of `x`, each times the same row of the scales `s`, clipped to the norm `thr`, times `post`.
pub fn clip_rows(x: &[f32], s: &[f32], d: usize, thr: f32, post: f32) -> Vec<f32> {
    let mut y: Vec<f32> = x.iter().zip(s).map(|(x, s)| x * s).collect();
    for row in y.chunks_exact_mut(d) {
        let f = (thr / (dot(row, row).sqrt() + 1e-6)).clamp(0.0, 1.0) * post;
        row.iter_mut().for_each(|v| *v *= f);
    }
    y
}

/// `x` rounded to the nearest f16, as an f32.
pub fn f16_round(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// The 8 experts with the largest sigmoid of their logit plus their bias (a tie goes to the lower index), and their
/// weights: their sigmoids over the 8's sum, times `scale`.
pub fn route(logits: &[f32], bias: &[f32], scale: f32) -> ([u32; 8], [f32; 8]) {
    let sig: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])).then(a.cmp(&b)));
    let sum = order[..8].iter().map(|&e| sig[e]).sum::<f32>() + 1e-20;
    (std::array::from_fn(|k| order[k] as u32), std::array::from_fn(|k| sig[order[k]] / sum * scale))
}

/// The output of an attention head from its partial, m the most score, l the sum of `exp(s - m)` and acc that of
/// `exp(s - m) v`: the softmax has a term of score 0 more.
pub fn finish(m: f32, l: f32, acc: &[f32]) -> Vec<f32> {
    let mm = m.max(0.0);
    let total = (-mm).exp() + l * (m - mm).exp();
    let f = if l > 0.0 { (m - mm).exp() / total } else { 0.0 };
    acc.iter().map(|a| a * f).collect()
}

/// A model and a sequence of it: [`Model::step`] takes the next token and gives the logits after it.
pub struct Model<'w> {
    pub hp: Hp,
    pub w: &'w Weights,
}

/// What a step keeps of the residual streams while it visits the layers.
struct Streams {
    x: Vec<f32>,
    blocks: Vec<Vec<f32>>,
}

impl Model<'_> {
    /// The logits after `token`, at the end of `seq`, which it joins.
    pub fn step(&self, seq: &mut Sequence, token: u32) -> Vec<f32> {
        self.tapped(seq, token, &[]).0
    }

    /// The logits after a token whose first state is `x`, a picture's row say, at the end of `seq`, which it joins.
    pub fn step_from(&self, seq: &mut Sequence, x: Vec<f32>) -> Vec<f32> {
        self.tapped_from(seq, x, &[]).0
    }

    /// The logits after `token`, at the end of `seq`, which it joins, and the taps of `targets`, as a drafter has them:
    /// of a visit, its input, the current stream as it starts; of the visits' count, the output normed.
    pub fn tapped(&self, seq: &mut Sequence, token: u32, targets: &[usize]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let x = rms_norm(self.w.embed.row(token as usize), Some(&self.w.tok_norm), self.hp.eps);
        self.tapped_from(seq, x, targets)
    }

    /// [`tapped`](Model::tapped) of a token whose first state is `x`: its embedding normed, or a picture's row.
    fn tapped_from(&self, seq: &mut Sequence, x: Vec<f32>, targets: &[usize]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let (hp, w) = (&self.hp, self.w);
        let mut s = Streams { x, blocks: vec![] };
        let (mut prelude, mut prelude_blocks, mut bank, mut pass_out) = (vec![], 0, vec![], vec![]);
        let (schedule, mut taps) = (hp.schedule(), vec![vec![]; targets.len()]);
        for (k, st) in schedule.iter().copied().enumerate() {
            if st.ip == hp.loop_start {
                if st.pass == 0 {
                    prelude = s.x.clone();
                    prelude_blocks = s.blocks.len();
                } else {
                    // The bank of the pass before: its blocks after its first, and its output.
                    bank = s.blocks[prelude_blocks + 1..].to_vec();
                    pass_out = std::mem::replace(&mut s.x, prelude.clone());
                    s.blocks.truncate(prelude_blocks);
                }
            }
            for (tap, _) in taps.iter_mut().zip(targets).filter(|&(_, &t)| t == k) {
                tap.clone_from(&s.x);
            }
            let mut states = bank.clone();
            states.push(pass_out.clone());
            self.visit(st, seq, &mut s, &states);
        }
        let mut states: Vec<&[f32]> = s.blocks.iter().map(Vec::as_slice).collect();
        states.push(&s.x);
        let out = rms_norm(&mix(&states, &w.out_q), Some(&w.out_norm), hp.eps);
        for (tap, _) in taps.iter_mut().zip(targets).filter(|&(_, &t)| t == schedule.len()) {
            tap.clone_from(&out);
        }
        seq.pos += 1;
        (w.unembed.times(&out).into_iter().map(|l| hp.softcap * (l / hp.softcap).tanh()).collect(), taps)
    }

    /// The controller `c` of a visit of the loop: `cur` mixed with `msg` by the gates of the down product of both,
    /// normed.
    fn control(&self, lp: &LoopWeights, c: usize, cur: &[f32], msg: &[f32]) -> Vec<f32> {
        let mut both = rms_norm(cur, None, self.hp.eps);
        both.extend(rms_norm(msg, None, self.hp.eps));
        let gate = lp.down[c].times(&both);
        let (f, g) = (lp.forget[c].times(&gate), lp.gain[c].times(&gate));
        (0..cur.len()).map(|i| (-f[i].tanh()).mul_add(cur[i], cur[i]) + g[i].tanh() * msg[i]).collect()
    }

    fn visit(&self, st: Step, seq: &mut Sequence, s: &mut Streams, bank: &[Vec<f32>]) {
        let (hp, l) = (&self.hp, &self.w.layers[st.ip]);
        let (n, nh, kv, dim) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.head_dim);
        let swa = hp.is_swa[st.ip];
        let looped = st.pass > 0;
        let starts = st.ip.is_multiple_of(hp.block_size);
        let pos = seq.pos;
        // The messages of the pass before.
        let msgs: Vec<Vec<f32>> = match (&l.lp, looped) {
            (Some(lp), true) => {
                let states: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
                let qs = lp.q_mlp.chunks_exact(n).chain(lp.k_v.chunks_exact(n));
                qs.map(|q| mix(&states, q)).collect()
            }
            _ => vec![],
        };
        let input = s.x.clone();
        // The attention's inputs.
        let mut ins: Vec<Vec<f32>> = match &l.attn_q {
            Some(q) => {
                let mut states: Vec<&[f32]> = s.blocks.iter().map(Vec::as_slice).collect();
                states.push(&s.x);
                q.chunks_exact(n).map(|q| mix(&states, q)).collect()
            }
            None => vec![s.x.clone()],
        };
        let lp = l.lp.as_ref().filter(|_| looped);
        if let Some(lp) = lp {
            ins = (0..3).map(|c| self.control(lp, c, &ins[if swa { 0 } else { c }], &msgs[MSG[c]])).collect();
        }
        let nin = if swa && lp.is_none() { 1 } else { 3 };
        let normed: Vec<Vec<f32>> = (0..nin)
            .map(|j| rms_norm(&ins[j.min(ins.len() - 1)], Some(&l.in_norms[if swa { 0 } else { j }]), hp.eps))
            .collect();
        let (xq, xk, xv) = (&normed[0], &normed[1.min(nin - 1)], &normed[2.min(nin - 1)]);
        // K and V of the token, into the cache.
        let slot = &mut seq.slots[st.il];
        let cscale = 1.0 / ((if swa { 1 } else { 2 } * hp.n_conv + 1) as f32).sqrt();
        let taps = l.taps.as_ref().map(|[tk, tv]| (tk.times(xk), tv.times(xv)));
        let k = slot.k.conv(&l.wk.times(xk), &l.k_conv, taps.as_ref().map(|t| (t.0.as_slice(), dim)), cscale);
        let mut v = slot.v.conv(&l.wv.times(xv), &l.v_conv, taps.as_ref().map(|t| (t.1.as_slice(), dim)), cscale);
        let mut k = k;
        for (kh, vh) in k.chunks_exact_mut(dim).zip(v.chunks_exact_mut(dim)) {
            let f = (hp.qk_clip / (dot(kh, kh).sqrt() + 1e-6)).clamp(0.0, 1.0);
            kh.iter_mut().for_each(|x| *x = f16_round(*x * f));
            let r = 1.0 / (dot(vh, vh) / dim as f32 + hp.eps).sqrt();
            vh.iter_mut().for_each(|x| *x = f16_round(*x * r));
        }
        debug_assert_eq!(k.len(), kv);
        slot.keys.push(k);
        slot.values.push(v);
        // The queries, the relative states and the sinks.
        let post = if swa { 1.0 } else { hp.tau(pos) };
        let q = clip_rows(&l.wq.times(xq), &l.q_clip, dim, hp.qk_clip, post);
        let r = clip_rows(&l.wr.times(xq), &l.rel_clip, hp.n_rel, hp.rel_clip, post);
        let sink = l.sink.times(xq);
        let gate = l.gate.times(xq);
        // Attention.
        let (extent, window) = if swa { (hp.n_swa, hp.n_swa) } else { (hp.rel_extent, usize::MAX) };
        let scale = 1.0 / (dim as f32).sqrt();
        let group = hp.n_head / hp.n_head_kv;
        let mut att = vec![0.0; nh];
        for h in 0..hp.n_head {
            let qh = &q[h * dim..][..dim];
            let (mut m, mut sum, mut acc) = (f32::NEG_INFINITY, 0.0f32, vec![0.0f32; dim]);
            for d in 0..(pos + 1).min(window) {
                let key = &slot.keys[pos - d][h / group * dim..][..dim];
                let mut score = dot(&qh.iter().map(|q| q * scale).collect::<Vec<f32>>(), key);
                if d < extent {
                    score += (0..hp.n_rel).map(|j| r[h * hp.n_rel + j] * l.rel_proj[j * extent + d]).sum::<f32>();
                }
                score -= sink[h];
                let value = &slot.values[pos - d][h / group * dim..][..dim];
                let best = m.max(score);
                let a = (m - best).exp();
                let e = (score - best).exp();
                sum = sum * a + e;
                for (acc, v) in acc.iter_mut().zip(value) {
                    *acc = *acc * a + e * v;
                }
                m = best;
            }
            att[h * dim..][..dim].copy_from_slice(&finish(m, sum, &acc));
        }
        let gated: Vec<f32> = att.iter().zip(&gate).map(|(a, g)| a * sigmoid(*g)).collect();
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let a = slot.post.conv(&l.wo.times(&gated), &l.post_conv, None, pscale);
        if starts {
            s.blocks.push(input);
            s.x = a;
        } else {
            s.x = input.iter().zip(&a).map(|(i, a)| i + a).collect();
        }
        // The experts.
        let mut states: Vec<&[f32]> = s.blocks.iter().map(Vec::as_slice).collect();
        states.push(&s.x);
        let mut m = mix(&states, &l.ffn_q);
        if let Some(lp) = lp {
            m = self.control(lp, 3, &m, &msgs[MSG[3]]);
        }
        let xn = rms_norm(&m, Some(&l.ffn_norm), hp.eps);
        let (ids, wts) = route(&l.router.times(&xn), &l.router_bias, hp.w_scale);
        let mut out = vec![0.0; n];
        for (&e, &wt) in ids.iter().zip(&wts) {
            let ex = &l.experts[e as usize];
            let gu = ex.gate_up.times(&xn);
            let act: Vec<f32> = gu.as_chunks().0.iter().map(|&[g, u]| situ(g, u, hp.situ_beta, hp.situ_lb)).collect();
            for (o, y) in out.iter_mut().zip(ex.down.times(&act)) {
                *o = wt.mul_add(y, *o);
            }
        }
        let f = slot.ffn.conv(&out, &l.ffn_conv, None, pscale);
        s.x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
    }
}

/// Numbers from a seed, the same on every machine: xorshift64*.
pub struct Numbers(u64);

impl Numbers {
    pub fn new(seed: u64) -> Numbers {
        Numbers(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn word(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A float from `-a` to `a`.
    pub fn float(&mut self, a: f32) -> f32 {
        ((self.word() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }

    pub fn floats(&mut self, len: usize, a: f32) -> Vec<f32> {
        (0..len).map(|_| self.float(a)).collect()
    }

    pub fn mat(&mut self, rows: usize, cols: usize) -> Mat {
        let a = 1.0 / (cols as f32).sqrt();
        Mat::new(rows, cols, self.floats(rows * cols, a))
    }
}

impl Weights {
    /// Weights of model `hp` from `seed`, each of about the size that keeps the vectors near 1 through a layer.
    pub fn random(hp: &Hp, seed: u64) -> Weights {
        let mut r = Numbers::new(seed);
        let (n, nh, kv) = (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim());
        let ones =
            |r: &mut Numbers, len: usize| -> Vec<f32> { r.floats(len, 0.25).into_iter().map(|x| 1.0 + x).collect() };
        let core = hp.loop_start..hp.loop_end;
        let layers = (0..hp.n_phys)
            .map(|i| {
                let swa = hp.is_swa[i];
                let extent = if swa { hp.n_swa } else { hp.rel_extent };
                let conv = |r: &mut Numbers, c: usize| r.floats(4 * c, 0.5);
                let ctl = |r: &mut Numbers| -> [Mat; 4] { std::array::from_fn(|_| r.mat(n, hp.gate_rank)) };
                LayerWeights {
                    in_norms: (0..if swa { 1 } else { 3 }).map(|_| ones(&mut r, n)).collect(),
                    attn_q: (i > 0).then(|| r.floats(if swa { n } else { 3 * n }, 1.0)),
                    ffn_q: r.floats(n, 1.0),
                    ffn_norm: ones(&mut r, n),
                    wq: r.mat(nh, n),
                    gate: r.mat(nh, n),
                    wr: r.mat(hp.n_head * hp.n_rel, n),
                    sink: r.mat(hp.n_head, n),
                    wk: r.mat(kv, n),
                    wv: r.mat(kv, n),
                    taps: (!swa).then(|| std::array::from_fn(|_| r.mat(hp.n_head_kv * hp.n_conv, n))),
                    k_conv: conv(&mut r, kv),
                    v_conv: conv(&mut r, kv),
                    post_conv: conv(&mut r, n),
                    ffn_conv: conv(&mut r, n),
                    wo: r.mat(n, nh),
                    router: r.mat(hp.n_expert, n),
                    router_bias: r.floats(hp.n_expert, 0.1),
                    q_clip: ones(&mut r, nh),
                    rel_clip: ones(&mut r, hp.n_head * hp.n_rel),
                    rel_proj: r.floats(hp.n_rel * extent, 0.5),
                    experts: (0..hp.n_expert)
                        .map(|_| Expert { gate_up: r.mat(2 * hp.n_ff_exp, n), down: r.mat(n, hp.n_ff_exp) })
                        .collect(),
                    lp: core.contains(&i).then(|| LoopWeights {
                        down: std::array::from_fn(|_| r.mat(hp.gate_rank, 2 * n)),
                        gain: ctl(&mut r),
                        forget: ctl(&mut r),
                        q_mlp: r.floats(2 * n, 1.0),
                        k_v: r.floats(2 * n, 1.0),
                    }),
                }
            })
            .collect();
        Weights {
            layers,
            embed: Mat::new(hp.n_vocab_padded, n, r.floats(hp.n_vocab_padded * n, 1.0)),
            tok_norm: ones(&mut r, n),
            out_norm: ones(&mut r, n),
            out_q: r.floats(n, 1.0),
            unembed: r.mat(hp.n_vocab, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_model_gives_logits_that_depend_on_the_tokens_before() {
        let hp = Hp::small();
        let w = Weights::random(&hp, 1);
        let model = Model { hp: hp.clone(), w: &w };
        let (mut a, mut b) = (Sequence::new(&hp), Sequence::new(&hp));
        let first = model.step(&mut a, 3);
        assert_eq!(first.len(), hp.n_vocab);
        assert!(first.iter().all(|l| l.is_finite() && l.abs() <= hp.softcap));
        // The same token after another gives other logits, and the same tokens the same.
        let after = model.step(&mut a, 5);
        model.step(&mut b, 4);
        assert_ne!(model.step(&mut b, 5), after);
        let mut c = Sequence::new(&hp);
        model.step(&mut c, 3);
        assert_eq!(model.step(&mut c, 5), after);
    }

    #[test]
    fn the_router_takes_the_eight_largest_and_weights_them_by_their_sigmoids() {
        let logits: Vec<f32> = (0..16).map(|e| e as f32 / 4.0 - 2.0).collect();
        let mut bias = vec![0.0; 16];
        bias[0] = 10.0;
        let (ids, wts) = route(&logits, &bias, 2.0);
        assert_eq!(ids, [0, 15, 14, 13, 12, 11, 10, 9]);
        let sum: f32 = ids.iter().map(|&e| sigmoid(logits[e as usize])).sum();
        assert!((wts[1] - sigmoid(logits[15]) / sum * 2.0).abs() < 1e-6);
    }

    #[test]
    fn a_mix_of_one_state_is_the_state_normed() {
        let x = [3.0, 4.0, 0.0, 0.0];
        let m = mix(&[&x], &[1.0, 0.0, 0.0, 1.0]);
        let normed = rms_norm(&x, None, 1e-6);
        assert!(m.iter().zip(&normed).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
