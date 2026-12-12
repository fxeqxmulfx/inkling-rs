//! The drafter that comes beside the checkpoint, DSpark (mtp.safetensors, and config.json's `mtp_config`), in plain
//! Rust with each weight an f32, as [`reference`](crate::reference) has the model: what the engine's kernels compute,
//! to test them against. It guesses the tokens after one that the model has picked, which the model then checks: a
//! guess changes no token the model gives, only how many it checks at once.
//!
//! - The context: of each position that the model has run, the inputs of its visits of `target_layer_ids` but the
//!   last, which is the visits' count, and its output normed, the taps. Each of the drafter's layers, and its head,
//!   mixes them by the softmax of its row of `fuse_weight`, and norms the mix. A layer's key and value of the position
//!   are its mix's projections, the key normed by head and rotated by the position.
//! - A block: the token picked, at the position after the sequence's, and `block - 1` rows of `mask_embed` after it.
//!   The token's row is its embedding normed, the model's first state. Each layer: the attention of the block's rows,
//!   normed, over the context's keys, of the window before the block on a sliding-window layer, and the block's, all
//!   of them, with q and k normed by head and rotated by their rows' positions; then the SwiGLU of the rows normed.
//!   Each adds onto the rows. The rows normed are the block's states.
//! - The head: a guess of each row after the first, in turn. A recurrence of a state of `rank`, of the row's state,
//!   the last position's mix, the state before and the guess before's row of `markov_w1`, gives a latent, whose
//!   projection added to the row's state gives the logits by the model's vocabulary head. The guess is the token of
//!   the first of their greatest of those a guess may be.

use serde_json::Value;

use crate::checkpoint::{Checkpoint, Dtype};
use crate::config::Hp;
use crate::reference::{Mat, dot, rms_norm, sigmoid};

/// The drafter's shape, of config.json's `mtp_config`.
#[derive(Clone, Debug)]
pub struct DraftHp {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub eps: f32,
    pub theta: f32,
    /// of each layer, whether it attends a sliding window of the context
    pub local: Vec<bool>,
    pub window: usize,
    /// the rows of a block: the token picked, and the guesses after it
    pub block: usize,
    pub rank: usize,
    /// the visits whose inputs the context mixes, and last the visits' count, the output normed
    pub targets: Vec<usize>,
}

impl DraftHp {
    /// The drafter's shape of the checkpoint's config.json, where it has one.
    pub fn from_config(c: &Value) -> Result<Option<DraftHp>, String> {
        let Some(t) = c.get("mtp_config") else {
            return Ok(None);
        };
        let get = |k: &str| t.get(k).ok_or_else(|| format!("config.json: mtp_config has no {k}"));
        let u =
            |k: &str| get(k)?.as_u64().map(|v| v as usize).ok_or_else(|| format!("config.json: {k} is not a count"));
        let f = |k: &str| get(k)?.as_f64().map(|v| v as f32).ok_or_else(|| format!("config.json: {k} is not a number"));
        let list = |k: &str| -> Result<Vec<usize>, String> {
            let v = get(k)?.as_array().ok_or_else(|| format!("config.json: {k} is not a list"))?;
            v.iter().map(|v| v.as_u64().map(|v| v as usize).ok_or_else(|| format!("config.json: a bad {k}"))).collect()
        };
        if get("markov_head_type")? != "rnn_hidden" {
            return Err(format!("config.json: a drafter's head of {}, not rnn_hidden", get("markov_head_type")?));
        }
        let layers = u("num_hidden_layers")?;
        let local = list("local_layer_ids")?;
        let hp = DraftHp {
            n_embd: u("hidden_size")?,
            n_head: u("num_attention_heads")?,
            n_head_kv: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            n_ff: u("intermediate_size")?,
            eps: f("rms_norm_eps")?,
            theta: f("rope_theta")?,
            local: (0..layers).map(|l| local.contains(&l)).collect(),
            window: u("sliding_window_size")?,
            block: u("block_size")?,
            rank: u("markov_rank")?,
            targets: list("target_layer_ids")?,
        };
        let heads = hp.n_head_kv > 0 && hp.n_head.is_multiple_of(hp.n_head_kv);
        if !heads || !hp.head_dim.is_multiple_of(2) || hp.block < 2 || hp.targets.len() < 2 {
            return Err(format!("config.json: a drafter of a shape it cannot have: {hp:?}"));
        }
        Ok(Some(hp))
    }

    /// A drafter of the model of `hp` at small sizes, for tests: 3 layers, the first and last of a window of 6, heads
    /// of 8 values, blocks of 4, its context of the inputs of visit 1 and of the one after half of them, and the
    /// output.
    pub fn small(hp: &Hp) -> DraftHp {
        let visits = hp.schedule().len();
        DraftHp {
            n_embd: hp.n_embd,
            n_head: 6,
            n_head_kv: 2,
            head_dim: 8,
            n_ff: 48,
            eps: 1e-6,
            theta: 10000.0,
            local: vec![true, false, true],
            window: 6,
            block: 4,
            rank: 8,
            targets: vec![1, visits / 2 + 1, visits],
        }
    }

    /// The width of the keys and values.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// A layer of the drafter.
#[derive(Clone, Debug)]
pub struct DraftLayer {
    /// the norm of the layer's mix of the taps
    pub mix_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// the norms of a head's q, k, and the context's k, `[head_dim]` each
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub k_ctx_norm: Vec<f32>,
    /// the projections of the block's rows normed, `[n_head * head_dim][n]` and `[kv][n]`, and of the mix, `[kv][n]`
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wk_ctx: Mat,
    pub wv_ctx: Mat,
    pub wo: Mat,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

/// The drafter's weights.
#[derive(Clone, Debug)]
pub struct DraftWeights {
    /// of each layer and then the head, its mix's weights of the taps: the softmax of its row of `fuse_weight`
    pub fuse: Vec<Vec<f32>>,
    pub layers: Vec<DraftLayer>,
    pub norm: Vec<f32>,
    pub mask: Vec<f32>,
    /// the head's: the norm of its mix, the projection of the latent `[n][rank]` and its bias, the rows of the tokens
    /// `[vocab][rank]`, and the recurrence `[3 rank][2 rank + 2 n]`, of the state, the guess before's row, the row's
    /// state and the mix, and its bias
    pub markov_norm: Vec<f32>,
    pub hidden_out: Mat,
    pub hidden_out_b: Vec<f32>,
    pub w1: Mat,
    pub rnn: Mat,
    pub rnn_b: Vec<f32>,
}

/// The softmax of each row of `rows` of `fuse`.
fn softmax_rows(fuse: &[f32], rows: usize) -> Vec<Vec<f32>> {
    fuse.chunks_exact(fuse.len() / rows.max(1))
        .map(|row| {
            let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|x| (x - best).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.iter().map(|e| e / sum).collect()
        })
        .collect()
}

impl DraftWeights {
    /// The weights of the drafter of `hp` of the checkpoint `ck` (mtp.safetensors), of a model of `vocab` tokens.
    pub fn read(ck: &Checkpoint, hp: &DraftHp, vocab: usize) -> Result<DraftWeights, String> {
        let (n, nh, kv, hd, nff, rank) =
            (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.head_dim, hp.n_ff, hp.rank);
        let floats = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            ck.of(name, Dtype::BF16, shape)?;
            ck.floats(name)
        };
        let mat =
            |name: &str, rows: usize, cols: usize| Ok::<_, String>(Mat::new(rows, cols, floats(name, &[rows, cols])?));
        let layers = (0..hp.local.len())
            .map(|l| {
                let p = |s: &str| format!("layers.{l}.{s}");
                Ok(DraftLayer {
                    mix_norm: floats(&p("dflare_norm.weight"), &[n])?,
                    attn_norm: floats(&p("input_layernorm.weight"), &[n])?,
                    ffn_norm: floats(&p("post_attention_layernorm.weight"), &[n])?,
                    q_norm: floats(&p("self_attn.q_norm.weight"), &[hd])?,
                    k_norm: floats(&p("self_attn.k_norm.weight"), &[hd])?,
                    k_ctx_norm: floats(&p("self_attn.k_norm_ctx.weight"), &[hd])?,
                    wq: mat(&p("self_attn.q_proj.weight"), nh, n)?,
                    wk: mat(&p("self_attn.k_proj.weight"), kv, n)?,
                    wv: mat(&p("self_attn.v_proj.weight"), kv, n)?,
                    wk_ctx: mat(&p("self_attn.k_proj_ctx.weight"), kv, n)?,
                    wv_ctx: mat(&p("self_attn.v_proj_ctx.weight"), kv, n)?,
                    wo: mat(&p("self_attn.o_proj.weight"), n, nh)?,
                    gate: mat(&p("mlp.gate_proj.weight"), nff, n)?,
                    up: mat(&p("mlp.up_proj.weight"), nff, n)?,
                    down: mat(&p("mlp.down_proj.weight"), n, nff)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mixes = hp.local.len() + 1;
        Ok(DraftWeights {
            fuse: softmax_rows(&floats("fuse_weight", &[mixes, hp.targets.len()])?, mixes),
            layers,
            norm: floats("norm.weight", &[n])?,
            mask: floats("mask_embed", &[n])?,
            markov_norm: floats("markov_head.dflare_norm.weight", &[n])?,
            hidden_out: mat("markov_head.hidden_out.weight", n, rank)?,
            hidden_out_b: floats("markov_head.hidden_out.bias", &[n])?,
            w1: mat("markov_head.markov_w1.weight", vocab, rank)?,
            rnn: mat("markov_head.rnn_proj.weight", 3 * rank, 2 * rank + 2 * n)?,
            rnn_b: floats("markov_head.rnn_proj.bias", &[3 * rank])?,
        })
    }

    /// Weights of `hp` drawn from `seed`, of a model of `vocab` tokens, for tests: each product's of about unit gain.
    pub fn random(hp: &DraftHp, vocab: usize, seed: u64) -> DraftWeights {
        let mut r = crate::reference::Numbers::new(seed);
        let (n, nh, kv, hd, nff, rank) =
            (hp.n_embd, hp.n_head * hp.head_dim, hp.kv_dim(), hp.head_dim, hp.n_ff, hp.rank);
        let ones = |r: &mut crate::reference::Numbers, len: usize| -> Vec<f32> {
            r.floats(len, 0.25).into_iter().map(|x| 1.0 + x).collect()
        };
        let mat = |r: &mut crate::reference::Numbers, rows: usize, cols: usize| {
            Mat::new(rows, cols, r.floats(rows * cols, 1.0 / (cols as f32).sqrt()))
        };
        let layers = (0..hp.local.len())
            .map(|_| DraftLayer {
                mix_norm: ones(&mut r, n),
                attn_norm: ones(&mut r, n),
                ffn_norm: ones(&mut r, n),
                q_norm: ones(&mut r, hd),
                k_norm: ones(&mut r, hd),
                k_ctx_norm: ones(&mut r, hd),
                wq: mat(&mut r, nh, n),
                wk: mat(&mut r, kv, n),
                wv: mat(&mut r, kv, n),
                wk_ctx: mat(&mut r, kv, n),
                wv_ctx: mat(&mut r, kv, n),
                wo: mat(&mut r, n, nh),
                gate: mat(&mut r, nff, n),
                up: mat(&mut r, nff, n),
                down: mat(&mut r, n, nff),
            })
            .collect();
        let mixes = hp.local.len() + 1;
        DraftWeights {
            fuse: softmax_rows(&r.floats(mixes * hp.targets.len(), 1.0), mixes),
            layers,
            norm: ones(&mut r, n),
            mask: r.floats(n, 1.0),
            markov_norm: ones(&mut r, n),
            hidden_out: mat(&mut r, n, rank),
            hidden_out_b: r.floats(n, 0.1),
            w1: mat(&mut r, vocab, rank),
            rnn: mat(&mut r, 3 * rank, 2 * rank + 2 * n),
            rnn_b: r.floats(3 * rank, 0.1),
        }
    }
}

/// `m` times each of `xs`, each row's dot product summed in order, the rows shared among the machine's threads, which
/// read each row once for all of `xs`.
pub fn products(m: &Mat, xs: &[&[f32]]) -> Vec<Vec<f32>> {
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let per = m.rows.div_ceil(threads).max(16);
    let mut ys = vec![vec![0.0; m.rows]; xs.len()];
    let mut parts: Vec<Vec<&mut [f32]>> = (0..m.rows.div_ceil(per)).map(|_| vec![]).collect();
    for y in &mut ys {
        for (part, y) in parts.iter_mut().zip(y.chunks_mut(per)) {
            part.push(y);
        }
    }
    std::thread::scope(|s| {
        for (k, mut part) in parts.into_iter().enumerate() {
            s.spawn(move || {
                for (r, row) in m.w.chunks_exact(m.cols).skip(k * per).take(per).enumerate() {
                    for (y, x) in part.iter_mut().zip(xs) {
                        y[r] = dot(row, x);
                    }
                }
            });
        }
    });
    ys
}

/// Each head of `x`, of `dim` values, normed and times `w`, and rotated by `pos`: value `i` of its first half and
/// value `i` of its second are turned by `pos` times `theta` to the `-2i / dim`.
fn rotated(x: &[f32], w: &[f32], dim: usize, pos: usize, theta: f32, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for head in x.chunks_exact(dim) {
        let h = rms_norm(head, Some(w), eps);
        let mut r = h.clone();
        for i in 0..dim / 2 {
            let angle = pos as f64 * f64::from(theta).powf(-2.0 * i as f64 / dim as f64);
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            r[i] = h[i] * cos - h[i + dim / 2] * sin;
            r[i + dim / 2] = h[i + dim / 2] * cos + h[i] * sin;
        }
        out.extend(r);
    }
    out
}

/// The mix of `taps` by `fuse`, normed and times `w`.
fn mixed(taps: &[&[f32]], fuse: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut m = vec![0.0; w.len()];
    for (tap, &a) in taps.iter().zip(fuse) {
        for (m, &x) in m.iter_mut().zip(*tap) {
            *m = a.mul_add(x, *m);
        }
    }
    rms_norm(&m, Some(w), eps)
}

/// A drafter's context: of each position committed, each layer's key and value, and the head's mix.
pub struct Draft<'w> {
    pub hp: DraftHp,
    pub w: &'w DraftWeights,
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
    mixes: Vec<Vec<f32>>,
}

impl<'w> Draft<'w> {
    pub fn new(hp: DraftHp, w: &'w DraftWeights) -> Draft<'w> {
        let layers = hp.local.len();
        Draft { hp, w, keys: vec![vec![]; layers], values: vec![vec![]; layers], mixes: vec![] }
    }

    /// The positions committed.
    pub fn len(&self) -> usize {
        self.mixes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mixes.is_empty()
    }

    /// Commits position `pos`, of the taps `taps` of the model's run of it, past those before it: those after it are
    /// dropped, of guesses the model did not take, or of a sequence that went back.
    pub fn commit(&mut self, pos: usize, taps: &[&[f32]]) -> Result<(), String> {
        let (hp, w) = (&self.hp, self.w);
        if pos > self.len() || taps.len() != hp.targets.len() || taps.iter().any(|t| t.len() != hp.n_embd) {
            return Err(format!("position {pos} of {} taps, after {} positions", taps.len(), self.len()));
        }
        for (l, layer) in w.layers.iter().enumerate() {
            let mix = mixed(taps, &w.fuse[l], &layer.mix_norm, hp.eps);
            let k = rotated(&layer.wk_ctx.times(&mix), &layer.k_ctx_norm, hp.head_dim, pos, hp.theta, hp.eps);
            self.keys[l].truncate(pos);
            self.keys[l].push(k);
            self.values[l].truncate(pos);
            self.values[l].push(layer.wv_ctx.times(&mix));
        }
        self.mixes.truncate(pos);
        self.mixes.push(mixed(taps, &w.fuse[hp.local.len()], &w.markov_norm, hp.eps));
        Ok(())
    }

    /// The guesses of the tokens after `token`, the model's pick at position `p`, of the context of the positions
    /// committed before it, whose first state is `x`: `block - 1` of them, each the token of the first of the greatest
    /// of its logits by the vocabulary head `head` of `tokens`, those a guess may be.
    pub fn guess(&self, p: usize, x: &[f32], token: u32, head: &Mat, tokens: &[u32]) -> Result<Vec<u32>, String> {
        Ok(self.guesses(p, x, token, head, tokens, None)?.0)
    }

    /// The guesses as [`guess`](Draft::guess) gives them, and the logits of each, of all the head's rows: of `picks`,
    /// the logits of each guess after those picks, the token before each guess the pick before it.
    pub fn guesses(
        &self,
        p: usize,
        x: &[f32],
        token: u32,
        head: &Mat,
        tokens: &[u32],
        picks: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let (hp, w) = (&self.hp, self.w);
        let (n, dim, rank) = (hp.n_embd, hp.head_dim, hp.rank);
        let past = |&t: &u32| t as usize >= head.rows || t as usize >= w.w1.rows;
        if p > self.len() || token as usize >= w.w1.rows || tokens.is_empty() || tokens.iter().any(past) {
            return Err(format!("guesses after token {token} at {p}, of {} positions", self.len()));
        }
        let mut rows: Vec<Vec<f32>> = (0..hp.block).map(|r| if r == 0 { x.to_vec() } else { w.mask.clone() }).collect();
        for (l, layer) in w.layers.iter().enumerate() {
            let normed: Vec<Vec<f32>> = rows.iter().map(|x| rms_norm(x, Some(&layer.attn_norm), hp.eps)).collect();
            let normed: Vec<&[f32]> = normed.iter().map(Vec::as_slice).collect();
            let (q, k, v) = (products(&layer.wq, &normed), products(&layer.wk, &normed), products(&layer.wv, &normed));
            let rope = |x: &[f32], norm: &[f32], r: usize| rotated(x, norm, dim, p + r, hp.theta, hp.eps);
            let q: Vec<Vec<f32>> = q.iter().enumerate().map(|(r, q)| rope(q, &layer.q_norm, r)).collect();
            let k: Vec<Vec<f32>> = k.iter().enumerate().map(|(r, k)| rope(k, &layer.k_norm, r)).collect();
            let from = if hp.local[l] { p.saturating_sub(hp.window) } else { 0 };
            let keys: Vec<&[f32]> = self.keys[l][from..p].iter().chain(&k).map(Vec::as_slice).collect();
            let values: Vec<&[f32]> = self.values[l][from..p].iter().chain(&v).map(Vec::as_slice).collect();
            let outs: Vec<Vec<f32>> = q.iter().map(|q| attend(q, &keys, &values, hp)).collect();
            let outs = products(&layer.wo, &outs.iter().map(Vec::as_slice).collect::<Vec<_>>());
            for (x, o) in rows.iter_mut().zip(outs) {
                x.iter_mut().zip(o).for_each(|(x, o)| *x += o);
            }
            let normed: Vec<Vec<f32>> = rows.iter().map(|x| rms_norm(x, Some(&layer.ffn_norm), hp.eps)).collect();
            let normed: Vec<&[f32]> = normed.iter().map(Vec::as_slice).collect();
            let (gate, up) = (products(&layer.gate, &normed), products(&layer.up, &normed));
            let act: Vec<Vec<f32>> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g.iter().zip(u).map(|(&g, u)| g * sigmoid(g) * u).collect())
                .collect();
            let downs = products(&layer.down, &act.iter().map(Vec::as_slice).collect::<Vec<_>>());
            for (x, d) in rows.iter_mut().zip(downs) {
                x.iter_mut().zip(d).for_each(|(x, d)| *x += d);
            }
        }
        let states: Vec<Vec<f32>> = rows.iter().map(|x| rms_norm(x, Some(&w.norm), hp.eps)).collect();
        // The head, a guess after another.
        let zeros = vec![0.0; n];
        let mix = p.checked_sub(1).and_then(|last| self.mixes.get(last)).unwrap_or(&zeros);
        let (mut state, mut before, mut guesses, mut all) = (vec![0.0; rank], token, vec![], vec![]);
        let count = picks.map_or(hp.block - 1, |p| p.len().min(hp.block - 1));
        for (g, h) in states[1..=count].iter().enumerate() {
            let row = w.w1.row(before as usize);
            let input: Vec<f32> = state.iter().chain(row).chain(h).chain(mix).copied().collect();
            let raw: Vec<f32> = w.rnn.times(&input).iter().zip(&w.rnn_b).map(|(r, b)| r + b).collect();
            for (j, s) in state.iter_mut().enumerate() {
                let gate = sigmoid(raw[j]);
                *s = gate * *s + (1.0 - gate) * raw[rank + j].tanh();
            }
            let latent: Vec<f32> = raw[2 * rank..].iter().map(|r| r.tanh()).collect();
            let out = w.hidden_out.times(&latent);
            let hidden: Vec<f32> = (0..n).map(|i| h[i] + out[i] + w.hidden_out_b[i]).collect();
            let logits = products(head, &[&hidden]).remove(0);
            let logit = |t: u32| logits[t as usize];
            let best = tokens.iter().copied().reduce(|b, t| if logit(t) > logit(b) { t } else { b }).unwrap_or(0);
            guesses.push(best);
            before = picks.and_then(|p| p.get(g).copied()).unwrap_or(best);
            all.push(logits);
        }
        Ok((guesses, all))
    }
}

/// The attention of `q`'s heads over `keys` and `values`, each head of q of the head of the keys of its group.
fn attend(q: &[f32], keys: &[&[f32]], values: &[&[f32]], hp: &DraftHp) -> Vec<f32> {
    let (dim, group) = (hp.head_dim, hp.n_head / hp.n_head_kv);
    let scale = 1.0 / (dim as f32).sqrt();
    let mut out = vec![0.0; q.len()];
    for (h, (qh, oh)) in q.chunks_exact(dim).zip(out.chunks_exact_mut(dim)).enumerate() {
        let at = (h / group) * dim..(h / group + 1) * dim;
        let scores: Vec<f32> = keys.iter().map(|k| dot(qh, &k[at.clone()]) * scale).collect();
        let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
        let sum: f32 = e.iter().sum();
        for (e, v) in e.iter().zip(values) {
            for (o, x) in oh.iter_mut().zip(&v[at.clone()]) {
                *o = (e / sum).mul_add(*x, *o);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drafter's guesses of a context are its own again: committing a position past the context drops those after
    /// it, so that the guesses after it are those of the context up to it.
    #[test]
    fn a_commit_drops_the_positions_after_it() {
        let hp = DraftHp::small(&Hp::small());
        let (vocab, w) = (50, DraftWeights::random(&hp, 50, 3));
        let all: Vec<u32> = (0..vocab as u32).collect();
        let head = Mat::new(vocab, 32, crate::reference::Numbers::new(4).floats(vocab * 32, 0.5));
        let mut r = crate::reference::Numbers::new(5);
        let taps: Vec<Vec<Vec<f32>>> = (0..12).map(|_| (0..3).map(|_| r.floats(32, 1.0)).collect()).collect();
        let x = r.floats(32, 1.0);
        let mut d = Draft::new(hp.clone(), &w);
        for (pos, t) in taps.iter().enumerate().take(9) {
            d.commit(pos, &t.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        }
        let want = d.guess(9, &x, 7, &head, &all).unwrap();
        assert_eq!(want.len(), hp.block - 1);
        for (pos, t) in taps.iter().enumerate().skip(9) {
            d.commit(pos, &t.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        }
        assert_eq!(d.len(), 12);
        // Of the context before the block alone, whatever comes after it.
        assert_eq!(d.guess(9, &x, 7, &head, &all).unwrap(), want);
        assert_ne!(d.guess(12, &x, 7, &head, &all).unwrap(), want);
        let t = &taps[8];
        d.commit(8, &t.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        assert_eq!((d.len(), d.guess(9, &x, 7, &head, &all).unwrap()), (9, want));
        assert!(d.commit(10, &taps[0].iter().map(Vec::as_slice).collect::<Vec<_>>()).is_err());
        assert!(d.guess(10, &x, 7, &head, &all).is_err());
    }
}
