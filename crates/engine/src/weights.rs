//! The weights that the GPU has, but the experts': of each layer the norms, the queries of the mixes, the dense matrices
//! in BF16, the short convolutions' weights, the clips' scales and the relative profiles, and the controllers of the
//! loop; and the output's.

use std::ops::Range;

use ik_model::checkpoint::{Checkpoint, Dtype};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda, Grid, Plain};

use crate::Result;
use crate::shape::{GATES, HEAD, HEADS, KV, KV_HEADS, REL, WARP_ROWS, att_col};

/// A BF16 matrix, its rows as words of two values, the first in the low half, as `gemv` reads them; made of parts, the
/// rows of tensors one after another, each part's rounded up to a warp's 32 with rows of 0.
pub struct Dense {
    pub w: Buffer<u32>,
    pub rows: usize,
    pub k: usize,
    /// The rows of each part.
    pub parts: Vec<Range<usize>>,
}

/// The 6-bit sketch of the vocabulary head, which [`sketch`](kernite_dense::kernels) makes of each row: its values
/// near whole multiples of its scale, of 6 bits each, in `codes`, `[rows / 16][k / 128][3][32][4]`, of tiles of 16
/// rows as `screen`'s `mma` takes them; its scale; and the bound of its products' error as a multiple of the input's
/// norm. A step that wants each token's most likely alone bounds each row's logit by it first, and the head's product
/// then reads only the tiles of rows that may hold one.
pub struct Sketch {
    pub codes: Buffer<u32>,
    pub s: Buffer<f32>,
    pub e: Buffer<f32>,
}

/// What the bound of a sketch's error holds beside what the sketch leaves of a row, as a multiple of the norms of the
/// row and the input, `c` of [`sketch`](kernite_dense::kernels): of the head's product, the rounding of f32 sums of
/// 2304 terms, `3e-4` at most; what the input's two parts of 8 bits leave of it, `7.5e-4` at most of the norms of the
/// input and of the sketch's row, which the bound takes of the row's and of what the sketch leaves; and the screen's
/// own rounding, `1e-4`: `1.2e-3` in all.
const SKETCH_ROUNDING: f32 = 2e-3;

/// The most columns of a matrix that a sketch takes: those of an input of 288 runs of 8, as `sketch_input` takes it.
pub const SKETCH_COLS: usize = 2304;

/// The columns of which a sketch takes a multiple: 72 runs of 16, as its lanes take 9 runs each and `mma` 128 values.
pub const SKETCH_STEP: usize = 1152;

impl Sketch {
    /// The sketch of `head`, of a multiple of [`SKETCH_STEP`] columns, [`SKETCH_COLS`] at most, by the GPU of `cuda`.
    pub fn of(cuda: &Cuda, k: &kernite_dense::kernels::Kernels, head: &Dense) -> Result<Sketch> {
        let (rows, cols) = (head.rows, head.k);
        if !cols.is_multiple_of(SKETCH_STEP) || cols > SKETCH_COLS {
            let most = SKETCH_COLS;
            return Err(
                format!("a sketch of rows of {cols} values; it takes multiples of {SKETCH_STEP} to {most}").into()
            );
        }
        let tiles = rows.div_ceil(16);
        let mut codes = cuda.alloc::<u32>(tiles * 16 * cols * 3 / 16)?;
        let (mut s, mut e) = (cuda.alloc::<f32>(rows)?, cuda.alloc::<f32>(rows)?);
        let grid = Grid::of([tiles, 3, 1], [4, 8, (cols / 128).max(16)]);
        let [chunks, supers] = [cols / 16, cols / 128];
        let c = SKETCH_ROUNDING;
        k.sketch(grid, &head.w, &mut codes, &mut s, &mut e, rows, chunks, supers, c)?;
        cuda.sync()?;
        Ok(Sketch { codes, s, e })
    }
}

/// Rows `at` of a [`Dense`], a projection of their own: `rows` of them, and its parts', from `at.start` on.
pub struct Rows {
    pub at: Range<usize>,
    pub rows: usize,
    pub parts: Vec<Range<usize>>,
}

/// The controllers of a layer of the loop, of the q, k and v inputs and the experts', side by side, so that a launch
/// makes those of the attention's three inputs at once: their down products, `[4][64][2n]`, their forget and gain rows,
/// `[4][2][n][64]` as words, and the queries of their messages, `[4][n]`, each controller's row its own.
pub struct Controllers {
    pub down: Dense,
    pub fg: Buffer<u32>,
    pub msg_q: Buffer<f32>,
}

/// A layer's weights on the GPU.
pub struct Layer {
    pub swa: bool,
    /// The norms of the q, k and v inputs, `[3][n]`: one, `[n]`, on a sliding-window layer.
    pub in_norms: Buffer<f32>,
    /// The queries of the attention's inputs, `[1 or 3][n]`, and how many; none on layer 0.
    pub attn_q: Option<(Buffer<f32>, usize)>,
    pub ffn_q: Buffer<f32>,
    pub ffn_norm: Buffer<f32>,
    /// The projections of the q, k and v inputs, one after another, so that a token's take one launch.
    pub qkv: Dense,
    /// Of the q input: queries, output gates, relative states and sinks, a part each.
    pub q: Rows,
    /// Of the k and v inputs, and on a full-attention layer their convolutions' taps, a second part.
    pub k: Rows,
    pub v: Rows,
    /// The short convolutions' weights, `[c][4]`, the oldest input's first.
    pub k_conv: Buffer<f32>,
    pub v_conv: Buffer<f32>,
    pub post_conv: Buffer<f32>,
    pub ffn_conv: Buffer<f32>,
    /// The attention's output projection, where the GPU holds it: of no rows where the nodes do.
    pub wo: Dense,
    pub router: Dense,
    pub router_bias: Buffer<f32>,
    /// The clips' scales, `[heads][128]` and `[heads][16]`.
    pub q_clip: Buffer<f32>,
    pub rel_clip: Buffer<f32>,
    /// The relative bias profiles, BF16 `[16][extent]`, and the extent; and the same as `flash` reads them, f16 `[pad +
    /// extent][16]` as words, the first `pad` rows 0.
    pub rel_proj: Buffer<u16>,
    pub extent: usize,
    pub profiles: Buffer<u32>,
    /// Of a layer of the loop's core: its controllers.
    pub controllers: Option<Controllers>,
}

/// `wo`, the attention's output projection, BF16 `[n][3072]`: each row's columns in the order of [`att_col`], that of
/// the attention's output.
fn att_order(wo: &[u16], n: usize) -> Vec<u32> {
    let nh = HEADS * HEAD;
    let mut words = vec![0u32; n * nh / 2];
    let mut row = vec![0u16; nh];
    for (src, dst) in wo.chunks_exact(nh).zip(words.chunks_exact_mut(nh / 2)) {
        for (h, d) in (0..HEADS).flat_map(|h| (0..HEAD).map(move |d| (h, d))) {
            row[att_col(h, d)] = src[h * HEAD + d];
        }
        for (w, &[lo, hi]) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
            *w = u32::from(lo) | u32::from(hi) << 16;
        }
    }
    words
}

/// The relative profiles `rel`, BF16 `[16][extent]`, as `flash` reads them: `[pad + extent][16]` as words of the f16s
/// nearest them, two each, the first in the low half, values `2i` and `2i + 1` at word `2 (i % 4) + i / 4`, so that a
/// lane's operand of an `mma`, values 2c and 2c + 1 and 8 after, is 8 bytes; the first `pad` rows 0. Of the
/// checkpoint's, the f16s are the BF16s but of 95 of 393216, below 2^-14, each less than 2^-24 from its own.
fn profiles(rel: &[u16], extent: usize, pad: usize) -> Vec<u32> {
    let half = |b: u16| u32::from(half::f16::from_f32(f32::from_bits(u32::from(b) << 16)).to_bits());
    let mut words = vec![0u32; (pad + extent) * REL / 2];
    for (d, row) in words[pad * REL / 2..].as_chunks_mut::<{ REL / 2 }>().0.iter_mut().enumerate() {
        for i in 0..REL / 2 {
            row[2 * (i % 4) + i / 4] = half(rel[2 * i * extent + d]) | half(rel[(2 * i + 1) * extent + d]) << 16;
        }
    }
    words
}

/// The GPU's weights but the experts'.
pub struct Weights {
    pub layers: Vec<Layer>,
    pub tok_norm: Buffer<f32>,
    pub out_q: Buffer<f32>,
    pub out_norm: Buffer<f32>,
    /// The vocabulary head's first rows, as many as the GPU's memory has room for: the nodes have the others.
    pub unembed: Dense,
    /// The head's sketch, where the GPU has all of the head and room for it beside; and of a drafter's, the sketch of
    /// the head's rows of the tokens its guesses may be, in their order.
    pub sketch: Option<Sketch>,
    pub guessed: Option<Sketch>,
    /// The weights of a norm that has none, 1s, `[n]`, and the taps of a layer that has none, 0s, `[8][4]`.
    pub ones: Buffer<f32>,
    pub no_taps: Buffer<f32>,
    /// The rows of 0 before each layer's `profiles`: as many as `flash` takes of a batch's most tokens.
    pub pad: usize,
}

/// The rows of each of `parts`, each its name and rows, one after another, each part's rounded up to a warp's 32 with
/// rows of 0; and the rows of all.
fn layout(parts: &[(String, usize)]) -> (Vec<Range<usize>>, usize) {
    let mut end = 0;
    let ranges = parts
        .iter()
        .map(|(_, rows)| {
            let at = end..end + rows;
            end += rows.next_multiple_of(WARP_ROWS);
            at
        })
        .collect();
    (ranges, end)
}

/// What reads the weights of the checkpoint to the GPU.
pub(crate) struct Loader<'a> {
    pub ck: &'a Checkpoint,
    pub hp: &'a Hp,
    pub cuda: &'a Cuda,
    /// The rows of 0 before the relative profiles that `flash` reads.
    pub pad: usize,
}

impl Loader<'_> {
    /// The values of float tensor `name`, which must be of `shape`.
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.ck.tensor(name)?;
        if t.shape != shape {
            return Err(format!("{name} is {:?}, not {shape:?}", t.shape).into());
        }
        Ok(self.ck.floats(name)?)
    }

    /// `values` in a buffer of the GPU's.
    pub fn upload<T: Plain>(&self, values: &[T]) -> Result<Buffer<T>> {
        Ok(self.cuda.upload(values)?)
    }

    /// The attention's output projection of layer `i`, its columns in the order of the attention's output, as words.
    pub fn wo(&self, i: usize) -> Result<Vec<u32>> {
        let (n, nh) = (self.hp.n_embd, HEADS * HEAD);
        Ok(att_order(&self.ck.bf16(&format!("model.llm.layers.{i}.attn.wo_ud.weight"), &[n, nh])?, n))
    }

    /// The BF16 matrix of rows of `k` values, of `words`, `[rows][k / 2]`: a [`Dense`] of no rows where it has none.
    pub fn matrix(&self, mut words: Vec<u32>, k: usize) -> Result<Dense> {
        let rows = words.len() / (k / 2);
        words.resize(words.len().max(1), 0);
        Ok(Dense { w: self.upload(&words)?, rows, k, parts: std::iter::once(0..rows).collect() })
    }

    /// Float tensor `name` of `shape` on the GPU.
    fn vector(&self, name: &str, shape: &[usize]) -> Result<Buffer<f32>> {
        self.upload(&self.floats(name, shape)?)
    }

    /// The BF16 matrix of the tensors `parts`, each its name and rows, of `k` values each.
    pub fn dense(&self, parts: &[(String, usize)], k: usize) -> Result<Dense> {
        let (ranges, rows) = layout(parts);
        Ok(Dense { w: self.upload(&self.words_of(parts, k)?)?, rows, k, parts: ranges })
    }

    /// The words of the BF16 matrix of the tensors `parts`, as [`layout`] places their rows, of `k` values each.
    fn words_of(&self, parts: &[(String, usize)], k: usize) -> Result<Vec<u32>> {
        let (ranges, rows) = layout(parts);
        let mut words = vec![0u32; rows * k / 2];
        for ((name, rows), at) in parts.iter().zip(ranges) {
            let bytes = self.ck.bytes(name, Dtype::BF16, &[*rows, k])?;
            let to = words.get_mut(at.start * k / 2..at.end * k / 2).ok_or("a part past the matrix")?;
            for (w, &b) in to.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(b);
            }
        }
        Ok(words)
    }

    /// The tensors of layer `i`'s q, k and v projections, each its name and rows: q's 4, then k's and v's, 1 each of a
    /// sliding window's layer, else 2, the second the taps of its short convolution.
    fn qkv_parts(&self, i: usize) -> Vec<(String, usize)> {
        let (nh, taps) = (HEADS * HEAD, KV_HEADS * self.hp.n_conv);
        let attn = |s: &str| format!("model.llm.layers.{i}.attn.{s}");
        let q = [("wq_du", nh), ("gate_attn", nh), ("wr_du", HEADS * REL), ("attn_sink_proj", HEADS)];
        let mut parts: Vec<(String, usize)> = q.map(|(s, rows)| (attn(&format!("{s}.weight")), rows)).into();
        for c in ["k", "v"] {
            parts.push((attn(&format!("w{c}_dv.weight")), KV));
            if !self.hp.is_swa[i] {
                parts.push((attn(&format!("{c}_sconv.weight_proj")), taps));
            }
        }
        parts
    }

    /// Layer `i`'s q, k and v projections, as words, the rows of each tensor as the layer's `qkv` has them.
    pub fn qkv(&self, i: usize) -> Result<Vec<u32>> {
        self.words_of(&self.qkv_parts(i), self.hp.n_embd)
    }

    /// The first rows of the vocabulary head, of `words`, `[rows][n / 2]`: a [`Dense`] of no rows where it has none.
    pub fn head(&self, words: Vec<u32>) -> Result<Dense> {
        self.matrix(words, self.hp.n_embd)
    }

    /// The weights of a short convolution of `c` channels, `[c][4]` oldest first: of a conv1d's `[c][1][4]`, oldest
    /// first, or of a static one's `[4][c]`, whose first is of the token's own input.
    fn conv(&self, name: &str, c: usize, is_static: bool) -> Result<Buffer<f32>> {
        let w = match is_static {
            true => {
                let w = self.floats(name, &[4, c])?;
                (0..c).flat_map(|ch| (0..4).map(move |j| (ch, j))).map(|(ch, j)| w[(3 - j) * c + ch]).collect()
            }
            false => self.floats(name, &[c, 1, 4])?,
        };
        self.upload(&w)
    }

    /// The words of BF16 tensor `name` of `shape`, two values each.
    pub fn words(&self, name: &str, shape: &[usize]) -> Result<Vec<u32>> {
        let bytes = self.ck.bytes(name, Dtype::BF16, shape)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect())
    }

    /// The controllers of layer `i`, with `msg_q` the queries of their messages.
    fn controllers(&self, i: usize, msg_q: &[f32]) -> Result<Controllers> {
        let n = self.hp.n_embd;
        let name = |c: &str, s: &str| format!("model.llm.layers.{i}.controllers.{c}.{s}");
        let all = ["attn", "k", "v", "mlp"];
        let down = self.dense(&all.map(|c| (name(c, "down_weight"), GATES)), 2 * n)?;
        let mut fg = vec![];
        for c in all {
            fg.extend(self.words(&name(c, "forget_weight"), &[n, GATES])?);
            fg.extend(self.words(&name(c, "gain_weight"), &[n, GATES])?);
        }
        Ok(Controllers { down, fg: self.upload(&fg)?, msg_q: self.upload(msg_q)? })
    }

    /// The GPU's weights of layer `i`.
    pub fn layer(&self, i: usize) -> Result<Layer> {
        let (hp, n) = (self.hp, self.hp.n_embd);
        let name = |s: &str| format!("model.llm.layers.{i}.{s}");
        let swa = hp.is_swa[i];
        let norm = |s: &str| self.vector(&name(s), &[n]);
        let in_norms = match swa {
            true => norm("attn_norm.weight")?,
            false => {
                let each = ["q", "k", "v"].map(|s| self.floats(&name(&format!("{s}_input_norm.weight")), &[n]));
                let [q, k, v] = each;
                self.upload(&[q?, k?, v?].concat())?
            }
        };
        let queries = if swa { 1 } else { 3 };
        let attn_q = match i {
            0 => None,
            _ => {
                let shape = if swa { vec![n] } else { vec![3, n] };
                Some((self.vector(&format!("model.llm.attn_res.attn_queries.{}", i - 1), &shape)?, queries))
            }
        };
        let conv = |c: &str| match swa {
            true => self.conv(&name(&format!("attn.{c}_sconv.weight")), KV, false),
            false => self.conv(&name(&format!("attn.{c}_sconv.static_w")), KV, true),
        };
        let (k_conv, v_conv) = (conv("k")?, conv("v")?);
        // Its shape: the engine places its words, on the GPU or the nodes.
        let (parts, rows) = layout(&self.qkv_parts(i));
        let qkv = Dense { w: self.upload(&[0u32])?, rows, k: n, parts };
        // q's 4 parts, then k's and v's, 1 or 2 each.
        let each = if swa { 1 } else { 2 };
        let rows = |from: usize, count: usize| -> Result<Rows> {
            let ps = qkv.parts.get(from..from + count).ok_or("fewer parts of q, k and v than their tensors")?;
            let start = ps.first().map_or(0, |p| p.start);
            let end = qkv.parts.get(from + count).map_or(qkv.rows, |p| p.start);
            let parts = ps.iter().map(|p| p.start - start..p.end - start).collect();
            Ok(Rows { at: start..end, rows: end - start, parts })
        };
        let (q, k, v) = (rows(0, 4)?, rows(4, each)?, rows(4 + each, each)?);
        let extent = if swa { hp.n_swa } else { hp.rel_extent };
        let rel: Vec<u16> = self.ck.bf16(&name("attn.rel_logits_proj.proj"), &[REL, extent])?;
        let controllers = match (hp.loop_start..hp.loop_end).contains(&i) {
            false => None,
            true => {
                let (j, core) = (i - hp.loop_start, hp.loop_end - hp.loop_start);
                let rows = |s: &str| -> Result<Vec<f32>> {
                    let q = self.floats(&format!("model.llm.middle_cycle_cross_pass_{s}"), &[2 * core, n])?;
                    Ok(q[2 * j * n..(2 * j + 2) * n].to_vec())
                };
                // The queries of the q input's and the experts', then of the k and v inputs': each controller's in its
                // own row.
                let (qs, kv) = (rows("queries")?, rows("kv_queries")?);
                let msg_q = [&qs[..n], &kv[..n], &kv[n..], &qs[n..]].concat();
                Some(self.controllers(i, &msg_q)?)
            }
        };
        Ok(Layer {
            swa,
            in_norms,
            attn_q,
            ffn_q: self.vector(&format!("model.llm.attn_res.mlp_queries.{i}"), &[n])?,
            ffn_norm: norm("mlp_norm.weight")?,
            qkv,
            q,
            k,
            v,
            k_conv,
            v_conv,
            post_conv: self.conv(&name("attn_sconv.weight"), n, false)?,
            ffn_conv: self.conv(&name("mlp_sconv.weight"), n, false)?,
            wo: self.matrix(vec![], HEADS * HEAD)?,
            router: self.dense(&[(name("mlp.gate.weight"), hp.n_expert)], n)?,
            router_bias: self.vector(&name("mlp.gate.bias"), &[hp.n_expert])?,
            q_clip: self.vector(&name("attn.q_l2_clip.scale"), &[HEADS, HEAD])?,
            rel_clip: self.vector(&name("attn.rel_l2_clip.scale"), &[HEADS, REL])?,
            profiles: self.upload(&profiles(&rel, extent, self.pad))?,
            rel_proj: self.upload(&rel)?,
            extent,
            controllers,
        })
    }

    /// The GPU's weights but the experts'.
    pub fn weights(&self) -> Result<Weights> {
        let (hp, n) = (self.hp, self.hp.n_embd);
        let layers = (0..hp.n_phys).map(|i| self.layer(i)).collect::<Result<_>>()?;
        Ok(Weights {
            layers,
            tok_norm: self.vector("model.llm.embed_norm.weight", &[n])?,
            out_q: self.vector("model.llm.attn_res.output_query", &[n])?,
            out_norm: self.vector("model.llm.norm.weight", &[n])?,
            unembed: self.head(vec![])?,
            sketch: None,
            guessed: None,
            ones: self.upload(&vec![1.0; n])?,
            no_taps: self.upload(&[0.0; KV_HEADS * 4])?,
            pad: self.pad,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each value of a row of the output's projection goes to the column of its head's dimension in the attention's
    /// output, and the columns are each one of them.
    #[test]
    fn the_output_projection_takes_the_attention_in_its_order() {
        let (n, nh) = (2, HEADS * HEAD);
        let wo: Vec<u16> = (0..n * nh).map(|i| i as u16).collect();
        let words = att_order(&wo, n);
        let value = |row: usize, col: usize| (words[(row * nh + col) / 2] >> (16 * (col % 2))) as u16;
        let mut seen = vec![false; nh];
        for (h, d) in (0..HEADS).flat_map(|h| (0..HEAD).map(move |d| (h, d))) {
            let col = att_col(h, d);
            assert!(!seen[col], "head {h} dimension {d} at column {col} twice");
            seen[col] = true;
            for row in 0..n {
                assert_eq!(value(row, col), (row * nh + h * HEAD + d) as u16);
            }
        }
        assert_eq!(att_col(4, 37), 1024 + 128 * 2 + 16 + 5);
    }

    /// Row `pad + d` of the profiles as `flash` reads them has the f16 of value `i` of distance `d` at its word `2 (i /
    /// 2 % 4) + i / 8`, and the rows before are 0.
    #[test]
    fn the_profiles_are_by_distance_after_the_pad() {
        let (extent, pad) = (5, 3);
        let of = |i: usize| (i as f32 + 1.0) / 64.0 - 0.5;
        let rel: Vec<u16> = (0..REL * extent).map(|i| (of(i).to_bits() >> 16) as u16).collect();
        let words = profiles(&rel, extent, pad);
        assert_eq!(words.len(), (pad + extent) * REL / 2);
        let value = |row: usize, i: usize| (words[row * REL / 2 + 2 * (i / 2 % 4) + i / 8] >> (16 * (i % 2))) as u16;
        for i in 0..REL {
            for row in 0..pad {
                assert_eq!(value(row, i), 0);
            }
            for d in 0..extent {
                assert_eq!(half::f16::from_bits(value(pad + d, i)).to_f32(), of(i * extent + d));
            }
        }
    }
}
