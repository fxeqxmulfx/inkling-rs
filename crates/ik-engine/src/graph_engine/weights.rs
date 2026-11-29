//! What of the weights a place has: of each matrix the rows whose products are made there, and of each vector the
//! channels that are kept there, in memory on its node.

use std::ops::Range;
use std::sync::Arc;

use kernite_cpu::{Grid, Items, Rows, launch, launch_parts};
use kernite_graph_engine::{Near, Node};

use super::math::{CTRL, CTRL_BLOCK, GATES, ctrl_blocks};
use super::place::Matrix;
use super::{Dims, Result, text};
use crate::checkpoint::{Checkpoint, Dtype};
use crate::experts::{Fmt, Mat};
use crate::g4;
use crate::hp::Hp;

/// The rows of one matrix of a layer's experts that a place has, of each expert the same.
pub struct Experts {
    pub fmt: Fmt,
    /// Whether the rows are in the layout of g4.rs.
    pub g4: bool,
    /// The first of the rows, how many there are, and the values of one.
    pub first: usize,
    pub rows: usize,
    pub k: usize,
    /// What each expert's rows are scaled by.
    pub factor: Near<f32>,
    /// [expert][row] of codes and of scales, and the bytes of a row's.
    q: Near<u8>,
    s: Near<u8>,
    qw: usize,
    sw: usize,
}

impl Experts {
    /// The rows of expert `e`.
    #[inline]
    pub fn of(&self, e: usize) -> Mat<'_> {
        let (q, s) = (self.rows * self.qw, self.rows * self.sw);
        Mat { fmt: self.fmt, q: &self.q[e * q..(e + 1) * q], s: &self.s[e * s..(e + 1) * s], factor: 1.0, rows: self.rows, k: self.k }
    }
}

/// What a place has of the controllers of a layer of the loop, each in the order q, k, v, the experts' input.
pub struct LoopW {
    /// The down projections [64] of the place's channels, those of the input and those of the message.
    pub down: [[Matrix; 2]; 4],
    /// The gains and the forget weights of the place's channels, by blocks of them (see `math::ctrl_blocks`).
    pub out: [Near<u16>; 4],
    /// The queries of the layer's messages, at the place's channels: those of the attention's and the experts' input, and
    /// those of k and v.
    pub msg_q: [Near<f32>; 4],
}

pub struct LayerW {
    pub swa: bool,
    /// The norms of the attention's inputs, whole: of q, k and v, or one of all three.
    pub in_norms: Vec<Near<f32>>,
    /// The queries of the attention's inputs at the place's channels: none, one, or those of q, k and v.
    pub attn_q: Vec<Near<f32>>,
    pub ffn_q: Near<f32>,
    /// The norm of the experts' input, whole.
    pub ffn_norm: Near<f32>,
    /// The projections of the q input, of the place's heads: q | output gate | relative states | sinks.
    pub g: Matrix,
    /// The projection of K at place 0, of V at place 1, with that of the convolution's taps in full attention.
    pub kv: Matrix,
    /// The rows of the output projection that give the place's channels.
    pub wo: Matrix,
    /// Half of the router's rows, and the bias, whole.
    pub router: Matrix,
    pub router_bias: Near<f32>,
    pub q_clip: Near<f32>,
    pub rel_clip: Near<f32>,
    /// The relative bias profiles [16][extent], BF16, whole.
    pub rel_proj: Near<u16>,
    /// The short convolutions' weights, [4] oldest first: of K at place 0 and V at place 1, and at the place's channels.
    pub kv_conv: Near<f32>,
    pub post_conv: Near<f32>,
    pub ffn_conv: Near<f32>,
    pub gate_up: Experts,
    pub down: Experts,
    pub lp: Option<LoopW>,
}

pub struct Weights {
    pub layers: Vec<LayerW>,
    /// At the place's channels.
    pub tok_norm: Near<f32>,
    pub out_q: Near<f32>,
    /// Whole.
    pub out_norm: Near<f32>,
    /// The place's rows of the unembedding.
    pub unembed: Matrix,
}

/// The rows of the unembedding that place `p` has.
pub fn vocab_rows(hp: &Hp, p: usize) -> Range<usize> {
    let half = (hp.n_vocab / 2).next_multiple_of(16);
    if p == 0 { 0..half } else { half..hp.n_vocab }
}

/// Rows of a tensor: its name, how many it has, and which of them they are.
pub type TensorRows = (String, usize, Range<usize>);

/// The rows of the projections of the q input that place `p` has, of layer `i`: those of its heads' queries, output
/// gates, relative states and sinks.
pub fn dense_rows(hp: &Hp, i: usize, p: usize) -> [TensorRows; 4] {
    let (nh, nr) = (hp.n_head * hp.head_dim, hp.n_head * hp.n_rel);
    [("wq_du", nh), ("gate_attn", nh), ("wr_du", nr), ("attn_sink_proj", hp.n_head)]
        .map(|(name, all)| (format!("model.llm.layers.{i}.attn.{name}.weight"), all, p * all / 2..(p + 1) * all / 2))
}

/// What copies the weights of place `p` to its node, with the threads of `grid`.
pub struct Loader {
    pub ck: Arc<Checkpoint>,
    pub hp: Hp,
    pub d: Dims,
    pub node: Node,
    pub grid: Grid<'static>,
    pub p: usize,
}

impl Loader {
    /// `values`, on the place's node.
    fn near<T: Copy>(&self, values: &[T]) -> Result<Near<T>> {
        self.node.copied(values).map_err(text)
    }

    /// The rows `range` of each of the BF16 tensors [total][k], one under the other.
    fn rows(&self, parts: &[TensorRows], k: usize) -> Result<Matrix> {
        let mut src: Vec<&[u8]> = vec![];
        for (name, total, range) in parts {
            let b = self.ck.get(name, Dtype::BF16, &[*total, k])?;
            src.extend(b[range.start * k * 2..range.end * k * 2].chunks_exact(k * 2));
        }
        let mut w = self.node.zeros::<u16>(src.len() * k).map_err(text)?;
        launch_parts(self.grid, Rows::new(&mut w, k).by_rows(32), |_, mut w| {
            for r in w.rows() {
                for (t, b) in w.row_mut(r).unwrap_or_default().iter_mut().zip(src[r].chunks_exact(2)) {
                    *t = u16::from_le_bytes([b[0], b[1]]);
                }
            }
        })
        .map_err(text)?;
        Ok(Matrix { w, k })
    }

    /// The floats of a tensor of this type and shape.
    fn floats(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.ck.tensor(name)?;
        if t.dtype != dtype || t.shape.as_slice() != shape {
            return Err(format!("{name}: {:?} {:?}, not {dtype:?} {shape:?}", t.dtype, t.shape));
        }
        self.ck.floats(name)
    }

    /// The place's channels.
    fn channels(&self) -> Range<usize> {
        self.p * self.d.h..(self.p + 1) * self.d.h
    }

    /// The place's channels of each row of n.
    fn halves(&self, v: &[f32]) -> Result<Vec<Near<f32>>> {
        v.chunks_exact(self.d.n).map(|row| self.near(&row[self.channels()])).collect()
    }

    /// The place's channels of a vector of n.
    fn half(&self, v: &[f32]) -> Result<Near<f32>> {
        self.near(&v[self.channels()])
    }

    /// The weights of a short convolution, [4] oldest first of the channels `of`: from a conv1d's [c][1][4], oldest
    /// first, or a static one's [4][c], lag 0 the current token.
    fn conv(&self, name: &str, c: usize, is_static: bool, of: Range<usize>) -> Result<Near<f32>> {
        let shape = if is_static { vec![4, c] } else { vec![c, 1, 4] };
        let w = self.floats(name, Dtype::BF16, &shape)?;
        let mut o = vec![];
        for j in 0..4 {
            o.extend(of.clone().map(|ch| if is_static { w[(3 - j) * c + ch] } else { w[ch * 4 + j] }));
        }
        self.near(&o)
    }

    /// The place's rows of the matrix `w` [experts][total][k] of layer `i`.
    fn experts(&self, i: usize, w: &str, total: usize, k: usize) -> Result<Experts> {
        let ne = self.hp.n_expert;
        let name = |part: &str| format!("model.llm.layers.{i}.mlp.experts.{w}_{part}");
        let fmt = match self.ck.tensor(&name("weight"))?.dtype {
            Dtype::U8 => Fmt::NvFp4,
            Dtype::F8E4M3 => Fmt::MxFp8,
            d => return Err(format!("layer {i}: experts of {d:?}; the engine reads ModelOpt NVFP4 (U8 codes) or MXFP8 (F8_E4M3 values)")),
        };
        let (qt, st, qw, sw) = match fmt {
            Fmt::NvFp4 => (Dtype::U8, Dtype::F8E4M3, k / 2, k / 16),
            Fmt::MxFp8 => (Dtype::F8E4M3, Dtype::U8, k, k / 32),
        };
        let qs = self.ck.get(&name("weight"), qt, &[ne, total, qw])?;
        let ss = self.ck.get(&name("weight_scale"), st, &[ne, total, sw])?;
        let factor = if fmt == Fmt::NvFp4 {
            let amax = self.ck.floats(&name("weight_amax"))?;
            let denom = self.ck.floats(&name("weight_outer_scale_denominator"))?[0];
            amax.iter().map(|&a| a / denom).collect()
        } else {
            vec![1f32; ne]
        };
        let half = total / 2;
        assert!(total.is_multiple_of(32), "{total} rows");
        let first = self.p * half;
        let mut q = self.node.zeros::<u8>(ne * half * qw).map_err(text)?;
        let mut s = self.node.zeros::<u8>(ne * half * sw).map_err(text)?;
        let g4 = fmt == Fmt::NvFp4 && k.is_multiple_of(128);
        // an expert's a row
        let experts = Items::new(ne, (Rows::new(&mut q, half * qw).by_rows(1), Rows::new(&mut s, half * sw).by_rows(1)));
        launch(self.grid, |_| {
            for (e, (mut q, mut s)) in &experts {
                let at = e * total + first;
                let (fq, fs) = (&qs[at * qw..(at + half) * qw], &ss[at * sw..(at + half) * sw]);
                let (tq, ts) = (q.row_mut(e).unwrap_or_default(), s.row_mut(e).unwrap_or_default());
                if g4 {
                    for r in 0..half {
                        let (a, b) = (r * qw..(r + 1) * qw, r * sw..(r + 1) * sw);
                        g4::relayout_row(k, &fq[a.clone()], &fs[b.clone()], &mut tq[a], &mut ts[b]);
                    }
                } else {
                    tq.copy_from_slice(fq);
                    ts.copy_from_slice(fs);
                }
            }
        })
        .map_err(text)?;
        Ok(Experts { fmt, g4, first, rows: half, k, factor: self.near(&factor)?, q, s, qw, sw })
    }

    /// The controllers of layer `i`, the `j`-th of the loop's core.
    fn controllers(&self, i: usize, j: usize) -> Result<LoopW> {
        let (hp, n, h) = (&self.hp, self.d.n, self.d.h);
        if hp.gate_rank != GATES || !h.is_multiple_of(CTRL) {
            return Err(format!("controllers of {} gates over {h} channels", hp.gate_rank));
        }
        let core = hp.loop_end - hp.loop_start;
        let q_mlp = self.floats("model.llm.middle_cycle_cross_pass_queries", Dtype::F32, &[2 * core, n])?;
        let k_v = self.floats("model.llm.middle_cycle_cross_pass_kv_queries", Dtype::F32, &[2 * core, n])?;
        let of = |v: &[f32]| self.halves(&v[2 * j * n..(2 * j + 2) * n]);
        let mut msg_q = of(&q_mlp)?;
        msg_q.extend(of(&k_v)?);
        let (mut down, mut out) = (vec![], vec![]);
        for c in ["attn", "k", "v", "mlp"] {
            let name = |s: &str| format!("model.llm.layers.{i}.controllers.{c}.{s}");
            let words = |name: &str, shape: &[usize]| -> Result<Vec<u16>> {
                Ok(self.ck.get(name, Dtype::BF16, shape)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
            };
            let w = words(&name("down_weight"), &[GATES, 2 * n])?;
            let part = |first: usize| -> Result<Matrix> {
                let cols: Vec<u16> = w.chunks_exact(2 * n).flat_map(|row| row[first..first + h].iter().copied()).collect();
                Ok(Matrix { w: self.near(&cols)?, k: h })
            };
            let at = self.p * h;
            down.push([part(at)?, part(n + at)?]);
            let (gain, forget) = (words(&name("gain_weight"), &[n, GATES])?, words(&name("forget_weight"), &[n, GATES])?);
            let mut blocks = self.node.zeros::<u16>(h / CTRL * CTRL_BLOCK).map_err(text)?;
            ctrl_blocks(h, |ch, g| [gain[(at + ch) * GATES + g], forget[(at + ch) * GATES + g]], &mut blocks);
            out.push(blocks);
        }
        let four = || "a controller is missing".to_string();
        Ok(LoopW {
            down: down.try_into().map_err(|_| four())?,
            out: out.try_into().map_err(|_| four())?,
            msg_q: msg_q.try_into().map_err(|_| four())?,
        })
    }

    fn layer(&self, i: usize) -> Result<LayerW> {
        let (hp, d, p) = (&self.hp, self.d, self.p);
        let n = d.n;
        let name = |s: &str| format!("model.llm.layers.{i}.{s}");
        let bf = Dtype::BF16;
        let swa = hp.is_swa[i];
        let norm = |s: &str| -> Result<Near<f32>> { self.near(&self.floats(&name(s), bf, &[n])?) };
        let in_norms = match swa {
            true => vec![norm("attn_norm.weight")?],
            false => vec![norm("q_input_norm.weight")?, norm("k_input_norm.weight")?, norm("v_input_norm.weight")?],
        };
        let attn_q = match i {
            0 => vec![],
            _ => {
                let shape = if swa { vec![n] } else { vec![3, n] };
                self.halves(&self.floats(&format!("model.llm.attn_res.attn_queries.{}", i - 1), Dtype::F32, &shape)?)?
            }
        };
        // the place's heads of a matrix of `all` rows
        let heads = |all: usize| p * all / 2..(p + 1) * all / 2;
        let g = self.rows(&dense_rows(hp, i, p), n)?;
        let (kv, taps) = (hp.kv_dim(), hp.n_head_kv * hp.n_conv);
        let c = if p == 0 { "k" } else { "v" };
        let (proj, sconv) = (name(&format!("attn.w{c}_dv.weight")), name(&format!("attn.{c}_sconv")));
        let (kv_rows, kv_conv) = if swa {
            (self.rows(&[(proj, kv, 0..kv)], n)?, self.conv(&format!("{sconv}.weight"), kv, false, 0..kv)?)
        } else {
            let tap = format!("{sconv}.weight_proj");
            (self.rows(&[(proj, kv, 0..kv), (tap, taps, 0..taps)], n)?, self.conv(&format!("{sconv}.static_w"), kv, true, 0..kv)?)
        };
        let extent = if swa { hp.n_swa } else { hp.rel_extent };
        let rel: Vec<u16> = self.ck.get(&name("attn.rel_logits_proj.proj"), bf, &[hp.n_rel, extent])?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let of_heads = |v: Vec<f32>| self.near(&v[heads(v.len())]);
        Ok(LayerW {
            swa,
            in_norms,
            attn_q,
            ffn_q: self.half(&self.floats(&format!("model.llm.attn_res.mlp_queries.{i}"), Dtype::F32, &[n])?)?,
            ffn_norm: norm("mlp_norm.weight")?,
            g,
            kv: kv_rows,
            wo: self.rows(&[(name("attn.wo_ud.weight"), n, self.channels())], d.nh)?,
            router: self.rows(&[(name("mlp.gate.weight"), hp.n_expert, heads(hp.n_expert))], n)?,
            router_bias: self.near(&self.floats(&name("mlp.gate.bias"), Dtype::F32, &[hp.n_expert])?)?,
            q_clip: of_heads(self.floats(&name("attn.q_l2_clip.scale"), bf, &[hp.n_head, hp.head_dim])?)?,
            rel_clip: of_heads(self.floats(&name("attn.rel_l2_clip.scale"), bf, &[hp.n_head, hp.n_rel])?)?,
            rel_proj: self.near(&rel)?,
            kv_conv,
            post_conv: self.conv(&name("attn_sconv.weight"), n, false, self.channels())?,
            ffn_conv: self.conv(&name("mlp_sconv.weight"), n, false, self.channels())?,
            gate_up: self.experts(i, "w13", 2 * hp.n_ff_exp, n)?,
            down: self.experts(i, "w2", n, hp.n_ff_exp)?,
            lp: match (hp.loop_start..hp.loop_end).contains(&i) {
                true => Some(self.controllers(i, i - hp.loop_start)?),
                false => None,
            },
        })
    }

    pub fn load(&self) -> Result<Weights> {
        let (hp, n) = (&self.hp, self.d.n);
        let layers = (0..hp.n_phys).map(|i| self.layer(i)).collect::<Result<_>>()?;
        let bf = Dtype::BF16;
        Ok(Weights {
            layers,
            tok_norm: self.half(&self.floats("model.llm.embed_norm.weight", bf, &[n])?)?,
            out_q: self.half(&self.floats("model.llm.attn_res.output_query", Dtype::F32, &[n])?)?,
            out_norm: self.near(&self.floats("model.llm.norm.weight", bf, &[n])?)?,
            unembed: self.rows(&[("model.llm.unembed.weight".into(), hp.n_vocab_padded, vocab_rows(hp, self.p))], n)?,
        })
    }
}
