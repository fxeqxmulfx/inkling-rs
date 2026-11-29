//! The experts of the CPU engine: the checkpoint's NVFP4 and MXFP8 matrices, the rows of each split over the NUMA
//! nodes. A layer's 8 experts of a token (or the experts of several tokens) run in two regions: the gate_up product and
//! the activation, then the down product, which a thread takes for a chunk of rows and all the experts.

use std::sync::Arc;

use crate::abuf::ABuf;
use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu::{dot_row, x_pos};
use crate::cpu_batch::dot_rows;
use crate::cpu_math::Simd;
use crate::dense::split_rows;
use crate::experts::{Fmt, Mat};
use crate::g4;
use crate::hp::Hp;
use crate::numa::NodeMem;
use crate::team::{Queues, Team};
use std::sync::atomic::{AtomicUsize, Ordering};

pub type Result<T> = std::result::Result<T, String>;

/// Rows of gate_up that a thread takes at once: 16 pairs of gate and up, whose 16 activations fill a cache line of the
/// activations' buffer.
const GU_CHUNK: usize = 32;
/// Rows of down that a thread takes at once.
const DN_CHUNK: usize = 16;
/// Rows of down at once for several tokens, a multiple of the 3 rows of a tile.
const DN_BATCH: usize = 12;

/// One matrix's part on a node, for all experts: rows a..b of each, its codes and scales, [expert][row][..].
struct NodePart {
    a: usize,
    b: usize,
    q: *const u8,
    s: *const u8,
}

/// A matrix of the experts of a layer.
struct Split {
    rows: usize,
    k: usize,
    fmt: Fmt,
    /// whether the rows are in the layout of g4.rs (NVFP4 rows of a multiple of 128 values)
    g4: bool,
    /// per expert: what its rows are scaled by
    factor: Vec<f32>,
    parts: Vec<NodePart>,
    /// bytes of a row's codes and scales
    qw: usize,
    sw: usize,
}

// SAFETY: the memory is written when the split is made, and then only read
unsafe impl Send for Split {}
unsafe impl Sync for Split {}

impl Split {
    /// The part of expert e that node n has, as a matrix of its rows (row 0 the part's first), and the part's first row.
    fn part(&self, n: usize, e: usize) -> (Mat<'_>, usize) {
        let p = &self.parts[n];
        let rows = p.b - p.a;
        let (qb, sb) = (rows * self.qw, rows * self.sw);
        // SAFETY: the node's memory holds each expert's rows a..b, qb bytes of codes and sb of scales
        let (q, s) = unsafe { (std::slice::from_raw_parts(p.q.add(e * qb), qb), std::slice::from_raw_parts(p.s.add(e * sb), sb)) };
        (Mat { fmt: self.fmt, q, s, factor: 1.0, rows, k: self.k }, p.a)
    }

    /// The rows that node n has.
    fn range(&self, n: usize) -> (usize, usize) {
        (self.parts[n].a, self.parts[n].b)
    }
}

/// How the copies of an expert matrix's node part are made.
#[derive(Clone, Copy)]
enum CopyTask {
    Bytes { dst: usize, src: usize, n: usize },
    /// codes (dq from qs) and scales (ds from ss) of `rows` rows of k values, recoded by g4
    G4 { dq: usize, ds: usize, qs: usize, ss: usize, rows: usize, k: usize },
}

/// The source of one layer's experts: the bytes as the checkpoint has them, [experts][rows][..].
pub struct LayerSrc<'a> {
    pub fmt: Fmt,
    /// gate_up's codes and scales
    pub gu: [&'a [u8]; 2],
    /// down's
    pub dn: [&'a [u8]; 2],
    pub gu_f: Vec<f32>,
    pub dn_f: Vec<f32>,
}

struct Layer {
    gu: Split,
    dn: Split,
}

pub struct CpuExperts {
    pub n_expert: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub beta: f32,
    pub lb: f32,
    simd: Simd,
    layers: Vec<Layer>,
    _mem: Arc<Vec<NodeMem>>,
}

/// The order that the kernels take an expert's inputs of k values in (see cpu::order_x and g4::order_x), by the vectors.
/// `g4` for the rows in the layout of g4.rs.
pub fn order(simd: Simd, fmt: Fmt, g4l: bool, x: &[f32], out: &mut [f32]) {
    let _ = simd;
    assert_eq!(x.len(), out.len());
    if g4l {
        g4::order_x(x, out);
        return;
    }
    match fmt {
        Fmt::MxFp8 => out.copy_from_slice(x),
        // each block of 16: its even elements, then its odd ones
        Fmt::NvFp4 => {
            for (o, i) in out.chunks_exact_mut(16).zip(x.chunks_exact(16)) {
                for j in 0..8 {
                    o[j] = i[2 * j];
                    o[8 + j] = i[2 * j + 1];
                }
            }
        }
    }
}

impl CpuExperts {
    /// The experts of the checkpoint.
    pub fn load(ck: &Checkpoint, hp: &Hp, mem: &Arc<Vec<NodeMem>>, team: &Team, simd: Simd) -> Result<CpuExperts> {
        let (n, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
        let mut srcs = vec![];
        for i in 0..hp.n_phys {
            let name = |w: &str, part: &str| format!("model.llm.layers.{i}.mlp.experts.{w}_{part}");
            let fmt = match ck.tensor(&name("w13", "weight"))?.dtype {
                Dtype::U8 => Fmt::NvFp4,
                Dtype::F8E4M3 => Fmt::MxFp8,
                d => return Err(format!("layer {i}: experts of {d:?}; the engine reads ModelOpt NVFP4 (U8 codes) or MXFP8 (F8_E4M3 values)")),
            };
            let (qt, st, per_byte, block) = match fmt {
                Fmt::NvFp4 => (Dtype::U8, Dtype::F8E4M3, 2, 16),
                Fmt::MxFp8 => (Dtype::F8E4M3, Dtype::U8, 1, 32),
            };
            let mut qs: [[&[u8]; 2]; 2] = [[&[]; 2]; 2];
            let mut fac = [vec![1f32; ne], vec![1f32; ne]];
            for (m, (w, rows, k)) in [("w13", 2 * nff, n), ("w2", n, nff)].into_iter().enumerate() {
                qs[m][0] = ck.get(&name(w, "weight"), qt, &[ne, rows, k / per_byte])?;
                qs[m][1] = ck.get(&name(w, "weight_scale"), st, &[ne, rows, k / block])?;
                if fmt == Fmt::NvFp4 {
                    let amax = ck.floats(&name(w, "weight_amax"))?;
                    let denom = ck.floats(&name(w, "weight_outer_scale_denominator"))?[0];
                    fac[m] = amax.iter().map(|&a| a / denom).collect();
                }
            }
            let [gu_f, dn_f] = fac;
            srcs.push(LayerSrc { fmt, gu: qs[0], dn: qs[1], gu_f, dn_f });
        }
        Self::build(srcs, ne, n, nff, hp.situ_beta, hp.situ_lb, mem, team, simd)
    }

    /// Experts of these sources: `n_expert` of gate_up [2 nff][n] and down [n][nff] each.
    #[allow(clippy::too_many_arguments)]
    pub fn build(srcs: Vec<LayerSrc>, n_expert: usize, n: usize, nff: usize, beta: f32, lb: f32, mem: &Arc<Vec<NodeMem>>, team: &Team, simd: Simd) -> Result<CpuExperts> {
        let nodes = team.nodes;
        let mut layers = vec![];
        // the copies of each node
        let mut copies: Vec<Vec<CopyTask>> = vec![vec![]; nodes];
        for s in srcs {
            let mk = |src: [&[u8]; 2], rows: usize, k: usize, factor: Vec<f32>, copies: &mut Vec<Vec<CopyTask>>| -> Result<Split> {
                let (qw, sw) = match s.fmt {
                    Fmt::NvFp4 => (k / 2, k / 16),
                    Fmt::MxFp8 => (k, k / 32),
                };
                assert!(src[0].len() == n_expert * rows * qw && src[1].len() == n_expert * rows * sw, "{:?} {rows}x{k}: {} and {} bytes", s.fmt, src[0].len(), src[1].len());
                // the NVFP4 rows that the kernels take in their own layout (see g4.rs); IK_NO_G4 keeps the checkpoint's
                let g4 = s.fmt == Fmt::NvFp4 && k.is_multiple_of(128) && std::env::var_os("IK_NO_G4").is_none();
                let mut parts = vec![];
                for (node, node_copies) in copies.iter_mut().enumerate() {
                    let (a, b) = split_rows(rows, nodes, node);
                    let (qb, sb) = ((b - a) * qw, (b - a) * sw);
                    let q: *mut u8 = mem[node].take(n_expert * qb)?;
                    let sp: *mut u8 = mem[node].take(n_expert * sb)?;
                    for e in 0..n_expert {
                        // SAFETY: the offsets are inside the source slices, checked above
                        unsafe {
                            let (dq, ds) = (q.add(e * qb) as usize, sp.add(e * sb) as usize);
                            let (qs, ss) = (src[0].as_ptr().add((e * rows + a) * qw) as usize, src[1].as_ptr().add((e * rows + a) * sw) as usize);
                            if g4 {
                                node_copies.push(CopyTask::G4 { dq, ds, qs, ss, rows: b - a, k });
                            } else {
                                node_copies.push(CopyTask::Bytes { dst: dq, src: qs, n: qb });
                                node_copies.push(CopyTask::Bytes { dst: ds, src: ss, n: sb });
                            }
                        }
                    }
                    parts.push(NodePart { a, b, q, s: sp });
                }
                Ok(Split { rows, k, fmt: s.fmt, g4, factor, parts, qw, sw })
            };
            let gu = mk(s.gu, 2 * nff, n, s.gu_f, &mut copies)?;
            let dn = mk(s.dn, n, nff, s.dn_f, &mut copies)?;
            layers.push(Layer { gu, dn });
        }
        let items: Vec<usize> = copies.iter().map(Vec::len).collect();
        team.for_items(&items, |tc, i| match copies[tc.node][i] {
            // SAFETY: the destination is the node's memory, n bytes of it that no other item writes; the source is n
            // bytes of the checkpoint's mapping or of the caller's buffers
            CopyTask::Bytes { dst, src, n } => unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) },
            CopyTask::G4 { dq, ds, qs, ss, rows, k } => {
                let (qw, sw) = (k / 2, k / 16);
                for r in 0..rows {
                    // SAFETY: the sources hold `rows` rows of qw and sw bytes, the destinations room for them, and this item alone writes them
                    unsafe {
                        let q = std::slice::from_raw_parts((qs as *const u8).add(r * qw), qw);
                        let s = std::slice::from_raw_parts((ss as *const u8).add(r * sw), sw);
                        let dqr = std::slice::from_raw_parts_mut((dq as *mut u8).add(r * qw), qw);
                        let dsr = std::slice::from_raw_parts_mut((ds as *mut u8).add(r * sw), sw);
                        g4::relayout_row(k, q, s, dqr, dsr);
                    }
                }
            }
        });
        Ok(CpuExperts { n_expert, n_embd: n, n_ff: nff, beta, lb, simd, layers, _mem: mem.clone() })
    }

    pub fn fmt(&self, layer: usize) -> Fmt {
        self.layers[layer].gu.fmt
    }

    /// The bytes that one expert of `layer` has (codes and scales of both matrices).
    pub fn expert_bytes(&self, layer: usize) -> usize {
        let l = &self.layers[layer];
        let of = |s: &Split| s.rows * (s.qw + s.sw);
        of(&l.gu) + of(&l.dn)
    }

    /// The dots of rows r0..r0 + rows of `m` (of a matrix whose rows are g4 or not, as `g4l`) with `x`, the activations in
    /// the order of [`order`], into h. The expert's factor is left out.
    #[inline]
    fn row_dots(m: &Mat, g4l: bool, r0: usize, rows: usize, x: &[f32], h: &mut [f32]) {
        if g4l {
            let (qw, sw) = (m.k / 2, m.k / 16);
            assert!(rows <= h.len() && x.len() >= m.k && m.q.len() >= (r0 + rows) * qw && m.s.len() >= (r0 + rows) * sw);
            // SAFETY: the slices hold what `rows` rows of the matrix need (checked), and x k floats; the CPU has the
            // features (Simd::detect was called to build the experts)
            unsafe { g4::rows(m.k, m.q.as_ptr().add(r0 * qw), m.s.as_ptr().add(r0 * sw), rows, &[x.as_ptr()], &mut h[..rows]) };
        } else {
            for (j, hj) in h[..rows].iter_mut().enumerate() {
                *hj = dot_row(m, r0 + j, x);
            }
        }
    }

    /// Where the activations' value i goes in the order that the rows of `dn` take them: see `order`.
    #[inline]
    fn act_pos(dn: &Split, i: usize) -> usize {
        if dn.g4 { g4::x_pos(i) } else { x_pos(dn.fmt, i) }
    }

    /// The sum of the 8 experts `ids` of `layer` with weights `wts` on one token's activations `x` (n_embd values, not
    /// in the kernels' order): out = Σ w_k down_k · situ(gate_up_k · x). `sc` is the scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn token(&self, team: &Team, layer: usize, ids: &[u32; 8], wts: &[f32; 8], x: &[f32], sc: &mut Scratch, out: &mut [f32]) {
        let l = &self.layers[layer];
        let n = self.n_embd;
        assert!(x.len() == n && out.len() == n);
        let (gu_g4, dn_g4) = (l.gu.g4, l.dn.g4);
        order(self.simd, l.gu.fmt, gu_g4, x, &mut sc.xo[..n]);
        let simd = self.simd;
        // gate_up and the activation: per expert and chunk of 32 rows
        let nodes = team.nodes;
        let per_expert: Vec<usize> = (0..nodes).map(|nd| (l.gu.range(nd).1 - l.gu.range(nd).0).div_ceil(GU_CHUNK)).collect();
        let items: Vec<usize> = per_expert.iter().map(|c| c * 8).collect();
        let q = Queues::new(&items);
        let xo = &sc.xo[..n];
        let a: Vec<*mut f32> = sc.a.iter().map(|b| b.ptr()).collect();
        let a = SendPtrs(a);
        let dn = &l.dn;
        team.run(|tc| {
            let a = &a;
            let chunks = per_expert[tc.node];
            while let Some(i) = q.take(tc) {
                let (kk, c) = (i / chunks, i % chunks);
                let e = ids[kk] as usize;
                let (m, a0) = l.gu.part(tc.node, e);
                let r0 = c * GU_CHUNK;
                let rows = GU_CHUNK.min(m.rows - r0);
                let f = l.gu.factor[e];
                let mut h = [0f32; GU_CHUNK];
                Self::row_dots(&m, gu_g4, r0, rows, xo, &mut h);
                for hj in &mut h[..rows] {
                    *hj *= f;
                }
                let mut act = [0f32; GU_CHUNK / 2];
                simd.situ(&h[..rows], self.beta, self.lb, &mut act[..rows / 2]);
                // the pairs of the node's rows (r0 is even): pair i = (a0 + r0) / 2 + j
                let p0 = (a0 + r0) / 2;
                for (j, v) in act[..rows / 2].iter().enumerate() {
                    // SAFETY: the buffer holds n_ff values, the pair's position in the kernels' order is inside it, and
                    // each pair is this item's alone
                    unsafe { *a.0[kk].add(Self::act_pos(dn, p0 + j)) = *v };
                }
            }
        });
        // down: per chunk of rows, all the experts
        let items: Vec<usize> = (0..nodes).map(|nd| (dn.range(nd).1 - dn.range(nd).0).div_ceil(DN_CHUNK)).collect();
        let q = Queues::new(&items);
        let outp = SendPtr(out.as_mut_ptr());
        let acts: [&[f32]; 8] = std::array::from_fn(|kk| &sc.a[kk][..self.n_ff]);
        team.run(|tc| {
            let outp = &outp;
            let nd = tc.node;
            let (a0, b0) = dn.range(nd);
            let mats: [Mat; 8] = std::array::from_fn(|kk| dn.part(nd, ids[kk] as usize).0);
            let fs: [f32; 8] = std::array::from_fn(|kk| dn.factor[ids[kk] as usize] * wts[kk]);
            while let Some(c) = q.take(tc) {
                let r0 = c * DN_CHUNK;
                let rows = DN_CHUNK.min(b0 - a0 - r0);
                let mut acc = [0f32; DN_CHUNK];
                let mut h = [0f32; DN_CHUNK];
                for kk in 0..8 {
                    Self::row_dots(&mats[kk], dn_g4, r0, rows, acts[kk], &mut h);
                    for (s, v) in acc[..rows].iter_mut().zip(&h) {
                        *s += fs[kk] * v;
                    }
                }
                for (j, v) in acc[..rows].iter().enumerate() {
                    // SAFETY: out holds n_embd values, and the rows a0 + r0.. are this item's alone
                    unsafe { *outp.0.add(a0 + r0 + j) = *v };
                }
            }
        });
    }

    /// The sums for several tokens: out[t] = Σ over k of wts[t][k] down_e(situ(gate_up_e x[t])), e = ids[t][k]. `xs[t]`
    /// and `outs[t]` hold n_embd values. `sc` is the scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn batch(&self, team: &Team, layer: usize, ids: &[[u32; 8]], wts: &[[f32; 8]], xs: &[&[f32]], outs: &[*mut f32], sc: &mut BatchScratch) {
        let t0 = std::time::Instant::now();
        let nt = ids.len();
        assert!(wts.len() == nt && xs.len() == nt && outs.len() == nt);
        let l = &self.layers[layer];
        let (n, nff) = (self.n_embd, self.n_ff);
        let nodes = team.nodes;
        let simd = self.simd;
        let (gu_g4, dn_g4) = (l.gu.g4, l.dn.g4);
        // the tokens' activations in the kernels' order (the natural one if the rows are as the checkpoint has them)
        sc.grow(nt, 0, n, nff);
        {
            let xop = SendPtrs(sc.xos[..nt].iter().map(|b| b.ptr()).collect());
            let next = AtomicUsize::new(0);
            team.run(|_| {
                let xop = &xop;
                loop {
                    let t = next.fetch_add(1, Ordering::Relaxed);
                    if t >= nt {
                        break;
                    }
                    // SAFETY: the token's buffer is this item's alone, and holds n values
                    let o = unsafe { std::slice::from_raw_parts_mut(xop.0[t], n) };
                    if gu_g4 { g4::order_x(&xs[t][..n], o) } else { o.copy_from_slice(&xs[t][..n]) }
                }
            });
        }
        probe(0, t0);
        // the pairs (expert, token): the experts in order, each with its tokens, and each pair's weight
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![vec![]; self.n_expert];
        for t in 0..nt {
            for k in 0..8 {
                by_expert[ids[t][k] as usize].push((t, wts[t][k]));
            }
        }
        // pair p: expert eidx[p], token
        let mut used: Vec<(usize, usize, usize)> = vec![]; // (expert, first pair, pairs)
        let mut pairs: Vec<(usize, f32)> = vec![]; // (token, weight)
        for (e, ts) in by_expert.iter().enumerate() {
            if !ts.is_empty() {
                used.push((e, pairs.len(), ts.len()));
                pairs.extend(ts.iter().copied());
            }
        }
        // the activations [pair][n_ff]
        sc.grow(nt, pairs.len(), n, nff);
        let acts: Vec<*mut f32> = sc.acts[..pairs.len()].iter().map(|b| b.ptr()).collect();
        let actp = SendPtrs(acts);
        let dn = &l.dn;
        probe(1, t0);
        // gate_up: per expert and chunk of rows, the expert's tokens
        let chunk = 48;
        let per_expert: Vec<usize> = (0..nodes).map(|nd| (l.gu.range(nd).1 - l.gu.range(nd).0).div_ceil(chunk)).collect();
        let items: Vec<usize> = per_expert.iter().map(|c| c * used.len()).collect();
        let q = Queues::new(&items);
        let start = std::time::Instant::now();
        team.run(|tc| {
            let t_in = start.elapsed().as_nanos() as u64;
            let actp = &actp;
            let chunks = per_expert[tc.node];
            let mut out = vec![0f32; chunk * nt.max(1) + 8];
            let mut gu = vec![0f32; chunk + 8];
            let mut busy_from: Option<std::time::Instant> = None;
            while let Some(i) = q.take(tc) {
                busy_from.get_or_insert_with(std::time::Instant::now);
                let (u, c) = (i / chunks, i % chunks);
                let (e, p0, np) = used[u];
                let (m, a0) = l.gu.part(tc.node, e);
                let r0 = c * chunk;
                let rows = chunk.min(m.rows - r0);
                Self::rows_dots(&m, gu_g4, r0, rows, |s| (&sc.xos[pairs[p0 + s].0][..n], &xs[pairs[p0 + s].0][..n]), np, &mut out);
                let f = l.gu.factor[e];
                let pair0 = (a0 + r0) / 2;
                for s in 0..np {
                    for j in 0..rows {
                        gu[j] = out[j * np + s] * f;
                    }
                    let mut act = [0f32; 24];
                    simd.situ(&gu[..rows], self.beta, self.lb, &mut act[..rows / 2]);
                    let ap = actp.0[p0 + s];
                    for (j, v) in act[..rows / 2].iter().enumerate() {
                        // the rows of down take the natural order when they are as the checkpoint has them (`dot_rows`)
                        let at = if dn_g4 { g4::x_pos(pair0 + j) } else { pair0 + j };
                        // SAFETY: the buffer holds n_ff values, the position is inside it, and the pair of rows is this
                        // item's alone
                        unsafe { *ap.add(at) = *v };
                    }
                }
            }
            if let Some(b) = busy_from {
                BUSY[1].fetch_add(b.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        });
        {
            let wall = start.elapsed().as_nanos() as u64;
            BUSY[0].fetch_add(wall * 28, Ordering::Relaxed);
        }
        probe(2, t0);
        // down: per chunk of rows, all the experts' tokens
        let dn = &l.dn;
        let chunk = DN_BATCH;
        let items: Vec<usize> = (0..nodes).map(|nd| (dn.range(nd).1 - dn.range(nd).0).div_ceil(chunk)).collect();
        let q = Queues::new(&items);
        let outp = SendPtrs(outs.to_vec());
        team.run(|tc| {
            let outp = &outp;
            let nd = tc.node;
            let (a0, b0) = dn.range(nd);
            let mut acc = vec![0f32; chunk * nt];
            let mut tmp = vec![0f32; chunk * nt];
            while let Some(c) = q.take(tc) {
                let r0 = c * chunk;
                let rows = chunk.min(b0 - a0 - r0);
                acc[..rows * nt].fill(0.0);
                for &(e, p0, np) in &used {
                    let (m, _) = dn.part(nd, e);
                    Self::rows_dots(&m, dn_g4, r0, rows, |s| (unsafe { std::slice::from_raw_parts(sc.acts[p0 + s].ptr(), nff) }, unsafe { std::slice::from_raw_parts(sc.acts[p0 + s].ptr(), nff) }), np, &mut tmp);
                    let f = dn.factor[e];
                    for (s, &(t, w)) in pairs[p0..p0 + np].iter().enumerate() {
                        let g = f * w;
                        for j in 0..rows {
                            acc[j * nt + t] += g * tmp[j * np + s];
                        }
                    }
                }
                for t in 0..nt {
                    for j in 0..rows {
                        // SAFETY: outs[t] holds n_embd values, and the rows a0 + r0.. are this item's alone
                        unsafe { *outp.0[t].add(a0 + r0 + j) = acc[j * nt + t] };
                    }
                }
            }
        });
    }

    /// The dots of rows r0..r0 + rows of `m` with np tokens' activations: out [rows][np]. `x(s)` is token s's activations
    /// in the order of the layout (g4 rows) and, of the other kind, as they are.
    fn rows_dots<'a>(m: &Mat, g4l: bool, r0: usize, rows: usize, x: impl Fn(usize) -> (&'a [f32], &'a [f32]), np: usize, out: &mut [f32]) {
        if g4l {
            let (qw, sw) = (m.k / 2, m.k / 16);
            assert!(m.q.len() >= (r0 + rows) * qw && m.s.len() >= (r0 + rows) * sw && out.len() >= rows * np);
            let mut tmp = [0f32; 48 * 4];
            let mut at = 0;
            while at < np {
                let nb = (np - at).min(4);
                let mut xp = [std::ptr::null::<f32>(); 4];
                for (s, p) in xp[..nb].iter_mut().enumerate() {
                    let o = x(at + s).0;
                    assert!(o.len() >= m.k);
                    *p = o.as_ptr();
                }
                // SAFETY: the slices hold what the rows need (checked), and each token's activations k floats
                unsafe { g4::rows(m.k, m.q.as_ptr().add(r0 * qw), m.s.as_ptr().add(r0 * sw), rows, &xp[..nb], &mut tmp[..rows * nb]) };
                for j in 0..rows {
                    for s in 0..nb {
                        out[j * np + at + s] = tmp[j * nb + s];
                    }
                }
                at += nb;
            }
        } else {
            let sel: Vec<&[f32]> = (0..np).map(|s| x(s).1).collect();
            dot_rows(m, r0, rows, &sel, &mut out[..rows * np]);
        }
    }
}

pub static BUSY: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

static PROBE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn probe(i: usize, t0: std::time::Instant) {
    PROBE[i].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    PROBE[i + 4].fetch_add(1, Ordering::Relaxed);
}

/// Nanoseconds from the start of a `batch` to the probes' points (the order, the pairs, gate_up, down), and the calls.
pub fn probes() -> Vec<(u64, u64)> {
    (0..4).map(|i| (PROBE[i].load(Ordering::Relaxed), PROBE[i + 4].load(Ordering::Relaxed))).collect()
}

/// The scratch of a batch's MoE: the tokens' activations in the kernels' order, and those of the pairs of an expert and
/// a token.
#[derive(Default)]
pub struct BatchScratch {
    pub xos: Vec<ABuf<f32>>,
    pub acts: Vec<ABuf<f32>>,
}

impl BatchScratch {
    /// Room for `nt` tokens' activations of n values and `np` pairs' of nff.
    fn grow(&mut self, nt: usize, np: usize, n: usize, nff: usize) {
        while self.xos.len() < nt {
            self.xos.push(ABuf::new(n));
        }
        while self.acts.len() < np {
            self.acts.push(ABuf::new(nff));
        }
    }
}

/// The scratch of one token's MoE: its activations in the kernels' order, and those of the experts.
pub struct Scratch {
    pub xo: ABuf<f32>,
    pub a: Vec<ABuf<f32>>,
}

impl Scratch {
    pub fn new(n: usize, nff: usize) -> Scratch {
        Scratch { xo: ABuf::new(n), a: (0..8).map(|_| ABuf::new(nff)).collect() }
    }
}

struct SendPtr(*mut f32);
// SAFETY: the threads that use it write parts of their own
unsafe impl Sync for SendPtr {}
struct SendPtrs(Vec<*mut f32>);
// SAFETY: as above
unsafe impl Sync for SendPtrs {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::{random_mat, random_x};
    use crate::numa::Topology;

    #[test]
    fn orders() {
        let simd = Simd::detect().unwrap();
        let x: Vec<f32> = (0..48).map(|i| i as f32).collect();
        for fmt in [Fmt::NvFp4, Fmt::MxFp8] {
            let mut out = vec![0f32; 48];
            order(simd, fmt, false, &x, &mut out);
            for i in 0..48 {
                assert_eq!(out[x_pos(fmt, i)], x[i], "{fmt:?} {i}");
            }
        }
    }

    /// The sum over experts by its definition, in f64.
    fn reference(q_s: &[(Vec<u8>, Vec<u8>)], f: &[f32], fmt: Fmt, ids: &[u32; 8], wts: &[f32; 8], x: &[f32], n: usize, nff: usize, beta: f32, lb: f32) -> Vec<f64> {
        let mut out = vec![0f64; n];
        for kk in 0..8 {
            let e = ids[kk] as usize;
            let (gq, gs) = (&q_s[2 * e].0, &q_s[2 * e].1);
            let (dq, ds) = (&q_s[2 * e + 1].0, &q_s[2 * e + 1].1);
            let gu = Mat { fmt, q: gq, s: gs, factor: 1.0, rows: 2 * nff, k: n };
            let dn = Mat { fmt, q: dq, s: ds, factor: 1.0, rows: n, k: nff };
            let mut h = vec![0f64; 2 * nff];
            let mut row = vec![0f32; n.max(nff)];
            for r in 0..2 * nff {
                gu.dequant_row(r, &mut row[..n]);
                h[r] = row[..n].iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * f[2 * e] as f64;
            }
            let act: Vec<f64> = (0..nff)
                .map(|i| {
                    let (g, u) = (h[2 * i], h[2 * i + 1]);
                    (4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * 25.0 * (u / 25.0).tanh()) * (beta as f64 / 4.0) * (lb as f64 / 25.0)
                })
                .collect();
            for r in 0..n {
                dn.dequant_row(r, &mut row[..nff]);
                out[r] += wts[kk] as f64 * f[2 * e + 1] as f64 * row[..nff].iter().zip(&act).map(|(a, b)| *a as f64 * b).sum::<f64>();
            }
        }
        out
    }

    #[test]
    fn token_and_batch_match_reference() {
        let simd = Simd::detect().unwrap();
        let team = Team::new(&Topology::detect(), Some(3)).unwrap();
        let mem: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 64 << 20).unwrap()).collect());
        let mut bsc = BatchScratch::default();
        let mut seed = 0x1357_9bdf_2468_aceu64;
        let (ne, n, nff) = (16, 256, 128);
        for fmt in [Fmt::NvFp4, Fmt::MxFp8] {
            let mut store: Vec<(Vec<u8>, Vec<u8>)> = vec![];
            let mut f = vec![];
            for e in 0..ne {
                let gu = random_mat(fmt, 2 * nff, n, true, &mut seed);
                let dn = random_mat(fmt, n, nff, true, &mut seed);
                let _ = e;
                store.push(gu);
                store.push(dn);
                f.push(0.25 + (e as f32) * 0.01);
                f.push(0.5 + (e as f32) * 0.02);
            }
            // the tensors of the checkpoint: the experts one after another
            let cat = |m: usize, part: usize| -> Vec<u8> { (0..ne).flat_map(|e| if part == 0 { store[2 * e + m].0.clone() } else { store[2 * e + m].1.clone() }).collect() };
            let (gq, gs, dq, ds) = (cat(0, 0), cat(0, 1), cat(1, 0), cat(1, 1));
            let src = LayerSrc { fmt, gu: [&gq, &gs], dn: [&dq, &ds], gu_f: f.iter().step_by(2).copied().collect(), dn_f: f.iter().skip(1).step_by(2).copied().collect() };
            let ex = CpuExperts::build(vec![src], ne, n, nff, 4.0, 25.0, &mem, &team, simd).unwrap();
            // the factors in the reference are by [2 e] and [2 e + 1]
            for trial in 0..3 {
                let x = random_x(n, &mut seed);
                let ids: [u32; 8] = std::array::from_fn(|i| ((trial * 3 + i * 5) % ne) as u32);
                let wts: [f32; 8] = std::array::from_fn(|i| 0.1 + i as f32 * 0.05);
                let mut sc = Scratch::new(n, nff);
                let mut out = vec![0f32; n];
                ex.token(&team, 0, &ids, &wts, &x, &mut sc, &mut out);
                let want = reference(&store, &f, fmt, &ids, &wts, &x, n, nff, 4.0, 25.0);
                for r in 0..n {
                    assert!((out[r] as f64 - want[r]).abs() <= 1e-3 * (1.0 + want[r].abs()), "{fmt:?} trial {trial} row {r}: {} vs {}", out[r], want[r]);
                }
            }
            // a batch of 5 tokens with different experts, against one token at a time
            let nt = 5;
            let xs: Vec<Vec<f32>> = (0..nt).map(|_| random_x(n, &mut seed)).collect();
            let ids: Vec<[u32; 8]> = (0..nt).map(|t| std::array::from_fn(|i| ((t * 7 + i * 3) % ne) as u32)).collect();
            let wts: Vec<[f32; 8]> = (0..nt).map(|t| std::array::from_fn(|i| 0.05 + (t + i) as f32 * 0.02)).collect();
            let mut outs = vec![vec![0f32; n]; nt];
            {
                let xr: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
                let op: Vec<*mut f32> = outs.iter_mut().map(|o| o.as_mut_ptr()).collect();
                ex.batch(&team, 0, &ids, &wts, &xr, &op, &mut bsc);
            }
            for t in 0..nt {
                let want = reference(&store, &f, fmt, &ids[t], &wts[t], &xs[t], n, nff, 4.0, 25.0);
                for r in 0..n {
                    assert!((outs[t][r] as f64 - want[r]).abs() <= 2e-3 * (1.0 + want[r].abs()), "{fmt:?} token {t} row {r}: {} vs {}", outs[t][r], want[r]);
                }
            }
        }
    }
}
