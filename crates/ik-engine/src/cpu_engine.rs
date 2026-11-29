//! The CPU engine: the whole model in host memory, its matrices split over the NUMA nodes by rows, and a team of
//! threads of a thread each physical core (`team.rs`). The math is the GPU engine's (see `engine.rs`, `ik-kernels`),
//! computed with AVX2.
//!
//! A step of the engine is a batch of T tokens at positions pos.., processed layer visit by layer visit: the matrix
//! products of all tokens share their weights' rows, which come from memory once a visit. A decode step is a batch of
//! one.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::abuf::ABuf;
use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu_attn::{HEADS, KV_HEADS, N_REL, Partial, Prep, Query, ROW, rows_prep};
use crate::cpu_experts::{BatchScratch, CpuExperts, Scratch};
use crate::cpu_math::Simd;
use crate::dense::{Dense, Job, run_jobs};
use crate::hp::{Hp, Step};
use crate::numa::{NodeMem, Topology, check_room};
use crate::team::{Queues, Team, Tc};

mod draft;
pub use draft::{Draft, DraftStats};

pub type Result<T> = std::result::Result<T, String>;

/// KV rows of a chunk: chunks alternate between the nodes.
const KC: usize = 32;
/// Rows past the anchor that the draft model uses for its block.
const BLOCK_ROWS: usize = 16;
/// Rows of a chunk that one thread takes at once in a decode step.
const SEG: usize = 8;
/// Tokens from which a thread takes whole tokens' attention, and per-token phases run on the team.
const BATCH_PAR: usize = 4;
/// Rows of a controller's channels that a thread takes at once.
const CTRL_CHUNK: usize = 256;
/// Controller messages of the loop: the row of a token's messages for each controller (q, k, v, the MoE's).
const MSG: [usize; 4] = [0, 2, 3, 1];

/// A raw pointer that threads share; each writes parts of its own.
#[derive(Clone, Copy)]
struct Share<T>(*mut T);
// SAFETY: see the uses
unsafe impl<T> Sync for Share<T> {}
unsafe impl<T> Send for Share<T> {}
impl<T> Share<T> {
    fn at(&self, i: usize) -> *mut T {
        // SAFETY: the uses index inside their buffers
        unsafe { self.0.add(i) }
    }
}

/// A ring of the last inputs of a short convolution, C channels each: the 3 before the batch's first token, then the
/// batch's. `row(i)`: 0..3 are the state of the token before the batch's first, 3 + t the input of its token t.
struct Ring {
    buf: ABuf<f32>,
    c: usize,
    cap: usize,
    start: usize,
}

impl Ring {
    fn new(c: usize, batch: usize) -> Ring {
        let cap = batch + 3;
        Ring { buf: ABuf::new(c * cap), c, cap, start: 0 }
    }
    fn row(&self, i: usize) -> &[f32] {
        let p = (self.start + i) % self.cap;
        &self.buf[p * self.c..(p + 1) * self.c]
    }
    fn row_mut(&mut self, i: usize) -> &mut [f32] {
        let p = (self.start + i) % self.cap;
        let c = self.c;
        &mut self.buf[p * c..(p + 1) * c]
    }
    /// The state after `k` of the batch's tokens.
    fn commit(&mut self, k: usize) {
        self.start = (self.start + k) % self.cap;
    }
    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.start = 0;
    }
    /// Copies the state (rows 0..3) into `out` [3 c].
    fn save(&self, out: &mut [f32]) {
        for i in 0..3 {
            out[i * self.c..(i + 1) * self.c].copy_from_slice(self.row(i));
        }
    }
    fn load(&mut self, state: &[f32]) {
        self.start = 0;
        let c = self.c;
        self.buf[..3 * c].copy_from_slice(&state[..3 * c]);
    }
}

/// The convolution states of one visit's slot.
struct SlotConv {
    k: Ring,
    v: Ring,
    post: Ring,
    ffn: Ring,
}

impl SlotConv {
    fn rings(&self) -> [&Ring; 4] {
        [&self.k, &self.v, &self.post, &self.ffn]
    }
    fn rings_mut(&mut self) -> [&mut Ring; 4] {
        [&mut self.k, &mut self.v, &mut self.post, &mut self.ffn]
    }
}

/// The state of a sequence at a position, to come back to: the short convolutions' last inputs, and what the draft has
/// of the last token. The KV rows before the position stay as they are.
struct State {
    pos: usize,
    conv: Vec<f32>,
    draft: Option<(Vec<f32>, Option<usize>)>,
}

/// The K and V rows (f16) of all slots: the rows of a slot's chunk c (KC positions) are on node c % nodes.
struct KvStore {
    nodes: usize,
    /// [slot][node]: the first row of the node's chunks
    k: Vec<Vec<*mut u16>>,
    v: Vec<Vec<*mut u16>>,
    _mem: Vec<NodeMem>,
}

// SAFETY: rows are written by the engine thread, and read by the team only in regions in which none is written
unsafe impl Send for KvStore {}
unsafe impl Sync for KvStore {}

impl KvStore {
    /// The bytes on a node that all rows of `slots` slots take, at most.
    fn bytes(slots: usize, ctx: usize, nodes: usize) -> usize {
        slots * 2 * (ctx.div_ceil(KC).div_ceil(nodes) * KC * ROW * 2 + 4096)
    }

    fn new(slots: usize, ctx: usize, nodes: usize) -> Result<KvStore> {
        let chunks = ctx.div_ceil(KC);
        let mut mem = vec![];
        let (mut k, mut v) = (vec![], vec![]);
        let per: Vec<usize> = (0..nodes).map(|n| (chunks + nodes - 1 - n) / nodes * KC).collect();
        for (n, &rows) in per.iter().enumerate() {
            mem.push(NodeMem::new(n, slots * 2 * (rows * ROW * 2 + 4096))?);
        }
        for _ in 0..slots {
            for list in [&mut k, &mut v] {
                let mut p = vec![];
                for (n, &rows) in per.iter().enumerate() {
                    p.push(mem[n].take::<u16>(rows * ROW)?);
                }
                list.push(p);
            }
        }
        Ok(KvStore { nodes, k, v, _mem: mem })
    }

    /// A pointer from which row p of `chunk` (p / KC) of slot `il` is at + p * ROW: not itself in bounds for chunks after the first.
    fn base(&self, which: usize, il: usize, chunk: usize) -> *const u16 {
        let p0 = chunk * KC;
        (self.row(which, il, p0) as *const u16).wrapping_sub(p0 * ROW)
    }

    /// The pointer to row `p` (`which` 0 K, 1 V) of slot `il`.
    fn row(&self, which: usize, il: usize, p: usize) -> *mut u16 {
        let c = p / KC;
        let (n, lc) = (c % self.nodes, c / self.nodes);
        let base = if which == 0 { self.k[il][n] } else { self.v[il][n] };
        // SAFETY: the node's memory holds the chunk lc's rows
        unsafe { base.add((lc * KC + p % KC) * ROW) }
    }
}

struct LoopW {
    /// the controllers' down projections [64][2 n] (q, k, v, the MoE's)
    down: Vec<Dense>,
    /// their gain and forget projections by channel [64][n], transposed
    gain_t: Vec<ABuf<f32>>,
    forget_t: Vec<ABuf<f32>>,
    /// this layer's message queries: [2][n] for (q, mlp), [2][n] for (k, v)
    q_mlp: Vec<f32>,
    k_v: Vec<f32>,
}

struct LayerW {
    swa: bool,
    in_norms: Vec<Vec<f32>>,
    attn_q: Option<Vec<f32>>,
    ffn_q: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// the projections of the q input: q | output gate | relative states | sinks
    g0: Dense,
    gk: Dense,
    gv: Dense,
    wo: Dense,
    router: Dense,
    router_bias: Vec<f32>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    /// the relative bias profiles [16][extent], BF16
    rel_proj: Vec<u16>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    lp: Option<LoopW>,
}

struct CpuWeights {
    layers: Vec<LayerW>,
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_q: Vec<f32>,
    unembed: Dense,
}

impl CpuWeights {
    fn load(ck: &Checkpoint, hp: &Hp, mem: &Arc<Vec<NodeMem>>, team: &Team) -> Result<CpuWeights> {
        let n = hp.n_embd;
        let nh = hp.n_head * hp.head_dim;
        let kv = hp.kv_dim();
        let f32v = |name: &str, dtype: Dtype, shape: &[usize]| -> Result<Vec<f32>> {
            let t = ck.tensor(name)?;
            if t.dtype != dtype || t.shape.as_slice() != shape {
                return Err(format!("{name}: {:?} {:?}, not {dtype:?} {shape:?}", t.dtype, t.shape));
            }
            ck.floats(name)
        };
        let bf = Dtype::BF16;
        let core = hp.loop_end - hp.loop_start;
        let msg_q = f32v("model.llm.middle_cycle_cross_pass_queries", Dtype::F32, &[2 * core, n])?;
        let msg_kv = f32v("model.llm.middle_cycle_cross_pass_kv_queries", Dtype::F32, &[2 * core, n])?;
        // a conv1d weight [c][1][4] BF16 (oldest first) as [4][c] f32, oldest first
        let conv1d = |name: &str, c: usize| -> Result<Vec<f32>> {
            let w = f32v(name, bf, &[c, 1, 4])?;
            let mut o = vec![0f32; 4 * c];
            for ch in 0..c {
                for j in 0..4 {
                    o[j * c + ch] = w[ch * 4 + j];
                }
            }
            Ok(o)
        };
        // a static weight [4][c] BF16 (lag 0 the current token) as [4][c] f32, oldest first
        let conv_static = |name: &str, c: usize| -> Result<Vec<f32>> {
            let w = f32v(name, bf, &[4, c])?;
            let mut o = vec![0f32; 4 * c];
            for lag in 0..4 {
                o[(3 - lag) * c..(4 - lag) * c].copy_from_slice(&w[lag * c..(lag + 1) * c]);
            }
            Ok(o)
        };
        let mut layers = vec![];
        for i in 0..hp.n_phys {
            let p = |s: &str| format!("model.llm.layers.{i}.{s}");
            let vec_bf = |s: &str| f32v(&p(s), bf, &[n]);
            let swa = hp.is_swa[i];
            let in_norms = if swa {
                vec![vec_bf("attn_norm.weight")?]
            } else {
                vec![vec_bf("q_input_norm.weight")?, vec_bf("k_input_norm.weight")?, vec_bf("v_input_norm.weight")?]
            };
            let attn_q = if i == 0 {
                None
            } else {
                let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
                Some(if swa { f32v(&name, Dtype::F32, &[n])? } else { f32v(&name, Dtype::F32, &[3, n])? })
            };
            let dense = |names: &[(&str, usize)]| -> Result<Dense> {
                let full: Vec<(String, usize)> = names.iter().map(|(s, r)| (p(s), *r)).collect();
                let parts: Vec<(&str, usize, usize)> = full.iter().map(|(s, r)| (s.as_str(), *r, *r)).collect();
                Dense::load(ck, mem, team, &parts, n)
            };
            let taps = hp.n_head_kv * hp.n_conv;
            let g0 = dense(&[("attn.wq_du.weight", nh), ("attn.gate_attn.weight", nh), ("attn.wr_du.weight", hp.n_head * hp.n_rel), ("attn.attn_sink_proj.weight", hp.n_head)])?;
            let (gk, gv, k_conv, v_conv) = if swa {
                (dense(&[("attn.wk_dv.weight", kv)])?, dense(&[("attn.wv_dv.weight", kv)])?, conv1d(&p("attn.k_sconv.weight"), kv)?, conv1d(&p("attn.v_sconv.weight"), kv)?)
            } else {
                (
                    dense(&[("attn.wk_dv.weight", kv), ("attn.k_sconv.weight_proj", taps)])?,
                    dense(&[("attn.wv_dv.weight", kv), ("attn.v_sconv.weight_proj", taps)])?,
                    conv_static(&p("attn.k_sconv.static_w"), kv)?,
                    conv_static(&p("attn.v_sconv.static_w"), kv)?,
                )
            };
            let wo = Dense::load(ck, mem, team, &[(&p("attn.wo_ud.weight"), n, n)], nh)?;
            let router = Dense::load(ck, mem, team, &[(&p("mlp.gate.weight"), hp.n_expert, hp.n_expert)], n)?;
            let lp = if i >= hp.loop_start && i < hp.loop_end {
                let j = i - hp.loop_start;
                let (mut down, mut gain_t, mut forget_t) = (vec![], vec![], vec![]);
                for c in ["attn", "k", "v", "mlp"] {
                    let q = |s: &str| p(&format!("controllers.{c}.{s}"));
                    down.push(Dense::load(ck, mem, team, &[(&q("down_weight"), hp.gate_rank, hp.gate_rank)], 2 * n)?);
                    for (name, list) in [("gain_weight", &mut gain_t), ("forget_weight", &mut forget_t)] {
                        let w = f32v(&q(name), bf, &[n, hp.gate_rank])?;
                        let mut t = ABuf::<f32>::new(hp.gate_rank * n);
                        for ch in 0..n {
                            for g in 0..hp.gate_rank {
                                t[g * n + ch] = w[ch * hp.gate_rank + g];
                            }
                        }
                        list.push(t);
                    }
                }
                Some(LoopW { down, gain_t, forget_t, q_mlp: msg_q[2 * j * n..(2 * j + 2) * n].to_vec(), k_v: msg_kv[2 * j * n..(2 * j + 2) * n].to_vec() })
            } else {
                None
            };
            let rel_proj = {
                let b = ck.get(&p("attn.rel_logits_proj.proj"), bf, &[hp.n_rel, if swa { hp.n_swa } else { hp.rel_extent }])?;
                b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
            };
            layers.push(LayerW {
                swa,
                in_norms,
                attn_q,
                ffn_q: f32v(&format!("model.llm.attn_res.mlp_queries.{i}"), Dtype::F32, &[n])?,
                ffn_norm: vec_bf("mlp_norm.weight")?,
                g0,
                gk,
                gv,
                wo,
                router,
                router_bias: f32v(&p("mlp.gate.bias"), Dtype::F32, &[hp.n_expert])?,
                q_clip: f32v(&p("attn.q_l2_clip.scale"), bf, &[hp.n_head, hp.head_dim])?,
                rel_clip: f32v(&p("attn.rel_l2_clip.scale"), bf, &[hp.n_head, hp.n_rel])?,
                rel_proj,
                k_conv,
                v_conv,
                post_conv: conv1d(&p("attn_sconv.weight"), n)?,
                ffn_conv: conv1d(&p("mlp_sconv.weight"), n)?,
                lp,
            });
        }
        let unembed = Dense::load(ck, mem, team, &[("model.llm.unembed.weight", hp.n_vocab_padded, hp.n_vocab)], n)?;
        Ok(CpuWeights {
            layers,
            tok_norm: f32v("model.llm.embed_norm.weight", bf, &[n])?,
            out_norm: f32v("model.llm.norm.weight", bf, &[n])?,
            out_q: f32v("model.llm.attn_res.output_query", Dtype::F32, &[n])?,
            unembed,
        })
    }
}

/// The vectors of one token of the batch.
struct Tok {
    x: ABuf<f32>,
    inp: ABuf<f32>,
    prelude: ABuf<f32>,
    pass_out: [ABuf<f32>; 2],
    /// block vectors: the residual streams that were closed, and the block starts'
    arena: Vec<ABuf<f32>>,
    msgs: ABuf<f32>,
    mixed: ABuf<f32>,
    ctl_in: ABuf<f32>,
    ctl_gate: ABuf<f32>,
    ctl: ABuf<f32>,
    inputs: ABuf<f32>,
    g0: ABuf<f32>,
    gk: ABuf<f32>,
    gv: ABuf<f32>,
    k: ABuf<f32>,
    v: ABuf<f32>,
    q: ABuf<f32>,
    r: ABuf<f32>,
    sink: ABuf<f32>,
    att: ABuf<f32>,
    att2: ABuf<f32>,
    a: ABuf<f32>,
    ffm: ABuf<f32>,
    xn: ABuf<f32>,
    rlog: ABuf<f32>,
    mout: ABuf<f32>,
    ids: [u32; 8],
    wts: [f32; 8],
    /// the features that the draft model reads: the inputs of the tapped visits and the final norm's output
    feat: [ABuf<f32>; 4],
}

impl Tok {
    fn new(hp: &Hp) -> Tok {
        let n = hp.n_embd;
        let nh = hp.n_head * hp.head_dim;
        let b = |len: usize| ABuf::<f32>::new(len);
        Tok {
            x: b(n),
            inp: b(n),
            prelude: b(n),
            pass_out: [b(n), b(n)],
            arena: (0..24).map(|_| b(n)).collect(),
            msgs: b(4 * n),
            mixed: b(3 * n),
            ctl_in: b(6 * 2 * n),
            ctl_gate: b(4 * 64),
            ctl: b(3 * n),
            inputs: b(3 * n),
            g0: b(nh * 2 + hp.n_head * hp.n_rel + hp.n_head),
            gk: b(hp.kv_dim() + hp.n_head_kv * hp.n_conv),
            gv: b(hp.kv_dim() + hp.n_head_kv * hp.n_conv),
            k: b(hp.kv_dim()),
            v: b(hp.kv_dim()),
            q: b(nh),
            r: b(hp.n_head * hp.n_rel),
            sink: b(hp.n_head),
            att: b(nh),
            att2: b(nh),
            a: b(n),
            ffm: b(n),
            xn: b(n),
            rlog: b(hp.n_expert),
            mout: b(n),
            ids: [0; 8],
            wts: [0.0; 8],
            feat: [b(n), b(n), b(n), b(n)],
        }
    }
}

/// What the attention of a batch of tokens has for one visit: each token's query, prepared.
struct AttnIn<'a> {
    prep: Prep,
    pos: usize,
    hi: usize,
    q: &'a [f32],
    r: &'a [f32],
    sink: &'a [f32],
    proj: &'a [u16],
    extent: usize,
    scale: f32,
}

impl AttnIn<'_> {
    fn query(&self) -> Query<'_> {
        Query { q: self.q, r: self.r, sink: self.sink, proj: self.proj, extent: self.extent, scale: self.scale, pos: self.pos }
    }
}

/// Positions p0..p1 (in one chunk) of the rows that a token attends to.
#[derive(Clone, Copy)]
struct Seg {
    t: u32,
    p0: u32,
    p1: u32,
}

/// Splits the positions pos + 1 − hi ..= pos into segments of at most `rows`, each in one chunk, by the node of the
/// chunk.
fn segments(t: usize, pos: usize, hi: usize, nodes: usize, rows: usize, out: &mut [Vec<Seg>]) {
    let mut p = pos + 1 - hi;
    while p <= pos {
        let c = p / KC;
        let end = ((c + 1) * KC).min(pos + 1).min(p + rows);
        out[c % nodes].push(Seg { t: t as u32, p0: p as u32, p1: end as u32 });
        p = end;
    }
}

/// The per-thread partials of attention, in memory of the threads' own.
struct Accs {
    v: Vec<Vec<Partial>>,
}

/// Tokens whose partials the threads of one batch of attention have at once.
const ATT_BATCH: usize = 8;

impl Accs {
    fn new(threads: usize) -> Accs {
        // per thread: partials of ATT_BATCH tokens, 24 heads each
        Accs { v: (0..threads).map(|_| vec![Partial::EMPTY; HEADS * ATT_BATCH]).collect() }
    }
}

struct AccPtr(*mut Partial);
// SAFETY: each thread has partials of its own
unsafe impl Sync for AccPtr {}

/// Where a token's logits are wanted.
#[derive(Clone, Copy, PartialEq)]
pub enum Want {
    /// the last token's only
    Last,
    /// each token's
    All,
    /// none
    None,
}

pub struct CpuOptions {
    pub n_ctx: usize,
    /// threads of the team on each node (None: every core)
    pub per_node: Option<usize>,
    /// the most tokens of one batch
    pub batch: usize,
}

impl Default for CpuOptions {
    fn default() -> CpuOptions {
        CpuOptions { n_ctx: 32768, per_node: None, batch: 64 }
    }
}

/// Seconds the parts of the steps took (IK_CPU_PROF).
#[derive(Default, Clone)]
pub struct Prof {
    pub parts: Vec<(&'static str, f64)>,
    pub steps: u64,
    pub tokens: u64,
}

impl Prof {
    fn add(&mut self, name: &'static str, s: f64) {
        match self.parts.iter_mut().find(|p| p.0 == name) {
            Some(p) => p.1 += s,
            None => self.parts.push((name, s)),
        }
    }
}

struct Timer(Option<std::time::Instant>);
impl Timer {
    fn start(on: bool) -> Timer {
        Timer(on.then(std::time::Instant::now))
    }
    fn lap(&mut self, p: &mut Prof, name: &'static str) {
        if let Some(t) = &mut self.0 {
            let e = t.elapsed().as_secs_f64();
            p.add(name, e);
            *t = std::time::Instant::now();
        }
    }
}

/// What does not change as the tokens come: the weights, the team, the caches' memory.
struct Core {
    hp: Hp,
    ck: Arc<Checkpoint>,
    simd: Simd,
    team: Team,
    w: CpuWeights,
    ex: CpuExperts,
    kv: KvStore,
}

pub struct CpuEngine {
    pub hp: Hp,
    pub n_ctx: usize,
    /// the tokens in the context, and how many: `pos` is the next position
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub prof: Prof,
    pub prof_on: bool,
    core: Core,
    sched: Vec<Step>,
    conv: Vec<SlotConv>,
    accs: Accs,
    toks: Vec<Tok>,
    logits: Vec<ABuf<f32>>,
    scratch: Scratch,
    batch_scratch: BatchScratch,
    batch: usize,
    /// the draft model of speculative decoding (see load_draft), and the layer visits whose inputs it reads
    draft: Option<Draft>,
    taps: Vec<usize>,
    /// the state at the end of the last prompt fed, and at a checkpoint
    snap: Option<State>,
    ckpt: Option<State>,
    _mem: Arc<Vec<NodeMem>>,
}

/// Runs `f(t, token)` for each token: on the calling thread for a few, on the team (tokens taken as they come) for many.
fn for_tokens<F: Fn(usize, &mut Tok) + Sync>(team: &Team, toks: &mut [Tok], f: F) {
    if toks.len() < BATCH_PAR {
        for (t, tk) in toks.iter_mut().enumerate() {
            f(t, tk);
        }
        return;
    }
    let n = toks.len();
    let p = Share(toks.as_mut_ptr());
    let next = AtomicUsize::new(0);
    team.run(|_| {
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= n {
                break;
            }
            // SAFETY: each token is taken by one thread
            f(t, unsafe { &mut *p.at(t) });
        }
    });
}

impl Core {
    /// The embedding of `token`, as f32.
    fn embed(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let n = self.hp.n_embd;
        if token as usize >= self.hp.n_vocab {
            return Err(format!("token {token} is past the vocabulary of {}", self.hp.n_vocab));
        }
        let e = self.ck.get("model.llm.embed.weight", Dtype::BF16, &[self.hp.n_vocab_padded, n])?;
        let row = &e[token as usize * n * 2..(token as usize + 1) * n * 2];
        for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
            *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
        Ok(())
    }

    /// One layer visit of the batch.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self, st: Step, toks: &mut [Tok], pos0: usize, blocks: &mut Vec<usize>, bank: &[usize], pass_out_ix: usize, next_block: &mut usize, conv: &mut [SlotConv],
        accs: &mut Accs, scratch: &mut Scratch, batch_scratch: &mut BatchScratch, timer: &mut Timer, prof: &mut Prof,
    ) -> Result<()> {
        let hp = &self.hp;
        let n = hp.n_embd;
        let nt = toks.len();
        let nh = hp.n_head * hp.head_dim;
        let simd = self.simd;
        let team = &self.team;
        let w = &self.w.layers[st.ip];
        let swa = w.swa;
        let looped = st.pass > 0;
        let block_start = st.ip % hp.block_size == 0;
        let bid = if block_start {
            let id = *next_block;
            *next_block += 1;
            Some(id)
        } else {
            None
        };
        let eps = hp.eps;

        // ---- per token: the messages (looped), the layer's input kept, the attention inputs, and their norms
        let bl: &[usize] = &blocks[..];
        for_tokens(team, toks, |_, tk| {
            let Tok { x, inp, arena, msgs, mixed, pass_out, ctl_in, .. } = tk;
            if looped {
                let lp = w.lp.as_ref().unwrap();
                let mut states: Vec<&[f32]> = bank.iter().map(|&b| &arena[b][..]).collect();
                states.push(&pass_out[pass_out_ix]);
                let n2 = 2 * n;
                let _ = n2;
                for (row, qq) in lp.q_mlp.chunks_exact(n).enumerate() {
                    simd.mix(&states, qq, &mut msgs[row * n..(row + 1) * n]);
                }
                for (row, qq) in lp.k_v.chunks_exact(n).enumerate() {
                    simd.mix(&states, qq, &mut msgs[(2 + row) * n..(3 + row) * n]);
                }
            }
            // the layer's input, kept for the residual (or as a block vector)
            let dst: &mut [f32] = if let Some(b) = bid { &mut arena[b] } else { &mut *inp };
            dst.copy_from_slice(x);
            // the attention inputs
            if let Some(q) = &w.attn_q {
                let mut states: Vec<&[f32]> = bl.iter().map(|&b| &arena[b][..]).collect();
                states.push(x);
                for (row, qq) in q.chunks_exact(n).enumerate() {
                    simd.mix(&states, qq, &mut mixed[row * n..(row + 1) * n]);
                }
            }
            if looped {
                // each controller's down input: cur / rms and msg / rms, concatenated
                for j in 0..3 {
                    let cur: &[f32] = if w.attn_q.is_some() { &mixed[(if swa { 0 } else { j }) * n..][..n] } else { x };
                    let m = &msgs[MSG[j] * n..][..n];
                    let g = &mut ctl_in[j * 2 * n..(j + 1) * 2 * n];
                    let (gc, gm) = g.split_at_mut(n);
                    simd.rms_norm(cur, None, gc, eps);
                    simd.rms_norm(m, None, gm, eps);
                }
            }
        });
        timer.lap(prof, "mixes");

        // ---- the loop controllers of the q, k and v inputs
        if looped {
            self.controllers(w, toks, &[0, 1, 2], swa);
            timer.lap(prof, "controllers");
        }
        // ---- the inputs' norms: per token, per input
        let nin = if swa && !looped { 1 } else { 3 };
        for_tokens(team, toks, |_, tk| {
            let Tok { x, mixed, ctl, inputs, .. } = tk;
            for j in 0..nin {
                let norm = &w.in_norms[if swa { 0 } else { j }];
                let src: &[f32] = if looped {
                    &ctl[j * n..(j + 1) * n]
                } else if w.attn_q.is_some() {
                    &mixed[(if swa { 0 } else { j }) * n..][..n]
                } else {
                    x
                };
                simd.rms_norm(src, Some(norm), &mut inputs[j * n..(j + 1) * n], eps);
            }
        });
        let ix = |j: usize| if nin == 1 { 0 } else { j };
        timer.lap(prof, "norms");

        // ---- the projections
        {
            let xs0: Vec<*const f32> = toks.iter().map(|t| t.inputs.ptr() as *const f32).collect();
            let xs1: Vec<*const f32> = toks.iter().map(|t| unsafe { (t.inputs.ptr() as *const f32).add(ix(1) * n) }).collect();
            let xs2: Vec<*const f32> = toks.iter().map(|t| unsafe { (t.inputs.ptr() as *const f32).add(ix(2) * n) }).collect();
            let y0: Vec<*mut f32> = toks.iter().map(|t| t.g0.ptr()).collect();
            let y1: Vec<*mut f32> = toks.iter().map(|t| t.gk.ptr()).collect();
            let y2: Vec<*mut f32> = toks.iter().map(|t| t.gv.ptr()).collect();
            run_jobs(team, simd, &[Job { m: &w.g0, xs: &xs0, ys: &y0 }, Job { m: &w.gk, xs: &xs1, ys: &y1 }, Job { m: &w.gv, xs: &xs2, ys: &y2 }]);
        }
        timer.lap(prof, "projections");

        // ---- short convolutions of K and V (in order of the tokens), clips, norms, the KV rows, Q and R clips
        {
            let kv = hp.kv_dim();
            let cscale = if swa { 1.0 / ((hp.n_conv + 1) as f32).sqrt() } else { 1.0 / ((2 * hp.n_conv + 1) as f32).sqrt() };
            let cv = &mut conv[st.il];
            for (t, tk) in toks.iter_mut().enumerate() {
                let Tok { gk, gv, k, v, g0, q, r, .. } = tk;
                for (ring, gx, out, cw) in [(&mut cv.k, &*gk, &mut *k, &w.k_conv), (&mut cv.v, &*gv, &mut *v, &w.v_conv)] {
                    ring.row_mut(3 + t).copy_from_slice(&gx[..kv]);
                    let taps = (!swa).then_some(&gx[kv..kv + hp.n_head_kv * hp.n_conv]);
                    simd.conv4([ring.row(t), ring.row(t + 1), ring.row(t + 2)], ring.row(t + 3), cw, taps, hp.head_dim, cscale, out);
                }
                simd.kv_norm(&mut k[..kv], &mut v[..kv], hp.head_dim, hp.qk_clip, hp.eps);
                let pos = pos0 + t;
                // SAFETY: the KV rows of position pos (which is inside the context) are written by this thread alone, and
                // no region runs while they are
                unsafe {
                    simd.to_f16(&k[..kv], std::slice::from_raw_parts_mut(self.kv.row(0, st.il, pos), kv));
                    simd.to_f16(&v[..kv], std::slice::from_raw_parts_mut(self.kv.row(1, st.il, pos), kv));
                }
                let post = if swa { 1.0 } else { hp.tau(pos) };
                simd.clip_rows(&g0[..nh], &w.q_clip, hp.head_dim, hp.qk_clip, post, &mut q[..nh]);
                let rs = &g0[2 * nh..2 * nh + hp.n_head * hp.n_rel];
                simd.clip_rows(rs, &w.rel_clip, hp.n_rel, hp.rel_clip, post, &mut r[..hp.n_head * hp.n_rel]);
            }
        }
        timer.lap(prof, "conv kv clip");

        // ---- attention
        self.attention(st.il, swa, w, toks, pos0, accs);
        timer.lap(prof, "attention");

        // ---- the gate, the output projection, the post convolution and the residual
        let team = &self.team;
        for_tokens(team, toks, |_, tk| {
            let Tok { att, att2, g0, .. } = tk;
            simd.mul_sigmoid(&att[..nh], &g0[nh..2 * nh], &mut att2[..nh]);
        });
        {
            let xs: Vec<*const f32> = toks.iter().map(|t| t.att2.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = toks.iter().map(|t| t.a.ptr()).collect();
            run_jobs(team, simd, &[Job { m: &w.wo, xs: &xs, ys: &ys }]);
        }
        timer.lap(prof, "wo");
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        {
            let cv = &mut conv[st.il];
            for (t, tk) in toks.iter_mut().enumerate() {
                let Tok { a, x, inp, arena, .. } = tk;
                let ring = &mut cv.post;
                ring.row_mut(3 + t).copy_from_slice(&a[..n]);
                simd.conv4([ring.row(t), ring.row(t + 1), ring.row(t + 2)], ring.row(t + 3), &w.post_conv, None, 1, pscale, x);
                if !block_start {
                    let src = &inp[..n];
                    for (d, s) in x.iter_mut().zip(src) {
                        *d += *s;
                    }
                } else {
                    let _ = arena;
                }
            }
        }
        if let Some(b) = bid {
            blocks.push(b);
        }
        timer.lap(prof, "post conv");

        // ---- MoE: the input mix (and its controller), the norm, the router, the experts, the post convolution
        let bl: &[usize] = &blocks[..];
        for_tokens(team, toks, |_, tk| {
            let Tok { x, arena, ffm, msgs, ctl_in, .. } = tk;
            let mut states: Vec<&[f32]> = bl.iter().map(|&b| &arena[b][..]).collect();
            states.push(x);
            simd.mix(&states, &w.ffn_q, ffm);
            if looped {
                let m = &msgs[MSG[3] * n..][..n];
                let g = &mut ctl_in[6 * n..8 * n];
                let (gc, gm) = g.split_at_mut(n);
                simd.rms_norm(&ffm[..n], None, gc, eps);
                simd.rms_norm(m, None, gm, eps);
            }
        });
        if looped {
            self.controllers(w, toks, &[3], swa);
        }
        let team = &self.team;
        for_tokens(team, toks, |_, tk| {
            let Tok { ffm, ctl, xn, .. } = tk;
            let src: &[f32] = if looped { &ctl[..n] } else { &ffm[..n] };
            simd.rms_norm(src, Some(&w.ffn_norm), &mut xn[..n], eps);
        });
        timer.lap(prof, "moe input");
        {
            let xs: Vec<*const f32> = toks.iter().map(|t| t.xn.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = toks.iter().map(|t| t.rlog.ptr()).collect();
            run_jobs(team, simd, &[Job { m: &w.router, xs: &xs, ys: &ys }]);
        }
        for_tokens(team, toks, |_, tk| {
            route(&tk.rlog, &w.router_bias, hp.w_scale, &mut tk.ids, &mut tk.wts);
        });
        timer.lap(prof, "router");
        // the experts
        if nt == 1 {
            let tk = &mut toks[0];
            let Tok { ids, wts, xn, mout, .. } = tk;
            self.ex.token(&self.team, st.ip, ids, wts, &xn[..n], scratch, &mut mout[..n]);
        } else {
            let ids: Vec<[u32; 8]> = toks.iter().map(|t| t.ids).collect();
            let wts: Vec<[f32; 8]> = toks.iter().map(|t| t.wts).collect();
            let xs: Vec<&[f32]> = toks.iter().map(|t| &t.xn[..n]).collect();
            let outs: Vec<*mut f32> = toks.iter().map(|t| t.mout.ptr()).collect();
            self.ex.batch(&self.team, st.ip, &ids, &wts, &xs, &outs, batch_scratch);
        }
        timer.lap(prof, "experts");
        {
            let cv = &mut conv[st.il];
            for (t, tk) in toks.iter_mut().enumerate() {
                let Tok { mout, x, a, .. } = tk;
                let ring = &mut cv.ffn;
                ring.row_mut(3 + t).copy_from_slice(&mout[..n]);
                // the convolution's output into `a`'s buffer, then onto x
                simd.conv4([ring.row(t), ring.row(t + 1), ring.row(t + 2)], ring.row(t + 3), &w.ffn_conv, None, 1, pscale, &mut a[..n]);
                for (d, s) in x.iter_mut().zip(&a[..n]) {
                    *d += *s;
                }
            }
        }
        timer.lap(prof, "ffn conv");
        Ok(())
    }

    /// The controllers `cs` of the tokens (c: 0 q, 1 k, 2 v, 3 the MoE's input): down projections of the inputs that
    /// are in `ctl_in`, then the outputs: of the q, k and v controllers into `ctl` (by c, n floats each), and of the MoE's
    /// into `ctl`'s first n floats (its cur is `ffm`).
    fn controllers(&self, w: &LayerW, toks: &mut [Tok], cs: &[usize], swa: bool) {
        let n = self.hp.n_embd;
        let simd = self.simd;
        let team = &self.team;
        let lp = w.lp.as_ref().unwrap();
        // the down products: a 64-row matrix per controller, per token
        let gates = 64;
        let moe = cs == [3];
        let xs: Vec<Vec<*const f32>> = cs.iter().map(|&c| toks.iter().map(|t| unsafe { (t.ctl_in.ptr() as *const f32).add(if moe { 6 * n } else { c * 2 * n }) }).collect()).collect();
        let ys: Vec<Vec<*mut f32>> = cs.iter().map(|&c| toks.iter().map(|t| unsafe { t.ctl_gate.ptr().add(if moe { 0 } else { c * gates }) }).collect()).collect();
        let jobs: Vec<Job> = cs.iter().enumerate().map(|(i, &c)| Job { m: &lp.down[c], xs: &xs[i], ys: &ys[i] }).collect();
        run_jobs(team, simd, &jobs);
        // the outputs, by chunks of channels
        let chunks = n.div_ceil(CTRL_CHUNK);
        let items = cs.len() * toks.len() * chunks;
        let p = Share(toks.as_mut_ptr());
        let next = AtomicUsize::new(0);
        team.run(|_| {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items {
                    break;
                }
                let (ci, rest) = (i % cs.len(), i / cs.len());
                let (t, ch) = (rest / chunks, rest % chunks);
                let c = cs[ci];
                let c0 = ch * CTRL_CHUNK;
                let m = CTRL_CHUNK.min(n - c0);
                // SAFETY: each (token, controller, chunk) is one item's; the fields read are written by none here
                let tk = unsafe { &*p.at(t) };
                let gate = unsafe { std::slice::from_raw_parts(tk.ctl_gate.ptr().add(if moe { 0 } else { c * gates }), gates) };
                let (cur, msg) = if moe {
                    (&tk.ffm[c0..c0 + m], &tk.msgs[MSG[3] * n + c0..MSG[3] * n + c0 + m])
                } else {
                    let cur: &[f32] = if w.attn_q.is_some() { &tk.mixed[(if swa { 0 } else { c }) * n + c0..][..m] } else { &tk.x[c0..c0 + m] };
                    (cur, &tk.msgs[MSG[c] * n + c0..MSG[c] * n + c0 + m])
                };
                // SAFETY: the output range is this item's alone
                let out = unsafe { std::slice::from_raw_parts_mut(tk.ctl.ptr().add((if moe { 0 } else { c }) * n + c0), m) };
                simd.ctrl_out(cur, msg, gate, &lp.gain_t[c], &lp.forget_t[c], n, c0, out);
            }
        });
    }

    /// The attention of slot `il` for the batch: att of each token from its q, r and sinks (in its `g0` and `q`, `r`).
    fn attention(&self, il: usize, swa: bool, w: &LayerW, toks: &mut [Tok], pos0: usize, accs: &mut Accs) {
        let hp = &self.hp;
        let nh = hp.n_head * hp.head_dim;
        let extent = if swa { hp.n_swa } else { hp.rel_extent };
        let window = if swa { hp.n_swa } else { usize::MAX };
        let scale = 1.0 / (hp.head_dim as f32).sqrt();
        let nt = toks.len();
        // the sinks of each token
        for tk in toks.iter_mut() {
            let Tok { g0, sink, .. } = tk;
            sink[..hp.n_head].copy_from_slice(&g0[2 * nh + hp.n_head * hp.n_rel..2 * nh + hp.n_head * hp.n_rel + hp.n_head]);
        }
        let p = Share(toks.as_mut_ptr());
        let proj: &[u16] = &w.rel_proj;
        let ins: Vec<AttnIn> = (0..nt)
            .map(|t| {
                // SAFETY: the tokens are not written while the attention reads their q, r and sink
                let tk = unsafe { &*p.at(t) };
                let pos = pos0 + t;
                AttnIn {
                    prep: Prep::new(&Query { q: &tk.q, r: &tk.r, sink: &tk.sink, proj, extent, scale, pos }),
                    pos,
                    hi: (pos + 1).min(window),
                    q: &tk.q,
                    r: &tk.r,
                    sink: &tk.sink,
                    proj,
                    extent,
                    scale,
                }
            })
            .collect();
        let kv = &self.kv;
        attend(&self.team, &ins, &|which, chunk| kv.base(which, il, chunk), accs, &|t, h, pa: &Partial| {
            // SAFETY: each (token, head) is one item's
            let out = unsafe { std::slice::from_raw_parts_mut((*p.at(t)).att.ptr().add(h * 128), 128) };
            finish_head(pa, out);
        });
    }
}

/// Merges the threads' partials of each head of `tn` tokens and gives them to `f` (token, head, the merged partial), on
/// the team.
fn merge_partials(team: &Team, tn: usize, accs: &Accs, f: impl Fn(usize, usize, &Partial) + Sync) {
    let next = AtomicUsize::new(0);
    let items = tn * HEADS;
    let threads = team.len();
    team.run(|_| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= items {
                break;
            }
            let (t, h) = (i / HEADS, i % HEADS);
            let mut total = Partial::EMPTY;
            for th in 0..threads {
                total.merge(&accs.v[th][t * HEADS + h]);
            }
            f(t, h, &total);
        }
    });
}

/// The attention of the prepared queries `ins` over their rows (positions pos + 1 - hi ..= pos of each) of a cache's K
/// and V: the partials of each (query, head) go to `f`. `base(which, chunk)` (which 0 K, 1 V) is a pointer from which
/// row p of the chunk p / KC is at + p * ROW.
fn attend(team: &Team, ins: &[AttnIn], base: &(dyn Fn(usize, usize) -> *const u16 + Sync), accs: &mut Accs, f: &(dyn Fn(usize, usize, &Partial) + Sync)) {
    let nodes = team.nodes;
    let nt = ins.len();
    let run_seg = |ai: &AttnIn, seg: Seg, out: &mut [Partial]| {
        let chunk = seg.p0 as usize / KC;
        let (lo, hi) = (ai.pos - (seg.p1 as usize - 1), ai.pos - seg.p0 as usize + 1);
        let out: &mut [Partial; HEADS] = out.try_into().unwrap();
        // SAFETY: the rows pos − hi + 1 ..= pos − lo of the chunk are written (they are at most pos), each of ROW f16
        // values
        unsafe { rows_prep(&ai.query(), &ai.prep, base(0, chunk), base(1, chunk), lo, hi, out) };
    };
    if nt < BATCH_PAR {
        // segments of rows over all threads, partials merged
        let mut segs: Vec<Vec<Seg>> = vec![vec![]; nodes];
        for (t, ai) in ins.iter().enumerate() {
            segments(t, ai.pos, ai.hi, nodes, SEG, &mut segs);
        }
        let q = Queues::new(&segs.iter().map(Vec::len).collect::<Vec<_>>());
        let acc_ptrs: Vec<AccPtr> = accs.v.iter_mut().map(|v| AccPtr(v.as_mut_ptr())).collect();
        team.run(|tc: Tc| {
            // SAFETY: the thread's own partials
            let acc = unsafe { std::slice::from_raw_parts_mut(acc_ptrs[tc.t].0, HEADS * BATCH_PAR) };
            for a in acc[..nt * HEADS].iter_mut() {
                *a = Partial::EMPTY;
            }
            while let Some(i) = q.take(tc) {
                let s = segs[tc.node][i];
                let t = s.t as usize;
                run_seg(&ins[t], s, &mut acc[t * HEADS..(t + 1) * HEADS]);
            }
        });
        merge_partials(team, nt, accs, f);
    } else {
        // sub-batches of tokens: the threads take segments of rows, and read each once for all the tokens
        for sub in (0..nt).step_by(ATT_BATCH) {
            let tn = (nt - sub).min(ATT_BATCH);
            let start = (0..tn).map(|t| ins[sub + t].pos + 1 - ins[sub + t].hi).min().unwrap();
            let end = (0..tn).map(|t| ins[sub + t].pos).max().unwrap();
            let mut segs: Vec<Vec<Seg>> = vec![vec![]; nodes];
            segments(0, end, end + 1 - start, nodes, SEG, &mut segs);
            let q = Queues::new(&segs.iter().map(Vec::len).collect::<Vec<_>>());
            let acc_ptrs: Vec<AccPtr> = accs.v.iter_mut().map(|v| AccPtr(v.as_mut_ptr())).collect();
            team.run(|tc: Tc| {
                // SAFETY: the thread's own partials
                let acc = unsafe { std::slice::from_raw_parts_mut(acc_ptrs[tc.t].0, HEADS * tn) };
                acc.fill(Partial::EMPTY);
                while let Some(i) = q.take(tc) {
                    let sg = segs[tc.node][i];
                    let (p0, p1) = (sg.p0 as usize, sg.p1 as usize);
                    for t in 0..tn {
                        let ai = &ins[sub + t];
                        let lo = p0.max(ai.pos + 1 - ai.hi);
                        let hi = p1.min(ai.pos + 1);
                        if lo < hi {
                            run_seg(ai, Seg { t: 0, p0: lo as u32, p1: hi as u32 }, &mut acc[t * HEADS..(t + 1) * HEADS]);
                        }
                    }
                }
            });
            merge_partials(team, tn, accs, |t, h, pa: &Partial| f(sub + t, h, pa));
        }
    }
}

impl CpuEngine {
    /// The engine of the checkpoint at `path`.
    pub fn new(path: &std::path::Path, opt: CpuOptions) -> Result<CpuEngine> {
        let ck = Arc::new(Checkpoint::open(path)?);
        let hp = Hp::from_config(&ck.config)?;
        let simd = Simd::detect().ok_or("the CPU engine needs AVX2, FMA and F16C")?;
        let topo = Topology::detect();
        let team = Team::new(&topo, opt.per_node)?;
        let nodes = team.nodes;
        // bytes of the dense matrices and the experts on a node: the checkpoint's, split
        let total: usize = ck.total_bytes();
        let per_node = (total / nodes + total / nodes / 8).next_multiple_of(2 << 20) + (256 << 20);
        check_room(nodes, total / nodes + KvStore::bytes(hp.n_slots(), opt.n_ctx, nodes))?;
        let mem: Arc<Vec<NodeMem>> = Arc::new((0..nodes).map(|n| NodeMem::new(n, per_node)).collect::<Result<Vec<_>>>()?);
        let t0 = std::time::Instant::now();
        let w = CpuWeights::load(&ck, &hp, &mem, &team)?;
        let t1 = t0.elapsed().as_secs_f64();
        let ex = CpuExperts::load(&ck, &hp, &mem, &team, simd)?;
        eprintln!("weights loaded in {:.1} s (dense) + {:.1} s (experts); {} MiB on each node, on huge pages", t1, t0.elapsed().as_secs_f64() - t1, mem[0].used() >> 20);
        let kv = KvStore::new(hp.n_slots(), opt.n_ctx, nodes)?;
        let batch = opt.batch.max(1);
        let conv = (0..hp.n_slots())
            .map(|_| SlotConv {
                k: Ring::new(hp.kv_dim(), batch),
                v: Ring::new(hp.kv_dim(), batch),
                post: Ring::new(hp.n_embd, batch),
                ffn: Ring::new(hp.n_embd, batch),
            })
            .collect();
        let threads = team.len();
        let sched = hp.schedule();
        Ok(CpuEngine {
            n_ctx: opt.n_ctx,
            tokens: vec![],
            pos: 0,
            prof: Prof::default(),
            prof_on: std::env::var("IK_CPU_PROF").is_ok(),
            sched,
            conv,
            accs: Accs::new(threads),
            toks: vec![],
            logits: vec![],
            scratch: Scratch::new(hp.n_embd, hp.n_ff_exp),
            batch_scratch: BatchScratch::default(),
            batch,
            draft: None,
            taps: vec![],
            snap: None,
            ckpt: None,
            _mem: mem,
            core: Core { hp: hp.clone(), ck, simd, team, w, ex, kv },
            hp,
        })
    }

    /// The checkpoint's tokenizer.
    pub fn tokenizer(&self) -> Result<crate::tokenizer::Tokenizer> {
        self.core.ck.tokenizer()
    }

    /// Loads the draft model of speculative decoding that comes with the checkpoint; false if there is none.
    pub fn load_draft(&mut self) -> Result<bool> {
        let Some(ck) = Checkpoint::open_draft(&self.core.ck.dir)? else { return Ok(false) };
        let d = Draft::load(ck, &self.core, self.n_ctx, self.sched.len())?;
        self.taps = d.taps().to_vec();
        self.draft = Some(d);
        Ok(true)
    }

    /// The draft's proposal of the tokens after `anchor` (at position `pos`), and the argmaxes of its base logits: for
    /// diagnosis; nothing is processed.
    pub fn draft_propose(&mut self, anchor: u32, k: usize) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let n0 = self.pos;
        let CpuEngine { core, draft, .. } = self;
        let Some(d) = draft else { return Ok(None) };
        if !d.ready(n0) {
            return Ok(None);
        }
        let t = d.propose(core, anchor, n0, k)?;
        Ok(Some((t, d.base_picks.clone())))
    }

    /// What the draft model has done, if there is one.
    pub fn draft_stats(&self) -> Option<&DraftStats> {
        self.draft.as_ref().map(|d| &d.stats)
    }

    /// The checkpoint.
    pub fn checkpoint_ref(&self) -> &Checkpoint {
        &self.core.ck
    }

    /// Whether the draft model is loaded.
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Threads of the team.
    pub fn threads(&self) -> usize {
        self.core.team.len()
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) {
        for c in &mut self.conv {
            c.k.reset();
            c.v.reset();
            c.post.reset();
            c.ffn.reset();
        }
        self.tokens.clear();
        self.pos = 0;
        self.snap = None;
        self.ckpt = None;
        if let Some(d) = &mut self.draft {
            d.reset();
        }
    }

    fn save_state(&self) -> State {
        let mut conv = vec![];
        for c in &self.conv {
            for r in c.rings() {
                let at = conv.len();
                conv.resize(at + 3 * r.c, 0.0);
                r.save(&mut conv[at..]);
            }
        }
        State { pos: self.pos, conv, draft: self.draft.as_ref().map(|d| d.save()) }
    }

    /// Back to the state `s` of the sequence, at its position. The KV rows of later positions are not read again.
    fn load_state(&mut self, s: &State) {
        let mut at = 0;
        for c in &mut self.conv {
            for r in c.rings_mut() {
                let n = 3 * r.c;
                r.load(&s.conv[at..at + n]);
                at += n;
            }
        }
        self.pos = s.pos;
        self.tokens.truncate(s.pos);
        if let (Some(d), Some(x)) = (&mut self.draft, &s.draft) {
            d.load_state(x);
        }
    }

    // ---- what the server uses

    /// Feeds a prompt: keeps the cached sequence if the prompt extends it; else goes back to the end of the last prompt if
    /// the new one starts with it; else starts over. Returns the logits after the last token, and how many prompt tokens
    /// were reused. `progress(processed, reused)` after each batch.
    pub fn feed_progress(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        let reuse = if prompt.len() > self.tokens.len() && prompt.starts_with(&self.tokens) {
            self.tokens.len()
        } else {
            let p = self.snap.as_ref().map(|s| s.pos).filter(|&p| p < prompt.len() && p <= self.tokens.len() && prompt[..p] == self.tokens[..p]);
            match p {
                Some(p) => {
                    let s = self.snap.take().unwrap();
                    self.load_state(&s);
                    self.snap = Some(s);
                    self.ckpt = None;
                    p
                }
                None => {
                    self.reset();
                    0
                }
            }
        };
        let logits = self.push(&prompt[reuse..], |pos| progress(pos, reuse))?;
        self.snap = Some(self.save_state());
        self.ckpt = None;
        Ok((logits, reuse))
    }

    /// Appends `toks` to the sequence in batches; the logits after the last.
    fn push(&mut self, toks: &[u32], mut progress: impl FnMut(usize)) -> Result<Vec<f32>> {
        let mut logits = vec![];
        let batch = self.batch;
        let n = toks.chunks(batch).len();
        for (i, chunk) in toks.chunks(batch).enumerate() {
            self.forward(chunk, if i + 1 == n { Want::Last } else { Want::None })?;
            if i + 1 == n {
                logits = self.logits(0).to_vec();
            }
            progress(self.pos);
        }
        Ok(logits)
    }

    /// Appends tokens to the sequence, as a prompt is fed, but keeps the snapshot where it is (the end of the last
    /// prompt). `progress(pos)` after each batch. Returns the logits after the last token.
    pub fn extend(&mut self, toks: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        self.push(toks, |pos| progress(pos))
    }

    /// Where the snapshot that rollback goes back to is: the end of the last prompt fed.
    pub fn snapshot_pos(&self) -> Option<usize> {
        self.snap.as_ref().map(|s| s.pos)
    }

    /// Goes back to the end of the last prompt. Returns that position.
    pub fn rollback(&mut self, _upcoming: usize) -> Result<usize> {
        let s = self.snap.take().filter(|s| s.pos <= self.tokens.len()).ok_or("no prompt to roll back to")?;
        self.load_state(&s);
        self.ckpt = None;
        let p = s.pos;
        self.snap = Some(s);
        Ok(p)
    }

    /// Marks the current position to come back to after a branch.
    pub fn checkpoint(&mut self) -> Result<()> {
        self.ckpt = Some(self.save_state());
        Ok(())
    }

    /// Goes back to the checkpoint, dropping the branch after it.
    pub fn back_to_checkpoint(&mut self) -> Result<()> {
        let c = self.ckpt.take().ok_or("no checkpoint")?;
        if c.pos > self.pos {
            return Err("the checkpoint is past the sequence's end".into());
        }
        self.load_state(&c);
        Ok(())
    }

    /// Processes `token` and returns the logits of the next.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward(&[token], Want::Last)?;
        Ok(self.logits(0).to_vec())
    }

    /// The logits (after the softcap) of token i of the last `forward` that wanted them.
    pub fn logits(&self, i: usize) -> &[f32] {
        &self.logits[i][..self.hp.n_vocab]
    }

    /// Processes `toks` at positions pos.. and commits them to the context. `want`: which tokens' logits (see
    /// `logits`). Returns how many tokens' logits are there.
    pub fn forward(&mut self, toks: &[u32], want: Want) -> Result<usize> {
        let n = self.run(toks, want)?;
        let pos0 = self.pos;
        self.commit(toks.len());
        self.tokens.extend_from_slice(toks);
        self.add_context(pos0, toks.len());
        Ok(n)
    }

    /// Gives the draft model the features of the first k tokens of the last `run`, committed from position pos0 on.
    fn add_context(&mut self, pos0: usize, k: usize) {
        let CpuEngine { core, draft, toks, .. } = self;
        if let Some(d) = draft {
            d.add_context(core, &toks[..k], pos0);
        }
    }

    /// One step of speculative decoding. `anchor` is the last token of the sequence, at position `pos` and not processed yet;
    /// up to k tokens after it are drafted, and the target processes the anchor and the drafts together. `pick(i, logits,
    /// seen)` gives the token after `seen`, the anchor and the drafts accepted so far (i of them after the anchor), from its
    /// logits. The drafts that `pick` gives are kept. Returns the tokens after the anchor: the drafts kept and then `pick`'s
    /// first token that is not one, which is not processed yet (the next anchor).
    pub fn spec_step(&mut self, anchor: u32, k: usize, pick: &mut dyn FnMut(usize, &[f32], &[u32]) -> u32) -> Result<Vec<u32>> {
        let n0 = self.pos;
        // the tokens of the batch fit the context, the draft's rows too
        let k = if n0 + BLOCK_ROWS >= self.n_ctx { 0 } else { k.min(self.n_ctx - n0 - 1).min(self.batch - 1) };
        let k = match &self.draft {
            Some(d) if d.ready(n0) => k,
            _ => 0,
        };
        let mut batch = vec![anchor];
        if k > 0 {
            let CpuEngine { core, draft, .. } = self;
            batch.extend(draft.as_mut().unwrap().propose(core, anchor, n0, k)?);
        }
        self.run(&batch, Want::All)?;
        let mut out = vec![];
        let mut kept = 0;
        loop {
            let t = pick(kept, self.logits(kept), &batch[..=kept]);
            out.push(t);
            if kept < k && t == batch[kept + 1] {
                kept += 1;
            } else {
                break;
            }
        }
        self.commit(1 + kept);
        self.tokens.extend_from_slice(&batch[..=kept]);
        self.add_context(n0, 1 + kept);
        Ok(out)
    }

    /// Processes `toks` at positions pos.. without committing: `commit` takes up to as many of them.
    pub fn run(&mut self, toks: &[u32], want: Want) -> Result<usize> {
        let nt = toks.len();
        assert!((1..=self.batch).contains(&nt), "{nt} tokens in a batch of at most {}", self.batch);
        let pos0 = self.pos;
        if pos0 + nt > self.n_ctx {
            return Err(format!("context of {} tokens is full", self.n_ctx));
        }
        while self.toks.len() < nt {
            self.toks.push(Tok::new(&self.hp));
        }
        let mut tk = std::mem::take(&mut self.toks);
        let r = self.run_inner(toks, &mut tk[..nt], pos0, want);
        self.toks = tk;
        r
    }

    fn run_inner(&mut self, tokens: &[u32], toks: &mut [Tok], pos0: usize, want: Want) -> Result<usize> {
        let on = self.prof_on;
        let mut timer = Timer::start(on);
        let mut prof = std::mem::take(&mut self.prof);
        let CpuEngine { core, sched, conv, accs, scratch, batch_scratch, logits, taps, .. } = self;
        let hp = &core.hp;
        let n = hp.n_embd;
        let simd = core.simd;
        // the embeddings, normalized
        for (t, tk) in toks.iter_mut().enumerate() {
            let mut emb = vec![0f32; n];
            core.embed(tokens[t], &mut emb)?;
            simd.rms_norm(&emb, Some(&core.w.tok_norm), &mut tk.x, hp.eps);
        }
        timer.lap(&mut prof, "embed");
        // the visits: block vectors are arena ids that all tokens share
        let mut blocks: Vec<usize> = vec![];
        let mut prelude_blocks: Vec<usize> = vec![];
        let mut bank: Vec<usize> = vec![];
        let mut pass_out_ix: usize = 0;
        let mut next_block = 0usize;
        for (vi, st) in sched.iter().enumerate() {
            if st.ip == hp.loop_start {
                if st.pass == 0 {
                    for_tokens(&core.team, toks, |_, tk| {
                        let Tok { x, prelude, .. } = tk;
                        prelude.copy_from_slice(x);
                    });
                    prelude_blocks = blocks.clone();
                } else {
                    // the bank of the previous pass: its blocks after the first core block, and its output
                    bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    pass_out_ix = st.pass - 1;
                    for_tokens(&core.team, toks, |_, tk| {
                        let Tok { x, prelude, pass_out, .. } = tk;
                        pass_out[pass_out_ix].copy_from_slice(x);
                        x.copy_from_slice(prelude);
                    });
                    blocks = prelude_blocks.clone();
                }
            }
            if let Ok(d) = std::env::var("IK_XDUMP") {
                use std::io::Write;
                for tk in toks.iter() {
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{d}/x_{vi}.f32")).unwrap();
                    let b: Vec<u8> = tk.x[..n].iter().flat_map(|v| v.to_le_bytes()).collect();
                    f.write_all(&b).unwrap();
                }
            }
            // the features that the draft reads (the last is the final norm's output, see below)
            if let Some(ti) = taps.iter().position(|&t| t == vi) {
                for_tokens(&core.team, toks, |_, tk| {
                    let Tok { x, feat, .. } = tk;
                    feat[ti].copy_from_slice(&x[..n]);
                });
            }
            core.visit(*st, toks, pos0, &mut blocks, &bank, pass_out_ix, &mut next_block, conv, accs, scratch, batch_scratch, &mut timer, &mut prof)?;
        }
        // the output: the mix of the blocks and x, normalized
        let w = &core.w;
        let bl = blocks.clone();
        let feats = !taps.is_empty();
        for_tokens(&core.team, toks, |_, tk| {
            let Tok { x, arena, a, feat, .. } = tk;
            let mut states: Vec<&[f32]> = bl.iter().map(|&b| &arena[b][..]).collect();
            states.push(x);
            let mut m = vec![0f32; n];
            simd.mix(&states, &w.out_q, &mut m);
            if let Ok(d) = std::env::var("IK_XDUMP") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{d}/premix.f32")).unwrap();
                f.write_all(&m.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                let mut g = std::fs::OpenOptions::new().create(true).append(true).open(format!("{d}/out.f32")).unwrap();
                let mut o = vec![0f32; n];
                simd.rms_norm(&m, Some(&w.out_norm), &mut o, hp.eps);
                g.write_all(&o.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            }
            simd.rms_norm(&m, Some(&w.out_norm), &mut a[..n], hp.eps);
            if feats {
                feat[3].copy_from_slice(&a[..n]);
            }
        });
        timer.lap(&mut prof, "final mix");
        let wanted: Vec<usize> = match want {
            Want::Last => vec![toks.len() - 1],
            Want::All => (0..toks.len()).collect(),
            Want::None => vec![],
        };
        if !wanted.is_empty() {
            let vocab = hp.n_vocab;
            while logits.len() < wanted.len() {
                logits.push(ABuf::new(vocab));
            }
            let xs: Vec<*const f32> = wanted.iter().map(|&t| toks[t].a.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = logits[..wanted.len()].iter().map(|l| l.ptr()).collect();
            run_jobs(&core.team, simd, &[Job { m: &w.unembed, xs: &xs, ys: &ys }]);
            timer.lap(&mut prof, "unembed");
            // the final soft cap, in chunks of 4096
            let chunk = 4096;
            let per = vocab.div_ceil(chunk);
            let total = per * wanted.len();
            let next = AtomicUsize::new(0);
            let yp: Vec<Share<f32>> = ys.iter().map(|&p| Share(p)).collect();
            let cap = hp.softcap;
            core.team.run(|_| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    let (w_, c) = (i / per, i % per);
                    let m = chunk.min(vocab - c * chunk);
                    // SAFETY: the buffer holds vocab values, and this chunk is this item's alone
                    let s = unsafe { std::slice::from_raw_parts_mut(yp[w_].at(c * chunk), m) };
                    simd.softcap(s, cap);
                }
            });
            timer.lap(&mut prof, "softcap");
        }
        prof.steps += u64::from(on);
        prof.tokens += if on { toks.len() as u64 } else { 0 };
        let wanted_n = wanted.len();
        self.prof = prof;
        Ok(wanted_n)
    }

    /// Commits the first `k` tokens of the last `run`: the positions and conv states advance by k.
    pub fn commit(&mut self, k: usize) {
        for c in &mut self.conv {
            c.k.commit(k);
            c.v.commit(k);
            c.post.commit(k);
            c.ffn.commit(k);
        }
        self.pos += k;
    }
}

/// The attention output of one head from its partial: the sink's logit 0 joins the softmax.
pub(crate) fn finish_head(pa: &Partial, out: &mut [f32]) {
    let mm = pa.m.max(0.0);
    let l = (-mm).exp() + pa.l * (pa.m - mm).exp();
    let f = if pa.l > 0.0 { (pa.m - mm).exp() / l } else { 0.0 };
    for (o, a) in out.iter_mut().zip(&pa.acc) {
        *o = a * f;
    }
}

/// The 8 experts with the largest sigmoid(logits) + bias (a tie goes to the lower index), and their weights: the sigmoids
/// over their sum, times `scale`.
fn route(logits: &[f32], bias: &[f32], scale: f32, ids: &mut [u32; 8], wts: &mut [f32; 8]) {
    let n = logits.len();
    let sig: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut sel: Vec<(f32, u32)> = (0..n).map(|e| (sig[e] + bias[e], e as u32)).collect();
    sel.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let sum: f32 = sel[..8].iter().map(|&(_, e)| sig[e as usize]).sum::<f32>() + 1e-20;
    for k in 0..8 {
        let e = sel[k].1;
        ids[k] = e;
        wts[k] = sig[e as usize] / sum * scale;
    }
}
