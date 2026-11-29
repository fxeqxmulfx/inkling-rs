//! The CPU engine as a graph of calls (kernite-graph-engine): the two sockets are its places, each with its cores and the
//! memory on its node, and a run of the graph is a step of the model. The math is cpu_engine.rs's.
//!
//! A step is a batch of tokens at positions pos.., processed layer visit by layer visit. Each place has half of the
//! channels of the tokens' vectors, half of the heads, and half of the rows of each matrix, and makes its part of each
//! phase of a visit by a call (see steps.rs) that launches its threads. The calls at the two places run at once, and wait
//! for each other where one reads what the other has written. A GPU may be a third place, which makes some rows of the
//! matrices' products of a step of one token (see gpu.rs).

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use kernite_cpu::Grid;
use kernite_cuda::{Buffer, Cuda, Plain};
use kernite_graph::{Common, CpuPlace, Gpu, Graph, Mem, QueuePlace};
use kernite_graph_engine::{Engine, Profile, nodes};
use kernite_macros::calls;

use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu_attn::{HEADS, Partial, ROW};
use crate::cpu_math::Simd;
use crate::hp::Hp;
use crate::model::Model;
use crate::tokenizer::Tokenizer;

mod gpu;
mod math;
mod place;
mod steps;
mod weights;

use gpu::{Card, Of};
pub use gpu::Share;
use steps::{Blocks, Env, Run, Visit};
pub use steps::Want;
use weights::{Loader, vocab_rows};

pub type Result<T> = std::result::Result<T, String>;

/// What an error says.
fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// KV rows of a chunk: chunks alternate between the places.
const KC: usize = 32;
/// Rows of a chunk that a thread takes at once.
const SEG: usize = 8;
/// Tokens whose attention partials a thread has at once.
const ATT_BATCH: usize = 8;
/// The most blocks of residual streams.
const ARENA: usize = 24;

/// The sizes of what the calls work on.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    /// Channels, and those of a place.
    pub n: usize,
    pub h: usize,
    /// Floats of all heads, and of a place's, and its heads.
    pub nh: usize,
    pub hq: usize,
    pub hh: usize,
    /// Floats of the relative states of a place's heads.
    pub hr: usize,
    /// Floats of a token's projections of the q input at a place.
    pub gw: usize,
    /// Floats of a K or V row, and of a row of its convolution's ring, which has the dynamic taps too.
    pub kv: usize,
    pub kw: usize,
    /// The most tokens of a run, and the rows of a convolution's ring.
    pub b: usize,
    pub cap: usize,
    /// The most logits that a place gives of a token.
    pub vocab: usize,
}

impl Dims {
    fn of(hp: &Hp, batch: usize) -> Result<Dims> {
        let n = hp.n_embd;
        let nh = hp.n_head * hp.head_dim;
        let d = Dims {
            n,
            h: n / 2,
            nh,
            hq: nh / 2,
            hh: hp.n_head / 2,
            hr: hp.n_head / 2 * hp.n_rel,
            gw: (nh + hp.n_head / 2 * (hp.n_rel + 1)).next_multiple_of(16),
            kv: hp.kv_dim(),
            kw: (hp.kv_dim() + hp.n_head_kv * hp.n_conv).next_multiple_of(16),
            b: batch,
            cap: batch + 3,
            vocab: vocab_rows(hp, 0).len(),
        };
        if hp.n_head != HEADS || d.kv != ROW || !d.h.is_multiple_of(128) || !hp.n_ff_exp.is_multiple_of(128) || !(1..=64).contains(&batch) || hp.n_expert > 256 {
            return Err(format!("the graph engine has no such sizes: {hp:?}, {batch} tokens"));
        }
        Ok(d)
    }
}

pub struct GraphOptions {
    pub n_ctx: usize,
    /// Threads of each place (None: every core of its socket).
    pub per_node: Option<usize>,
    /// The most tokens of one run.
    pub batch: usize,
    /// What a GPU makes of a run of one token.
    pub gpu: Share,
}

impl Default for GraphOptions {
    fn default() -> GraphOptions {
        GraphOptions { n_ctx: 32768, per_node: None, batch: 64, gpu: Share::default() }
    }
}

type Floats = Mem<[f32]>;

/// The graph's memory: of most of it each place has its own, on its node.
struct Mems {
    /// What the calls at each place need besides the vectors: one of it.
    env: [Mem<[Env]>; 2],
    /// Memory of no elements.
    none: Floats,
    /// The tokens' embeddings, which the host writes.
    emb: Floats,
    x: [Floats; 2],
    inp: [Floats; 2],
    prelude: [Floats; 2],
    pass_out: [Floats; 2],
    arena: [Floats; 2],
    msgs: [Floats; 2],
    mixed: [Floats; 2],
    ctl: [Floats; 2],
    ffm: [Floats; 2],
    ffc: [Floats; 2],
    mix_sums: [Floats; 2],
    mix_parts: [Floats; 2],
    control_sums: [Floats; 2],
    ffn_sums: [Floats; 2],
    ffn_parts: [Floats; 2],
    ffn_control_sums: [Floats; 2],
    final_sums: [Floats; 2],
    final_squares: [Floats; 2],
    ins: [Floats; 2],
    g: [Floats; 2],
    /// The rings of K's convolution at place 0 and of V's at place 1, and of those after the attention and the experts.
    kv_ring: [Floats; 2],
    post_ring: [Floats; 2],
    ffn_ring: [Floats; 2],
    qs: [Floats; 2],
    rs: [Floats; 2],
    queries: [Floats; 2],
    thread_parts: [Mem<[Partial]>; 2],
    parts: [Mem<[Partial]>; 2],
    att: [Floats; 2],
    woin: [Floats; 2],
    xn: [Floats; 2],
    xo: [Floats; 2],
    rl: [Floats; 2],
    route: [Mem<[u32]>; 2],
    act: [Floats; 2],
    acts: [Floats; 2],
    /// The K and the V rows of all slots, those that are at each place.
    k: [Mem<[u16]>; 2],
    v: [Mem<[u16]>; 2],
    logits: [Floats; 2],
    scratch: [Floats; 2],
    shared: Shared,
    gpu: Option<Third>,
}

/// The memory that the two places share with a GPU: the host's alone, of no elements, where there is none.
struct Shared {
    /// The q input of the attention, its outputs of all heads, and the input of the unembedding: from place 1.
    x: Mem<Common<f32>>,
    att: Mem<Common<f32>>,
    last: Mem<Common<f32>>,
    /// What the GPU makes for place 0 and then for place 1: what the attention waits for, the gates, the attention's
    /// output at the last channels, and the last logits.
    early: Mem<Common<f32>>,
    gates: Mem<Common<f32>>,
    output: Mem<Common<f32>>,
    logits: Mem<Common<f32>>,
}

/// A GPU: the third place.
struct Third {
    place: QueuePlace,
    /// One.
    card: Mem<[Card]>,
    /// Where a vector of the host's comes to.
    x: Mem<Buffer<f32>>,
}

/// Memory of `len` elements at each place, all zero.
fn pair<T: Plain + 'static>(e: &mut Engine<2>, len: usize) -> Result<[Mem<[T]>; 2]> {
    e.near(|node| node.zeros(len)).map_err(text)
}

/// KV rows of a slot at a place.
fn slot_rows(n_ctx: usize) -> usize {
    n_ctx.div_ceil(KC).div_ceil(2) * KC
}

/// The floats of a place's scratch: a mix's coefficients, a controller's gates and the threads' partial sums.
fn scratch_len(d: &Dims, threads: usize) -> usize {
    d.b * 7 * 32 + d.b * 3 * math::GATES + threads * (d.b * steps::MIX_SUMS + 32)
}

impl Shared {
    fn new(e: &mut Engine<2>, cuda: Option<&Cuda>, d: &Dims, share: &Share) -> Result<Shared> {
        let mut of = |len: usize| {
            let len = if cuda.is_some() { len } else { 0 };
            e.graph.memory(Box::new(Common::new(cuda, len).map_err(text)?)).map_err(text)
        };
        Ok(Shared {
            x: of(d.n)?,
            att: of(d.nh)?,
            last: of(d.n)?,
            early: of(2 * share.early(d))?,
            gates: of(2 * share.gates(d))?,
            output: of(2 * share.output)?,
            logits: of(2 * share.vocab)?,
        })
    }
}

impl Mems {
    fn new(e: &mut Engine<2>, env: [Mem<[Env]>; 2], shared: Shared, gpu: Option<Third>, hp: &Hp, d: &Dims, threads: usize, n_ctx: usize) -> Result<Mems> {
        let (b, h, n) = (d.b, d.h, d.n);
        let slots = hp.n_slots();
        let nff = hp.n_ff_exp;
        let kv = slots * slot_rows(n_ctx) * ROW;
        let emb = e.nodes[0].zeros(b * n).map_err(text)?;
        Ok(Mems {
            env,
            none: e.graph.memory(vec![]).map_err(text)?,
            emb: e.graph.memory(emb).map_err(text)?,
            x: pair(e, b * h)?,
            inp: pair(e, b * h)?,
            prelude: pair(e, b * h)?,
            pass_out: pair(e, 2 * b * h)?,
            arena: pair(e, ARENA * b * h)?,
            msgs: pair(e, 4 * b * h)?,
            mixed: pair(e, 3 * b * h)?,
            ctl: pair(e, 3 * b * h)?,
            ffm: pair(e, b * h)?,
            ffc: pair(e, b * h)?,
            mix_sums: pair(e, b * steps::MIX_SUMS)?,
            mix_parts: pair(e, b * steps::MIX_PARTS)?,
            control_sums: pair(e, b * steps::CONTROL_SUMS)?,
            ffn_sums: pair(e, b * steps::FFN_SUMS)?,
            ffn_parts: pair(e, b * steps::FFN_PARTS)?,
            ffn_control_sums: pair(e, b * steps::CONTROL_SUMS)?,
            final_sums: pair(e, b * steps::FFN_SUMS)?,
            final_squares: pair(e, b)?,
            ins: pair(e, 2 * b * n)?,
            g: pair(e, b * d.gw)?,
            kv_ring: pair(e, slots * d.cap * d.kw)?,
            post_ring: pair(e, slots * d.cap * h)?,
            ffn_ring: pair(e, slots * d.cap * h)?,
            qs: pair(e, b * d.hq)?,
            rs: pair(e, b * d.hr)?,
            queries: pair(e, b * steps::QUERY)?,
            thread_parts: e.near(|node| node.filled(threads * ATT_BATCH * HEADS, Partial::EMPTY)).map_err(text)?,
            parts: e.near(|node| node.filled(b * HEADS, Partial::EMPTY)).map_err(text)?,
            att: pair(e, b * d.hq)?,
            woin: pair(e, b * d.nh)?,
            xn: pair(e, b * n)?,
            xo: pair(e, b * n)?,
            rl: pair(e, b * hp.n_expert / 2)?,
            route: pair(e, b * steps::ROUTE)?,
            act: pair(e, 8 * b * nff)?,
            acts: pair(e, 8 * b * nff)?,
            k: pair(e, kv)?,
            v: pair(e, kv)?,
            logits: pair(e, b * d.vocab)?,
            scratch: pair(e, scratch_len(d, threads))?,
            shared,
            gpu,
        })
    }

    /// The bytes that a place's take, at most.
    fn bytes(hp: &Hp, d: &Dims, threads: usize, n_ctx: usize) -> usize {
        let (b, slots) = (d.b, hp.n_slots());
        let kv = 2 * slots * slot_rows(n_ctx) * ROW * 2;
        let rings = slots * d.cap * (d.kw + 2 * d.h);
        let vectors = b * ((ARENA + 24) * d.n + 4 * d.nh + 2 * d.gw + 16 * hp.n_ff_exp + 8 * steps::MIX_PARTS + steps::QUERY + d.vocab);
        let partials = (threads * ATT_BATCH + b) * HEADS * size_of::<Partial>();
        kv + 4 * (rings + vectors + scratch_len(d, threads)) + partials + (64 << 20)
    }
}

/// What the calls of a step are written with.
struct Writer<'w> {
    g: &'w mut Graph<'static>,
    c: [CpuPlace; 2],
    m: &'w mut Mems,
    hp: &'w Hp,
    d: Dims,
    share: Share,
}

/// The parts that a visit's slot has of the KV rows, and of the rings of the convolutions.
struct Parts {
    kv: std::ops::Range<usize>,
    ring: std::ops::Range<usize>,
    kv_ring: std::ops::Range<usize>,
}

impl Writer<'_> {
    /// Writes the calls of a step.
    fn step(&mut self, n_ctx: usize) {
        let (hp, d, c) = (self.hp, self.d, self.c);
        for p in 0..2 {
            let m = &mut *self.m;
            calls! { self.g => c[p]: steps::embed(&m.env[p][..], &m.emb[..], &mut m.x[p][..]); }
        }
        // the blocks of the residual streams, by their numbers
        let (mut blocks, mut prelude, mut bank): (Vec<usize>, Vec<usize>, Vec<usize>) = (vec![], vec![], vec![]);
        let (mut next_block, mut pass) = (0, 0);
        let (kv_rows, ring, kv_ring) = (slot_rows(n_ctx) * ROW, d.cap * d.h, d.cap * d.kw);
        for st in hp.schedule() {
            if st.ip == hp.loop_start {
                for p in 0..2 {
                    let m = &mut *self.m;
                    calls! { self.g => c[p]: steps::turn(&m.env[p][..], st.pass, &mut m.x[p][..], &mut m.prelude[p][..], &mut m.pass_out[p][..]); }
                }
                if st.pass == 0 {
                    prelude = blocks.clone();
                } else {
                    // the bank of the pass before: its blocks after the first of the core, and its output
                    bank = blocks[prelude.len() + 1..].to_vec();
                    pass = st.pass - 1;
                    blocks = prelude.clone();
                }
            }
            let starts = (st.ip % hp.block_size == 0).then_some(next_block);
            next_block += usize::from(starts.is_some());
            let before = Blocks::of(&blocks);
            blocks.extend(starts);
            let v = Visit {
                layer: st.ip,
                looped: st.pass > 0,
                pass,
                starts,
                blocks: before,
                after: Blocks::of(&blocks),
                bank: Blocks::of(&bank),
            };
            let of = Parts {
                kv: st.il * kv_rows..(st.il + 1) * kv_rows,
                ring: st.il * ring..(st.il + 1) * ring,
                kv_ring: st.il * kv_ring..(st.il + 1) * kv_ring,
            };
            self.visit(v, of);
        }
        self.end(Blocks::of(&blocks));
    }

    /// Writes the calls of a layer's visit.
    fn visit(&mut self, v: Visit, of: Parts) {
        let (d, share, c) = (self.d, self.share, self.c);
        let both = [0, 1];
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::mix_sums(
                    &m.env[p][..], v, &m.x[p][..], &m.pass_out[p][..], &mut m.arena[p][..], &mut m.inp[p][..], &mut m.scratch[p][..],
                    &mut m.mix_sums[p][..]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::mix(
                    &m.env[p][..], v, &m.mix_sums[0][..], &m.mix_sums[1][..], &m.x[p][..], &m.pass_out[p][..], &m.arena[p][..],
                    &mut m.msgs[p][..], &mut m.mixed[p][..], &mut m.scratch[p][..], &mut m.mix_parts[p][..]
                );
            }
        }
        for p in both.into_iter().filter(|_| v.looped) {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::control(
                    &m.env[p][..], v, &m.mix_parts[0][..], &m.mix_parts[1][..], &m.msgs[p][..], &m.mixed[p][..], &mut m.ctl[p][..],
                    &mut m.scratch[p][..], &mut m.control_sums[p][..]
                );
            }
        }
        {
            // where the attention's inputs are, and the sums of their squares; layer 0's are the stream as it is
            let m = &mut *self.m;
            let (width, sums, x) = match v.looped {
                true => (steps::CONTROL_SUMS, &m.control_sums, &m.ctl),
                false if v.layer == 0 => (steps::MIX_PARTS, &m.mix_parts, &m.x),
                false => (steps::MIX_PARTS, &m.mix_parts, &m.mixed),
            };
            calls! { self.g =>
                c[0]: steps::inputs(
                    &m.env[0][..], v, width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.ins[0][..], &mut m.none[..]
                );
                c[1]: steps::inputs(
                    &m.env[1][..], v, width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.ins[1][..], &mut m.shared.x[..]
                );
            }
        }
        if let Mems { env, shared: s, gpu: Some(gpu), .. } = &mut *self.m {
            calls! { self.g =>
                gpu.place: gpu::product_from(&env[0][..], &mut gpu.card[..], Of::Early(v.layer), &s.x[..], &mut gpu.x[..], &mut s.early[..]);
                gpu.place: gpu::product(&env[0][..], &gpu.card[..], Of::Gates(v.layer), &gpu.x[..d.n], &mut s.gates[..]);
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::project(&m.env[p][..], v, &m.ins[p][..], &mut m.g[p][..], &mut m.kv_ring[p][of.kv_ring.clone()]);
            }
        }
        {
            let e = share.early(&d);
            let m = &mut *self.m;
            let ([k0, k1], [v0, v1]) = (&mut m.k, &mut m.v);
            calls! { self.g =>
                c[0]: steps::heads(
                    &m.env[0][..], v, &m.g[0][..], &m.shared.early[..e], &m.kv_ring[0][of.kv_ring.clone()], &mut m.qs[0][..],
                    &mut m.rs[0][..], &mut k0[of.kv.clone()], &mut k1[of.kv.clone()]
                );
                c[1]: steps::heads(
                    &m.env[1][..], v, &m.g[1][..], &m.shared.early[e..], &m.kv_ring[1][of.kv_ring.clone()], &mut m.qs[1][..],
                    &mut m.rs[1][..], &mut v0[of.kv.clone()], &mut v1[of.kv.clone()]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::attend(
                    &m.env[p][..], v, &m.qs[0][..], &m.qs[1][..], &m.rs[0][..], &m.rs[1][..], &m.g[0][..], &m.g[1][..],
                    &m.shared.early[..], &m.k[p][of.kv.clone()], &m.v[p][of.kv.clone()], &mut m.queries[p][..], &mut m.thread_parts[p][..],
                    &mut m.parts[p][..]
                );
            }
        }
        for p in both {
            let gates = share.gates(&d);
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::gate(
                    &m.env[p][..], v, &m.parts[0][..], &m.parts[1][..], &m.g[p][..], &m.shared.gates[p * gates..(p + 1) * gates],
                    &mut m.att[p][..]
                );
            }
        }
        {
            let m = &mut *self.m;
            calls! { self.g =>
                c[0]: steps::gather(&m.env[0][..], v, &m.att[0][..], &m.att[1][..], &mut m.woin[0][..], &mut m.none[..]);
                c[1]: steps::gather(&m.env[1][..], v, &m.att[0][..], &m.att[1][..], &mut m.woin[1][..], &mut m.shared.att[..]);
            }
        }
        if let Mems { env, shared: s, gpu: Some(gpu), .. } = &mut *self.m {
            calls! { self.g =>
                gpu.place: gpu::product_from(&env[0][..], &mut gpu.card[..], Of::Output(v.layer), &s.att[..], &mut gpu.x[..], &mut s.output[..]);
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g => c[p]: steps::output(&m.env[p][..], v, &m.woin[p][..], &mut m.post_ring[p][of.ring.clone()]); }
        }
        for p in both {
            let out = share.output;
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::post(
                    &m.env[p][..], v, &mut m.post_ring[p][of.ring.clone()], &m.shared.output[p * out..(p + 1) * out], &m.inp[p][..],
                    &m.arena[p][..], &mut m.x[p][..], &mut m.scratch[p][..], &mut m.ffn_sums[p][..]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::ffn_mix(
                    &m.env[p][..], v, &m.ffn_sums[0][..], &m.ffn_sums[1][..], &m.arena[p][..], &m.x[p][..], &m.msgs[p][..],
                    &mut m.ffm[p][..], &mut m.scratch[p][..], &mut m.ffn_parts[p][..]
                );
            }
        }
        for p in both.into_iter().filter(|_| v.looped) {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::ffn_control(
                    &m.env[p][..], v, &m.ffn_parts[0][..], &m.ffn_parts[1][..], &m.ffm[p][..], &m.msgs[p][..], &mut m.ffc[p][..],
                    &mut m.scratch[p][..], &mut m.ffn_control_sums[p][..]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            let (width, sums, x) = match v.looped {
                true => (steps::CONTROL_SUMS, &m.ffn_control_sums, &m.ffc),
                false => (steps::FFN_PARTS, &m.ffn_parts, &m.ffm),
            };
            calls! { self.g =>
                c[p]: steps::moe_input(
                    &m.env[p][..], v, width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.xn[p][..], &mut m.xo[p][..],
                    &mut m.rl[p][..]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::gate_up(
                    &m.env[p][..], v, &m.rl[0][..], &m.rl[1][..], &m.xn[p][..], &m.xo[p][..], &mut m.route[p][..], &mut m.act[p][..]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::down(
                    &m.env[p][..], v, &m.act[0][..], &m.act[1][..], &m.route[p][..], &mut m.acts[p][..], &mut m.ffn_ring[p][of.ring.clone()]
                );
            }
        }
        for p in both {
            let m = &mut *self.m;
            calls! { self.g => c[p]: steps::ffn_post(&m.env[p][..], v, &m.ffn_ring[p][of.ring.clone()], &mut m.x[p][..]); }
        }
    }

    /// Writes the calls that give the logits, of the residual stream and the streams of `blocks`.
    fn end(&mut self, blocks: Blocks) {
        let c = self.c;
        for p in 0..2 {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::final_sums(&m.env[p][..], blocks, &m.x[p][..], &m.arena[p][..], &mut m.scratch[p][..], &mut m.final_sums[p][..]);
            }
        }
        for p in 0..2 {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::final_mix(
                    &m.env[p][..], blocks, &m.final_sums[0][..], &m.final_sums[1][..], &m.x[p][..], &m.arena[p][..], &mut m.ffm[p][..],
                    &mut m.scratch[p][..], &mut m.final_squares[p][..]
                );
            }
        }
        {
            let m = &mut *self.m;
            let sq = &m.final_squares;
            calls! { self.g =>
                c[0]: steps::final_in(
                    &m.env[0][..], &sq[0][..], &sq[1][..], &m.ffm[0][..], &m.ffm[1][..], &mut m.xn[0][..], &mut m.none[..]
                );
                c[1]: steps::final_in(
                    &m.env[1][..], &sq[0][..], &sq[1][..], &m.ffm[0][..], &m.ffm[1][..], &mut m.xn[1][..], &mut m.shared.last[..]
                );
            }
        }
        if let Mems { env, shared: s, gpu: Some(gpu), .. } = &mut *self.m {
            calls! { self.g =>
                gpu.place: gpu::product_from(&env[0][..], &mut gpu.card[..], Of::Unembed, &s.last[..], &mut gpu.x[..], &mut s.logits[..]);
            }
        }
        let of = self.share.vocab;
        for p in 0..2 {
            let m = &mut *self.m;
            calls! { self.g =>
                c[p]: steps::unembed(&m.env[p][..], &m.xn[p][..], &mut m.logits[p][..]);
                c[p]: steps::cap(&m.env[p][..], &m.shared.logits[p * of..(p + 1) * of], &mut m.logits[p][..]);
            }
        }
    }
}

/// The state of a sequence at a position, to come back to: the last inputs of the short convolutions. The KV rows before
/// the position stay as they are.
struct State {
    pos: usize,
    rows: Vec<f32>,
}

/// The engine: a sequence of tokens, and the graph that a step of it is.
pub struct GraphEngine {
    e: Engine<2>,
    m: Mems,
    ck: Arc<Checkpoint>,
    pub hp: Hp,
    d: Dims,
    pub n_ctx: usize,
    pub tokens: Vec<u32>,
    pub pos: usize,
    /// The first row of the convolutions' rings.
    start: usize,
    /// The logits of the last run's tokens that were copied out, and which.
    logits: Vec<f32>,
    snap: Option<State>,
    ckpt: Option<State>,
    share: Share,
}

impl GraphEngine {
    /// The engine of the checkpoint at `path`.
    pub fn new(path: &Path, opt: GraphOptions) -> Result<GraphEngine> {
        let ck = Arc::new(Checkpoint::open(path)?);
        let hp = Hp::from_config(&ck.config)?;
        let d = Dims::of(&hp, opt.batch)?;
        let (share, n_ctx) = (opt.gpu, opt.n_ctx);
        share.check(&hp, &d)?;
        let simd = Simd::detect().ok_or("the CPU engine needs AVX2, FMA and F16C")?;
        let mut nodes = nodes::<2>().map_err(text)?;
        for node in &mut nodes {
            node.cores.truncate(opt.per_node.unwrap_or(usize::MAX).max(1));
        }
        // the CPU of this thread, where it drives a GPU
        let driver = match share.on {
            true => Some(nodes[1].spare().ok_or("no core to drive the GPU")?),
            false => None,
        };
        let threads = nodes[0].cores.len().max(nodes[1].cores.len());
        // the memory: half of the weights, and what the calls reach
        let places = if nodes[0].number() == nodes[1].number() { 2 } else { 1 };
        let need = places * (ck.total_bytes() / 2 + Mems::bytes(&hp, &d, threads, n_ctx));
        for node in &nodes {
            // 1 GiB is left for the rest of the system
            if let Some(left) = node.available().filter(|left| *left < need + (1 << 30)) {
                let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
                return Err(format!(
                    "node {} has {:.1} GiB of memory left, and the graph engine needs {:.1} on it (and 1 to spare): is another engine running?",
                    node.number(), gib(left), gib(need)
                ));
            }
        }
        let mut e = Engine::on(nodes, Duration::from_millis(5)).map_err(text)?;
        // each place's threads copy its weights
        let began = Instant::now();
        let mut loaded = e.graph.memory(vec![None, None]).map_err(text)?;
        for p in 0..2 {
            let (at, node) = (e.cpus[p], e.nodes[p].clone());
            let loader = Loader { ck: ck.clone(), hp: hp.clone(), d, node, grid: at.grid(), p };
            at.named("load").call(&mut e.graph, loaded.part_mut(p..p + 1), move |to| {
                to[0] = Some(loader.load()?);
                Ok::<_, String>(())
            });
        }
        e.graph.run().map_err(text)?;
        e.graph.clear();
        eprintln!("weights loaded in {:.1} s", began.elapsed().as_secs_f64());
        let mut env = vec![];
        for (p, w) in loaded.host_mut(&e.graph).map_err(text)?.iter_mut().enumerate() {
            let w = w.take().ok_or("a place's weights are missing")?;
            let run = Run { tokens: 1, pos: 0, start: 0, want: Want::None };
            let (grid, threads) = (e.cpus[p].grid(), e.nodes[p].cores.len());
            env.push(vec![Env { p, grid, threads, simd, hp: hp.clone(), d, w, share, run }]);
        }
        let mut place = |env: Vec<Env>| e.graph.memory(env).map_err(text);
        let env = match <[_; 2]>::try_from(env) {
            Ok([a, b]) => [place(a)?, place(b)?],
            Err(_) => return Err("a place is missing".into()),
        };
        let cuda = match driver {
            Some(cpu) => {
                kernite_cpu::launch(Grid::on(&[cpu]), |_| ()).map_err(text)?;
                Some(Cuda::new().map_err(text)?)
            }
            None => None,
        };
        let gpu = match &cuda {
            Some(cuda) => Some(Third {
                place: e.graph.queue(Gpu::new(cuda)),
                card: e.graph.memory(vec![Card::new(cuda, &ck, &hp, &d, &share)?]).map_err(text)?,
                x: e.graph.memory(Box::new(cuda.alloc(gpu::X).map_err(text)?)).map_err(text)?,
            }),
            None => None,
        };
        let shared = Shared::new(&mut e, cuda.as_ref(), &d, &share)?;
        let mut m = Mems::new(&mut e, env, shared, gpu, &hp, &d, threads, n_ctx)?;
        Writer { g: &mut e.graph, c: e.cpus, m: &mut m, hp: &hp, d, share }.step(n_ctx);
        e.profile = std::env::var_os("IK_CPU_PROF").map(|_| Profile::default());
        let (tokens, logits) = (vec![], vec![]);
        Ok(GraphEngine { e, m, ck, hp, d, n_ctx, tokens, pos: 0, start: 0, logits, snap: None, ckpt: None, share })
    }

    /// The checkpoint's tokenizer.
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        self.ck.tokenizer()
    }

    pub fn checkpoint_ref(&self) -> &Checkpoint {
        &self.ck
    }

    /// Threads of the two places.
    pub fn threads(&self) -> usize {
        self.e.nodes.iter().map(|node| node.cores.len()).sum()
    }

    /// What a GPU makes of a run of one token.
    pub fn gpu(&self) -> Share {
        self.share
    }

    /// Processes `toks` at positions pos.. without committing them: `commit` takes up to as many. `want`: whose logits.
    pub fn run(&mut self, toks: &[u32], want: Want) -> Result<usize> {
        let (n, nt) = (self.d.n, toks.len());
        assert!((1..=self.d.b).contains(&nt), "{nt} tokens in a run of at most {}", self.d.b);
        if self.pos + nt > self.n_ctx {
            return Err(format!("context of {} tokens is full", self.n_ctx));
        }
        let e = self.ck.get("model.llm.embed.weight", Dtype::BF16, &[self.hp.n_vocab_padded, n])?;
        let emb = self.m.emb.host_mut(&self.e.graph).map_err(text)?;
        for (t, to) in toks.iter().zip(emb.chunks_exact_mut(n)) {
            if *t as usize >= self.hp.n_vocab {
                return Err(format!("token {t} is past the vocabulary of {}", self.hp.n_vocab));
            }
            for (o, b) in to.iter_mut().zip(e[*t as usize * n * 2..].chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        let run = Run { tokens: nt, pos: self.pos, start: self.start, want };
        for env in &mut self.m.env {
            env.host_mut(&self.e.graph).map_err(text)?[0].run = run;
        }
        self.logits.clear();
        self.e.run().map_err(text)?;
        let count = run.wanted().1;
        // the two places' rows, one after the other
        for t in 0..count {
            for (p, logits) in self.m.logits.iter().enumerate() {
                let of = &logits.host(&self.e.graph).map_err(text)?[t * self.d.vocab..];
                self.logits.extend_from_slice(&of[..vocab_rows(&self.hp, p).len()]);
            }
        }
        Ok(count)
    }

    /// Commits the first `k` tokens of the last run.
    pub fn commit(&mut self, k: usize) {
        self.start = (self.start + k) % self.d.cap;
        self.pos += k;
    }

    /// Processes `toks` and commits them to the sequence.
    pub fn forward(&mut self, toks: &[u32], want: Want) -> Result<usize> {
        let n = self.run(toks, want)?;
        self.commit(toks.len());
        self.tokens.extend_from_slice(toks);
        Ok(n)
    }

    /// The logits of token i of those that the last run gave.
    pub fn logits(&self, i: usize) -> &[f32] {
        &self.logits[i * self.hp.n_vocab..(i + 1) * self.hp.n_vocab]
    }

    /// The state of the sequence.
    fn save(&self) -> Result<State> {
        let (cap, kw, h, m) = (self.d.cap, self.d.kw, self.d.h, &self.m);
        let mut rows = vec![];
        for (width, rings) in [(kw, &m.kv_ring), (h, &m.post_ring), (h, &m.ffn_ring)] {
            for ring in rings {
                for slot in ring.host(&self.e.graph).map_err(text)?.chunks_exact(cap * width) {
                    for r in (0..3).map(|i| (self.start + i) % cap) {
                        rows.extend_from_slice(&slot[r * width..(r + 1) * width]);
                    }
                }
            }
        }
        Ok(State { pos: self.pos, rows })
    }

    /// Back to the state `s` of the sequence, at its position, or to its beginning. The KV rows of later positions are not
    /// read again.
    fn load(&mut self, s: Option<&State>) -> Result<()> {
        let (cap, kw, h, m) = (self.d.cap, self.d.kw, self.d.h, &mut self.m);
        self.start = 0;
        self.pos = s.map_or(0, |s| s.pos);
        self.tokens.truncate(self.pos);
        let mut from = s.map_or(&[][..], |s| &s.rows);
        for (width, rings) in [(kw, &mut m.kv_ring), (h, &mut m.post_ring), (h, &mut m.ffn_ring)] {
            for ring in rings {
                for slot in ring.host_mut(&self.e.graph).map_err(text)?.chunks_exact_mut(cap * width) {
                    let to = &mut slot[..3 * width];
                    match from.split_at_checked(3 * width) {
                        Some((rows, rest)) => {
                            to.copy_from_slice(rows);
                            from = rest;
                        }
                        None => to.fill(0.0),
                    }
                }
            }
        }
        Ok(())
    }

    /// Appends `toks` to the sequence in batches; the logits after the last.
    fn push(&mut self, toks: &[u32], mut progress: impl FnMut(usize)) -> Result<Vec<f32>> {
        let mut chunks = toks.chunks(self.d.b).peekable();
        while let Some(chunk) = chunks.next() {
            self.forward(chunk, if chunks.peek().is_none() { Want::Last } else { Want::None })?;
            progress(self.pos);
        }
        Ok(self.logits.clone())
    }

    /// What the calls took since the last time, where they are timed.
    pub fn times(&mut self) -> String {
        self.e.profile.as_mut().map(|profile| std::mem::take(profile).to_string()).unwrap_or_default()
    }
}

impl Model for GraphEngine {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward(&[token], Want::Last)?;
        Ok(self.logits.clone())
    }
    fn feed_progress(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        let reuse = if prompt.len() > self.tokens.len() && prompt.starts_with(&self.tokens) {
            self.tokens.len()
        } else {
            match self.snap.take().filter(|s| s.pos < prompt.len() && s.pos <= self.tokens.len() && prompt[..s.pos] == self.tokens[..s.pos]) {
                Some(s) => {
                    self.load(Some(&s))?;
                    s.pos
                }
                None => {
                    self.reset()?;
                    0
                }
            }
        };
        let logits = self.push(&prompt[reuse..], |pos| progress(pos, reuse))?;
        self.snap = Some(self.save()?);
        self.ckpt = None;
        Ok((logits, reuse))
    }
    fn extend(&mut self, toks: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        self.push(toks, progress)
    }
    fn snapshot_pos(&self) -> Option<usize> {
        self.snap.as_ref().map(|s| s.pos)
    }
    fn rollback(&mut self, _upcoming: usize) -> Result<usize> {
        let s = self.snap.take().filter(|s| s.pos <= self.tokens.len()).ok_or("no prompt to roll back to")?;
        self.load(Some(&s))?;
        self.ckpt = None;
        let p = s.pos;
        self.snap = Some(s);
        Ok(p)
    }
    fn checkpoint(&mut self) -> Result<()> {
        self.ckpt = Some(self.save()?);
        Ok(())
    }
    fn back_to_checkpoint(&mut self) -> Result<()> {
        let c = self.ckpt.take().ok_or("no checkpoint")?;
        if c.pos > self.pos {
            return Err("the checkpoint is past the sequence's end".into());
        }
        self.load(Some(&c))
    }
    fn reset(&mut self) -> Result<()> {
        self.load(None)?;
        self.snap = None;
        self.ckpt = None;
        Ok(())
    }
}
