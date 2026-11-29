//! The CPU engine as a graph of calls (kernite-scheduler): the two sockets are its places, each with its cores and the
//! memory on its node, and a run of the graph is a step of the model. The math is cpu_engine.rs's.
//!
//! A step is a batch of tokens at positions pos.., processed layer visit by layer visit. Each place has half of the
//! channels of the tokens' vectors, half of the heads, and half of the rows of each matrix, and makes its part of each
//! phase of a visit by a call (see steps.rs) that launches its threads. The calls at the two places run at once, and wait
//! for each other where one reads what the other has written. A GPU may be a third place, which makes some rows of the
//! matrices' products of a step of one token (see gpu.rs).

use std::cell::Cell;
use std::panic::Location;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use kernite_cpu::Grid;
use kernite_cuda::{Buffer, Cuda};
use kernite_macros::calls;
use kernite_scheduler::{Cpu, CpuPlace, Gpu, Graph, Hosted, Mem, Memory, QueuePlace, Timing, graph};

use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu_attn::{HEADS, Partial, ROW};
use crate::cpu_math::Simd;
use crate::hp::Hp;
use crate::model::Model;
use crate::numa::{Topology, check_room, sibling};
use crate::tokenizer::Tokenizer;

mod gpu;
mod math;
mod place;
mod steps;
mod weights;

use gpu::{GpuWeights, Pinned};
use place::{PlaceMem, Zero};
pub use gpu::Share;
use steps::{Blocks, Ctl, Here, Visit};
pub use steps::Want;
use weights::{Loader, Weights, vocab_rows};

pub type Result<T> = std::result::Result<T, String>;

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
        if hp.n_head != HEADS || d.kv != ROW || !d.h.is_multiple_of(128) || !hp.n_ff_exp.is_multiple_of(32) || !(1..=64).contains(&batch) || hp.n_expert > 256 {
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

type Floats<'g> = Mem<'g, [f32]>;

/// The graph's memory: of most of it each place has its own, on its node.
struct Mems<'g> {
    /// Memory of no elements.
    none: Floats<'g>,
    /// The tokens' embeddings, which the host writes.
    emb: Floats<'g>,
    x: [Floats<'g>; 2],
    inp: [Floats<'g>; 2],
    prelude: [Floats<'g>; 2],
    pass_out: [Floats<'g>; 2],
    arena: [Floats<'g>; 2],
    msgs: [Floats<'g>; 2],
    mixed: [Floats<'g>; 2],
    ctl: [Floats<'g>; 2],
    ffm: [Floats<'g>; 2],
    ffc: [Floats<'g>; 2],
    mix_sums: [Floats<'g>; 2],
    mix_parts: [Floats<'g>; 2],
    control_sums: [Floats<'g>; 2],
    ffn_sums: [Floats<'g>; 2],
    ffn_parts: [Floats<'g>; 2],
    ffn_control_sums: [Floats<'g>; 2],
    final_sums: [Floats<'g>; 2],
    final_squares: [Floats<'g>; 2],
    ins: [Floats<'g>; 2],
    g: [Floats<'g>; 2],
    /// The rings of K's convolution at place 0 and of V's at place 1, and of those after the attention and the experts.
    kv_ring: [Floats<'g>; 2],
    post_ring: [Floats<'g>; 2],
    ffn_ring: [Floats<'g>; 2],
    qs: [Floats<'g>; 2],
    rs: [Floats<'g>; 2],
    queries: [Floats<'g>; 2],
    thread_parts: [Mem<'g, [Partial]>; 2],
    parts: [Mem<'g, [Partial]>; 2],
    att: [Floats<'g>; 2],
    woin: [Floats<'g>; 2],
    xn: [Floats<'g>; 2],
    xo: [Floats<'g>; 2],
    rl: [Floats<'g>; 2],
    route: [Mem<'g, [u32]>; 2],
    act: [Floats<'g>; 2],
    acts: [Floats<'g>; 2],
    /// The K and the V rows of all slots, those that are at each place.
    k: [Mem<'g, [u16]>; 2],
    v: [Mem<'g, [u16]>; 2],
    logits: [Floats<'g>; 2],
    scratch: [Floats<'g>; 2],
}

/// A buffer of `len` values at each place, as memory of the graph's.
fn pair<'g, 'env, T: Zero + 'static>(g: &mut Graph<'g, 'env>, mem: &'env [PlaceMem; 2], len: usize) -> Result<[Mem<'g, [T]>; 2]> {
    let mut one = |p: usize| g.memory(mem[p].take::<T>(len)?).map_err(|e| e.to_string());
    Ok([one(0)?, one(1)?])
}

/// KV rows of a slot at a place.
fn slot_rows(n_ctx: usize) -> usize {
    n_ctx.div_ceil(KC).div_ceil(2) * KC
}

/// The floats of a place's scratch: a mix's coefficients, a controller's gates and the threads' partial sums.
fn scratch_len(d: &Dims, threads: usize) -> usize {
    d.b * 7 * 32 + d.b * 3 * math::GATES + threads * (d.b * steps::MIX_SUMS + 32)
}

impl<'g> Mems<'g> {
    fn new<'env>(g: &mut Graph<'g, 'env>, mem: &'env [PlaceMem; 2], hp: &Hp, d: &Dims, threads: usize, n_ctx: usize) -> Result<Mems<'g>> {
        let (b, h, n) = (d.b, d.h, d.n);
        let slots = hp.n_slots();
        let nff = hp.n_ff_exp;
        let kv = slots * slot_rows(n_ctx) * ROW;
        Ok(Mems {
            none: g.memory(&mut [][..]).map_err(|e| e.to_string())?,
            emb: g.memory(mem[0].take(b * n)?).map_err(|e| e.to_string())?,
            x: pair(g, mem, b * h)?,
            inp: pair(g, mem, b * h)?,
            prelude: pair(g, mem, b * h)?,
            pass_out: pair(g, mem, 2 * b * h)?,
            arena: pair(g, mem, ARENA * b * h)?,
            msgs: pair(g, mem, 4 * b * h)?,
            mixed: pair(g, mem, 3 * b * h)?,
            ctl: pair(g, mem, 3 * b * h)?,
            ffm: pair(g, mem, b * h)?,
            ffc: pair(g, mem, b * h)?,
            mix_sums: pair(g, mem, b * steps::MIX_SUMS)?,
            mix_parts: pair(g, mem, b * steps::MIX_PARTS)?,
            control_sums: pair(g, mem, b * steps::CONTROL_SUMS)?,
            ffn_sums: pair(g, mem, b * steps::FFN_SUMS)?,
            ffn_parts: pair(g, mem, b * steps::FFN_PARTS)?,
            ffn_control_sums: pair(g, mem, b * steps::CONTROL_SUMS)?,
            final_sums: pair(g, mem, b * steps::FFN_SUMS)?,
            final_squares: pair(g, mem, b)?,
            ins: pair(g, mem, 2 * b * n)?,
            g: pair(g, mem, b * d.gw)?,
            kv_ring: pair(g, mem, slots * d.cap * d.kw)?,
            post_ring: pair(g, mem, slots * d.cap * h)?,
            ffn_ring: pair(g, mem, slots * d.cap * h)?,
            qs: pair(g, mem, b * d.hq)?,
            rs: pair(g, mem, b * d.hr)?,
            queries: pair(g, mem, b * steps::QUERY)?,
            thread_parts: pair(g, mem, threads * ATT_BATCH * HEADS)?,
            parts: pair(g, mem, b * HEADS)?,
            att: pair(g, mem, b * d.hq)?,
            woin: pair(g, mem, b * d.nh)?,
            xn: pair(g, mem, b * n)?,
            xo: pair(g, mem, b * n)?,
            rl: pair(g, mem, b * hp.n_expert / 2)?,
            route: pair(g, mem, b * steps::ROUTE)?,
            act: pair(g, mem, 8 * b * nff)?,
            acts: pair(g, mem, 8 * b * nff)?,
            k: pair(g, mem, kv)?,
            v: pair(g, mem, kv)?,
            logits: pair(g, mem, b * d.vocab)?,
            scratch: pair(g, mem, scratch_len(d, threads))?,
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

/// The memory that the two places share with a GPU: of no elements, where there is none.
struct Shared<'g, M: Memory + ?Sized> {
    /// The q input of the attention, its outputs of all heads, and the input of the unembedding: from place 1.
    x: Mem<'g, M>,
    att: Mem<'g, M>,
    last: Mem<'g, M>,
    /// What the GPU makes for place 0 and then for place 1: what the attention waits for, the gates, the attention's
    /// output at the last channels, and the last logits.
    early: Mem<'g, M>,
    gates: Mem<'g, M>,
    output: Mem<'g, M>,
    logits: Mem<'g, M>,
}

/// What makes a share of a run of one token beside the two places.
trait Third<'g, 'env> {
    type Memory: Hosted<Element = f32> + ?Sized;

    fn share(&self) -> Share;
    fn shared(&mut self) -> &mut Shared<'g, Self::Memory>;

    /// Writes the calls that make its share of the q input's projections, of the attention's output, and of the logits.
    fn project(&mut self, g: &mut Graph<'g, 'env>, layer: usize);
    fn output(&mut self, g: &mut Graph<'g, 'env>, layer: usize);
    fn unembed(&mut self, g: &mut Graph<'g, 'env>);
}

/// Nothing: the two places make all.
struct NoGpu<'g>(Shared<'g, [f32]>);

impl<'g> NoGpu<'g> {
    fn new<'env>(g: &mut Graph<'g, 'env>) -> Result<NoGpu<'g>> {
        let mut one = || g.memory(&mut [][..]).map_err(|e| e.to_string());
        Ok(NoGpu(Shared { x: one()?, att: one()?, last: one()?, early: one()?, gates: one()?, output: one()?, logits: one()? }))
    }
}

impl<'g, 'env> Third<'g, 'env> for NoGpu<'g> {
    type Memory = [f32];

    fn share(&self) -> Share {
        Share::default()
    }
    fn shared(&mut self) -> &mut Shared<'g, [f32]> {
        &mut self.0
    }
    fn project(&mut self, _: &mut Graph<'g, 'env>, _: usize) {}
    fn output(&mut self, _: &mut Graph<'g, 'env>, _: usize) {}
    fn unembed(&mut self, _: &mut Graph<'g, 'env>) {}
}

/// A GPU, with what it has.
struct Card {
    queue: Gpu,
    kernels: gpu::kernels::Kernels,
    weights: GpuWeights,
    /// Where a vector of the host's comes to, and the number of the launch that brought it.
    x: Buffer<f32>,
    turn: Cell<u32>,
    /// x, att, last, early, gates, output, logits.
    pinned: [Pinned; 7],
}

impl Card {
    fn new(of: [&Loader; 2], share: &Share) -> Result<Card> {
        let err = |e: kernite_cuda::Error| e.to_string();
        let (hp, d) = (of[0].hp, of[0].d);
        if !gpu::takes(&d) {
            return Err(format!("the GPU's kernels have no such sizes: {d:?}"));
        }
        let cuda = Cuda::new().map_err(err)?;
        // some is left for the display
        let (needed, (free, _)) = (GpuWeights::bytes(&d, hp.n_phys, share) + (64 << 20), cuda.memory().map_err(err)?);
        if needed + (128 << 20) > free {
            return Err(format!("the GPU's share is {} MiB, and it has {} free", needed >> 20, free >> 20));
        }
        let began = std::time::Instant::now();
        let weights = GpuWeights::load(&cuda, of, share)?;
        eprintln!("{} MiB of weights on the GPU, in {:.1} s", GpuWeights::bytes(&d, hp.n_phys, share) >> 20, began.elapsed().as_secs_f64());
        let pinned = |len: usize| cuda.pinned::<f32>(len).map_err(err);
        Ok(Card {
            queue: Gpu::new(&cuda),
            kernels: gpu::kernels::Kernels::load(&cuda).map_err(err)?,
            weights,
            x: cuda.alloc(d.n.max(d.nh) + 1).map_err(err)?,
            turn: Cell::new(0),
            pinned: [
                pinned(d.n)?,
                pinned(d.nh)?,
                pinned(d.n)?,
                pinned(2 * share.early(&d))?,
                pinned(2 * share.gates(&d))?,
                pinned(2 * share.output)?,
                pinned(2 * share.vocab)?,
            ],
        })
    }
}

/// A GPU as the third place.
struct Gpu0<'g, 'env> {
    at: gpu::At<'env>,
    share: Share,
    place: QueuePlace<'g, 'env>,
    weights: &'env GpuWeights,
    x: Mem<'g, Buffer<f32>>,
    shared: Shared<'g, Pinned>,
}

impl<'g, 'env> Gpu0<'g, 'env> {
    fn new(g: &mut Graph<'g, 'env>, card: &'env mut Card, ctl: &'env Ctl, share: Share) -> Result<Gpu0<'g, 'env>> {
        let Card { queue, kernels, weights, x, turn, pinned } = card;
        let place = g.queue(queue);
        let x = g.memory(x).map_err(|e| e.to_string())?;
        let [a, b, c, d, e, f, h] = pinned;
        let mut one = |m: &'env mut Pinned| g.memory(m).map_err(|e| e.to_string());
        let shared = Shared { x: one(a)?, att: one(b)?, last: one(c)?, early: one(d)?, gates: one(e)?, output: one(f)?, logits: one(h)? };
        Ok(Gpu0 { at: gpu::At { kernels, ctl, turn }, share, place, weights, x, shared })
    }
}

impl<'g, 'env> Third<'g, 'env> for Gpu0<'g, 'env> {
    type Memory = Pinned;

    fn share(&self) -> Share {
        self.share
    }
    fn shared(&mut self) -> &mut Shared<'g, Pinned> {
        &mut self.shared
    }

    fn project(&mut self, g: &mut Graph<'g, 'env>, layer: usize) {
        let (at, c, s) = (self.at, self.place, &mut self.shared);
        let n = s.x.len();
        let (early, gates) = (&self.weights.layers[layer].early, &self.weights.layers[layer].gates);
        calls! { g =>
            c: gpu::product_from(at, early, &s.x[..], &mut self.x[..n + 1], &mut s.early[..]);
            c: gpu::product(at, gates, &self.x[..n], &mut s.gates[..]);
        }
    }
    fn output(&mut self, g: &mut Graph<'g, 'env>, layer: usize) {
        let (at, c, s, w) = (self.at, self.place, &mut self.shared, &self.weights.layers[layer].output);
        let n = s.att.len();
        calls! { g => c: gpu::product_from(at, w, &s.att[..], &mut self.x[..n + 1], &mut s.output[..]); }
    }
    fn unembed(&mut self, g: &mut Graph<'g, 'env>) {
        let (at, c, s, w) = (self.at, self.place, &mut self.shared, &self.weights.unembed);
        let n = s.last.len();
        calls! { g => c: gpu::product_from(at, w, &s.last[..], &mut self.x[..n + 1], &mut s.logits[..]); }
    }
}

/// Writes the calls of a step to the graph.
fn write<'g, 'env, T: Third<'g, 'env>>(g: &mut Graph<'g, 'env>, m: &mut Mems<'g>, c: [CpuPlace<'g, 'env>; 2], here: [Here<'env>; 2], n_ctx: usize, t: &mut T) {
    let hp = here[0].hp;
    let d = here[0].d;
    for p in 0..2 {
        calls! { g => c[p]: steps::embed(here[p], &m.emb, &mut m.x[p][..]); }
    }
    // the blocks of the residual streams, by their numbers
    let (mut blocks, mut prelude, mut bank): (Vec<usize>, Vec<usize>, Vec<usize>) = (vec![], vec![], vec![]);
    let (mut next_block, mut pass) = (0, 0);
    let (kv_rows, ring, kv_ring) = (slot_rows(n_ctx) * ROW, d.cap * d.h, d.cap * d.kw);
    for st in hp.schedule() {
        if st.ip == hp.loop_start {
            for p in 0..2 {
                calls! { g => c[p]: steps::turn(here[p], st.pass, &mut m.x[p][..], &mut m.prelude[p][..], &mut m.pass_out[p][..]); }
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
        let at = |p: usize| -> Visit<'env> {
            Visit {
                at: here[p],
                l: &here[p].w.layers[st.ip],
                looped: st.pass > 0,
                pass,
                starts,
                blocks: before,
                after: Blocks::of(&blocks),
                bank: Blocks::of(&bank),
            }
        };
        let of = Parts {
            kv: st.il * kv_rows..(st.il + 1) * kv_rows,
            ring: st.il * ring..(st.il + 1) * ring,
            kv_ring: st.il * kv_ring..(st.il + 1) * kv_ring,
        };
        visit(g, m, c, [at(0), at(1)], st.ip, of, t);
    }
    let blocks = Blocks::of(&blocks);
    for p in 0..2 {
        calls! { g => c[p]: steps::final_sums(here[p], blocks, &m.x[p][..], &m.arena[p][..], &mut m.scratch[p][..], &mut m.final_sums[p][..]); }
    }
    for p in 0..2 {
        calls! { g =>
            c[p]: steps::final_mix(
                here[p], blocks, &m.final_sums[0][..], &m.final_sums[1][..], &m.x[p][..], &m.arena[p][..], &mut m.ffm[p][..], &mut m.scratch[p][..],
                &mut m.final_squares[p][..]
            );
        }
    }
    let sq = &m.final_squares;
    calls! { g =>
        c[0]: steps::final_in(here[0], &sq[0][..], &sq[1][..], &m.ffm[0][..], &m.ffm[1][..], &mut m.xn[0][..], &mut m.none[..]);
        c[1]: steps::final_in(here[1], &sq[0][..], &sq[1][..], &m.ffm[0][..], &m.ffm[1][..], &mut m.xn[1][..], &mut t.shared().last[..]);
    }
    t.unembed(g);
    let of = t.share().vocab;
    for p in 0..2 {
        calls! { g =>
            c[p]: steps::unembed(here[p], &m.xn[p][..], &mut m.logits[p][..]);
            c[p]: steps::cap(here[p], &t.shared().logits[p * of..(p + 1) * of], &mut m.logits[p][..]);
        }
    }
}

/// The parts that a visit's slot has of the KV rows, and of the rings of the convolutions.
struct Parts {
    kv: std::ops::Range<usize>,
    ring: std::ops::Range<usize>,
    kv_ring: std::ops::Range<usize>,
}

/// Writes the calls of a visit of layer `layer`, at the two places and at the third.
fn visit<'g, 'env, T: Third<'g, 'env>>(
    g: &mut Graph<'g, 'env>, m: &mut Mems<'g>, c: [CpuPlace<'g, 'env>; 2], vs: [Visit<'env>; 2], layer: usize, of: Parts, t: &mut T,
) {
    let both = [0, 1];
    let looped = vs[0].looped;
    let (d, share) = (vs[0].at.d, t.share());
    for p in both {
        calls! { g =>
            c[p]: steps::mix_sums(
                vs[p], &m.x[p][..], &m.pass_out[p][..], &mut m.arena[p][..], &mut m.inp[p][..], &mut m.scratch[p][..], &mut m.mix_sums[p][..]
            );
        }
    }
    for p in both {
        calls! { g =>
            c[p]: steps::mix(
                vs[p], &m.mix_sums[0][..], &m.mix_sums[1][..], &m.x[p][..], &m.pass_out[p][..], &m.arena[p][..], &mut m.msgs[p][..],
                &mut m.mixed[p][..], &mut m.scratch[p][..], &mut m.mix_parts[p][..]
            );
        }
    }
    if looped {
        for p in both {
            calls! { g =>
                c[p]: steps::control(
                    vs[p], &m.mix_parts[0][..], &m.mix_parts[1][..], &m.msgs[p][..], &m.mixed[p][..], &mut m.ctl[p][..], &mut m.scratch[p][..],
                    &mut m.control_sums[p][..]
                );
            }
        }
    }
    {
        // where the attention's inputs are, and the sums of their squares
        let (width, sums, x) = match looped {
            true => (steps::CONTROL_SUMS, &m.control_sums, &m.ctl),
            false if vs[0].l.attn_q.is_empty() => (steps::MIX_PARTS, &m.mix_parts, &m.x),
            false => (steps::MIX_PARTS, &m.mix_parts, &m.mixed),
        };
        calls! { g =>
            c[0]: steps::inputs(vs[0], width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.ins[0][..], &mut m.none[..]);
            c[1]: steps::inputs(vs[1], width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.ins[1][..], &mut t.shared().x[..]);
        }
    }
    t.project(g, layer);
    for p in both {
        calls! { g => c[p]: steps::project(vs[p], &m.ins[p][..], &mut m.g[p][..], &mut m.kv_ring[p][of.kv_ring.clone()]); }
    }
    {
        let e = share.early(&d);
        let ([k0, k1], [v0, v1]) = (&mut m.k, &mut m.v);
        calls! { g =>
            c[0]: steps::heads(
                vs[0], &m.g[0][..], &t.shared().early[..e], &m.kv_ring[0][of.kv_ring.clone()], &mut m.qs[0][..], &mut m.rs[0][..],
                &mut k0[of.kv.clone()], &mut k1[of.kv.clone()]
            );
            c[1]: steps::heads(
                vs[1], &m.g[1][..], &t.shared().early[e..], &m.kv_ring[1][of.kv_ring.clone()], &mut m.qs[1][..], &mut m.rs[1][..],
                &mut v0[of.kv.clone()], &mut v1[of.kv.clone()]
            );
        }
    }
    for p in both {
        calls! { g =>
            c[p]: steps::attend(
                vs[p], &m.qs[0][..], &m.qs[1][..], &m.rs[0][..], &m.rs[1][..], &m.g[0][..], &m.g[1][..], &t.shared().early[..],
                &m.k[p][of.kv.clone()], &m.v[p][of.kv.clone()], &mut m.queries[p][..], &mut m.thread_parts[p][..], &mut m.parts[p][..]
            );
        }
    }
    for p in both {
        let gates = share.gates(&d);
        calls! { g =>
            c[p]: steps::gate(
                vs[p], &m.parts[0][..], &m.parts[1][..], &m.g[p][..], &t.shared().gates[p * gates..(p + 1) * gates], &mut m.att[p][..]
            );
        }
    }
    calls! { g =>
        c[0]: steps::gather(vs[0], &m.att[0][..], &m.att[1][..], &mut m.woin[0][..], &mut m.none[..]);
        c[1]: steps::gather(vs[1], &m.att[0][..], &m.att[1][..], &mut m.woin[1][..], &mut t.shared().att[..]);
    }
    t.output(g, layer);
    for p in both {
        calls! { g => c[p]: steps::output(vs[p], &m.woin[p][..], &mut m.post_ring[p][of.ring.clone()]); }
    }
    for p in both {
        let out = share.output;
        calls! { g =>
            c[p]: steps::post(
                vs[p], &mut m.post_ring[p][of.ring.clone()], &t.shared().output[p * out..(p + 1) * out], &m.inp[p][..], &m.arena[p][..],
                &mut m.x[p][..], &mut m.scratch[p][..], &mut m.ffn_sums[p][..]
            );
        }
    }
    for p in both {
        calls! { g =>
            c[p]: steps::ffn_mix(
                vs[p], &m.ffn_sums[0][..], &m.ffn_sums[1][..], &m.arena[p][..], &m.x[p][..], &m.msgs[p][..], &mut m.ffm[p][..], &mut m.scratch[p][..],
                &mut m.ffn_parts[p][..]
            );
        }
    }
    if looped {
        for p in both {
            calls! { g =>
                c[p]: steps::ffn_control(
                    vs[p], &m.ffn_parts[0][..], &m.ffn_parts[1][..], &m.ffm[p][..], &m.msgs[p][..], &mut m.ffc[p][..], &mut m.scratch[p][..],
                    &mut m.ffn_control_sums[p][..]
                );
            }
        }
    }
    for p in both {
        let (width, sums, x) = match looped {
            true => (steps::CONTROL_SUMS, &m.ffn_control_sums, &m.ffc),
            false => (steps::FFN_PARTS, &m.ffn_parts, &m.ffm),
        };
        calls! { g =>
            c[p]: steps::moe_input(
                vs[p], width, &sums[0][..], &sums[1][..], &x[0][..], &x[1][..], &mut m.xn[p][..], &mut m.xo[p][..], &mut m.rl[p][..]
            );
        }
    }
    for p in both {
        calls! { g =>
            c[p]: steps::gate_up(vs[p], &m.rl[0][..], &m.rl[1][..], &m.xn[p][..], &m.xo[p][..], &mut m.route[p][..], &mut m.act[p][..]);
        }
    }
    for p in both {
        calls! { g =>
            c[p]: steps::down(vs[p], &m.act[0][..], &m.act[1][..], &m.route[p][..], &mut m.acts[p][..], &mut m.ffn_ring[p][of.ring.clone()]);
        }
    }
    for p in both {
        calls! { g => c[p]: steps::ffn_post(vs[p], &m.ffn_ring[p][of.ring.clone()], &mut m.x[p][..]); }
    }
}

/// The state of a sequence at a position, to come back to: the last inputs of the short convolutions. The KV rows before
/// the position stay as they are.
struct State {
    pos: usize,
    rows: Vec<f32>,
}

/// What the calls of some steps took, by where they are written.
#[derive(Default)]
struct Times {
    steps: u32,
    calls: Vec<(&'static Location<'static>, [Time; 3])>,
}

/// What some calls at a place took: how long they waited for others when those before them at the place had ended, how
/// long they then ran, and how many they were.
#[derive(Clone, Copy, Default)]
struct Time {
    waited: Duration,
    ran: Duration,
    calls: u32,
}

impl Times {
    /// Adds a step's.
    fn add(&mut self, timings: &[Timing]) {
        self.steps += 1;
        // when the last call of each place had ended
        let mut last = [Duration::ZERO; 3];
        for t in timings {
            let i = self.calls.iter().position(|(at, _)| *at == t.at).unwrap_or_else(|| {
                self.calls.push((t.at, Default::default()));
                self.calls.len() - 1
            });
            let (of, last) = (&mut self.calls[i].1[t.place], &mut last[t.place]);
            let began = t.began.max(*last);
            of.waited += began - *last;
            of.ran += t.ended - began;
            of.calls += 1;
            *last = t.ended;
        }
    }

    /// Of each function, what the calls of it took a step, at each place.
    fn say(&self) -> String {
        let mut of: Vec<(&str, [Time; 3])> = vec![];
        for (at, times) in &self.calls {
            let name = called(at);
            match of.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sums)) => sums.iter_mut().zip(times).for_each(|(sum, time)| sum.add(time)),
                None => of.push((name, *times)),
            }
        }
        of.sort_by_key(|(_, [a, b, c])| std::cmp::Reverse((a.waited + a.ran).max(b.waited + b.ran).max(c.ran)));
        let mut all = [Time::default(); 3];
        let mut out = format!("{} steps; of each function of the graph's calls, the ms a step that they waited + ran, at each place:\n", self.steps);
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / f64::from(self.steps.max(1));
        let mut line = |name: &str, times: &[Time; 3]| {
            out += &format!("  {name:14}");
            for t in times.iter().take_while(|t| t.calls > 0 || times[2].calls > 0) {
                out += &format!("  {:8.3} + {:8.3} ({:6.2} us a call)", ms(t.waited), ms(t.ran), t.ran.as_secs_f64() * 1e6 / f64::from(t.calls.max(1)));
            }
            out += "\n";
        };
        for (name, times) in &of {
            line(name, times);
            all.iter_mut().zip(times).for_each(|(sum, time)| sum.add(time));
        }
        line("in all", &all);
        out
    }
}

impl Time {
    fn add(&mut self, t: &Time) {
        self.waited += t.waited;
        self.ran += t.ran;
        self.calls += t.calls;
    }
}

/// The function that the call of a graph calls which is written `at` a place of this file.
fn called(at: &Location) -> &'static str {
    let line = include_str!("graph_engine.rs").lines().nth(at.line() as usize - 1).unwrap_or_default();
    let call = line.get(at.column() as usize - 1..).unwrap_or_default();
    call.split('(').next().and_then(|call| call.rsplit(':').next()).unwrap_or_default()
}

/// The engine: a sequence of tokens, and the graph that a step of it is.
pub struct GraphEngine<'a, 'g, 'env> {
    g: &'a mut Graph<'g, 'env>,
    m: Mems<'g>,
    ck: Arc<Checkpoint>,
    ctl: &'env Ctl,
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
    threads: usize,
    share: Share,
    /// What the steps took, if they are timed.
    times: Option<Times>,
}

/// Makes the engine of the checkpoint at `path`, and gives what `f` does of it.
pub fn with<R>(path: &Path, opt: GraphOptions, f: impl FnOnce(&mut GraphEngine) -> R) -> Result<R> {
    let ck = Arc::new(Checkpoint::open(path)?);
    let hp = Hp::from_config(&ck.config)?;
    let d = Dims::of(&hp, opt.batch)?;
    opt.gpu.check(&hp, &d)?;
    let simd = Simd::detect().ok_or("the CPU engine needs AVX2, FMA and F16C")?;
    let err = |e: &dyn std::fmt::Display| e.to_string();
    // the cores of the two places, and their nodes
    let topo = Topology::detect();
    let cores: Vec<Vec<usize>> = match &topo.nodes[..] {
        [one] if one.len() > 1 => one.chunks(one.len().div_ceil(2)).map(<[usize]>::to_vec).collect(),
        [a, b, ..] => vec![a.clone(), b.clone()],
        _ => return Err("the graph engine needs two cores".into()),
    };
    let few = |list: &Vec<usize>| list[..opt.per_node.unwrap_or(list.len()).clamp(1, list.len())].to_vec();
    let mut cpus = [few(&cores[0]), few(&cores[1])];
    // the thread that drives the GPU is the other hyperthread of place 1's last core, or has that core to itself
    let driver = match opt.gpu.on {
        true => Some(cpus[1].last().and_then(|c| sibling(*c)).or_else(|| cpus[1].pop()).ok_or("no core to drive the GPU")?),
        false => None,
    };
    let nodes = if topo.nodes.len() > 1 { [0, 1] } else { [0, 0] };
    let threads = cpus[0].len().max(cpus[1].len());
    let spin = Duration::from_millis(5);
    let mut c0 = Cpu::on(&cpus[0]).map_err(|e| err(&e))?.spin(spin);
    let mut c1 = Cpu::on(&cpus[1]).map_err(|e| err(&e))?.spin(spin);
    // the memory: half of the weights, and what the calls reach
    let total = ck.total_bytes();
    let (weights, vectors) = ((total / 2 + total / 16).next_multiple_of(2 << 20) + (256 << 20), Mems::bytes(&hp, &d, threads, opt.n_ctx));
    check_room(topo.nodes.len().min(2), (total / 2 + vectors) * if nodes == [0, 0] { 2 } else { 1 })?;
    let new = |len: usize| -> Result<[PlaceMem; 2]> { Ok([PlaceMem::new(nodes[0], len)?, PlaceMem::new(nodes[1], len)?]) };
    let (weights, vectors) = (new(weights)?, new(vectors)?);
    let began = std::time::Instant::now();
    let loader = |p: usize, mem| Loader { ck: &ck, hp: &hp, d, mem, grid: Grid::on(&cpus[p]), p };
    let w: Vec<Weights> = std::thread::scope(|s| {
        // each place's threads copy its own
        let handles: Vec<_> = (0..2)
            .map(|p| {
                let (mem, loader) = (SendMem(&weights[p]), &loader);
                s.spawn(move || loader(p, { mem }.0).load())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect::<Result<_>>()
    })?;
    eprintln!("weights loaded in {:.1} s; {} MiB on each node, on huge pages", began.elapsed().as_secs_f64(), weights[0].used() >> 20);
    let share = opt.gpu;
    let mut card = match driver {
        Some(cpu) => {
            // this thread drives the GPU
            kernite_cpu::launch(Grid::on(&[cpu]), |_| ()).map_err(|e| err(&e))?;
            Some(Card::new([&loader(0, &weights[0]), &loader(1, &weights[1])], &share)?)
        }
        None => None,
    };
    let card = card.as_mut();
    let ctl = Ctl::default();
    let (hp_ref, w_ref, ctl_ref, n_ctx) = (&hp, &w, &ctl, opt.n_ctx);
    graph(|g| {
        let c = [g.cpu(&mut c0), g.cpu(&mut c1)];
        let here = [0, 1].map(|p| Here { p, grid: c[p].grid(), threads: cpus[p].len(), simd, hp: hp_ref, d, ctl: ctl_ref, w: &w_ref[p], share });
        let mut m = Mems::new(g, &vectors, hp_ref, &d, threads, n_ctx)?;
        match card {
            Some(card) => {
                let mut gpu0 = Gpu0::new(g, card, ctl_ref, share)?;
                write(g, &mut m, c, here, n_ctx, &mut gpu0);
            }
            None => {
                let mut none = NoGpu::new(g)?;
                write(g, &mut m, c, here, n_ctx, &mut none);
            }
        }
        let mut engine = GraphEngine {
            g,
            m,
            ck: ck.clone(),
            ctl: ctl_ref,
            hp: hp_ref.clone(),
            d,
            n_ctx,
            tokens: vec![],
            pos: 0,
            start: 0,
            logits: vec![],
            snap: None,
            ckpt: None,
            threads: cpus[0].len() + cpus[1].len(),
            share,
            times: std::env::var_os("IK_CPU_PROF").map(|_| Times::default()),
        };
        Ok(f(&mut engine))
    })
}

/// A place's memory, for the thread that fills it.
struct SendMem<'m>(&'m PlaceMem);
// SAFETY: the thread that is given it alone takes of it until it has ended
unsafe impl Send for SendMem<'_> {}

impl GraphEngine<'_, '_, '_> {
    /// The checkpoint's tokenizer.
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        self.ck.tokenizer()
    }

    pub fn checkpoint_ref(&self) -> &Checkpoint {
        &self.ck
    }

    /// Threads of the two places.
    pub fn threads(&self) -> usize {
        self.threads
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
        let emb = self.m.emb.host_mut(self.g);
        for (t, to) in toks.iter().zip(emb.chunks_exact_mut(n)) {
            if *t as usize >= self.hp.n_vocab {
                return Err(format!("token {t} is past the vocabulary of {}", self.hp.n_vocab));
            }
            for (o, b) in to.iter_mut().zip(e[*t as usize * n * 2..].chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        self.ctl.set(nt, self.pos, self.start, want);
        self.logits.clear();
        match &mut self.times {
            None => self.g.run().map_err(|e| e.to_string())?,
            Some(times) => times.add(&self.g.run_timed().map_err(|e| e.to_string())?),
        }
        let count = self.ctl.wanted().1;
        // the two places' rows, one after the other
        for t in 0..count {
            for p in 0..2 {
                let of = &self.m.logits[p].host(self.g)[t * self.d.vocab..];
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

    /// The rings' widths and memories: K's and V's convolutions, and those after the attention and the experts.
    fn rings(&self) -> [(usize, &[f32]); 6] {
        let (kw, h) = (self.d.kw, self.d.h);
        let m = &self.m;
        [
            (kw, m.kv_ring[0].host(self.g)),
            (kw, m.kv_ring[1].host(self.g)),
            (h, m.post_ring[0].host(self.g)),
            (h, m.post_ring[1].host(self.g)),
            (h, m.ffn_ring[0].host(self.g)),
            (h, m.ffn_ring[1].host(self.g)),
        ]
    }

    fn save(&self) -> State {
        let (cap, slots) = (self.d.cap, self.hp.n_slots());
        let mut rows = vec![];
        for (width, ring) in self.rings() {
            for slot in ring.chunks_exact(cap * width).take(slots) {
                for i in 0..3 {
                    let r = (self.start + i) % cap;
                    rows.extend_from_slice(&slot[r * width..(r + 1) * width]);
                }
            }
        }
        State { pos: self.pos, rows }
    }

    /// Back to the state `s` of the sequence, at its position, or to its beginning. The KV rows of later positions are not
    /// read again.
    fn load(&mut self, s: Option<&State>) {
        let (cap, kw, h) = (self.d.cap, self.d.kw, self.d.h);
        self.start = 0;
        self.pos = s.map_or(0, |s| s.pos);
        self.tokens.truncate(self.pos);
        let mut from = s.map_or(&[][..], |s| &s.rows);
        let g = &*self.g;
        let m = &mut self.m;
        for (width, ring) in [(kw, &mut m.kv_ring), (h, &mut m.post_ring), (h, &mut m.ffn_ring)] {
            for ring in ring {
                for slot in ring.host_mut(g).chunks_exact_mut(cap * width) {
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
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) {
        self.load(None);
        self.snap = None;
        self.ckpt = None;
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
        self.times.as_mut().map(|times| std::mem::take(times).say()).unwrap_or_default()
    }
}

impl Model for GraphEngine<'_, '_, '_> {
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
                    self.load(Some(&s));
                    s.pos
                }
                None => {
                    self.reset();
                    0
                }
            }
        };
        let logits = self.push(&prompt[reuse..], |pos| progress(pos, reuse))?;
        self.snap = Some(self.save());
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
        self.load(Some(&s));
        self.ckpt = None;
        let p = s.pos;
        self.snap = Some(s);
        Ok(p)
    }
    fn checkpoint(&mut self) -> Result<()> {
        self.ckpt = Some(self.save());
        Ok(())
    }
    fn back_to_checkpoint(&mut self) -> Result<()> {
        let c = self.ckpt.take().ok_or("no checkpoint")?;
        if c.pos > self.pos {
            return Err("the checkpoint is past the sequence's end".into());
        }
        self.load(Some(&c));
        Ok(())
    }
    fn reset(&mut self) -> Result<()> {
        GraphEngine::reset(self);
        Ok(())
    }
}
