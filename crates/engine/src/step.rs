//! A decode step as a graph of calls, kernite-graph's: the GPU's kernels, a call each, the copies between the GPU and
//! the host, and a call at each NUMA node for its part of the experts that the GPU's cache does not hold. The graph is
//! written once, for the visits of [`Hp::schedule`], and run for each token: what a run changes, the token and its
//! position, the calls read from the host's memory when they are made.
//!
//! The residual streams are rows of one buffer, `stack`: the blocks' streams, one after another, and the current one
//! after them, so that a mix reads the states as one run of rows. A visit that starts a block writes its output to the
//! row after its input's, which stays as the block's stream. A pass of the loop after the first copies the bank of the
//! pass before, its blocks after its first and its output, to `bank`, and starts again from the prelude's output.
//!
//! The caches of K and V hold a position's row before the rows of the positions before it, so that a token's keys are
//! one run of rows, or two where a sliding window's ring wraps: the row of position `p` is `cap - 1 - p % cap`.

use std::rc::Rc;
use std::sync::Arc;

use ik_cpu::{Experts, order};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda, Grid};
use kernite_graph::{Common, CpuPlace, Gpu, Graph, Mem, QueuePlace, Read};
use kernite_graph_engine::Near;

use crate::experts::{self, Bank, NONE};
use crate::shape::{CHUNK, EXPERT_ROWS, GATES, GROUP, HEAD, HEADS, KV, KV_HEADS, REL, STATES, T_MAX, USED};
use crate::weights::Weights;
use crate::{Result, text};

/// The GPU's kernels.
pub struct Kernels {
    pub vector: ik_gpu::vector::kernels::Kernels,
    pub attention: ik_gpu::attention::kernels::Kernels,
    pub dense: ik_gpu::dense::kernels::Kernels,
    pub experts: ik_gpu::experts::kernels::Kernels,
}

impl Kernels {
    pub fn load(cuda: &Cuda) -> Result<Kernels> {
        Ok(Kernels {
            vector: ik_gpu::vector::kernels::Kernels::load(cuda).map_err(text)?,
            attention: ik_gpu::attention::kernels::Kernels::load(cuda).map_err(text)?,
            dense: ik_gpu::dense::kernels::Kernels::load(cuda).map_err(text)?,
            experts: ik_gpu::experts::kernels::Kernels::load(cuda).map_err(text)?,
        })
    }
}

/// What the graph's calls are given beside its memory: the GPU's calls share what the GPU has, and the nodes' calls,
/// on threads of their own, what the host has.
pub struct Given {
    pub hp: Hp,
    pub cuda: Cuda,
    pub kernels: Rc<Kernels>,
    pub weights: Rc<Weights>,
    pub cached: Rc<Vec<experts::Cached>>,
    /// Each layer's experts at each node.
    pub at_nodes: Vec<Vec<Arc<Experts<Near<u8>>>>>,
    /// The embedding, BF16 `[vocab][n]`, which the host has.
    pub embed: Arc<Vec<u16>>,
    /// The rows of the caches of a full-attention layer: the longest sequence.
    pub ctx: usize,
}

/// A visit of a layer, as the step's bookkeeping of the streams has it.
#[derive(Clone, Copy, Debug)]
struct Visit {
    /// The slot of its caches, and its layer.
    il: usize,
    ip: usize,
    /// Whether it is of the loop's second or third pass.
    looped: bool,
    /// The row of `stack` of the current stream, and so the states of a mix, the rows up to it.
    x: usize,
    /// Whether it starts a block: its output goes to the row after.
    starts: bool,
    /// What it does first at the loop's start: keeps the stream as the prelude's, or starts a pass after the first,
    /// whose bank is `stack`'s rows `from..from + count`, and whose stream starts at row `to`.
    keep: bool,
    pass: Option<(usize, usize, usize)>,
    /// The states of the bank of its pass.
    bank: usize,
}

/// The visits of a step, and the rows of `stack` that it uses, and that of the output's stream.
fn visits(hp: &Hp) -> Result<(Vec<Visit>, usize, usize)> {
    let (mut x, mut prelude, mut bank, mut rows) = (0, 0, 0, 1);
    let mut out = vec![];
    for st in hp.schedule() {
        let (mut keep, mut pass) = (false, None);
        if st.ip == hp.loop_start {
            if st.pass == 0 {
                keep = true;
                prelude = x;
            } else {
                bank = x - prelude;
                pass = Some((prelude + 1, bank, prelude));
                x = prelude;
            }
        }
        let starts = st.ip.is_multiple_of(hp.block_size);
        out.push(Visit { il: st.il, ip: st.ip, looped: st.pass > 0, x, starts, keep, pass, bank });
        if starts {
            x += 1;
        }
        rows = rows.max(x + 1);
        if x + 1 > STATES || bank > STATES {
            return Err(format!("a mix of {} states; the kernels mix {STATES} at most", (x + 1).max(bank)));
        }
    }
    Ok((out, rows, x))
}

/// A grid of the GPU's.
fn grid(blocks: [usize; 3], threads: [usize; 3]) -> Grid {
    Grid { blocks: blocks.map(|b| b as u32), threads: threads.map(|t| t as u32), shared: 0 }
}

/// A grid of a thread for each of `n` elements, in blocks of 256.
fn each(n: usize) -> Grid {
    grid([n.div_ceil(256), 1, 1], [256, 1, 1])
}

/// The grid of a dense product of `rows`: a warp for each 32, 4 to a block.
fn rows_grid(rows: usize) -> Grid {
    grid([1, rows.div_ceil(4 * 32), 1], [32, 4, 1])
}

/// The rows of the caches of a slot: a full-attention layer's hold the longest sequence, and a sliding-window layer's
/// its window and a branch's tokens after it.
fn cap(hp: &Hp, swa: bool, ctx: usize) -> usize {
    if swa { hp.n_swa + T_MAX } else { ctx }
}

/// What the engine saves of a sequence, to come back to: at the end of a prompt the rings of the convolutions and the
/// sliding windows' rows, at a checkpoint the rings alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    Prompt,
    Checkpoint,
}

/// Writes to graph `g` a copy at `gpu`, by `cuda`, of part `from` of memory `a` to part `to` of `b`.
macro_rules! copy {
    ($g:expr, $gpu:expr, $cuda:expr, $a:expr, $from:expr, $b:expr, $to:expr) => {{
        let c = $cuda.clone();
        $gpu.call($g, ($a.part($from), $b.part_mut($to)), move |(f, mut t)| -> Done { Ok(c.copy(&mut t, &f)?) });
    }};
}

/// The step's memory: the GPU's buffers, and what the host has.
pub struct Memory {
    stack: Mem<Buffer<f32>>,
    prelude: Mem<Buffer<f32>>,
    bank: Mem<Buffer<f32>>,
    /// The mixes of the attention's inputs, `[3][n]`; the inputs after their controllers, `[4][n]`, the experts' last;
    /// a controller's normed pair, `[2n]`, and its gates; the messages of the pass before, `[4][n]`.
    ins: Mem<Buffer<f32>>,
    ctl: Mem<Buffer<f32>>,
    both: Mem<Buffer<f32>>,
    gates: Mem<Buffer<f32>>,
    msgs: Mem<Buffer<f32>>,
    /// The q, k and v inputs normed, `[3][n]`, and their projections.
    normed: Mem<Buffer<f32>>,
    qproj: Mem<Buffer<f32>>,
    kproj: Mem<Buffer<f32>>,
    vproj: Mem<Buffer<f32>>,
    /// What a full-attention layer's clips are times, of each token, which the host writes before a run, and a sliding
    /// window's, 1s.
    taus: Mem<Buffer<f32>>,
    ones: Mem<Buffer<f32>>,
    /// The queries and relative states clipped, the relative biases `[extent][24]`, the partials of each query head of
    /// a kv head and their most scores and sums, `[chunks][8][128]` each, and the attention's output.
    q: Mem<Buffer<f32>>,
    r: Mem<Buffer<f32>>,
    bias: Mem<Buffer<f32>>,
    acc: [Mem<Buffer<f32>>; GROUP],
    ml: Mem<Buffer<f32>>,
    att: Mem<Buffer<f32>>,
    a: Mem<Buffer<f32>>,
    /// The experts' input, mixed and normed, the router's logits, the experts and their weights, the activations of
    /// the cache's experts, `[8][nff]`, and their outputs, `[8][n]`.
    ffn: Mem<Buffer<f32>>,
    xn: Mem<Buffer<f32>>,
    logits_r: Mem<Buffer<f32>>,
    ids: Mem<Buffer<u32>>,
    wts: Mem<Buffer<f32>>,
    act: Mem<Buffer<f32>>,
    y: Mem<Buffer<f32>>,
    /// The output's mix, normed, and the logits.
    out: Mem<Buffer<f32>>,
    onorm: Mem<Buffer<f32>>,
    logits: Mem<Buffer<f32>>,
    /// The caches of K and V of each slot, one after the other, and their offsets; the rings of the short convolutions
    /// of K and V, `[slots][2][1024][4]`, and of the attention's output and the experts', `[slots][2][n][4]`.
    cache: Mem<Buffer<u16>>,
    at: Vec<usize>,
    /// The rows of each slot's caches, and the slots of a sliding window.
    caps: Vec<usize>,
    swa: Vec<usize>,
    rings_kv: Mem<Buffer<f32>>,
    rings_n: Mem<Buffer<f32>>,
    /// The token and its position, and whether its logits are wanted, which the host writes before a run.
    pub token: Mem<[u32]>,
    pub pos: Mem<[u32]>,
    pub want: Mem<[u32]>,
    /// What is saved of the sequence, as [`Saved`] numbers them: the rings, and the sliding windows' rows at the end of
    /// the prompt, `[slots of a window][2][window][1024]`.
    saved_kv: [Mem<Common<f32>>; 2],
    saved_n: [Mem<Common<f32>>; 2],
    windows: Mem<Common<u16>>,
    /// The token's embedding, which a node's thread writes; what the nodes are given of the experts' input, the
    /// experts and their weights, and the parts that they give, `[nodes][n]`; and the logits, `[vocab]`.
    embedded: Mem<Common<f32>>,
    xn_host: Mem<Common<f32>>,
    ids_host: Mem<Common<u32>>,
    wts_host: Mem<Common<f32>>,
    parts: Mem<Common<f32>>,
    pub logits_host: Mem<Common<f32>>,
}

impl Memory {
    /// The step's memory, in `g`, for a model of `hp` and `w`, sequences of `ctx` tokens at most, and `nodes` nodes.
    pub fn new(g: &mut Graph<'static>, hp: &Hp, cuda: &Cuda, w: &Weights, ctx: usize, nodes: usize) -> Result<Memory> {
        let (n, nff, nh) = (hp.n_embd, hp.n_ff_exp, HEADS * HEAD);
        let (_, rows, _) = visits(hp)?;
        let buffer = |g: &mut Graph<'static>, len: usize| -> Result<Mem<Buffer<f32>>> {
            g.memory(Box::new(cuda.alloc::<f32>(len.max(1)).map_err(text)?)).map_err(text)
        };
        let common = |g: &mut Graph<'static>, len: usize| -> Result<Mem<Common<f32>>> {
            g.memory(Box::new(Common::new(Some(cuda), len).map_err(text)?)).map_err(text)
        };
        let slots = hp.n_slots();
        let swa_of = |il: usize| {
            let st = hp.schedule().into_iter().find(|st| st.il == il);
            st.is_none_or(|st| hp.is_swa[st.ip])
        };
        let (mut at, mut caps, mut swa) = (vec![], vec![], vec![]);
        let mut cache_len = 0;
        let mut chunks = 1;
        for il in 0..slots {
            let cap = cap(hp, swa_of(il), ctx);
            at.push(cache_len);
            caps.push(cap);
            if swa_of(il) {
                swa.push(il);
            }
            cache_len += 2 * cap * KV;
            chunks = chunks.max(cap.div_ceil(CHUNK) + 1);
        }
        let windows = Common::<u16>::new(Some(cuda), (swa.len() * 2 * hp.n_swa * KV).max(1)).map_err(text)?;
        let extent = w.layers.iter().map(|l| l.extent).max().unwrap_or(1);
        let qrows = w.layers.first().map_or(1, |l| l.q.rows);
        let kvrows = w.layers.iter().map(|l| l.k.rows.max(l.v.rows)).max().unwrap_or(KV);
        Ok(Memory {
            stack: buffer(g, rows * n)?,
            prelude: buffer(g, n)?,
            bank: buffer(g, rows * n)?,
            ins: buffer(g, 3 * n)?,
            ctl: buffer(g, 4 * n)?,
            both: buffer(g, 2 * n)?,
            gates: buffer(g, GATES)?,
            msgs: buffer(g, 4 * n)?,
            normed: buffer(g, 3 * n)?,
            qproj: buffer(g, qrows)?,
            kproj: buffer(g, kvrows)?,
            vproj: buffer(g, kvrows)?,
            taus: buffer(g, 1)?,
            ones: g.memory(Box::new(cuda.upload(&[1.0f32]).map_err(text)?)).map_err(text)?,
            q: buffer(g, nh)?,
            r: buffer(g, HEADS * REL)?,
            bias: buffer(g, extent * HEADS)?,
            acc: [buffer(g, chunks * KV)?, buffer(g, chunks * KV)?, buffer(g, chunks * KV)?],
            ml: buffer(g, chunks * KV)?,
            att: buffer(g, nh)?,
            a: buffer(g, n)?,
            ffn: buffer(g, n)?,
            xn: buffer(g, n)?,
            logits_r: buffer(g, hp.n_expert)?,
            ids: g.memory(Box::new(cuda.alloc::<u32>(USED).map_err(text)?)).map_err(text)?,
            wts: buffer(g, USED)?,
            act: buffer(g, USED * nff)?,
            y: buffer(g, USED * n)?,
            out: buffer(g, n)?,
            onorm: buffer(g, n)?,
            logits: buffer(g, hp.n_vocab_padded)?,
            cache: g.memory(Box::new(cuda.alloc::<u16>(cache_len).map_err(text)?)).map_err(text)?,
            at,
            caps,
            swa,
            rings_kv: buffer(g, slots * 2 * KV * 4)?,
            rings_n: buffer(g, slots * 2 * n * 4)?,
            token: g.memory(vec![0u32]).map_err(text)?,
            pos: g.memory(vec![0u32]).map_err(text)?,
            want: g.memory(vec![1u32]).map_err(text)?,
            saved_kv: [common(g, slots * 2 * KV * 4)?, common(g, slots * 2 * KV * 4)?],
            saved_n: [common(g, slots * 2 * n * 4)?, common(g, slots * 2 * n * 4)?],
            windows: g.memory(Box::new(windows)).map_err(text)?,
            embedded: common(g, n)?,
            xn_host: common(g, n)?,
            ids_host: g.memory(Box::new(Common::<u32>::new(Some(cuda), USED).map_err(text)?)).map_err(text)?,
            wts_host: common(g, USED)?,
            parts: common(g, nodes * n)?,
            logits_host: common(g, hp.n_vocab_padded)?,
        })
    }
}

/// What a call gives the graph.
type Done = std::result::Result<(), kernite_graph::AnyError>;

/// The message that each controller takes, of the q, k and v inputs and the experts', by its row of the messages.
const MSG: [usize; 4] = [0, 2, 3, 1];

/// Where an input of the attention is: the current stream, a mix of the streams, or a controller's output.
#[derive(Clone, Copy)]
enum Input {
    Stack(usize),
    Ins(usize),
    Ctl(usize),
}

/// Where a controller's input is: the current stream, a mix of the streams, or the experts' input.
#[derive(Clone, Copy)]
enum Cur {
    Stack(usize),
    Ins(usize),
    Ffn,
}

/// The part of `n` floats that `at` is.
fn cur<'a>(
    stack: &'a Mem<Buffer<f32>>,
    ins: &'a Mem<Buffer<f32>>,
    ffn: &'a Mem<Buffer<f32>>,
    n: usize,
    at: Cur,
) -> Read<'a, Buffer<f32>> {
    match at {
        Cur::Stack(row) => stack.part(row * n..(row + 1) * n),
        Cur::Ins(row) => ins.part(row * n..(row + 1) * n),
        Cur::Ffn => ffn.part(..),
    }
}

/// The part of `n` floats that `input` is.
fn input<'a>(
    stack: &'a Mem<Buffer<f32>>,
    ins: &'a Mem<Buffer<f32>>,
    ctl: &'a Mem<Buffer<f32>>,
    n: usize,
    at: Input,
) -> Read<'a, Buffer<f32>> {
    match at {
        Input::Stack(row) => stack.part(row * n..(row + 1) * n),
        Input::Ins(row) => ins.part(row * n..(row + 1) * n),
        Input::Ctl(row) => ctl.part(row * n..(row + 1) * n),
    }
}

/// `mix::<s>`, of `s` states, 1 to 6.
#[allow(clippy::too_many_arguments)]
fn mix(
    k: &Kernels,
    s: usize,
    stack: &impl kernite_cuda::Memory<f32>,
    q: &impl kernite_cuda::Memory<f32>,
    out: &mut impl kernite_cuda::MemoryMut<f32>,
    n: usize,
    queries: usize,
) -> Done {
    let (g, n, t, qs) = (grid([1, queries, 1], [256, 1, 1]), n as u32, 1, queries as u32);
    let v = &k.vector;
    match s {
        1 => v.mix::<1>(g, stack, q, out, n, t, qs)?,
        2 => v.mix::<2>(g, stack, q, out, n, t, qs)?,
        3 => v.mix::<3>(g, stack, q, out, n, t, qs)?,
        4 => v.mix::<4>(g, stack, q, out, n, t, qs)?,
        5 => v.mix::<5>(g, stack, q, out, n, t, qs)?,
        6 => v.mix::<6>(g, stack, q, out, n, t, qs)?,
        _ => return Err(format!("a mix of {s} states").into()),
    }
    Ok(())
}

/// The keys of a token at position `pos` of a cache of `cap` rows and a window of `window`: the launches of the
/// partials, each its first row, count, distance and first chunk; and the chunks of all.
fn keys(pos: usize, cap: usize, window: usize) -> ([(usize, usize, usize, usize); 2], usize) {
    let total = (pos + 1).min(window).min(cap);
    let row = cap - 1 - pos % cap;
    let first = total.min(cap - row);
    let chunks = first.div_ceil(CHUNK);
    let second = (0, total - first, first, chunks);
    ([(row, first, 0, 0), second], chunks + second.1.div_ceil(CHUNK))
}

impl Memory {
    /// Writes the calls of a step to `g`: the GPU's at `gpu`, and each node's at its place, of the threads given.
    pub fn write(
        &mut self,
        g: &mut Graph<'static>,
        given: &Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
    ) -> Result<()> {
        let m = self;
        let hp = &given.hp;
        let (n, eps) = (hp.n_embd, hp.eps);
        let n32 = n as u32;
        let (visits, _, last) = visits(hp)?;
        // The embedding of the token, at node 0.
        let (embed, cpu0) = (given.embed.clone(), cpus.first().ok_or("an engine of no node")?.0);
        cpu0.call(g, (m.token.part(..), m.embedded.part_mut(..)), move |(token, x)| -> Done {
            let row = token.first().map_or(0, |&t| t as usize);
            let row = embed.get(row * n..(row + 1) * n).ok_or_else(|| format!("token {row} is past the embedding"))?;
            x.iter_mut().zip(row).for_each(|(x, &b)| *x = f32::from_bits(u32::from(b) << 16));
            Ok(())
        });
        // A sequence starts with its rings at 0.
        let zeros = (vec![0.0f32; m.rings_kv.len()], vec![0.0f32; m.rings_n.len()]);
        gpu.call(
            g,
            (m.pos.part(..), m.rings_kv.part_mut(..), m.rings_n.part_mut(..)),
            move |(pos, mut kv, mut rn)| -> Done {
                if pos.first() == Some(&0) {
                    kv.write(&zeros.0)?;
                    rn.write(&zeros.1)?;
                }
                Ok(())
            },
        );
        // The clips' factor of the token's position.
        let h = hp.clone();
        gpu.call(g, (m.pos.part(..), m.taus.part_mut(..)), move |(pos, mut taus)| -> Done {
            Ok(taus.write(&[h.tau(pos.first().map_or(0, |&p| p as usize))])?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (m.embedded.part(..), m.stack.part_mut(..n)), move |(x, mut y)| -> Done {
            Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, &w.tok_norm, &mut y, n32, 1, eps)?)
        });
        for v in visits {
            let l = &given.weights.layers[v.ip];
            let swa = l.swa;
            let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
            let cuda = given.cuda.clone();
            if v.keep {
                gpu.call(
                    g,
                    (m.stack.part(v.x * n..(v.x + 1) * n), m.prelude.part_mut(..)),
                    move |(from, mut to)| -> Done { Ok(cuda.copy(&mut to, &from)?) },
                );
            }
            if let Some((from, count, to)) = v.pass {
                let c = given.cuda.clone();
                gpu.call(
                    g,
                    (m.stack.part(from * n..(from + count) * n), m.bank.part_mut(..count * n)),
                    move |(f, mut t)| -> Done { Ok(c.copy(&mut t, &f)?) },
                );
                let c = given.cuda.clone();
                gpu.call(g, (m.prelude.part(..), m.stack.part_mut(to * n..(to + 1) * n)), move |(f, mut t)| -> Done {
                    Ok(c.copy(&mut t, &f)?)
                });
            }
            let ip = v.ip;
            // The messages of the pass before.
            if lp {
                let (k, w, s) = (given.kernels.clone(), given.weights.clone(), v.bank);
                gpu.call(g, (m.bank.part(..s * n), m.msgs.part_mut(..)), move |(bank, mut msgs)| -> Done {
                    let msg_q = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.1;
                    mix(&k, s, &bank, msg_q, &mut msgs, n, 4)
                });
            }
            // The attention's inputs.
            let mut inputs = [Input::Stack(v.x); 3];
            if let Some((_, queries)) = &l.attn_q {
                let (k, w, s, queries) = (given.kernels.clone(), given.weights.clone(), v.x + 1, *queries);
                gpu.call(g, (m.stack.part(..s * n), m.ins.part_mut(..queries * n)), move |(stack, mut ins)| -> Done {
                    let aq = &w.layers[ip].attn_q.as_ref().ok_or("no queries")?.0;
                    mix(&k, s, &stack, aq, &mut ins, n, queries)
                });
                inputs = [0, 1, 2].map(|j| Input::Ins(j.min(queries - 1)));
            }
            if lp {
                for c in 0..3 {
                    let cur = match inputs[if swa { 0 } else { c }] {
                        Input::Ins(row) => Cur::Ins(row),
                        _ => Cur::Stack(v.x),
                    };
                    m.control(g, given, gpu, ip, c, cur);
                }
                inputs = [0, 1, 2].map(Input::Ctl);
            }
            let nin = if swa && !lp { 1 } else { 3 };
            for j in 0..nin {
                let (k, w) = (given.kernels.clone(), given.weights.clone());
                let src = input(&m.stack, &m.ins, &m.ctl, n, inputs[j]);
                gpu.call(g, (src, m.normed.part_mut(j * n..(j + 1) * n)), move |(x, mut y)| -> Done {
                    let norm = &w.layers[ip].in_norms[if swa { 0 } else { j }];
                    Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, norm, &mut y, n32, 1, eps)?)
                });
            }
            // The projections of the q, k and v inputs.
            let projections = [(0, l.q.rows), (1.min(nin - 1), l.k.rows), (2.min(nin - 1), l.v.rows)];
            for (which, (j, rows)) in projections.into_iter().enumerate() {
                let (k, w) = (given.kernels.clone(), given.weights.clone());
                let x = m.normed.part(j * n..(j + 1) * n);
                let y = match which {
                    0 => m.qproj.part_mut(..rows),
                    1 => m.kproj.part_mut(..rows),
                    _ => m.vproj.part_mut(..rows),
                };
                gpu.call(g, (x, y), move |(x, mut y)| -> Done {
                    let l = &w.layers[ip];
                    let d = [&l.q, &l.k, &l.v][which];
                    Ok(k.dense.gemv(rows_grid(d.rows), &d.w, &x, &mut y, d.rows as u32, (d.k / 8) as u32)?)
                });
            }
            m.attention(g, given, gpu, v)?;
            m.experts(g, given, gpu, cpus, v)?;
        }
        // The output: the mix of the streams by its query, normed, the unembedding and the soft cap.
        let (k, w, s) = (given.kernels.clone(), given.weights.clone(), last + 1);
        gpu.call(g, (m.stack.part(..s * n), m.out.part_mut(..)), move |(stack, mut out)| -> Done {
            mix(&k, s, &stack, &w.out_q, &mut out, n, 1)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (m.out.part(..), m.onorm.part_mut(..)), move |(x, mut y)| -> Done {
            Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, &w.out_norm, &mut y, n32, 1, eps)?)
        });
        // A step of a prompt but its last makes no logits.
        let (k, w, cap) = (given.kernels.clone(), given.weights.clone(), hp.softcap);
        gpu.call(g, (m.want.part(..), m.onorm.part(..), m.logits.part_mut(..)), move |(want, x, mut y)| -> Done {
            if want.first() == Some(&0) {
                return Ok(());
            }
            let u = &w.unembed;
            k.dense.gemv(rows_grid(u.rows), &u.w, &x, &mut y, u.rows as u32, (u.k / 8) as u32)?;
            Ok(k.vector.softcap(each(u.rows), &mut y, u.rows as u32, cap)?)
        });
        let c = given.cuda.clone();
        let access = (m.want.part(..), m.logits.part(..), m.logits_host.part_mut(..));
        gpu.call(g, access, move |(want, from, mut to)| -> Done {
            if want.first() == Some(&0) {
                return Ok(());
            }
            Ok(c.copy(&mut to, &from)?)
        });
        Ok(())
    }

    /// The attention of a visit: K and V of the token into its slot's caches, the queries and relative states clipped,
    /// the relative biases, the partials and their merge, and the output's projection and convolution onto the stream.
    fn attention(&mut self, g: &mut Graph<'static>, given: &Given, gpu: QueuePlace<Gpu>, v: Visit) -> Result<()> {
        let m = self;
        let hp = &given.hp;
        let (n, eps, ip, il) = (hp.n_embd, hp.eps, v.ip, v.il);
        let n32 = n as u32;
        let l = &given.weights.layers[ip];
        let swa = l.swa;
        let cap = cap(hp, swa, given.ctx);
        let window = if swa { hp.n_swa } else { usize::MAX };
        let (qk_clip, rel_clip) = (hp.qk_clip, hp.rel_clip);
        let row = move |pos: &[u32]| (cap - 1 - pos.first().map_or(0, |&p| p as usize) % cap) as u32;
        // K and V into the caches.
        let cscale = 1.0 / (((if swa { 1 } else { 2 }) * hp.n_conv + 1) as f32).sqrt();
        let slot = m.at[il];
        for (values, proj) in [(0u32, &m.kproj), (1, &m.vproj)] {
            let (k, w) = (given.kernels.clone(), given.weights.clone());
            let ring = (2 * il + values as usize) * KV * 4;
            let cache = slot + values as usize * cap * KV;
            let taps = if values == 0 { l.k.parts.get(1) } else { l.v.parts.get(1) };
            let access = (
                (m.pos.part(..), proj.part(..KV), proj.part(taps.cloned().unwrap_or(0..0))),
                (m.rings_kv.part_mut(ring..ring + KV * 4), m.cache.part_mut(cache..cache + cap * KV)),
            );
            let has_taps = taps.is_some();
            gpu.call(g, access, move |((pos, head, taps), (mut ring, mut cache))| -> Done {
                let l = &w.layers[ip];
                let conv = if values == 0 { &l.k_conv } else { &l.v_conv };
                let (row, g, clip) = (row(pos), grid([KV_HEADS, 1, 1], [HEAD, 1, 1]), qk_clip);
                match has_taps {
                    true => k
                        .vector
                        .kv_prep(g, &head, &taps, conv, &mut ring, &mut cache, row, cscale, clip, eps, values)?,
                    false => k
                        .vector
                        .kv_prep(g, &head, &w.no_taps, conv, &mut ring, &mut cache, row, cscale, clip, eps, values)?,
                }
                Ok(())
            });
        }
        // The queries and the relative states, clipped, and the relative biases.
        let (qp, gp, rp, sp) = (l.q.parts[0].clone(), l.q.parts[1].clone(), l.q.parts[2].clone(), l.q.parts[3].clone());
        let post = || if swa { m.ones.part(..) } else { m.taus.part(..) };
        let (k, w, qrows) = (given.kernels.clone(), given.weights.clone(), l.q.rows as u32);
        gpu.call(g, (post(), m.qproj.part(qp), m.q.part_mut(..)), move |(post, x, mut y)| -> Done {
            let g = grid([HEADS, 1, 1], [HEAD, 1, 1]);
            Ok(k.vector.clip_q(g, &x, &w.layers[ip].q_clip, &post, &mut y, HEADS as u32, 1, qrows, qk_clip)?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (post(), m.qproj.part(rp), m.r.part_mut(..)), move |(post, x, mut y)| -> Done {
            let (rels, clip) = ((HEADS * REL) as u32, &w.layers[ip].rel_clip);
            Ok(k.vector.clip_r(each(HEADS * REL), &x, clip, &post, &mut y, rels, 1, qrows, rel_clip)?)
        });
        let (k, w, extent) = (given.kernels.clone(), given.weights.clone(), l.extent);
        gpu.call(g, (m.r.part(..), m.bias.part_mut(..extent * HEADS)), move |(r, mut bias)| -> Done {
            let g = grid([extent.div_ceil(128), HEADS, 1], [128, 1, 1]);
            Ok(k.attention.rel_bias(g, &r, &w.layers[ip].rel_proj, &mut bias, extent as u32)?)
        });
        // The partials of the token's keys, and their merge, gated.
        let k = given.kernels.clone();
        let scale = 1.0 / (HEAD as f32).sqrt();
        let kc = m.cache.part(slot..slot + cap * KV);
        let vc = m.cache.part(slot + cap * KV..slot + 2 * cap * KV);
        let [a0, a1, a2] = &mut m.acc;
        let access = (
            (m.pos.part(..), kc, vc, m.q.part(..), m.bias.part(..extent * HEADS), m.qproj.part(sp)),
            (a0.part_mut(..), a1.part_mut(..), a2.part_mut(..), m.ml.part_mut(..)),
        );
        gpu.call(g, access, move |((pos, kc, vc, q, bias, sink), (mut a0, mut a1, mut a2, mut ml))| -> Done {
            let (launches, _) = keys(pos.first().map_or(0, |&p| p as usize), cap, window);
            for (row0, count, dist, chunk0) in launches {
                if count == 0 {
                    continue;
                }
                let g = grid([KV_HEADS, count.div_ceil(CHUNK), 1], [128, 1, 1]);
                let at = [row0, count, dist, extent, chunk0].map(|x| x as u32);
                let quads = (KV / 8) as u32;
                let (kc, vc) = (&kc, &vc);
                k.attention.partials(
                    g, kc, vc, &q, &bias, &sink, &mut a0, &mut a1, &mut a2, &mut ml, quads, at[0], at[1], at[2], at[3],
                    at[4], scale,
                )?;
            }
            Ok(())
        });
        let k = given.kernels.clone();
        let [a0, a1, a2] = &m.acc;
        let access = (
            (m.pos.part(..), a0.part(..), a1.part(..), a2.part(..)),
            (m.ml.part(..), m.qproj.part(gp), m.att.part_mut(..)),
        );
        gpu.call(g, access, move |((pos, a0, a1, a2), (ml, gate, mut att))| -> Done {
            let (_, chunks) = keys(pos.first().map_or(0, |&p| p as usize), cap, window);
            let g = grid([KV_HEADS, GROUP, 1], [16, 1, HEAD / 16]);
            Ok(k.attention.reduce(g, &a0, &a1, &a2, &ml, &gate, &mut att, chunks as u32)?)
        });
        // The output's projection, and its convolution onto the stream: a visit that starts a block writes it to the
        // row after its input's.
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (m.att.part(..), m.a.part_mut(..)), move |(x, mut y)| -> Done {
            let d = &w.layers[ip].wo;
            Ok(k.dense.gemv(rows_grid(d.rows), &d.w, &x, &mut y, d.rows as u32, (d.k / 8) as u32)?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let (to, add) = if v.starts { (v.x + 1, 0) } else { (v.x, 1) };
        let ring = 2 * il * n * 4;
        let access = (m.a.part(..), m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(to * n..(to + 1) * n));
        gpu.call(g, access, move |(a, mut ring, mut x)| -> Done {
            Ok(k.vector.conv_res(each(n), &a, &w.layers[ip].post_conv, &mut ring, &mut x, n32, pscale, add)?)
        });
        Ok(())
    }

    /// The experts of a visit: their input, mixed, controlled and normed; the router; the cache's experts on the GPU,
    /// and each node's part of the others; and their sum, convolved, onto the stream.
    fn experts(
        &mut self,
        g: &mut Graph<'static>,
        given: &Given,
        gpu: QueuePlace<Gpu>,
        cpus: &[(CpuPlace, usize)],
        v: Visit,
    ) -> Result<()> {
        let m = self;
        let hp = &given.hp;
        let (n, nff, eps, ip, il) = (hp.n_embd, hp.n_ff_exp, hp.eps, v.ip, v.il);
        let n32 = n as u32;
        let l = &given.weights.layers[ip];
        let lp = l.controllers.as_ref().filter(|_| v.looped).is_some();
        let x = if v.starts { v.x + 1 } else { v.x };
        let (k, w, s) = (given.kernels.clone(), given.weights.clone(), x + 1);
        gpu.call(g, (m.stack.part(..s * n), m.ffn.part_mut(..)), move |(stack, mut out)| -> Done {
            mix(&k, s, &stack, &w.layers[ip].ffn_q, &mut out, n, 1)
        });
        let src = if lp {
            m.control(g, given, gpu, ip, 3, Cur::Ffn);
            m.ctl.part(3 * n..)
        } else {
            m.ffn.part(..)
        };
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (src, m.xn.part_mut(..)), move |(x, mut y)| -> Done {
            Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, &w.layers[ip].ffn_norm, &mut y, n32, 1, eps)?)
        });
        let (k, w, scale) = (given.kernels.clone(), given.weights.clone(), hp.w_scale);
        let access = (m.xn.part(..), m.logits_r.part_mut(..), m.ids.part_mut(..), m.wts.part_mut(..));
        gpu.call(g, access, move |(x, mut logits, mut ids, mut wts)| -> Done {
            let (l, g) = (&w.layers[ip], grid([1, 1, 1], [128, 1, 1]));
            k.dense.gemv(
                rows_grid(l.router.rows),
                &l.router.w,
                &x,
                &mut logits,
                l.router.rows as u32,
                (l.router.k / 8) as u32,
            )?;
            Ok(k.experts.route(g, &logits, &l.router_bias, &mut ids, &mut wts, 1, scale)?)
        });
        // What the nodes are given.
        let c = given.cuda.clone();
        let access = (m.xn.part(..), m.ids.part(..), m.wts.part(..));
        let host = (m.xn_host.part_mut(..), m.ids_host.part_mut(..), m.wts_host.part_mut(..));
        gpu.call(g, (access, host), move |((xn, ids, wts), (mut xh, mut ih, mut wh))| -> Done {
            c.copy(&mut xh, &xn)?;
            c.copy(&mut ih, &ids)?;
            Ok(c.copy(&mut wh, &wts)?)
        });
        // The cache's experts.
        let (beta, lb) = (hp.situ_beta, hp.situ_lb);
        let slots = given.cached[ip].slots;
        if slots > 0 {
            let (k, e) = (given.kernels.clone(), given.cached.clone());
            gpu.call(g, (m.ids.part(..), m.xn.part(..), m.act.part_mut(..)), move |(ids, x, mut act)| -> Done {
                let c = &e[ip];
                let (rows, blocks) = (2 * nff, 2 * nff / EXPERT_ROWS);
                let g = grid([1, 1, USED * blocks], [4, 8, EXPERT_ROWS / 32]);
                let [rows, k32, slots, blocks, outs] = [rows, n / 32, c.slots, blocks, nff].map(|x| x as u32);
                match &c.gate_up {
                    Bank::Nvfp4(codes, scales) => k.experts.nvfp4::<1>(
                        g,
                        codes,
                        scales,
                        &c.factors[0],
                        &ids,
                        &c.table,
                        &x,
                        &mut act,
                        rows,
                        k32,
                        slots,
                        0,
                        blocks,
                        outs,
                        beta,
                        lb,
                    )?,
                    Bank::Mxfp8(codes, scales) => k.experts.mxfp8::<1>(
                        g, codes, scales, &ids, &c.table, &x, &mut act, rows, k32, slots, 0, blocks, outs, beta, lb,
                    )?,
                }
                Ok(())
            });
            let (k, e) = (given.kernels.clone(), given.cached.clone());
            gpu.call(g, (m.ids.part(..), m.act.part(..), m.y.part_mut(..)), move |(ids, act, mut y)| -> Done {
                let c = &e[ip];
                let blocks = n / EXPERT_ROWS;
                let g = grid([1, 1, USED * blocks], [4, 8, EXPERT_ROWS / 32]);
                let [rows, k32, slots, blocks, outs] = [n, nff / 32, c.slots, blocks, n].map(|x| x as u32);
                match &c.down {
                    Bank::Nvfp4(codes, scales) => k.experts.nvfp4::<0>(
                        g,
                        codes,
                        scales,
                        &c.factors[1],
                        &ids,
                        &c.table,
                        &act,
                        &mut y,
                        rows,
                        k32,
                        slots,
                        k32,
                        blocks,
                        outs,
                        beta,
                        lb,
                    )?,
                    Bank::Mxfp8(codes, scales) => k.experts.mxfp8::<0>(
                        g, codes, scales, &ids, &c.table, &act, &mut y, rows, k32, slots, k32, blocks, outs, beta, lb,
                    )?,
                }
                Ok(())
            });
        }
        // Each node's part of the others.
        for (p, &(place, threads)) in cpus.iter().enumerate() {
            let (node, held) = (given.at_nodes[ip][p].clone(), given.cached[ip].held.clone());
            let (mut ordered, mut act) = (vec![0.0; n], vec![0.0; USED * node.pairs().len()]);
            let access =
                (m.xn_host.part(..), m.ids_host.part(..), m.wts_host.part(..), m.parts.part_mut(p * n..(p + 1) * n));
            place.call(g, access, move |(xn, ids, wts, out)| -> Done {
                order(&[xn], &mut ordered);
                let mut misses = [(0, 0.0); USED];
                let mut count = 0;
                for (&id, &wt) in ids.iter().zip(wts) {
                    if held.get(id as usize).is_some_and(|&slot| slot == NONE) && count < USED {
                        misses[count] = (id as usize, wt);
                        count += 1;
                    }
                }
                Ok(node.step(place.grid(1, threads), &ordered, &misses[..count], &mut act, out)?)
            });
        }
        // Their sum, convolved, onto the stream.
        let (k, w, e, nodes) = (given.kernels.clone(), given.weights.clone(), given.cached.clone(), cpus.len());
        let pscale = 1.0 / ((hp.n_conv + 1) as f32).sqrt();
        let ring = (2 * il + 1) * n * 4;
        let access = (
            (m.y.part(..), m.wts.part(..), m.ids.part(..), m.parts.part(..)),
            (m.rings_n.part_mut(ring..ring + n * 4), m.stack.part_mut(x * n..(x + 1) * n)),
        );
        gpu.call(g, access, move |((y, wts, ids, parts), (mut ring, mut x))| -> Done {
            let (c, conv) = (&e[ip], &w.layers[ip].ffn_conv);
            let (g, slots) = (each(n), c.slots as u32);
            let ex = &k.experts;
            match nodes {
                1 => {
                    ex.moe_res::<1>(g, &y, &wts, &ids, &c.table, &parts, conv, &mut ring, &mut x, n32, slots, pscale)?
                }
                2 => {
                    ex.moe_res::<2>(g, &y, &wts, &ids, &c.table, &parts, conv, &mut ring, &mut x, n32, slots, pscale)?
                }
                4 => {
                    ex.moe_res::<4>(g, &y, &wts, &ids, &c.table, &parts, conv, &mut ring, &mut x, n32, slots, pscale)?
                }
                8 => {
                    ex.moe_res::<8>(g, &y, &wts, &ids, &c.table, &parts, conv, &mut ring, &mut x, n32, slots, pscale)?
                }
                _ => return Err(format!("{nodes} nodes; the engine has 1, 2, 4 or 8").into()),
            }
            Ok(())
        });
        Ok(())
    }

    /// Writes to `g` the copies that save what `saved` is of the sequence at `pos`, or with `back` that bring it back.
    pub fn save(
        &mut self,
        g: &mut Graph<'static>,
        given: &Given,
        gpu: QueuePlace<Gpu>,
        saved: Saved,
        pos: usize,
        back: bool,
    ) {
        let m = self;
        let (cuda, which, window) = (&given.cuda, saved as usize, given.hp.n_swa);
        match back {
            true => {
                copy!(g, gpu, cuda, m.saved_kv[which], .., m.rings_kv, ..);
                copy!(g, gpu, cuda, m.saved_n[which], .., m.rings_n, ..);
            }
            false => {
                copy!(g, gpu, cuda, m.rings_kv, .., m.saved_kv[which], ..);
                copy!(g, gpu, cuda, m.rings_n, .., m.saved_n[which], ..);
            }
        }
        if saved == Saved::Checkpoint || pos == 0 {
            return;
        }
        // The rows of each window that the token at `pos` reads, but its own: those of the keys of the token before.
        for (k, &il) in m.swa.iter().enumerate() {
            let cap = m.caps[il];
            let mut done = 0;
            for (row, count, _, _) in keys(pos - 1, cap, window).0.into_iter().filter(|l| l.1 > 0) {
                for values in 0..2 {
                    let live = m.at[il] + (values * cap + row) * KV;
                    let kept = ((2 * k + values) * window + done) * KV;
                    let (live, kept) = (live..live + count * KV, kept..kept + count * KV);
                    match back {
                        true => copy!(g, gpu, cuda, m.windows, kept, m.cache, live),
                        false => copy!(g, gpu, cuda, m.cache, live, m.windows, kept),
                    }
                }
                done += count;
            }
        }
    }

    /// Controller `c` of layer `ip`'s visit: of the input `cur` and its message, into row `c` of `ctl`.
    fn control(&mut self, g: &mut Graph<'static>, given: &Given, gpu: QueuePlace<Gpu>, ip: usize, c: usize, at: Cur) {
        let m = self;
        let (n, eps) = (given.hp.n_embd, given.hp.eps);
        let n32 = n as u32;
        let msg = MSG[c];
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        let src = cur(&m.stack, &m.ins, &m.ffn, n, at);
        gpu.call(g, (src, m.both.part_mut(..n)), move |(x, mut y)| -> Done {
            Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, &w.ones, &mut y, n32, 1, eps)?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (m.msgs.part(msg * n..(msg + 1) * n), m.both.part_mut(n..)), move |(x, mut y)| -> Done {
            Ok(k.vector.rms_norm(grid([1, 1, 1], [256, 1, 1]), &x, &w.ones, &mut y, n32, 1, eps)?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        gpu.call(g, (m.both.part(..), m.gates.part_mut(..)), move |(x, mut y)| -> Done {
            let down = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.0[c].down;
            Ok(k.dense.gemv(rows_grid(down.rows), &down.w, &x, &mut y, down.rows as u32, (down.k / 8) as u32)?)
        });
        let (k, w) = (given.kernels.clone(), given.weights.clone());
        let src = cur(&m.stack, &m.ins, &m.ffn, n, at);
        let access = (src, m.msgs.part(msg * n..(msg + 1) * n), m.gates.part(..), m.ctl.part_mut(c * n..(c + 1) * n));
        gpu.call(g, access, move |(cur, msg, gates, mut out)| -> Done {
            let fg = &w.layers[ip].controllers.as_ref().ok_or("no controllers")?.0[c].fg;
            Ok(k.vector.control(each(n), &cur, &msg, &gates, fg, &mut out, n32, 1)?)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The states that each mix of a step takes, as the reference's streams have them, by names: of the attention's
    /// inputs, of the messages of the pass before, and of the experts' input, at each visit; and the output's.
    fn reference(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (mut x, mut blocks) = ("e".to_string(), Vec::<String>::new());
        let (mut prelude, mut prelude_blocks, mut bank, mut pass_out) = (String::new(), 0, vec![], vec![]);
        let mut out = vec![];
        for (k, st) in hp.schedule().into_iter().enumerate() {
            if st.ip == hp.loop_start {
                if st.pass == 0 {
                    prelude = x.clone();
                    prelude_blocks = blocks.len();
                } else {
                    bank = blocks[prelude_blocks + 1..].to_vec();
                    pass_out = vec![std::mem::replace(&mut x, prelude.clone())];
                    blocks.truncate(prelude_blocks);
                }
            }
            let msgs = match st.pass > 0 {
                true => [bank.clone(), pass_out.clone()].concat(),
                false => vec![],
            };
            let attn = [blocks.clone(), vec![x.clone()]].concat();
            let a = format!("a{k}");
            if st.ip.is_multiple_of(hp.block_size) {
                blocks.push(x);
                x = a;
            } else {
                x = format!("({x}+{a})");
            }
            let ffn = [blocks.clone(), vec![x.clone()]].concat();
            x = format!("({x}+f{k})");
            out.push([attn, msgs, ffn]);
        }
        (out, [blocks, vec![x]].concat())
    }

    /// The same, as the step's rows of `stack` and `bank` have them.
    fn rows(hp: &Hp) -> (Vec<[Vec<String>; 3]>, Vec<String>) {
        let (visits, rows, last) = visits(hp).unwrap();
        let (mut stack, mut bank, mut prelude) = (vec![String::new(); rows], vec![String::new(); rows], String::new());
        stack[0] = "e".into();
        let mut out = vec![];
        for (k, v) in visits.iter().enumerate() {
            if v.keep {
                prelude = stack[v.x].clone();
            }
            if let Some((from, count, to)) = v.pass {
                bank[..count].clone_from_slice(&stack[from..from + count]);
                stack[to] = prelude.clone();
            }
            let msgs = match v.looped {
                true => bank[..v.bank].to_vec(),
                false => vec![],
            };
            let attn = stack[..=v.x].to_vec();
            let a = format!("a{k}");
            let x = match v.starts {
                true => {
                    stack[v.x + 1] = a;
                    v.x + 1
                }
                false => {
                    stack[v.x] = format!("({}+{a})", stack[v.x]);
                    v.x
                }
            };
            let ffn = stack[..=x].to_vec();
            stack[x] = format!("({}+f{k})", stack[x]);
            out.push([attn, msgs, ffn]);
        }
        (out, stack[..=last].to_vec())
    }

    /// Each mix of the step takes the states that the reference's takes, of the small model and of others of its
    /// shape, the loop's core at other layers and blocks of other sizes.
    #[test]
    fn the_rows_of_the_streams_are_the_references_streams() {
        let mut models = vec![Hp::small()];
        for (loop_start, loop_end, block_size) in [(1, 5, 2), (2, 6, 3), (3, 7, 4), (0, 4, 2), (2, 8, 2)] {
            models.push(Hp { loop_start, loop_end, block_size, ..Hp::small() });
        }
        for hp in models {
            let (want, got) = (reference(&hp), rows(&hp));
            assert_eq!(got, want, "loop {}..{}, blocks of {}", hp.loop_start, hp.loop_end, hp.block_size);
        }
    }

    #[test]
    fn the_keys_of_a_ring_are_its_rows_from_the_token_on() {
        // A full cache: one launch.
        assert_eq!(keys(0, 1000, usize::MAX), ([(999, 1, 0, 0), (0, 0, 1, 1)], 1));
        assert_eq!(keys(300, 1000, usize::MAX), ([(699, 301, 0, 0), (0, 0, 301, 3)], 3));
        // A window of 5 in a ring of 5: position 7 is row 2, then rows 3 and 4, then 0 and 1.
        assert_eq!(keys(7, 5, 5), ([(2, 3, 0, 0), (0, 2, 3, 1)], 2));
        assert_eq!(keys(4, 5, 5), ([(0, 5, 0, 0), (0, 0, 5, 1)], 1));
        assert_eq!(keys(1, 5, 5), ([(3, 2, 0, 0), (0, 0, 2, 1)], 1));
    }
}
