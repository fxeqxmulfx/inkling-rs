//! The engine: the model's weights on the GPU and the NUMA nodes, the graph of a step, and its runs.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use ik_cpu::Matrix;
use ik_model::checkpoint::Checkpoint;
use ik_model::config::Hp;
use ik_model::decoder::{Cancelled, Decoder, Result, Reuse};
use ik_model::vision::{Picture, Pictures, VisionHp, VisionWeights};
use ik_model::{DraftHp, DraftWeights, Sampler};
use kernite_cuda::Cuda;
use kernite_graph::{CpuPlace, Gpu, Graph, QueuePlace};
use kernite_graph_engine::{Near, Node, nodes};

use crate::draft::{self, Drafter};
use crate::experts::{self, Cached, Uses};
use crate::pace::Pace;
use crate::shape::{self, ALONE, EXPERTS, HEAD, HEADS, KEPT_CTX, T_MAX, WARP_ROWS};
use crate::step::stream::{HeadPart, ROUND, Stream};
use crate::step::{G, Given, Kernels, MMA_ROWS, Memory, Saved, Want, full_rows, node_rows};
use crate::vision::Tower;
use crate::weights::{Loader, SKETCH_COLS, SKETCH_STEP, Sketch};

/// How the engine is made.
#[derive(Clone, Debug)]
pub struct Options {
    /// The longest sequence, or the longest whose caches of full attention the GPU's memory holds where that is shorter.
    /// The caches have the rows of the sequence, and the cache of experts the rest of the memory.
    pub ctx: usize,
    /// The NUMA nodes whose cores and memory the engine takes, 1, 2, 4 or 8; the machine's, where none.
    pub nodes: Option<usize>,
    /// The bytes of the GPU's memory that the caches leave free; where none, a 32nd of what is free at the start,
    /// 64 MiB to 512 MiB.
    pub reserve: Option<usize>,
    /// The most experts of a layer that the cache holds; as many as the GPU's memory holds, where none.
    pub slots: Option<usize>,
    /// The most tokens of a prompt that a step takes at once, a multiple of 16; where none, by the memory free at the
    /// start: 512 from 3 GiB, else 256. A larger batch gives each expert more of its tokens, which pays for the GPU's
    /// streaming of those its cache does not hold, and the steps' work that does not grow with their tokens is done
    /// fewer times; on the smallest GPUs, its memory is the attention's ring's.
    pub batch: Option<usize>,
    /// The most tokens of a step of a prompt of more than [`LONG`] batches, with memory that the cache of experts gives
    /// back until the prompt ends, as much as the memory holds beside the caches of K and V of the prompt's end, a
    /// multiple of 16; where none, a batch's where that is given, else by the memory free at the start: 2048 from 12
    /// GiB, as more would take experts that the cache holds the most often, 4096 from 3 GiB, as there the GPU streams
    /// many, and a batch's under that.
    pub long: Option<usize>,
    /// How many layers' attention output projections the GPU holds, of the layers a token visits the most first, the
    /// nodes holding the others'; where none, as many as leave room for the caches of K and V of [`KEPT_CTX`] tokens,
    /// or of the context where it is shorter: of the layers it visits the most first, each one's output projection
    /// before its q, k and v.
    pub outputs: Option<usize>,
    /// How many layers' attention q, k and v projections the GPU holds, so; where none, so.
    pub qkv: Option<usize>,
    /// The rows of the vocabulary head that the GPU holds, the nodes holding the others; where none, as many as leave
    /// room besides the projections for those caches.
    pub head: Option<usize>,
    /// The most rows of each cache of full attention, a multiple of 1024, past which it is a ring of the window of a
    /// token's last positions, the nodes holding all of them; where none, as many as the GPU's memory holds, where
    /// that is less than `ctx`'s.
    pub ring: Option<usize>,
    /// The guesses of each cycle of the checkpoint's drafter, under [`ALONE`](shape::ALONE), of which a step of a
    /// greedy decoding checks those it is sure enough of, the first ones while the product of their probabilities by
    /// its softmax is 0.9 at least, with the token before them, of the tokens that the GPU's weights make alone; none
    /// where 0. Its context is the sequence's last 16384 positions at most. The engine times the cycles and the steps
    /// of a token, and pauses the cycles while their tokens come slower than the steps'.
    pub draft: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            ctx: 16384,
            nodes: None,
            reserve: None,
            slots: None,
            batch: None,
            long: None,
            outputs: None,
            qkv: None,
            head: None,
            ring: None,
            draft: 0,
        }
    }
}

/// The batches past which a prompt takes steps of the most tokens of [`Options::batch`].
pub const LONG: usize = 4;

/// The engine of a sequence, a [`Decoder`]: a token fed gives the logits of the next, and joins the sequence.
pub struct Engine {
    pub hp: Hp,
    /// The checkpoint, which the cache of experts reads the experts it takes again from.
    ck: Checkpoint,
    /// The bytes of the GPU's memory that the cache of experts leaves free, and the most experts of a layer it holds.
    reserve: usize,
    most: usize,
    graph: G,
    memory: Memory,
    /// The most tokens of a step but those of a long prompt.
    batch: usize,
    /// Whether the GPU has a sketch of the vocabulary head, but while a long prompt's steps take its memory; and the
    /// nodes' parts of the head, which the GPU copies its own from as the steps end, where they take that too.
    sketches: bool,
    lent: Vec<HeadPart>,
    gpu: QueuePlace<Gpu>,
    cpus: Vec<(CpuPlace, usize)>,
    /// The tokens of the batch whose step the graph's page of batches has, and whether it is a drafter's cycle.
    batched: Option<(usize, bool)>,
    /// The tokens of the sequence, and the most it may have.
    tokens: Vec<u32>,
    ctx: usize,
    /// Where what is saved was saved, as [`Saved`] numbers them: the end of the last prompt, and the checkpoint.
    saved: [Option<usize>; 2],
    /// The end of the last prompt, where the caches of the sliding windows alone hold their rows of it: the copy to
    /// the host waits for a step or a rebatch that would write over them, which a decoding of [`SETTLE`] tokens at
    /// most does not come to, and going back to it takes them where they are. Of a prompt of 8192 tokens, the copies
    /// of 160 MB at its end took 16 ms.
    unsaved: Option<usize>,
    /// Set while a client's job runs: a feed stops after the step in which it turns true, as
    /// [`Decoder::cancel_on`] says.
    cancel: Option<Arc<AtomicBool>>,
    /// The tokens since the cache of experts last took the most used, and how many times it has.
    since: usize,
    rounds: usize,
    /// The tokens of the steps of tokens each alone since the last step of a batch.
    decoded: usize,
    /// Where the experts coming into the cache are read to.
    stage: experts::Stage,
    /// The CPU of the thread that runs the graph, where it has one of its own.
    spare: Option<usize>,
    /// Of the drafter's last cycle: how many tokens of its step the sequence kept, the last of which no call has taken
    /// yet, `unfed`, and the most likely after each of them, which the calls take; and its guesses after the token
    /// after them, which it puts at a position.
    cycled: usize,
    unfed: usize,
    ahead: VecDeque<u32>,
    picks: Option<(u32, usize, Vec<u32>, Vec<f32>)>,
    /// The drafter's cycles, and the tokens they kept; and when they come, and whether the last step's graph was
    /// written for it.
    cycles: (usize, usize),
    pace: Pace,
    wrote: bool,
    /// The shape of the model's vision tower, where it has one, and the tower, made at the first picture.
    vision: Option<VisionHp>,
    tower: Option<Tower>,
}

/// The positions of the drafter's context at most, of a sequence's last: its layer of full attention's.
const DRAFT_CTX: usize = 16384;

/// The page of the graph of runs of their own, a save say, which each writes again.
const ONCE: usize = 0;

/// The page of the graph of a step of a batch, which a batch of another shape writes again.
const BATCHES: usize = 1;

/// The page of the graph of a step of `t` tokens each alone, of a drafter's cycle or not, which keeps its calls: `t`
/// is [`ALONE`](shape::ALONE) at most, so that the pages are few.
fn page(t: usize, cycle: bool) -> usize {
    2 + 2 * t + usize::from(cycle)
}

/// The product of how sure the drafter is of the guesses that a cycle checks, at least, past the first. Of this PC's
/// decoding of code and of English prose, a cycle of 7 tokens takes some 38 ms, and each token fewer some 4.4 less,
/// where the sequence keeps 95% of the guesses the drafter is 0.95 sure of and fewer than 40% of those under 0.6: of
/// the cycles of its logs, products from 0.85 to 0.93 give the most tokens a second. It decodes code 1.09 times as
/// fast as cycles of 2 guesses, and prose of 4 guesses 1.07 times as fast as steps of a token.
pub(crate) const SURE: f32 = 0.9;

/// How many of the drafter's guesses a cycle checks, of how sure it is of each, `sure`: those up to the first after
/// which the product of their sureness is below [`SURE`], one at least.
fn checked(sure: &[f32]) -> usize {
    let mut product = 1.0;
    sure.iter()
        .take_while(|&&s| {
            product *= s;
            product >= SURE
        })
        .count()
        .max(1)
}

/// The caches of experts of the graph's given, each to change, the uses of the experts and the stream that swaps them:
/// once the graph has dropped the calls of each page, which borrow them.
fn caches(graph: &mut G) -> (Vec<&mut Cached>, &Uses, Option<&RefCell<Stream>>) {
    let Given { cached, uses, stream, .. } = graph.env_mut();
    (cached.iter_mut().map(RefCell::get_mut).collect(), uses, stream.as_deref())
}

/// Gives back slots of the caches of `cached`, of `hp`, of the layers whose experts are the least used by `uses`
/// first, as [`experts::fewer`] chooses them, until the GPU of `cuda` has `need` bytes free; for a long prompt's
/// steps, `long`, by their uses of each visit, as [`experts::of_each_visit`] counts them.
fn give(cuda: &Cuda, hp: &Hp, cached: &mut [&mut Cached], uses: &Uses, (need, long): (usize, bool)) -> Result<()> {
    let granule = cuda.granule()?;
    let uses = if long { experts::of_each_visit(hp, uses.all()) } else { uses.all() };
    loop {
        let free = cuda.memory()?.0;
        if free >= need || cached.iter().all(|c| c.slots == 0) {
            return Ok(());
        }
        let shared: Vec<&Cached> = cached.iter().map(|c| &**c).collect();
        let slots = experts::fewer(&shared, hp, &uses, need - free, granule);
        for (c, slots) in cached.iter_mut().zip(slots) {
            c.shrink(hp, slots)?;
        }
    }
}

/// Has the caches of `cached` take as many slots as the memory of the GPU of `cuda` past `reserve` holds, `most` a
/// layer at most, the slots of the experts the most used by `uses` first, as [`experts::more`] chooses them, of a long
/// prompt's steps, `long`, by their uses of each visit, each layer's of the experts of the most uses that it does not
/// hold: read from the checkpoint `ck` through `stage`, or copied by the `stream` from the nodes, beside the runs.
fn take(
    cuda: &Cuda,
    (hp, ck): (&Hp, &Checkpoint),
    cached: &mut [&mut Cached],
    (uses, stage, stream): (&Uses, &mut experts::Stage, Option<&RefCell<Stream>>),
    (reserve, most, long): (usize, usize, bool),
) -> Result<()> {
    let granule = cuda.granule()?;
    for (i, c) in cached.iter_mut().enumerate() {
        c.prefer(&uses.of(i));
    }
    let free = cuda.memory()?.0.saturating_sub(reserve);
    let shared: Vec<&Cached> = cached.iter().map(|c| &**c).collect();
    let uses = if long { experts::of_each_visit(hp, uses.all()) } else { uses.all() };
    let slots = experts::more(&shared, hp, &uses, free, granule, most);
    let coming = experts::grow(hp, cached, &slots)?;
    match stream {
        Some(stream) => stream.borrow_mut().fill(cuda, &coming),
        None => experts::fill_grown(cuda, ck, hp, cached, &coming, stage),
    }
}

/// The tokens after which the cache of experts takes the most used that it does not hold.
const SWAP_EVERY: usize = 32;

/// The tokens of a decoding's steps after which its steps take [`REST`] tokens at most, and give the memory of the
/// batch's to the cache of experts, until a prompt's steps take it back. On this PC, the cache then holds some 90
/// experts more, of which plain steps decode 2.2% faster and a drafter's cycles 5.5%; giving the memory and reading
/// the experts, and writing the graph's pages again, took some 100 ms, which a drafter's decoding of 256 tokens more
/// gave back: of 1024 tokens, it decoded 4.6% faster, and plain steps as fast. The GPU now copies the experts from the
/// nodes beside the steps, where it streams them.
pub(crate) const SETTLE: usize = 256;

/// The most tokens of a decoding's steps past [`SETTLE`]: a cycle's, [`ALONE`](shape::ALONE), in the least batch.
pub(crate) const REST: usize = 16;

/// The GPU's memory that the steps of a batch of more tokens than [`Options::batch`]'s keep free, of the reserve at
/// most, and the cache of experts the rest: the steps make none of theirs. Of a prompt of 8192 tokens in steps of
/// 2048, the cache then held 93.8% of the experts used, where it held 92.5% with the reserve's 484 MB free.
const LONG_KEEP: usize = 64 << 20;

/// A prompt of more steps than these, of more tokens than a batch's, lends them the GPU's vocabulary head as well as
/// its sketch, where the nodes hold the head and the GPU streams experts: the cache takes its memory, and the GPU
/// copies it back beside the last step. Of a prompt of 32768 tokens in 16 steps, the cache held 96.4% of the experts
/// used where it held 94.8%, and the prompt took 6.03 s where it took 6.40; of 16384 in 8, 2.83 s where 2.95; of 8192
/// in 4, as long, where the first 32 tokens decoded after took 11 ms more, as the cache took its experts back.
const LEND: usize = 4;

/// The experts of a layer that the cache takes then at most: a round's reads and copies, of each layer at once, take
/// some milliseconds, and a cache that starts cold holds most of what is used within some hundreds of tokens.
const SWAPS: usize = 4;

/// The times it does that after which each count of the experts' use is halved: of each 4096 tokens.
const HALVE_EVERY: usize = 4096 / SWAP_EVERY;

/// The machine's NUMA nodes, as many as the system lists online.
fn machine_nodes() -> usize {
    let online = std::fs::read_to_string("/sys/devices/system/node/online").unwrap_or_default();
    let count = online.trim().split(',').filter(|r| !r.is_empty()).map(|r| match r.split_once('-') {
        Some((a, b)) => b.parse::<usize>().unwrap_or(0).saturating_sub(a.parse().unwrap_or(0)) + 1,
        None => 1,
    });
    count.sum::<usize>().max(1)
}

/// A graph with a place on each of a machine's NUMA nodes, each with its number of threads, and the nodes.
struct Places {
    graph: Graph<'static>,
    cpus: Vec<(CpuPlace, usize)>,
    nodes: Vec<Node>,
    spare: Option<usize>,
}

/// The places of `N` nodes. The thread that runs the graph takes a core of the last node, where it has two at least.
fn places<const N: usize>() -> Result<Places> {
    // A thread starts on the CPUs of the thread that starts it: a launch on no CPU in particular takes this one off the
    // spare CPU that an engine before may have left it on, for the places' threads to start where they are put.
    kernite_cpu::launch(kernite_cpu::Grid::new(1, 1), |_| ())?;
    let mut nodes = nodes::<N>()?;
    // A core of its own, where the node has another: a thread of the node's that spins on the core's other hyperthread
    // would slow the launches of this one, which the GPU waits for.
    let spare = nodes.last_mut().and_then(|node| {
        let cores = node.cpus().len();
        let cpu = node.spare()?;
        match node.cpus().len() < cores {
            true => Some(cpu),
            false => node.spare().or(Some(cpu)),
        }
    });
    let e = kernite_graph_engine::Engine::on(nodes, crate::step::NODE_SPIN)?;
    if let Some(cpu) = spare {
        kernite_cpu::launch(kernite_cpu::Grid::new(1, 1).on(&[cpu]), |_| ())?;
    }
    let cpus = e.cpus.iter().zip(&e.nodes).map(|(&place, node)| (place, node.cpus().len())).collect();
    Ok(Places { graph: e.graph, cpus, nodes: e.nodes.to_vec(), spare })
}

/// A copy of the BF16 matrix of `words`, rows of `k` values, in the memory of each of `nodes`.
fn copies(nodes: &[Node], words: &[u32], k: usize) -> Result<Vec<Arc<Matrix<Near<u32>>>>> {
    let mut copies = vec![];
    for node in nodes {
        let mut near = node.zeros::<u32>(words.len())?;
        near.copy_from_slice(words);
        copies.push(Arc::new(Matrix::new(near, k)));
    }
    Ok(copies)
}

impl Engine {
    /// The engine of the checkpoint in `dir`.
    pub fn load(dir: &Path, options: &Options) -> Result<Engine> {
        let ck = Checkpoint::open(dir)?;
        let hp = Hp::from_config(&ck.config)?;
        shape::check(&hp)?;
        let processor = ck.text("processor_config.json").ok().and_then(|t| serde_json::from_str(&t).ok());
        let vision = VisionHp::from_config(&ck.config, processor.as_ref())?;
        if let Some(v) = vision.as_ref().filter(|v| v.n_out != hp.n_embd) {
            return Err(format!("a vision tower of rows of {}, of a model of {}", v.n_out, hp.n_embd).into());
        }
        let cuda = Cuda::new()?;
        let free = cuda.memory()?.0;
        let batch = options.batch.unwrap_or(match free >> 30 {
            3.. => 512,
            _ => 256,
        });
        let most = options.long.or(options.batch).unwrap_or(match free >> 30 {
            12.. => 2048,
            3.. => 4096,
            _ => batch,
        });
        let round = if free >> 30 >= 3 { ROUND } else { ROUND / 2 };
        let reserve = options.reserve.unwrap_or((free / 32).clamp(64 << 20, 512 << 20));
        let kernels = Rc::new(Kernels::load(&cuda)?);
        let loader = Loader { ck: &ck, hp: &hp, cuda: &cuda, pad: most };
        let mut weights = loader.weights()?;
        let embed = ck.bf16("model.llm.embed.weight", &[hp.n_vocab_padded, hp.n_embd])?;
        // A node has whole groups of 64 of each expert's pairs, one at least.
        let count = match options.nodes.unwrap_or_else(machine_nodes).min(hp.n_ff_exp / 64) {
            8.. => 8,
            4.. => 4,
            2.. => 2,
            _ => 1,
        };
        let Places { mut graph, cpus, nodes, spare } = match count {
            8 => places::<8>()?,
            4 => places::<4>()?,
            2 => places::<2>()?,
            _ => places::<1>()?,
        };
        let gpu = graph.queue(Gpu::new(&cuda));
        let mut memory = Memory::new(&mut graph, &hp, &cuda, &weights, options.ctx, nodes.len(), (batch, most))?;
        // The drafter, where the options ask for one, before the GPU's memory is shared out.
        let draft = match options.draft {
            0 => None,
            guesses if guesses >= ALONE => {
                return Err(format!("a drafter of {guesses} guesses; it makes {} at most", ALONE - 1).into());
            }
            guesses => {
                let dhp = DraftHp::from_config(&ck.config)?.ok_or("a drafter of a checkpoint that has none")?;
                let dck =
                    Checkpoint::open_draft(dir)?.ok_or("a drafter of a checkpoint whose own file is not there")?;
                let dw = DraftWeights::read(&dck, &dhp, hp.n_vocab_padded)?;
                let tokens = draft::guessed(hp.n_vocab, hp.n_vocab_padded);
                let drafter = Drafter::new(&cuda, &dhp, &dw, options.ctx.min(DRAFT_CTX), &tokens)?;
                memory.draft(&mut graph, &cuda)?;
                memory.tap(&mut graph, &cuda, &hp, &weights, &dhp.targets)?;
                Some((Rc::new(drafter), guesses))
            }
        };
        // The caches of experts, which hold none yet, each of its experts in the order of their uses of the prior; then
        // the longest sequence whose caches of full attention the memory left holds, of which the cache of experts
        // takes what the sequence does not yet, and gives it back as the sequence grows, as `experts::more` and
        // `experts::fewer` choose the slots, by the prior's uses and then by the routing's.
        let (prior, mut cached) = (experts::prior(hp.n_phys), vec![]);
        for (i, prior) in prior.iter().enumerate() {
            let (format, factors) = experts::kind(&ck, &hp, i)?;
            let mut cache = Cached::new(&cuda, &hp, format, &factors, (0..EXPERTS).collect())?;
            cache.prefer(prior);
            cached.push(cache);
        }
        // The attention's projections and the vocabulary head: the GPU holds as much of them as leaves room for the
        // caches of K and V of `KEPT_CTX` tokens, or of the context where it is shorter, the nodes the others. A token
        // reads the head once, and a layer's projections at each of its visits, each at a passage to the nodes and
        // back: the GPU holds the projections of the layers a token visits the most first, of each their output
        // projections before their q, k and v, of more bytes a passage, and then the head's first rows. Each node
        // holds the projections, and of the head as many rows as another.
        let (vocab, n, nh, granule) = (hp.n_vocab_padded, hp.n_embd, HEADS * HEAD, cuda.granule()?);
        let free = cuda.memory()?.0.saturating_sub(reserve);
        let keep = memory.growth(full_rows(options.ctx.min(KEPT_CTX), options.ctx));
        let mut room = free.saturating_sub(keep);
        let mut visits = vec![0; hp.n_phys];
        for step in hp.schedule() {
            *visits.get_mut(step.ip).ok_or("a visit past the layers")? += 1;
        }
        let mut layers: Vec<usize> = (0..hp.n_phys).collect();
        layers.sort_by_key(|&i| std::cmp::Reverse(visits[i]));
        // Of each layer, whether the GPU holds its output projection, and its q, k and v: those an option counts,
        // and then those the room holds.
        let mut kept = [vec![false; hp.n_phys], vec![false; hp.n_phys]];
        let bytes = |kind: usize, i: usize| {
            let rows = if kind == 0 { n * nh } else { weights.layers[i].qkv.rows * n };
            (2 * rows).next_multiple_of(granule)
        };
        for (kind, most) in [options.outputs, options.qkv].into_iter().enumerate() {
            for &i in layers.iter().take(most.unwrap_or(0)) {
                (kept[kind][i], room) = (true, room.saturating_sub(bytes(kind, i)));
            }
        }
        let free_kinds: Vec<usize> =
            [options.outputs, options.qkv].iter().enumerate().filter(|k| k.1.is_none()).map(|k| k.0).collect();
        for alike in layers.chunk_by(|&a, &b| visits[a] == visits[b]) {
            for &kind in &free_kinds {
                for &i in alike {
                    if bytes(kind, i) <= room {
                        (kept[kind][i], room) = (true, room - bytes(kind, i));
                    }
                }
            }
        }
        let room = room / granule * granule;
        let (mut wo, mut qkv) = (vec![], vec![]);
        for (i, layer) in weights.layers.iter_mut().enumerate() {
            let words = loader.qkv(i)?;
            qkv.push(match kept[1][i] {
                true => {
                    layer.qkv.w = loader.upload(&words)?;
                    vec![]
                }
                false => copies(&nodes, &words, n)?,
            });
            let words = loader.wo(i)?;
            wo.push(match kept[0][i] {
                true => {
                    layer.wo = loader.matrix(words, nh)?;
                    vec![]
                }
                false => copies(&nodes, &words, nh)?,
            });
        }
        let fits = options.head.unwrap_or(room / (2 * n)) / WARP_ROWS * WARP_ROWS;
        // The nodes' rows are 16 at least each, and 128 where the memory chooses.
        let least = if options.head.is_some() { 16 } else { 128 } * nodes.len();
        let rows =
            if fits >= vocab { vocab } else { fits.min(vocab.saturating_sub(least.next_multiple_of(WARP_ROWS))) };
        let words = loader.words("model.llm.unembed.weight", &[vocab, n])?;
        weights.unembed = loader.head(words.get(..rows * n / 2).ok_or("rows past the head's")?.to_vec())?;
        // Where the GPU has all of the head and room for its sketch beside, of 6 bits a value and 8 bytes a row, a
        // step that wants the most likely tokens alone reads only the head's rows that the sketch's bounds leave.
        let sketched = vocab.next_multiple_of(16) * n * 3 / 4 + vocab * 8;
        let head = (2 * vocab * n).next_multiple_of(granule);
        let sketches = n <= SKETCH_COLS && n.is_multiple_of(SKETCH_STEP);
        if rows == vocab && vocab >= MMA_ROWS && sketches && room >= head + sketched {
            weights.sketch = Some(Sketch::of(&cuda, &kernels.dense, &weights.unembed)?);
            // A drafter's guesses read the head's rows of its tokens: of those, a sketch of their own, in their order,
            // where each is of the rows the guesses read and the GPU has room for it and, while it is made, the rows.
            let tokens = draft::guessed(hp.n_vocab, hp.n_vocab_padded);
            let (count, below) = (tokens.len(), rows.min(hp.n_vocab) / 32 * 32);
            let guessed = count.next_multiple_of(16) * n * 3 / 4 + count * 8 + 2 * count * n;
            let all_below = tokens.iter().all(|&t| (t as usize) < below);
            if draft.is_some() && all_below && room >= head + sketched + guessed {
                let row = |t: u32| &words[t as usize * n / 2..(t as usize + 1) * n / 2];
                let picked: Vec<u32> = tokens.iter().flat_map(|&t| row(t)).copied().collect();
                weights.guessed = Some(Sketch::of(&cuda, &kernels.dense, &loader.head(picked)?)?);
            }
        }
        let long = most > batch;
        let (most, mut at_nodes) = (options.slots.unwrap_or(EXPERTS).min(EXPERTS), vec![]);
        // Where the cache cannot hold all of each layer's experts, the GPU streams those of a batch that pay from the
        // nodes: room for its rounds first, before the longest sequence is worked out, and the cache has the rest.
        let all: usize = cached.iter().map(|c| EXPERTS * c.slot_bytes(&hp)).sum();
        let free = cuda.memory()?.0.saturating_sub(reserve);
        let mut stream =
            (most < EXPERTS || all > free).then(|| Stream::new(&cuda, &hp, nodes.len(), round)).transpose()?;
        // The nodes hold the head's rows past the GPU's; and where the GPU has them all and streams experts, all of
        // them, from which it copies its own again as a long prompt's steps end, which take their memory for the cache
        // of experts, as [`LEND`] says.
        let lends = rows == vocab && long && stream.is_some();
        let first = if lends { 0 } else { rows };
        let mut head = vec![];
        for (p, node) in nodes.iter().enumerate().filter(|_| first < vocab) {
            let at = node_rows(vocab - first, p, nodes.len());
            let part = words.get((first + at.start) * n / 2..(first + at.end) * n / 2).ok_or("a node past the head")?;
            let mut near = node.zeros::<u32>(part.len())?;
            near.copy_from_slice(part);
            head.push(Arc::new(Matrix::new(near, n)));
        }
        drop(words);
        let lent = match lends {
            true => head.iter().map(|m| Ok(Rc::new(cuda.freeze(m.clone(), |m| m.words())?))).collect::<Result<_>>()?,
            false => vec![],
        };
        // A sequence longer than the GPU's memory holds the caches of full attention of: each is a ring of the window
        // of a token's last positions, with room for a batch's after them, as a sliding window's is, and the nodes
        // hold all the positions.
        let free = cuda.memory()?.0.saturating_sub(reserve);
        let longest = memory.longest(free);
        let staged = crate::step::far::gpu_bytes(batch, granule);
        let ring = options
            .ring
            .or_else(|| (options.ctx > longest).then(|| memory.longest(free.saturating_sub(staged)) + 16))
            .filter(|&rows| rows < options.ctx + 16);
        let ctx = match ring {
            Some(rows) => {
                let window = rows.saturating_sub(T_MAX.max(batch));
                let threads: Vec<usize> = cpus.iter().map(|&(_, threads)| threads).collect();
                memory.far(&mut graph, &cuda, &nodes, &threads, (options.ctx, rows, window), spare)?;
                options.ctx
            }
            None => options.ctx.min(longest),
        };
        if ctx < options.ctx.min(batch) {
            return Err(
                format!("the GPU's memory left holds the caches of a sequence of {ctx} tokens, under a batch").into()
            );
        }
        let free = cuda.memory()?.0.saturating_sub(reserve);
        let slots = experts::more(&cached.iter().collect::<Vec<_>>(), &hp, &prior, free, granule, most);
        for (i, (cache, &slots)) in cached.iter_mut().zip(&slots).enumerate() {
            let layer = experts::read(&ck, &hp, i)?;
            cache.grow(&hp, slots, &mut |e, m, codes, scales| layer.fill(e, m, codes, scales))?;
            at_nodes.push(experts::at_nodes(&hp, &layer, &nodes, stream.as_ref().map(|_| &cuda))?);
        }
        if let Some(stream) = &mut stream {
            stream.freeze(&cuda, &hp, &at_nodes)?;
        }
        let cached = cached.into_iter().map(RefCell::new).collect();
        let stage = experts::Stage::new(&cuda, &hp)?;
        let sketches = weights.sketch.is_some();
        let given = Given {
            hp: hp.clone(),
            cuda,
            kernels,
            weights: Rc::new(weights),
            cached,
            at_nodes,
            head,
            qkv,
            wo,
            embed: Arc::new(embed),
            pictures: Arc::new(RwLock::new(Pictures::new(hp.n_embd))),
            uses: Arc::new(Uses::new(hp.n_phys)),
            stream: stream.map(|stream| Rc::new(RefCell::new(stream))),
            draft,
        };
        let of_nodes = given.qkv.iter().chain(&given.wo).any(|p| !p.is_empty()) || rows < vocab;
        if given.draft.is_some() && of_nodes {
            return Err("a drafter of an engine whose GPU does not hold the projections and the head".into());
        }
        let mut graph = graph.with(given);
        graph.turn(page(1, false));
        graph.write(|given, g| memory.write(g, given, gpu, &cpus, 1, true, false))?;
        let (batched, tokens, saved) = (None, vec![], [None, None]);
        let (since, rounds) = (0, 0);
        Ok(Engine {
            hp,
            ck,
            reserve,
            most,
            graph,
            memory,
            batch,
            sketches,
            lent,
            gpu,
            cpus,
            batched,
            tokens,
            ctx,
            saved,
            unsaved: None,
            cancel: None,
            since,
            rounds,
            decoded: 0,
            stage,
            spare,
            cycled: 0,
            unfed: 0,
            ahead: VecDeque::new(),
            picks: None,
            cycles: (0, 0),
            pace: Pace::new(),
            wrote: false,
            vision,
            tower: None,
        })
    }

    /// Puts in each layer's cache the most used experts that it does not hold in the slots of the least used it holds,
    /// as [`Cached::swaps`] chooses them, `most` at most: where the GPU streams experts, it copies them from the nodes
    /// beside the runs, and [`land`](Engine::land) puts them in the slots; else the host reads them from the
    /// checkpoint now. Where the swaps before are not all in their slots, it waits for the next step: a round that
    /// waited for their copies kept the GPU waiting after a cache grew by 90 experts.
    fn swap(&mut self, most: usize) -> Result<()> {
        if self.graph.env().stream.as_ref().is_some_and(|stream| stream.borrow().swapping()) {
            return Ok(());
        }
        let uses = &self.graph.env().uses;
        let swaps: Vec<_> =
            self.graph.env().cached.iter().enumerate().map(|(i, c)| c.borrow().swaps(&uses.of(i), most)).collect();
        (self.since, self.rounds) = (0, self.rounds + 1);
        if self.rounds.is_multiple_of(HALVE_EVERY) {
            uses.halve();
        }
        if swaps.iter().all(Vec::is_empty) {
            return Ok(());
        }
        if let Some(stream) = &self.graph.env().stream {
            return stream.borrow_mut().swap(&self.graph.env().cuda, &swaps);
        }
        // Between runs, so that the graph's calls, which read the caches as they run, are as they were.
        let (cuda, hp, ck) = (&self.graph.env().cuda, &self.hp, &self.ck);
        experts::swap(cuda, ck, hp, &self.graph.env().cached, &swaps, &mut self.stage)?;
        // The threads that read the experts took this one off its CPU.
        if let Some(cpu) = self.spare {
            kernite_cpu::launch(kernite_cpu::Grid::new(1, 1).on(&[cpu]), |_| ())?;
        }
        Ok(())
    }

    /// Puts in the caches' slots the experts of the swaps that the GPU has copied, or with `all` of each swap begun,
    /// between runs.
    fn land(&mut self, all: bool) -> Result<()> {
        match &self.graph.env().stream {
            Some(stream) => {
                let given = (&self.graph.env().cuda, &*self.graph.env().kernels, &self.hp);
                stream.borrow_mut().land(given, &self.graph.env().cached, all)
            }
            None => Ok(()),
        }
    }

    /// The slots of the GPU's cache of experts, of all the layers: of the experts that it holds, and of those that the
    /// GPU copies to it.
    pub fn slots(&self) -> usize {
        self.graph.env().cached.iter().map(|c| c.borrow().slots).sum()
    }

    /// The drafter's guesses after the token after the tokens of its last cycle, where the calls have taken them all,
    /// and how sure it is of each, to change, and that token's position: the guesses that the next call's cycle
    /// takes, where that is its token.
    #[cfg(test)]
    pub(crate) fn guesses(&mut self) -> Option<(usize, &mut Vec<u32>, &mut Vec<f32>)> {
        match self.unfed {
            0 => self.picks.as_mut().map(|(_, at, picks, sure)| (*at, picks, sure)),
            _ => None,
        }
    }

    /// The drafter's cycles since the engine was made, and the tokens they kept.
    pub fn cycles(&self) -> (usize, usize) {
        self.cycles
    }

    /// The most tokens of the steps that the memory is made for now.
    #[cfg(test)]
    pub(crate) fn steps_batch(&self) -> usize {
        self.memory.batch()
    }

    /// Has the drafter's cycles go on whatever they take.
    #[cfg(test)]
    pub(crate) fn unpaced(&mut self) {
        self.pace = Pace::unweighed();
    }

    /// Of the experts the routing chose since the engine was made, how many, and how many the GPU's cache held.
    pub fn hits(&self) -> (u64, u64) {
        self.graph.env().uses.hits()
    }

    /// Has the GPU stream every expert of a batch that its cache does not hold; and how many experts it has streamed.
    #[cfg(test)]
    pub(crate) fn stream_all(&self) -> Option<Rc<RefCell<Stream>>> {
        let stream = self.graph.env().stream.clone()?;
        stream.borrow().cost.stream_all();
        Some(stream)
    }

    /// Whether a long prompt's steps may take the memory of the GPU's vocabulary head, which the nodes hold too.
    #[cfg(test)]
    pub(crate) fn lends(&self) -> bool {
        !self.lent.is_empty()
    }

    /// Whether the GPU's cache holds each expert of each layer.
    #[cfg(test)]
    pub(crate) fn held(&self) -> Vec<Vec<bool>> {
        self.graph
            .env()
            .cached
            .iter()
            .map(|c| c.borrow().held.all().iter().map(|&slot| slot != experts::NONE).collect())
            .collect()
    }

    /// Makes the caches of full attention `rows` rows each, with the sequence's positions where they were, and the
    /// cache of experts as many slots as the GPU's memory then holds: fewer where the caches take more, and more,
    /// read again from the checkpoint or copied from the nodes, where they take less.
    fn fit(&mut self, rows: usize) -> Result<()> {
        self.land(true)?;
        self.graph.clear_pages();
        self.batched = None;
        let (cuda, old) = (self.graph.env().cuda.clone(), self.memory.rows().unwrap_or(rows));
        let keep = self.keep(self.memory.batch());
        let (hp, (mut cached, uses, stream)) = (&self.hp, caches(&mut self.graph));
        if rows > old {
            let long = self.memory.batch() > self.batch;
            give(&cuda, hp, &mut cached, uses, (self.memory.growth(rows) + keep, long))?;
        }
        self.memory.resize(&cuda, rows, self.tokens.len())?;
        if rows < old {
            take(
                &cuda,
                (hp, &self.ck),
                &mut cached,
                (uses, &mut self.stage, stream),
                (self.reserve, self.most, false),
            )?;
        }
        Ok(())
    }

    /// Has the steps write the taps of `targets`, as a drafter's context takes them: of a visit, its input; of the
    /// visits' count, the output normed.
    pub fn tap(&mut self, targets: &[usize]) -> Result<()> {
        self.batched = None;
        let (cuda, w) = (self.graph.env().cuda.clone(), self.graph.env().weights.clone());
        self.memory.tap(&mut self.graph, &cuda, &self.hp, &w, targets)
    }

    /// The taps of the last step's `t` tokens, `[targets][t][n]`, as [`tap`](Engine::tap) has the steps write them.
    pub fn taps(&mut self, t: usize) -> Result<Vec<f32>> {
        self.settle()?;
        self.graph.turn(ONCE);
        self.memory.taps(&mut self.graph, self.gpu, self.hp.n_embd, t)
    }

    /// Appends `tokens` each alone, [`ALONE`](shape::ALONE) at most, in one step: the logits after each, those that a
    /// step of it alone gives, bit for bit.
    pub fn alone(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.settle()?;
        if tokens.len() > 1 {
            let cuda = self.graph.env().cuda.clone();
            self.memory.alone(&mut self.graph, &cuda)?;
        }
        self.step(tokens, Want::Logits, true, false)?;
        let (padded, vocab) = (self.hp.n_vocab_padded, self.hp.n_vocab);
        let logits = self.memory.logits_host.host(&self.graph)?;
        Ok(logits.chunks(padded).take(tokens.len()).map(|l| l[..vocab].to_vec()).collect())
    }

    /// The most tokens of the steps of `len` tokens after the sequence's: of more than [`LONG`] batches, the most of a
    /// long prompt's, or half as many, again and again, until the memory holds them with what the cache of experts
    /// gives back, beside the caches of K and V of the steps' end; else a batch's.
    pub(crate) fn long(&mut self, len: usize) -> Result<usize> {
        let most = self.memory.most().min(len.next_multiple_of(16));
        if len <= LONG * self.batch || most <= self.batch || self.memory.ring().is_some() {
            return Ok(self.batch);
        }
        let (cuda, hp, w) = (&self.graph.env().cuda, &self.hp, &self.graph.env().weights);
        let granule = cuda.granule()?;
        let cache: usize = self.graph.env().cached.iter().map(|c| c.borrow().slots * c.borrow().slot_bytes(hp)).sum();
        let rows = full_rows(self.tokens.len() + len, self.ctx);
        let growth = if self.memory.rows().is_some_and(|old| rows > old) { self.memory.growth(rows) } else { 0 };
        let room = (cuda.memory()?.0 + cache).saturating_sub(growth + self.reserve);
        let base = self.memory.bytes(hp, w, self.batch, granule)?;
        let mut b = most;
        while b > self.batch && self.memory.bytes(hp, w, b, granule)?.saturating_sub(base) > room {
            b = (b / 2).next_multiple_of(16);
        }
        Ok(b.max(self.batch))
    }

    /// The GPU's memory that steps of `batch` tokens keep free: the reserve, or [`LONG_KEEP`] of a long prompt's.
    fn keep(&self, batch: usize) -> usize {
        if batch > self.batch { LONG_KEEP.min(self.reserve) } else { self.reserve }
    }

    /// Makes the steps `b` tokens at most: more than now with memory that the cache of experts gives back, of the
    /// least used experts of each layer, and fewer giving it back to the cache, which reads them again. Steps of more
    /// tokens than a batch's take the memory of the vocabulary head's sketch first, and of the head too where `head`.
    fn rebatch(&mut self, b: usize, head: bool) -> Result<()> {
        let old = self.memory.batch();
        if b == old {
            return Ok(());
        }
        self.land(true)?;
        self.graph.clear_pages();
        self.batched = None;
        // A rebatch keeps the windows' rows of the sequence's last positions alone: of the last prompt's end, where the
        // sequence went past it, the host has them first.
        if self.unsaved.is_some_and(|end| end != self.tokens.len()) {
            self.save_windows()?;
        }
        // A long prompt's steps want no token alone, which the sketch of the vocabulary head is for, and the last of
        // them the last token's logits alone, which the nodes work out where they hold the head: they take the memory
        // of the sketch, and of the head where they lend it, before the cache's, and the GPU has them again as they
        // end. Of a prompt of 8192 tokens in steps of 2048, the cache then held 94.9% of the experts used where it held
        // 94.1% with the sketch.
        let long = b > self.batch;
        if long {
            self.lend(true, head)?;
        }
        let (cuda, weights, keep) = (self.graph.env().cuda.clone(), self.graph.env().weights.clone(), self.keep(b));
        let granule = cuda.granule()?;
        if b > old {
            let (hp, w) = (&self.hp, &*weights);
            let more = self.memory.bytes(hp, w, b, granule)?.saturating_sub(self.memory.bytes(hp, w, old, granule)?);
            let (mut cached, uses, _) = caches(&mut self.graph);
            give(&cuda, hp, &mut cached, uses, (more + keep, long))?;
        }
        self.memory.rebatch(&mut self.graph, &cuda, &self.hp, &weights, b, self.tokens.len())?;
        drop(weights);
        if b < old {
            // The head that the GPU copied back beside the last step, where it did; and room for the head and its
            // sketch, where they are lent still.
            let vocab = self.hp.n_vocab_padded;
            let returned = self.graph.env().stream.as_ref().map(|s| s.borrow_mut().head(&cuda)).transpose()?.flatten();
            if let Some(words) = returned {
                let w = Rc::get_mut(&mut self.graph.env_mut().weights)
                    .ok_or("the graph has calls that hold the weights")?;
                (w.unembed.w, w.unembed.rows) = (words, vocab);
            }
            let (hp, n, w) = (&self.hp, self.hp.n_embd, &self.graph.env().weights);
            let lent = !long && !self.lent.is_empty() && w.unembed.rows < vocab;
            let sketch = !long && self.sketches && w.sketch.is_none();
            let need = usize::from(lent) * (2 * vocab * n).next_multiple_of(granule)
                + usize::from(sketch) * (vocab.next_multiple_of(16) * n * 3 / 4 + vocab * 8).next_multiple_of(granule);
            if need > 0 {
                let (mut cached, uses, _) = caches(&mut self.graph);
                give(&cuda, hp, &mut cached, uses, (need + self.reserve, false))?;
            }
            if !long {
                self.lend(false, false)?;
            }
            let (mut cached, uses, stream) = caches(&mut self.graph);
            let (hp, ck) = (&self.hp, &self.ck);
            take(&cuda, (hp, ck), &mut cached, (uses, &mut self.stage, stream), (self.reserve, self.most, false))?;
        }
        Ok(())
    }

    /// Before the last of a long prompt's steps, where the GPU lent them its vocabulary head, has it copy the head back
    /// from the nodes beside the step, into memory that the cache gives back, as [`Stream::return_head`] does: the
    /// step's logits are the nodes' still. Of a prompt of 8192 tokens, the copy of its 883 MB after the steps took 74
    /// ms, and the last step 26 ms more with it beside, its bus busy: of 32768, the prompt took 6.03 s where 6.06.
    fn return_head(&mut self) -> Result<()> {
        let (vocab, n) = (self.hp.n_vocab_padded, self.hp.n_embd);
        if self.lent.is_empty() || self.graph.env().weights.unembed.rows == vocab {
            return Ok(());
        }
        self.land(true)?;
        self.graph.clear_pages();
        self.batched = None;
        let (cuda, keep) = (self.graph.env().cuda.clone(), self.keep(self.memory.batch()));
        let need = (2 * vocab * n).next_multiple_of(cuda.granule()?) + keep;
        let (mut cached, uses, stream) = caches(&mut self.graph);
        give(&cuda, &self.hp, &mut cached, uses, (need, true))?;
        if let Some(stream) = stream {
            stream.borrow_mut().return_head(cuda.alloc(vocab * n / 2)?, self.lent.clone());
        }
        Ok(())
    }

    /// Has the GPU give the memory of the sketch of the vocabulary head to the steps of more tokens than a batch's,
    /// `long`, and that of the head too, `head`, where the nodes hold it all; or has them again: the head copied from
    /// the nodes, where it is not back, and the sketch made of it, where it had one. The graph has no calls.
    fn lend(&mut self, long: bool, head: bool) -> Result<()> {
        let (cuda, kernels) = (self.graph.env().cuda.clone(), self.graph.env().kernels.clone());
        let w = Rc::get_mut(&mut self.graph.env_mut().weights).ok_or("the graph has calls that hold the weights")?;
        let vocab = self.hp.n_vocab_padded;
        match long {
            true => {
                w.sketch = None;
                if head && !self.lent.is_empty() {
                    (w.unembed.w, w.unembed.rows) = (cuda.alloc(1)?, 0);
                }
            }
            false => {
                if w.unembed.rows < vocab && !self.lent.is_empty() {
                    let mut words = cuda.alloc::<u32>(vocab * self.hp.n_embd / 2)?;
                    let mut at = 0;
                    for part in &self.lent {
                        cuda.copy(&mut words.part_mut(at..at + part.len())?, part)?;
                        at += part.len();
                    }
                    (w.unembed.w, w.unembed.rows) = (words, vocab);
                }
                if self.sketches && w.sketch.is_none() {
                    w.sketch = Some(Sketch::of(&cuda, &kernels.dense, &w.unembed)?);
                }
            }
        }
        Ok(())
    }

    /// Has the caches of full attention hold `len` positions: they grow by a quarter at least, so that a long sequence
    /// copies its rows few times, to a ring's rows at most.
    fn grow(&mut self, len: usize) -> Result<()> {
        let most = self.memory.ring().unwrap_or(usize::MAX);
        if let Some(rows) = self.memory.rows()
            && len + 16 > rows
            && rows < most
        {
            self.fit(full_rows(len.max(rows + rows / 4), self.ctx).min(most))?;
        }
        Ok(())
    }

    /// The step of `tokens`, at most a batch's, which join the sequence, and what is wanted of the last one, or of each
    /// of tokens `alone`, as [`Memory::write`] has them, or of a drafter's `cycle`. The graph's page of such a step,
    /// [`page`]'s, has its calls, which are written to it where it has none, or where it is the page of batches and
    /// has a batch of another shape's.
    fn step(&mut self, tokens: &[u32], want: Want, alone: bool, cycle: bool) -> Result<()> {
        let pos = self.tokens.len();
        if pos + tokens.len() > self.ctx {
            return Err(
                format!("a sequence of {} tokens; the engine was made for {}", pos + tokens.len(), self.ctx).into()
            );
        }
        self.grow(pos + tokens.len())?;
        let (t, alone) = (tokens.len(), alone || tokens.len() == 1);
        self.decoded = if alone { self.decoded + t } else { 0 };
        if self.decoded > SETTLE && self.memory.batch() > REST && self.memory.ring().is_none() {
            self.rebatch(REST, false)?;
        }
        // A position writes the row of a window's cache of the position `rows` before it.
        if let (Some(end), Some(rows)) = (self.unsaved, self.memory.window_rows())
            && pos + t > end.saturating_sub(self.hp.n_swa) + rows
        {
            self.save_windows()?;
        }
        let batch = (!alone).then_some((t, cycle));
        // A batch's step may stream experts, in the stages that swaps take: those it waits for, and the swaps
        // after take the spare alone, which the step puts in their slots as their copies end.
        if let Some(stream) = &self.graph.env().stream {
            stream.borrow_mut().batching = !alone;
        }
        if !alone {
            self.land(false)?;
        }
        let written = self.graph.turn(batch.map_or(page(t, cycle), |_| BATCHES)) && (alone || self.batched == batch);
        self.wrote = !written;
        if self.wrote {
            self.graph.clear();
            let (memory, gpu, cpus) = (&mut self.memory, self.gpu, &self.cpus);
            if let Err(e) = self.graph.write(|given, g| memory.write(g, given, gpu, cpus, t, alone, cycle)) {
                self.graph.clear();
                return Err(e);
            }
            self.batched = batch.or(self.batched);
        }
        self.picks = None;
        self.memory.token.host_mut(&self.graph)?[..tokens.len()].copy_from_slice(tokens);
        self.memory.pos.host_mut(&self.graph)?[0] = pos as u32;
        self.memory.want.host_mut(&self.graph)?[0] = want as u32;
        self.graph.run()?;
        self.land(false)?;
        self.tokens.extend_from_slice(tokens);
        if !cycle {
            self.since += tokens.len();
        }
        // The last step of a long prompt leaves its swaps to after the rebatch that ends the prompt's steps: their
        // copies held up its frees of the steps' memory, which wait for the GPU, 20 ms of a prompt of 8192 tokens.
        if self.since >= SWAP_EVERY && !(want == Want::Logits && self.memory.batch() > self.batch) {
            self.swap(SWAPS)?;
        }
        Ok(())
    }

    /// Saves what `saved` is of the sequence, or with `back` brings it back, at `pos`, in a run of its own: of the end
    /// of a prompt, the windows' rows too, from the host, where the caches no longer hold them.
    fn save(&mut self, saved: Saved, pos: usize, back: bool) -> Result<()> {
        let windows = saved == Saved::Prompt && back && self.unsaved != Some(pos);
        self.graph.turn(ONCE);
        self.graph.clear();
        let (memory, gpu, len) = (&mut self.memory, self.gpu, self.tokens.len());
        self.graph.write(|given, g| {
            memory.save(g, given, gpu, saved, pos, back, len);
            if windows {
                memory.windows(g, given, gpu, pos, true);
            }
        });
        self.graph.run()?;
        self.graph.clear();
        Ok(())
    }

    /// Saves the windows' rows of the end of the last prompt that the caches alone hold, in a run of its own.
    fn save_windows(&mut self) -> Result<()> {
        let Some(end) = self.unsaved else {
            return Ok(());
        };
        self.graph.turn(ONCE);
        self.graph.clear();
        let (memory, gpu) = (&mut self.memory, self.gpu);
        self.graph.write(|given, g| memory.windows(g, given, gpu, end, false));
        self.graph.run()?;
        self.graph.clear();
        self.unsaved = None;
        Ok(())
    }

    /// A drafter's cycle of `token`, the token after the sequence, and of the guesses after it that the last cycle made
    /// where it made them after this token, of `guesses`, those that [`checked`] says of how sure the drafter is of
    /// them: the token after it that the step `want`s, the most likely or one `sampler` draws, which joins the
    /// sequence with each guess that is the token so after the one before, up to the first that is not, and whose
    /// tokens after the calls of [`decode_sampled`](Decoder::decode_sampled) that take them take, a token each. A
    /// draw takes a guess with its chance, and of one it does not take, another token with its chance of the others,
    /// which is speculative sampling of a drafter that guesses one token: each token is drawn with its chance.
    fn cycle(&mut self, token: u32, guesses: usize, want: Want, sampler: &mut Sampler) -> Result<u32> {
        let pos = self.tokens.len();
        let mut tokens = vec![token];
        if let Some((after, at, picks, sure)) = &self.picks
            && (*after, *at) == (token, pos)
        {
            tokens.extend(picks.iter().take(checked(sure)).take(self.ctx.saturating_sub(pos + 1)));
        }
        self.drawn(&tokens, sampler)?;
        self.step(&tokens, want, true, true)?;
        let (kept, next) = match self.memory.kept.host(&self.graph)? {
            &[kept, _, next] => (kept as usize, next),
            _ => return Err("no tokens kept".into()),
        };
        let best = self.memory.best_host.host(&self.graph)?;
        let best = best.get(..kept).filter(|_| kept > 0).ok_or("no tokens kept")?.to_vec();
        let picks = self.memory.picks.host(&self.graph)?;
        let picks = picks.get(..guesses).ok_or("no guesses")?.to_vec();
        let sure = self.memory.sure.host(&self.graph)?;
        let sure = sure.get(..guesses).ok_or("no guesses")?.to_vec();
        self.tokens.truncate(pos + kept);
        self.since += kept;
        (self.cycled, self.unfed, self.picks) = (kept, kept - 1, Some((next, pos + kept, picks, sure)));
        self.cycles = (self.cycles.0 + 1, self.cycles.1 + kept);
        self.ahead = best.iter().skip(1).copied().collect();
        Ok(best[0])
    }

    /// Writes what the GPU draws the token after each of `tokens` by, of `sampler`'s [`draw`](Sampler::draw), where
    /// it makes one: the draw's scale and least share, and of each token, the next of them, its guess, and two numbers
    /// drawn.
    fn drawn(&mut self, tokens: &[u32], sampler: &mut Sampler) -> Result<()> {
        let Some(draw) = sampler.draw() else {
            return Ok(());
        };
        self.memory.want.host_mut(&self.graph)?[1..3].copy_from_slice(&[draw.scale.to_bits(), draw.least.to_bits()]);
        let draws = self.memory.draws.host_mut(&self.graph)?;
        for (j, d) in draws.as_chunks_mut::<3>().0.iter_mut().take(tokens.len()).enumerate() {
            let guess = tokens.get(j + 1).copied().unwrap_or(u32::MAX);
            d.copy_from_slice(&[guess, sampler.uniform().to_bits(), sampler.uniform().to_bits()]);
        }
        Ok(())
    }

    /// Goes back from the tokens that the drafter's last cycle kept and that no call has taken: the sequence ends at
    /// those taken, and the rings are as they were after them, in a run of their own.
    fn settle(&mut self) -> Result<()> {
        if self.unfed == 0 {
            return Ok(());
        }
        let kept = self.cycled - self.unfed;
        self.graph.turn(ONCE);
        self.graph.clear();
        let (memory, gpu) = (&mut self.memory, self.gpu);
        self.graph.write(|given, g| memory.rewind(g, given, gpu, kept))?;
        self.graph.run()?;
        self.graph.clear();
        self.tokens.truncate(self.tokens.len() - self.unfed);
        (self.unfed, self.picks) = (0, None);
        self.ahead.clear();
        Ok(())
    }

    /// Goes back to what `saved` is, at `pos`: of what is saved past it, nothing.
    fn back(&mut self, saved: Saved, pos: usize) -> Result<()> {
        self.save(saved, pos, true)?;
        self.tokens.truncate(pos);
        for s in &mut self.saved {
            *s = s.filter(|&s| s <= pos);
        }
        self.unsaved = self.unsaved.filter(|&s| s <= pos);
        Ok(())
    }
}

impl Decoder for Engine {
    /// Of a drafter's, those of the tokens its last cycle kept that the calls have taken.
    fn tokens(&self) -> &[u32] {
        &self.tokens[..self.tokens.len() - self.unfed]
    }

    fn n_ctx(&self) -> usize {
        self.ctx
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.extend(&[token], &mut |_| {})
    }

    /// The GPU finds the greatest logit, or makes the sampler's draw, and copies the token alone to the host; of
    /// another sampler, the host samples the logits. Of a drafter, of the tokens its last cycle kept, the next after
    /// `token`, where it is the next of them; else a cycle of `token`'s.
    fn decode_sampled(&mut self, token: u32, sampler: &mut Sampler) -> Result<u32> {
        let want = match sampler.draw() {
            _ if sampler.is_greedy() => Want::Best,
            Some(_) => Want::Sample,
            None => {
                let logits = self.decode(token)?;
                return Ok(sampler.sample(&logits, self.tokens(), &[]));
            }
        };
        if let Some((_, guesses)) = &self.graph.env().draft {
            let guesses = *guesses;
            if self.unfed > 0 && self.tokens.get(self.tokens.len() - self.unfed) == Some(&token) {
                self.unfed -= 1;
                return self.ahead.pop_front().ok_or_else(|| "no token after the cycle's".into());
            }
            self.settle()?;
            if self.pace.cycles() {
                let pos = self.tokens.len();
                let guessed = self.picks.as_ref().is_some_and(|(after, at, ..)| (*after, *at) == (token, pos));
                let started = Instant::now();
                let next = self.cycle(token, guesses, want, sampler)?;
                let took = started.elapsed();
                if guessed {
                    self.pace.cycled(self.cycled, (!self.wrote).then_some(took));
                }
                return Ok(next);
            }
        }
        let started = Instant::now();
        self.drawn(&[token], sampler)?;
        self.step(&[token], want, true, false)?;
        let best = self.memory.best_host.host(&self.graph)?;
        let took = started.elapsed();
        self.pace.stepped((!self.wrote).then_some(took));
        let vocab = self.hp.n_vocab;
        best.first().copied().filter(|&t| (t as usize) < vocab).ok_or_else(|| "no token of the logits".into())
    }

    fn feed(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        self.settle()?;
        match Reuse::of(&self.tokens, self.saved[0], prompt) {
            Reuse::All => {}
            Reuse::Saved(p) => {
                self.back(Saved::Prompt, p)?;
                self.saved[1] = None;
            }
            Reuse::None => {
                self.reset()?;
                // A sequence that needs less than half the rows of the caches of full attention gives the rest back to
                // the cache of experts.
                let rows = full_rows(prompt.len().max(self.memory.batch()), self.ctx);
                if self.memory.rows().is_some_and(|old| 2 * rows <= old) {
                    self.fit(rows)?;
                }
            }
        }
        let reused = self.tokens.len();
        let logits = self.extend(&prompt[reused..], &mut |fed| progress(fed, reused))?;
        let end = self.tokens.len();
        self.save(Saved::Prompt, end, false)?;
        (self.saved[0], self.unsaved) = (Some(end), Some(end));
        Ok((logits, reused))
    }

    /// The tokens, in steps of a batch's most at once, the last one's logits: of more than [`LONG`] batches, in steps
    /// of more, as [`long`](Engine::long) says, with memory that the cache of experts gives back until they end. Tokens
    /// that the steps' batch holds now, of a decoding's past [`SETTLE`] too, are its steps'.
    fn extend(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        self.settle()?;
        let now = self.memory.batch();
        let batch = if tokens.len() <= now { now } else { self.long(tokens.len())? };
        let head = batch > self.batch && tokens.len() > LEND * batch && !self.lent.is_empty();
        self.rebatch(batch, head)?;
        // The caches take the tokens' positions at once: of 8192 tokens in 4 steps, 1% faster than as the steps came.
        self.grow((self.tokens.len() + tokens.len()).min(self.ctx))?;
        // The memory of the head lent to the steps the cache takes after the caches of K and V took theirs, its experts
        // copied beside the steps, into the spare stage, as their visits begin: of a prompt of 8192 tokens, read at
        // once as the caches grew, its 107 experts kept the steps waiting 88 ms.
        if head {
            let (cuda, keep) = (self.graph.env().cuda.clone(), self.keep(batch));
            let (mut cached, uses, stream) = caches(&mut self.graph);
            if let Some(stream) = stream {
                stream.borrow_mut().batching = true;
            }
            take(&cuda, (&self.hp, &self.ck), &mut cached, (uses, &mut self.stage, stream), (keep, self.most, true))?;
        }
        let (mut stepped, mut fed) = (Ok(()), 0);
        for (k, step) in tokens.chunks(batch).enumerate() {
            let last = (k + 1) * batch >= tokens.len();
            if last && batch > self.batch {
                self.return_head()?;
            }
            stepped = self.step(step, if last { Want::Logits } else { Want::Nothing }, false, false);
            if stepped.is_err() {
                break;
            }
            fed += step.len();
            progress(self.tokens.len());
            // A client that left stops the feed at a step's end: the caches keep the tokens fed.
            if !last && self.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
        }
        let back = if batch == now { Ok(()) } else { self.rebatch(self.batch, false) };
        stepped.and(back)?;
        // The cache takes as many experts as it would have after the steps of a batch's tokens, the last's too.
        if batch > self.batch {
            self.swap(SWAPS * (fed.div_ceil(self.batch) + 1).saturating_sub(fed.div_ceil(batch)))?;
        }
        if fed < tokens.len() {
            return Err(Cancelled.into());
        }
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let logits = self.memory.logits_host.host(&self.graph)?;
        Ok(logits[..self.hp.n_vocab].to_vec())
    }

    fn snapshot_pos(&self) -> Option<usize> {
        self.saved[0]
    }

    fn cancel_on(&mut self, cancel: Option<Arc<AtomicBool>>) {
        self.cancel = cancel;
    }

    fn rollback(&mut self, _upcoming: usize) -> Result<usize> {
        self.settle()?;
        let p = self.saved[0].ok_or("no prompt to roll back to")?;
        self.back(Saved::Prompt, p)?;
        self.saved[1] = None;
        Ok(p)
    }

    fn checkpoint(&mut self) -> Result<()> {
        self.settle()?;
        let end = self.tokens.len();
        self.save(Saved::Checkpoint, end, false)?;
        self.saved[1] = Some(end);
        Ok(())
    }

    fn back_to_checkpoint(&mut self) -> Result<()> {
        self.settle()?;
        let c = self.saved[1].take().ok_or("no checkpoint")?;
        let branch = self.tokens.len() - c;
        if branch > T_MAX {
            return Err(format!("a branch of {branch} tokens; the engine comes back from {T_MAX} at most").into());
        }
        self.back(Saved::Checkpoint, c)
    }

    /// Starts a new sequence: its first step sets the rings of the convolutions to 0, and the caches' rows are written
    /// before they are read.
    fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        (self.saved, self.unsaved) = ([None, None], None);
        (self.unfed, self.picks) = (0, None);
        self.ahead.clear();
        Ok(())
    }

    /// The ids of a picture's rows, which the GPU's tower works out between steps: of the tower's weights, read from
    /// the checkpoint at the first picture, the GPU holds a layer's at a time. Where the GPU's memory does not hold
    /// what the tower takes beside the cache of experts, the cache gives back its least used experts for it, and reads
    /// them again after.
    fn picture(&mut self, bytes: &[u8]) -> Result<Range<u32>> {
        let hp = self.vision.clone().ok_or("this model takes no pictures")?;
        let key = Pictures::key(bytes);
        let (pictures, failed) =
            (self.graph.env().pictures.clone(), |_| "a thread that held the pictures failed".to_string());
        if let Some(ids) = pictures.write().map_err(failed)?.find(key) {
            return Ok(ids);
        }
        let picture = Picture::decode(bytes)?.planned(&hp);
        let (cells, patches) = (picture.cells(&hp), picture.patches(&hp));
        if self.tower.is_none() {
            let w = VisionWeights::read(&self.ck, &hp)?;
            self.tower = Some(Tower::new(&self.graph.env().cuda, &hp, &w)?);
        }
        let cuda = self.graph.env().cuda.clone();
        let need = self.tower.as_ref().map_or(0, |t| t.bytes(cells.0 * cells.1)) + MARGIN;
        let lent = cuda.memory()?.0 < need;
        if lent {
            self.land(true)?;
            self.graph.clear_pages();
            self.batched = None;
            let (mut cached, uses, _) = caches(&mut self.graph);
            give(&cuda, &self.hp, &mut cached, uses, (need, false))?;
        }
        let tower = self.tower.as_ref().ok_or("no tower")?;
        let rows = tower.encode(&cuda, &self.graph.env().kernels, cells, &patches);
        if lent {
            let (mut cached, uses, stream) = caches(&mut self.graph);
            let (hp, ck, stage) = (&self.hp, &self.ck, &mut self.stage);
            take(&cuda, (hp, ck), &mut cached, (uses, stage, stream), (self.reserve, self.most, false))?;
        }
        Ok(pictures.write().map_err(failed)?.put(key, rows?)?)
    }
}

/// The bytes of the GPU's memory that a picture's tower leaves free beside what it takes, at least.
const MARGIN: usize = 32 << 20;
