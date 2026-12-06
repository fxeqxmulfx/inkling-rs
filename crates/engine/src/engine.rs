//! The engine: the model's weights on the GPU and the NUMA nodes, the graph of a step, and its runs.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use ik_model::checkpoint::Checkpoint;
use ik_model::config::Hp;
use kernite_cuda::Cuda;
use kernite_graph::{CpuPlace, Gpu, Graph};
use kernite_graph_engine::{Node, nodes};

use crate::experts;
use crate::shape::{self, EXPERTS};
use crate::step::{Given, Kernels, Memory};
use crate::weights::Loader;
use crate::{Result, text};

/// How the engine is made.
#[derive(Clone, Debug)]
pub struct Options {
    /// The longest sequence: the rows of a full-attention layer's caches.
    pub ctx: usize,
    /// The NUMA nodes whose cores and memory the engine takes, 1, 2, 4 or 8; the machine's, where none.
    pub nodes: Option<usize>,
    /// The bytes of the GPU's memory that the cache of experts leaves free.
    pub reserve: usize,
    /// The most experts of a layer that the cache holds; as many as the GPU's memory holds, where none.
    pub slots: Option<usize>,
    /// How often each expert of each layer was routed to, `[layers][128]`: the cache holds the most used of each layer.
    pub counts: Option<Vec<Vec<u64>>>,
}

impl Default for Options {
    fn default() -> Options {
        Options { ctx: 16384, nodes: None, reserve: 512 << 20, slots: None, counts: None }
    }
}

/// The engine of a sequence: a step gives the logits after a token, which joins the sequence.
pub struct Engine {
    pub hp: Hp,
    graph: Graph<'static>,
    memory: Memory,
    /// The tokens of the sequence, and the most it may have.
    pos: usize,
    ctx: usize,
}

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
}

/// The places of `N` nodes. The thread that runs the graph takes a spare CPU of the last node, where it has one.
fn places<const N: usize>() -> Result<Places> {
    let mut nodes = nodes::<N>().map_err(text)?;
    let spare = nodes.last_mut().and_then(Node::spare);
    let e = kernite_graph_engine::Engine::on(nodes, kernite_cpu::SPIN).map_err(text)?;
    if let Some(cpu) = spare {
        kernite_cpu::launch(kernite_cpu::Grid::new(1, 1).on(&[cpu]), |_| ()).map_err(text)?;
    }
    let cpus = e.cpus.iter().zip(&e.nodes).map(|(&place, node)| (place, node.cpus().len())).collect();
    Ok(Places { graph: e.graph, cpus, nodes: e.nodes.to_vec() })
}

impl Engine {
    /// The engine of the checkpoint in `dir`.
    pub fn load(dir: &Path, options: &Options) -> Result<Engine> {
        let ck = Checkpoint::open(dir)?;
        let hp = Hp::from_config(&ck.config)?;
        shape::check(&hp)?;
        let cuda = Cuda::new().map_err(text)?;
        let kernels = Rc::new(Kernels::load(&cuda)?);
        let weights = Loader { ck: &ck, hp: &hp, cuda: &cuda }.weights()?;
        let embed = ck.bf16("model.llm.embed.weight", &[hp.n_vocab_padded, hp.n_embd])?;
        // A node has whole groups of 64 of each expert's pairs, one at least.
        let count = match options.nodes.unwrap_or_else(machine_nodes).min(hp.n_ff_exp / 64) {
            8.. => 8,
            4.. => 4,
            2.. => 2,
            _ => 1,
        };
        let Places { mut graph, cpus, nodes } = match count {
            8 => places::<8>()?,
            4 => places::<4>()?,
            2 => places::<2>()?,
            _ => places::<1>()?,
        };
        let gpu = graph.queue(Gpu::new(&cuda));
        let mut memory = Memory::new(&mut graph, &hp, &cuda, &weights, options.ctx, nodes.len())?;
        // The cache takes what the GPU has left, as much for each layer.
        let free = cuda.memory().map_err(text)?.0.saturating_sub(options.reserve);
        let (mut cached, mut at_nodes) = (vec![], vec![]);
        for i in 0..hp.n_phys {
            let layer = experts::read(&ck, &hp, i)?;
            let each = free / hp.n_phys / experts::slot_bytes(&hp, layer.format);
            let counts = options.counts.as_ref().and_then(|c| c.get(i)).map(Vec::as_slice);
            let held = experts::chosen(each.min(options.slots.unwrap_or(EXPERTS)).min(EXPERTS), counts);
            cached.push(experts::cache(&cuda, &hp, &layer, &held)?);
            at_nodes.push(experts::at_nodes(&hp, &layer, &nodes)?);
        }
        let given = Given {
            hp: hp.clone(),
            cuda,
            kernels,
            weights: Rc::new(weights),
            cached: Rc::new(cached),
            at_nodes,
            embed: Arc::new(embed),
            ctx: options.ctx,
        };
        memory.write(&mut graph, &given, gpu, &cpus)?;
        Ok(Engine { hp, graph, memory, pos: 0, ctx: options.ctx })
    }

    /// The logits after `token`, which joins the sequence: the vocabulary's, of the padded rows none.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        if self.pos >= self.ctx {
            return Err(format!("the sequence has {} tokens, the most the engine was made for", self.ctx));
        }
        self.memory.token.host_mut(&self.graph).map_err(text)?[0] = token;
        self.memory.pos.host_mut(&self.graph).map_err(text)?[0] = self.pos as u32;
        self.graph.run().map_err(text)?;
        self.pos += 1;
        let logits = self.memory.logits_host.host(&self.graph).map_err(text)?;
        Ok(&logits[..self.hp.n_vocab])
    }

    /// The tokens of the sequence.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Starts a new sequence: its first step sets the rings of the convolutions to 0, and the caches' rows are written
    /// before they are read.
    pub fn reset(&mut self) {
        self.pos = 0;
    }
}
