//! The engine: the model's weights on the GPU and the NUMA nodes, the graph of a step, and its runs.

use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use ik_model::checkpoint::Checkpoint;
use ik_model::config::Hp;
use ik_model::decoder::{Decoder, Result, Reuse};
use kernite_cuda::Cuda;
use kernite_graph::{CpuPlace, Gpu, Graph, QueuePlace};
use kernite_graph_engine::{Node, nodes};

use crate::experts;
use crate::shape::{self, EXPERTS, T_MAX};
use crate::step::{Given, Kernels, Memory, Saved};
use crate::text;
use crate::weights::Loader;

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
    /// The most tokens of a prompt that a step takes at once, a multiple of 16.
    pub batch: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options { ctx: 16384, nodes: None, reserve: 512 << 20, slots: None, counts: None, batch: 1024 }
    }
}

/// The engine of a sequence, a [`Decoder`]: a token fed gives the logits of the next, and joins the sequence.
pub struct Engine {
    pub hp: Hp,
    graph: Graph<'static>,
    memory: Memory,
    given: Given,
    gpu: QueuePlace<Gpu>,
    cpus: Vec<(CpuPlace, usize)>,
    /// The tokens of the step whose calls the graph has: a save or its restore has others for a run.
    written: Option<usize>,
    /// The tokens of the sequence, and the most it may have.
    tokens: Vec<u32>,
    ctx: usize,
    /// Where what is saved was saved, as [`Saved`] numbers them: the end of the last prompt, and the checkpoint.
    saved: [Option<usize>; 2],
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
        let weights = Loader { ck: &ck, hp: &hp, cuda: &cuda, pad: options.batch }.weights()?;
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
        let mut memory = Memory::new(&mut graph, &hp, &cuda, &weights, options.ctx, nodes.len(), options.batch)?;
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
        };
        memory.write(&mut graph, &given, gpu, &cpus, 1)?;
        let (written, tokens, ctx, saved) = (Some(1), vec![], options.ctx, [None, None]);
        Ok(Engine { hp, graph, memory, given, gpu, cpus, written, tokens, ctx, saved })
    }

    /// The step of `tokens`, at most a batch's, which join the sequence; the last one's logits where they are `wanted`.
    /// The graph has the calls of a step of as many tokens, which it is written with where it has not.
    fn step(&mut self, tokens: &[u32], wanted: bool) -> Result<()> {
        let pos = self.tokens.len();
        if pos + tokens.len() > self.ctx {
            return Err(format!("a sequence of {} tokens; the engine was made for {}", pos + tokens.len(), self.ctx));
        }
        if self.written != Some(tokens.len()) {
            self.graph.clear();
            self.written = None;
            self.memory.write(&mut self.graph, &self.given, self.gpu, &self.cpus, tokens.len())?;
            self.written = Some(tokens.len());
        }
        self.memory.token.host_mut(&self.graph).map_err(text)?[..tokens.len()].copy_from_slice(tokens);
        self.memory.pos.host_mut(&self.graph).map_err(text)?[0] = pos as u32;
        self.memory.want.host_mut(&self.graph).map_err(text)?[0] = u32::from(wanted);
        self.graph.run().map_err(text)?;
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Saves what `saved` is of the sequence, or with `back` brings it back, at `pos`, in a run of its own.
    fn save(&mut self, saved: Saved, pos: usize, back: bool) -> Result<()> {
        self.graph.clear();
        self.written = None;
        self.memory.save(&mut self.graph, &self.given, self.gpu, saved, pos, back);
        self.graph.run().map_err(text)?;
        self.graph.clear();
        Ok(())
    }

    /// Goes back to what `saved` is, at `pos`: of what is saved past it, nothing.
    fn back(&mut self, saved: Saved, pos: usize) -> Result<()> {
        self.save(saved, pos, true)?;
        self.tokens.truncate(pos);
        for s in &mut self.saved {
            *s = s.filter(|&s| s <= pos);
        }
        Ok(())
    }
}

impl Decoder for Engine {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn n_ctx(&self) -> usize {
        self.ctx
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.extend(&[token], &mut |_| {})
    }

    fn feed(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        match Reuse::of(&self.tokens, self.saved[0], prompt) {
            Reuse::All => {}
            Reuse::Saved(p) => {
                self.back(Saved::Prompt, p)?;
                self.saved[1] = None;
            }
            Reuse::None => self.reset()?,
        }
        let reused = self.tokens.len();
        let logits = self.extend(&prompt[reused..], &mut |fed| progress(fed, reused))?;
        let end = self.tokens.len();
        self.save(Saved::Prompt, end, false)?;
        self.saved[0] = Some(end);
        Ok((logits, reused))
    }

    /// The tokens, in steps of a batch's most at once, the last one's logits.
    fn extend(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        let batch = self.memory.batch();
        for (k, step) in tokens.chunks(batch).enumerate() {
            self.step(step, (k + 1) * batch >= tokens.len())?;
            progress(self.tokens.len());
        }
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let logits = self.memory.logits_host.host(&self.graph).map_err(text)?;
        Ok(logits[..self.hp.n_vocab].to_vec())
    }

    fn snapshot_pos(&self) -> Option<usize> {
        self.saved[0]
    }

    fn rollback(&mut self, _upcoming: usize) -> Result<usize> {
        let p = self.saved[0].ok_or("no prompt to roll back to")?;
        self.back(Saved::Prompt, p)?;
        self.saved[1] = None;
        Ok(p)
    }

    fn checkpoint(&mut self) -> Result<()> {
        let end = self.tokens.len();
        self.save(Saved::Checkpoint, end, false)?;
        self.saved[1] = Some(end);
        Ok(())
    }

    fn back_to_checkpoint(&mut self) -> Result<()> {
        let c = self.saved[1].take().ok_or("no checkpoint")?;
        let branch = self.tokens.len() - c;
        if branch > T_MAX {
            return Err(format!("a branch of {branch} tokens; the engine comes back from {T_MAX} at most"));
        }
        self.back(Saved::Checkpoint, c)
    }

    /// Starts a new sequence: its first step sets the rings of the convolutions to 0, and the caches' rows are written
    /// before they are read.
    fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        self.saved = [None, None];
        Ok(())
    }
}
