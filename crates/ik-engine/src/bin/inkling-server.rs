//! The Inkling-2-Mini server: `inkling-server <checkpoint dir> [--host 127.0.0.1] [--port 8080] [--ctx 16384]
//! [--engine auto|gpu|cpu|graph] [--slots N] [--draft] [--gpu-share off] [--ui DIR]
//! [--compact-reserve min(16384, ctx/8)] [--compact-keep 20000] [--compact-max 8] [--no-compact]
//! [--reasoning-summary off|inline|only] [--summary-every 1024]
//! [--temp 1.0] [--top-k 40] [--top-p 0.95] [--min-p 0.05] [--repeat-penalty 1.0] [--presence-penalty 0.0]
//! [--frequency-penalty 0.0] [--repeat-last-n 64] [--tools]`
//! `--engine cpu` runs the model on the CPU's cores (the checkpoint in host memory); auto uses the GPU where the GPU engine
//! runs, and the CPU otherwise (--slots: the GPU's expert cache; --draft: the CPU engine loads the draft model, which the server does not use yet).
//! `--engine graph` is the CPU engine as a graph of calls (kernite-scheduler), of which a GPU makes `--gpu-share`:
//! 2,448,44032, the heads, channels and logits that it makes for each socket, is best on a GTX 1050 of 2 GB.
//! The sampling flags set the defaults; a request's own temperature, top_k, ... take precedence.
//! OpenAI-compatible: /v1/chat/completions, /v1/completions, /v1/models, /health; /props as llama-server answers it, and
//! with --ui the files of a browser UI at / (the llama.cpp chat UI: tools/fetch-ui.sh). --tools gives that UI's model
//! the server's tools (/tools): it reads, searches and writes files and runs programs as the user the server runs as,
//! for callers on this machine only.
#![recursion_limit = "256"]

use std::sync::Arc;

use ik_engine::checkpoint::Checkpoint;
use ik_engine::cpu_engine::{CpuEngine, CpuOptions};
use ik_engine::engine::{Engine, Options, threads_from_env};
use ik_engine::graph_engine::{self, GraphEngine, GraphOptions, Share};
use ik_engine::hp::Hp;
use ik_engine::model::Model;
use ik_engine::server;

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let model = a.get(1).ok_or("usage: inkling-server <checkpoint dir> [--host H] [--port P] [--ctx N] [--slots N]")?.clone();
    let host = arg(&a, "--host").unwrap_or("127.0.0.1".into());
    let port = arg(&a, "--port").unwrap_or("8080".into());
    let n_ctx: usize = arg(&a, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(16384);
    let slots: usize = arg(&a, "--slots").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let ui = arg(&a, "--ui").map(std::path::PathBuf::from);
    let num = |k: &str, d: usize| -> Result<usize, String> { arg(&a, k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{k} {v}: not a number"))) };
    let d = ik_engine::compact::Settings::default();
    let compaction = ik_engine::compact::Settings {
        enabled: !a.iter().any(|x| x == "--no-compact"),
        reserve: num("--compact-reserve", d.reserve.min(n_ctx / 8))?,
        keep: num("--compact-keep", d.keep)?,
        max: num("--compact-max", d.max)?,
        summary_tokens: d.summary_tokens,
    };
    let mut notes = ik_engine::compact::Notes { every: num("--summary-every", 1024)?, ..Default::default() };
    if let Some(m) = arg(&a, "--reasoning-summary") {
        notes.mode = ik_engine::compact::NoteMode::parse(&serde_json::Value::String(m.clone())).ok_or(format!("--reasoning-summary {m}: off, inline or only"))?;
    }
    let s = ik_engine::sampler::SamplingParams::default();
    let real = |k: &str, d: f32| -> Result<f32, String> { arg(&a, k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{k} {v}: not a number"))) };
    let sampling = ik_engine::sampler::SamplingParams {
        temperature: real("--temp", s.temperature)?,
        top_k: num("--top-k", s.top_k)?,
        top_p: real("--top-p", s.top_p)?,
        min_p: real("--min-p", s.min_p)?,
        repeat_penalty: real("--repeat-penalty", s.repeat_penalty)?,
        presence_penalty: real("--presence-penalty", s.presence_penalty)?,
        frequency_penalty: real("--frequency-penalty", s.frequency_penalty)?,
        repeat_last_n: num("--repeat-last-n", s.repeat_last_n)?,
        seed: 0,
    };
    if compaction.enabled && compaction.reserve >= n_ctx / 2 {
        return Err(format!("--compact-reserve {} must be under half of --ctx {n_ctx}", compaction.reserve));
    }
    if let Some(d) = &ui
        && !d.join("index.html").is_file()
    {
        return Err(format!("--ui {}: no index.html there", d.display()));
    }
    let t0 = std::time::Instant::now();
    let tools = a.iter().any(|x| x == "--tools");
    // serves the model by an engine
    let run = |eng: &mut dyn Loaded| -> Result<(), String> {
        let (tok, name) = (Arc::new(eng.ck().tokenizer()?), eng.ck().name());
        eprintln!("{name}: loaded in {:.1}s {}, context {n_ctx}", t0.elapsed().as_secs_f64(), eng.describe());
        eprintln!("sampling unless a request says otherwise: temp {} top-k {} top-p {} min-p {} repeat-penalty {} presence-penalty {} frequency-penalty {} (last {})", sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p, sampling.repeat_penalty, sampling.presence_penalty, sampling.frequency_penalty, sampling.repeat_last_n);
        if tools {
            eprintln!("tools on: the chat UI's model may read, search and write files and run programs as this user (the UI asks first); only callers on this machine");
        }
        let site = server::Site { tools, ..site(eng.ck(), eng.hp(), &model, &name, n_ctx, ui.clone(), compaction.clone(), notes.clone(), sampling.clone()) };
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = format!("{host}:{port}");
        let tok2 = tok.clone();
        std::thread::Builder::new()
            .name("ik-http".into())
            .spawn(move || {
                // this thread and those of the connections inherit the CPU that the CPU engine pinned its leader to
                ik_engine::numa::unpin();
                if let Err(e) = server::serve(&addr, tx, tok2, name, site) {
                    eprintln!("server: {e}");
                    std::process::exit(1);
                }
            })
            .map_err(|e| e.to_string())?;
        eprintln!("listening on http://{host}:{port}{}", if ui.is_some() { " (open it in a browser to chat)" } else { "" });
        // the scheduler runs on this thread, where the CUDA context is current
        server::scheduler(eng, tok, rx);
        Ok(())
    };
    // the engine: the GPU's, or the CPU's; with auto, the GPU's if it runs here
    let path = std::path::Path::new(&model);
    let gpu = || Engine::new(path, Options { n_ctx, cache_slots: slots, threads: threads_from_env(), graph: true, upload_budget: 4 });
    let cpu = || cpu_engine(path, n_ctx, a.iter().any(|x| x == "--draft"));
    match arg(&a, "--engine").as_deref().unwrap_or("auto") {
        "gpu" => run(&mut gpu()?),
        "cpu" => run(&mut cpu()?),
        "graph" => {
            let share: Share = arg(&a, "--gpu-share").as_deref().unwrap_or("off").parse()?;
            graph_engine::with(path, GraphOptions { n_ctx, per_node: cores(), gpu: share, ..GraphOptions::default() }, |e| run(e))?
        }
        "auto" => match gpu() {
            Ok(mut e) => run(&mut e),
            Err(e) => {
                eprintln!("the GPU engine does not run here ({}); the CPU engine does", e.lines().next().unwrap_or(""));
                run(&mut cpu()?)
            }
        },
        w => Err(format!("--engine {w}: auto, gpu, cpu or graph")),
    }
}

/// An engine that was loaded.
trait Loaded: Model {
    fn ck(&self) -> &Checkpoint;
    fn hp(&self) -> &Hp;
    /// The engine, for the log.
    fn describe(&self) -> String;
}

impl Loaded for Engine {
    fn ck(&self) -> &Checkpoint {
        &self.ck
    }
    fn hp(&self) -> &Hp {
        &self.hp
    }
    fn describe(&self) -> String {
        format!("on {}, {} expert cache slots (fewer as the context fills)", self.ctx.name, self.cache.n_slots())
    }
}

impl Loaded for CpuEngine {
    fn ck(&self) -> &Checkpoint {
        self.checkpoint_ref()
    }
    fn hp(&self) -> &Hp {
        &self.hp
    }
    fn describe(&self) -> String {
        format!("on the CPU, {} threads{}", self.threads(), if self.has_draft() { ", with the draft model" } else { "" })
    }
}

impl Loaded for GraphEngine<'_, '_, '_> {
    fn ck(&self) -> &Checkpoint {
        self.checkpoint_ref()
    }
    fn hp(&self) -> &Hp {
        &self.hp
    }
    fn describe(&self) -> String {
        let gpu = self.gpu();
        let share = if gpu.on { format!(", and a GPU with {} heads, {} channels and {} logits of each socket's", gpu.heads, gpu.output, gpu.vocab) } else { String::new() };
        format!("as a graph, on {} threads of the CPU{share}", self.threads())
    }
}

/// Threads of each socket, if IK_CORES says how many.
fn cores() -> Option<usize> {
    std::env::var("IK_CORES").ok().and_then(|v| v.parse().ok())
}

/// The CPU engine, with the draft model of speculative decoding if the checkpoint has one and it is wanted.
fn cpu_engine(path: &std::path::Path, n_ctx: usize, draft: bool) -> Result<CpuEngine, String> {
    let mut e = CpuEngine::new(path, CpuOptions { n_ctx, per_node: cores(), batch: 64 })?;
    if draft {
        e.load_draft()?;
    }
    Ok(e)
}

/// /props and /v1/models in the form llama-server gives them, for the llama.cpp chat UI.
fn site(ck: &Checkpoint, hp: &Hp, path: &str, name: &str, n_ctx: usize, ui: Option<std::path::PathBuf>, compaction: ik_engine::compact::Settings, notes: ik_engine::compact::Notes, sampling: ik_engine::sampler::SamplingParams) -> server::Site {
    use serde_json::json;
    let d = &sampling;
    let template = ck.text("chat_template.jinja").unwrap_or_default();
    let props = json!({
        "default_generation_settings": {
            "n_ctx": n_ctx,
            "params": {
                "seed": 4294967295u32, "temperature": d.temperature, "dynatemp_range": 0.0, "dynatemp_exponent": 1.0,
                "top_k": d.top_k, "top_p": d.top_p, "min_p": d.min_p, "top_n_sigma": -1.0, "xtc_probability": 0.0,
                "xtc_threshold": 0.1, "typical_p": 1.0, "repeat_last_n": d.repeat_last_n, "repeat_penalty": d.repeat_penalty,
                "presence_penalty": d.presence_penalty, "frequency_penalty": d.frequency_penalty, "dry_multiplier": 0.0,
                "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 64, "mirostat": 0, "mirostat_tau": 5.0,
                "mirostat_eta": 0.1, "max_tokens": -1, "n_predict": -1, "n_keep": 0, "n_discard": 0, "ignore_eos": false,
                "stream": false, "n_probs": 0, "min_keep": 0, "chat_format": "Content-only", "reasoning_format": "auto",
                "reasoning_in_content": false, "generation_prompt": "",
                "samplers": ["penalties", "top_k", "top_p", "min_p", "temperature"], "timings_per_token": false,
                "post_sampling_probs": false, "backend_sampling": false, "lora": []
            }
        },
        "total_slots": 1,
        "model_alias": name,
        "model_path": path,
        "modalities": {"vision": false, "video": false, "audio": false},
        "endpoint_slots": false,
        "endpoint_props": false,
        "endpoint_metrics": false,
        "ui": ui.is_some(),
        "ui_settings": {},
        "chat_template": template,
        "chat_template_caps": {
            "supports_object_arguments": true, "supports_parallel_tool_calls": true, "supports_preserve_reasoning": true,
            "supports_reasoning_effort": true, "supports_string_content": true, "supports_system_role": true,
            "supports_tool_calls": true, "supports_tools": true, "supports_typed_content": true,
            "reasoning_effort_levels": ["none", "minimal", "low", "medium", "high", "max"], "reasoning_effort_rejected": []
        },
        "bos_token": "",
        "eos_token": "<|content_model_end_sampling|>",
        "build_info": format!("inkling-rs {}", env!("CARGO_PKG_VERSION")),
        "is_sleeping": false,
        "cors_proxy_enabled": false
    });
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_secs()).unwrap_or(0);
    let models = json!({
        "object": "list",
        "models": [{"name": name, "model": name, "type": "model", "capabilities": ["completion"], "details": {"format": "safetensors"}}],
        "data": [{
            "id": name, "aliases": [name], "tags": [], "object": "model", "owned_by": "inkling-rs", "created": created,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "meta": {"n_ctx": n_ctx, "n_ctx_train": 1048576, "n_vocab": hp.n_vocab, "n_embd": hp.n_embd}
        }]
    });
    server::Site { props, models, ui, compaction, notes, sampling, tools: false }
}
