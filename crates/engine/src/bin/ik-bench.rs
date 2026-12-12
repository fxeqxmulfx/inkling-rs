//! Prefill and decode speed: `ik-bench <checkpoint dir> [n_gen] [--text FILE] [--depth N] [--ctx N] [--batch N]
//! [--slots N] [--nodes N] [--outputs N] [--qkv N] [--head N] [--ring N] [--draft N] [--alone N]`. The prompt is a
//! chat's question, or the first `--depth` tokens of `--text`; the engine prefills it, then decodes `n_gen` tokens
//! (128), the most likely each time, with the drafter's `--draft` guesses where given, and says the speed and the share
//! of the routing's experts that the GPU's cache held every 32 tokens. With `--alone N`, it steps instead the text's
//! `n_gen` tokens after the prompt, `N` at a time, each alone, as a drafter's cycle checks its guesses: the same work
//! of each build, where greedy decoding writes other tokens as its sums change, and a drafter keeps other guesses. Its
//! last line, `decode: .. = X t/s`, is what `tools/ab.sh` reads.

use std::path::Path;
use std::time::Instant;

use ik_engine::{Decoder, Engine, Options, Result};
use ik_model::Checkpoint;
use ik_model::{Sampler, SamplingParams};

const QUESTION: &str = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache \
                        hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement \
                        policies.<|end_message|><|message_model|><|content_text|>";

/// The share of the routing's experts that the cache held between two counts of `Engine::hits`, in percent.
fn rate((chosen0, held0): (u64, u64), (chosen, held): (u64, u64)) -> f64 {
    100.0 * (held - held0) as f64 / (chosen - chosen0).max(1) as f64
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: ik-bench <checkpoint dir> [n_gen] [--text FILE] [--depth N] [--ctx N] [--batch N] [--long N] \
                 [--slots N] [--nodes N] [--outputs N] [--qkv N] [--head N] [--ring N] [--draft N] [--alone N]";
    let dir = Path::new(a.get(1).ok_or(usage)?);
    let flag = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    let num = |k: &str| flag(k).map(|v| v.parse::<usize>().map_err(|_| format!("{k} {v}: not a number"))).transpose();
    let n_gen = a.get(2).filter(|s| !s.starts_with("--")).map_or(Ok(128), |s| s.parse().map_err(|_| usage))?;
    let ck = Checkpoint::open(dir)?;
    let tok = ck.tokenizer()?;
    let mut prompt = match flag("--text") {
        Some(file) => tok.encode(&std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?, false),
        None => tok.encode(QUESTION, true),
    };
    let text = prompt.clone();
    prompt.truncate(num("--depth")?.unwrap_or(usize::MAX));
    let d = Options::default();
    let ctx = num("--ctx")?.unwrap_or((prompt.len() + n_gen + 1024).max(d.ctx));
    let (nodes, slots, batch, head) = (num("--nodes")?, num("--slots")?, num("--batch")?, num("--head")?);
    let (outputs, qkv, ring, long) = (num("--outputs")?, num("--qkv")?, num("--ring")?, num("--long")?);
    let draft = num("--draft")?.unwrap_or(d.draft);
    let options = Options { ctx, nodes, slots, batch, long, reserve: d.reserve, outputs, qkv, head, ring, draft };
    let t0 = Instant::now();
    let mut e = Engine::load(dir, &options)?;
    let (loaded, slots, ctx) = (t0.elapsed().as_secs_f64(), e.slots(), e.n_ctx());
    eprintln!("loaded in {loaded:.1}s: {slots} experts in the GPU's cache, context {ctx}");
    let t1 = Instant::now();
    let (logits, _) = e.feed(&prompt, &mut |_, _| {})?;
    let dt = t1.elapsed().as_secs_f64();
    let (n, hits) = (prompt.len(), e.hits());
    eprintln!("prefill: {n} tokens in {dt:.2}s = {:.1} t/s; the cache held {:.1}%", n as f64 / dt, rate((0, 0), hits));
    if let Some(t) = num("--alone")? {
        let after = text.get(n..(n + n_gen).min(text.len())).ok_or("no tokens of the text after the prompt")?;
        let (t2, mut lap, mut at, mut since) = (Instant::now(), Instant::now(), hits, 0);
        for (i, tokens) in after.chunks_exact(t.max(1)).enumerate() {
            e.alone(tokens)?;
            since += tokens.len();
            if since >= 128 {
                let (now, tps) = (e.hits(), since as f64 / lap.elapsed().as_secs_f64());
                let done = (i + 1) * tokens.len();
                eprintln!("  {done:5} tokens: {tps:.2} t/s (last {since}), the cache held {:.1}%", rate(at, now));
                (lap, at, since) = (Instant::now(), now, 0);
            }
        }
        let (dt, n) = (t2.elapsed().as_secs_f64(), after.len() / t.max(1) * t.max(1));
        let held = rate(hits, e.hits());
        eprintln!("decode: {n} tokens in {dt:.2}s = {:.2} t/s; the cache held {held:.1}%", n as f64 / dt);
        return Ok(());
    }
    // `--temp T` samples as the server does with run-inkling-rs.sh's flags (top-k 0, top-p 1, min-p 0), seeded, so
    // that two builds sample the same tokens; without it, greedy decoding.
    let temp = flag("--temp").map(|v| v.parse::<f32>().map_err(|_| format!("--temp {v}: not a number"))).transpose()?;
    let params = |t| SamplingParams { temperature: t, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1, ..Default::default() };
    let mut sampler = temp.map_or_else(Sampler::greedy, |t| Sampler::new(params(t)));
    let (t2, mut lap, mut at, mut out) = (Instant::now(), Instant::now(), hits, vec![]);
    let mut next = sampler.sample(&logits, &prompt, &[]);
    for i in 0..n_gen {
        out.push(next);
        if tok.eos.contains(&next) {
            break;
        }
        next = e.decode_sampled(next, &mut sampler)?;
        if (i + 1) % 32 == 0 {
            let now = e.hits();
            let (tps, held) = (32.0 / lap.elapsed().as_secs_f64(), rate(at, now));
            eprintln!(
                "  {:5} tokens: {tps:.2} t/s (last 32), the cache held {held:.1}%, {} experts in it",
                i + 1,
                e.slots()
            );
            (lap, at) = (Instant::now(), now);
        }
    }
    let dt = t2.elapsed().as_secs_f64();
    println!("{}", tok.decode(&out, false));
    let held = rate(hits, e.hits());
    let (cycles, kept) = e.cycles();
    if cycles > 0 {
        eprintln!("the drafter's cycles: {cycles}, of {:.2} tokens each", kept as f64 / cycles as f64);
    }
    eprintln!("decode: {} tokens in {dt:.2}s = {:.2} t/s; the cache held {held:.1}%", out.len(), out.len() as f64 / dt);
    Ok(())
}
