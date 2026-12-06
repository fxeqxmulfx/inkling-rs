//! Prefill and decode speed: `ik-bench <checkpoint dir> [n_gen] [--text FILE] [--depth N] [--ctx N] [--batch N]
//! [--slots N] [--nodes N]`. The prompt is a chat's question, or the first `--depth` tokens of `--text`; the engine
//! prefills it, then decodes `n_gen` tokens (128), the most likely each time, and says the speed and the share of the
//! routing's experts that the GPU's cache held every 32 tokens. Its last line, `decode: .. = X t/s`, is what
//! `tools/ab.sh` reads.

use std::path::Path;
use std::time::Instant;

use ik_engine::{Decoder, Engine, Options};
use ik_model::Checkpoint;

const QUESTION: &str = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache \
                        hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement \
                        policies.<|end_message|><|message_model|><|content_text|>";

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// The share of the routing's experts that the cache held between two counts of `Engine::hits`, in percent.
fn rate((chosen0, held0): (u64, u64), (chosen, held): (u64, u64)) -> f64 {
    100.0 * (held - held0) as f64 / (chosen - chosen0).max(1) as f64
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: ik-bench <checkpoint dir> [n_gen] [--text FILE] [--depth N] [--ctx N] [--batch N] [--slots N] \
                 [--nodes N]";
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
    prompt.truncate(num("--depth")?.unwrap_or(usize::MAX));
    let d = Options::default();
    let ctx = num("--ctx")?.unwrap_or((prompt.len() + n_gen + 1024).max(d.ctx));
    let options = Options {
        ctx,
        nodes: num("--nodes")?,
        slots: num("--slots")?,
        batch: num("--batch")?.unwrap_or(d.batch),
        reserve: d.reserve,
    };
    let t0 = Instant::now();
    let mut e = Engine::load(dir, &options)?;
    eprintln!("loaded in {:.1}s: {} experts in the GPU's cache, context {ctx}", t0.elapsed().as_secs_f64(), e.slots());
    let t1 = Instant::now();
    let (mut logits, _) = e.feed(&prompt, &mut |_, _| {})?;
    let dt = t1.elapsed().as_secs_f64();
    let (n, hits) = (prompt.len(), e.hits());
    eprintln!("prefill: {n} tokens in {dt:.2}s = {:.1} t/s; the cache held {:.1}%", n as f64 / dt, rate((0, 0), hits));
    let (t2, mut lap, mut at, mut out) = (Instant::now(), Instant::now(), hits, vec![]);
    for i in 0..n_gen {
        let next = argmax(&logits);
        out.push(next);
        if tok.eos.contains(&next) {
            break;
        }
        logits = e.decode(next)?;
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
    eprintln!("decode: {} tokens in {dt:.2}s = {:.2} t/s; the cache held {held:.1}%", out.len(), out.len() as f64 / dt);
    Ok(())
}
