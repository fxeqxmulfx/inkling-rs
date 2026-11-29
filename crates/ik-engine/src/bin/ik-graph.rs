//! The graph engine's speed and correctness, as ik-cpu's of the CPU engine: `ik-graph gen <checkpoint dir> [prompt] [n]`,
//! `ppl <dir> <text file> [n] [skip] [batch]`, `cmp <dir> <text file> [n] [batches]`, `check <dir> [references]`,
//! `rollback <dir>`, and `ref <dir> <text file> <n> <file of ik-cpu logits> [batches]`, the logits against those.
//! IK_CPU_PROF prints the time of the calls, IK_CORES=n is the threads of each place, and IK_GPU=2,448,44032 the GPU's
//! share: the heads, channels and logits that it makes for each place.
use std::path::Path;
use std::time::Instant;

use ik_engine::graph_engine::{GraphEngine, GraphOptions, Share, Want, with};
use ik_engine::model::Model;

const USAGE: &str = "usage: ik-graph gen|ppl|cmp|check|rollback|ref <checkpoint dir> ..";
const PROMPT: &str = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement policies.<|end_message|><|message_model|><|content_text|>";

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

/// KL divergence of the softmax of y from that of x.
fn kl(x: &[f32], y: &[f32]) -> f64 {
    let mx = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let my = y.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let (sx, sy): (f64, f64) = (x.iter().map(|&v| ((v - mx) as f64).exp()).sum(), y.iter().map(|&v| ((v - my) as f64).exp()).sum());
    let mut kl = 0f64;
    for (a, b) in x.iter().zip(y) {
        let p = ((a - mx) as f64).exp() / sx;
        let q = ((b - my) as f64).exp() / sy;
        if p > 1e-12 {
            kl += p * (p.ln() - q.max(1e-30).ln());
        }
    }
    kl
}

/// The tokens of the text's start, at most n.
fn ids_of(e: &GraphEngine, file: &str, n: usize) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(file).map_err(|x| x.to_string())?;
    Ok(e.tokenizer()?.encode(&text, false).into_iter().take(n).collect())
}

fn gen_(e: &mut GraphEngine, prompt: &str, n: usize, batch: usize) -> Result<(), String> {
    let prof = std::env::var_os("IK_CPU_PROF").is_some();
    let tok = e.tokenizer()?;
    let ids = tok.encode(prompt, true);
    let t = Instant::now();
    for (i, chunk) in ids.chunks(batch).enumerate() {
        e.forward(chunk, if (i + 1) * batch >= ids.len() { Want::Last } else { Want::None })?;
    }
    println!("prompt: {} tokens in {:.2} s ({:.1} t/s)", ids.len(), t.elapsed().as_secs_f64(), ids.len() as f64 / t.elapsed().as_secs_f64());
    if prof {
        println!("{}", e.times());
    }
    let mut out = vec![];
    let t = Instant::now();
    let mut lap = Instant::now();
    for g in 0..n {
        let next = argmax(e.logits(0));
        out.push(next);
        if tok.eos.contains(&next) {
            break;
        }
        e.forward(&[next], Want::Last)?;
        if (g + 1) % 32 == 0 {
            println!("  {:4} tokens: {:.2} t/s (last 32)", g + 1, 32.0 / lap.elapsed().as_secs_f64());
            lap = Instant::now();
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!("{} tokens in {dt:.2} s: {:.2} t/s", out.len(), out.len() as f64 / dt);
    println!("{}", tok.decode(&out, false));
    if prof {
        println!("{}", e.times());
    }
    Ok(())
}

fn ppl(e: &mut GraphEngine, file: &str, n: usize, skip: usize, batch: usize) -> Result<(), String> {
    let ids = ids_of(e, file, n)?;
    let n = ids.len();
    let t = Instant::now();
    let (mut nll, mut count, mut i) = (0f64, 0usize, 0);
    while i + 1 < n {
        let m = batch.min(n - 1 - i);
        e.forward(&ids[i..i + m], Want::All)?;
        for j in 0..m {
            if i + j + 1 >= skip {
                let l = e.logits(j);
                let mx = l.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let lse = mx as f64 + l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
                nll += lse - l[ids[i + j + 1] as usize] as f64;
                count += 1;
            }
        }
        i += m;
    }
    println!("{count} tokens scored of {n}: ppl {:.4}, mean nll {:.5} ({:.1} s)", (nll / count as f64).exp(), nll / count as f64, t.elapsed().as_secs_f64());
    Ok(())
}

/// The same text one token at a time and in batches, or against logits of another engine's.
fn cmp(e: &mut GraphEngine, ids: &[u32], batches: &[usize], base: Option<Vec<Vec<f32>>>) -> Result<(), String> {
    let n = ids.len();
    let base = match base {
        Some(b) => b,
        None => ids
            .iter()
            .map(|t| {
                e.forward(&[*t], Want::All)?;
                Ok(e.logits(0).to_vec())
            })
            .collect::<Result<_, String>>()?,
    };
    for &b in batches {
        e.reset();
        let (mut worst, mut sum, mut kls, mut flips) = ((0f32, 0), 0f64, 0f64, 0);
        for (i, chunk) in ids.chunks(b).enumerate() {
            e.forward(chunk, Want::All)?;
            for j in 0..chunk.len() {
                let (x, y, at) = (&base[i * b + j], e.logits(j), i * b + j);
                let d = max_diff(x, y);
                if d > worst.0 {
                    worst = (d, at);
                }
                sum += d as f64;
                kls += kl(x, y);
                flips += usize::from(argmax(x) != argmax(y));
            }
        }
        println!("batch {b:3}: worst logit difference {:.4} (token {}), mean of the tokens' worst {:.4}, mean KL {:.2e}, {flips} of {n} top tokens differ", worst.0, worst.1, sum / n as f64, kls / n as f64);
    }
    Ok(())
}

/// The sequence's ways back (extension, rollback, checkpoint) against the same tokens fed at once.
fn check(e: &mut GraphEngine, refs: usize) -> Result<(), String> {
    let ids = ids_of(e, "/usr/share/common-licenses/GPL-3", 200)?;
    let p3 = [&ids[..90], &ids[150..170]].concat();
    let p4 = [&p3[..], &ids[20..30]].concat();
    let p5 = [&p4[..], &ids[33..34]].concat();
    let mut fresh = |toks: &[u32]| -> Result<Vec<Vec<f32>>, String> {
        (0..refs)
            .map(|r| {
                e.reset();
                let one = if r % 2 == 0 { 0 } else { 1 + r / 2 };
                let (mut l, _) = e.feed_progress(&toks[..toks.len() - one], &mut |_, _| {})?;
                for &t in &toks[toks.len() - one..] {
                    l = e.decode(t)?;
                }
                Ok(l)
            })
            .collect()
    };
    let want = [fresh(&ids[..90])?, fresh(&ids[..100])?, fresh(&p3)?, fresh(&p4)?, fresh(&p5)?, fresh(&ids[120..160])?];
    e.reset();
    let mut bad = 0;
    let mut report = |what: &str, l: &[f32], w: &[Vec<f32>]| {
        let to: Vec<f32> = w.iter().map(|r| max_diff(l, r)).collect();
        let usual: Vec<f32> = (0..w.len()).map(|i| (0..w.len()).filter(|&j| j != i).map(|j| max_diff(&w[i], &w[j])).fold(f32::MAX, f32::min)).collect();
        let same = w.iter().filter(|r| argmax(r) == argmax(l)).count();
        bad += usize::from(same == 0);
        println!(
            "{what}: nearest reference {:.4} (references to their nearest: {:.4} to {:.4}); argmax as {same} of {}",
            to.iter().copied().fold(f32::MAX, f32::min),
            usual.iter().copied().fold(f32::MAX, f32::min),
            usual.iter().copied().fold(0f32, f32::max),
            w.len()
        );
    };
    let (_, r) = e.feed_progress(&ids[..50], &mut |_, _| {})?;
    assert_eq!(r, 0);
    let (l, r) = e.feed_progress(&ids[..90], &mut |_, _| {})?;
    assert_eq!(r, 50, "the sequence extends");
    report("extension", &l, &want[0]);
    let mut l = vec![];
    for &t in &ids[90..100] {
        l = e.decode(t)?;
    }
    report("decode", &l, &want[1]);
    let (l, r) = e.feed_progress(&p3, &mut |_, _| {})?;
    assert_eq!(r, 90, "back to the prompt's end");
    report("rollback by the prompt", &l, &want[2]);
    assert_eq!(e.snapshot_pos(), Some(110));
    e.extend(&ids[0..20], &mut |_| {})?;
    assert_eq!(e.rollback(0)?, 110);
    let l = e.extend(&ids[20..30], &mut |_| {})?;
    report("rollback and extend", &l, &want[3]);
    e.checkpoint()?;
    e.extend(&ids[100..130], &mut |_| {})?;
    e.back_to_checkpoint()?;
    assert_eq!(e.tokens, p4);
    let l = e.decode(ids[33])?;
    report("checkpoint and back", &l, &want[4]);
    let (l, r) = e.feed_progress(&ids[120..160], &mut |_, _| {})?;
    assert_eq!(r, 0);
    report("another prompt", &l, &want[5]);
    if bad > 0 { Err(format!("{bad} of 6 differ")) } else { Ok(()) }
}

/// What follows a prompt, directly and after a branch that was rolled back: the same KV rows before it, and the same
/// batches, so only the state that rollback brings back is in question.
fn rollback(e: &mut GraphEngine) -> Result<(), String> {
    let ids = ids_of(e, "/usr/share/common-licenses/GPL-3", 200)?;
    let p3 = [&ids[..90], &ids[150..170]].concat();
    for prompt in 0..4 {
        e.reset();
        e.feed_progress(&p3, &mut |_, _| {})?;
        let direct = e.extend(&ids[20..30], &mut |_| {})?;
        let mut again = vec![];
        for rep in 0..6 {
            assert_eq!(e.rollback(0)?, 110);
            if rep % 2 == 1 {
                // a branch of other tokens, long enough to go round the rings
                e.extend(&ids[rep * 7..rep * 7 + 25], &mut |_| {})?;
                assert_eq!(e.rollback(0)?, 110);
            }
            again.push(e.extend(&ids[20..30], &mut |_| {})?);
        }
        let d: Vec<String> = again.iter().map(|l| format!("{:.4}", max_diff(l, &direct))).collect();
        let m: Vec<String> = (1..again.len()).map(|i| format!("{:.4}", max_diff(&again[i], &again[0]))).collect();
        println!("prompt {prompt}: to the direct extension {} | among themselves {}", d.join(" "), m.join(" "));
    }
    Ok(())
}

/// The logits [tokens][vocab] that ik-cpu wrote.
fn logits_of(file: &str, vocab: usize) -> Result<Vec<Vec<f32>>, String> {
    let b = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    Ok(b.chunks_exact(4 * vocab).map(|t| t.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect())
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let per_node = std::env::var("IK_CORES").ok().and_then(|v| v.parse().ok());
    let mode = a.get(1).map(String::as_str).unwrap_or("");
    let path = Path::new(a.get(2).ok_or(USAGE)?);
    let n_arg = |i: usize, d: usize| -> usize { a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d) };
    let list = |i: usize| -> Vec<usize> { a.get(i).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 8, 32]) };
    let t = Instant::now();
    let loaded = |e: &GraphEngine| println!("loaded in {:.1} s, {} threads", t.elapsed().as_secs_f64(), e.threads());
    let gpu: Share = std::env::var("IK_GPU").as_deref().unwrap_or("off").parse()?;
    let opt = |n_ctx: usize, batch: usize| GraphOptions { n_ctx, per_node, batch, gpu };
    match mode {
        "gen" => with(path, opt(8192, 64), |e| {
            loaded(e);
            let prompt = a.get(3).filter(|s| !s.is_empty()).map_or(PROMPT, String::as_str);
            gen_(e, prompt, n_arg(4, 128), n_arg(5, 64))
        })?,
        "ppl" => {
            let (n, skip, batch) = (n_arg(4, 1024), n_arg(5, 64), n_arg(6, 1).max(1));
            with(path, opt(n + 8, batch), |e| {
                loaded(e);
                ppl(e, &a[3], n, skip, batch)
            })?
        }
        "cmp" => {
            let (n, batches) = (n_arg(4, 64), list(5));
            with(path, opt(n + 8, *batches.iter().max().unwrap()), |e| {
                let ids = ids_of(e, &a[3], n)?;
                cmp(e, &ids, &batches, None)
            })?
        }
        "ref" => {
            let (n, batches) = (n_arg(4, 64), list(6));
            with(path, opt(n + 8, *batches.iter().max().unwrap()), |e| {
                let ids = ids_of(e, &a[3], n)?;
                let base = logits_of(&a[5], e.hp.n_vocab)?;
                cmp(e, &ids, &batches, Some(base))
            })?
        }
        "check" => with(path, opt(512, 16), |e| check(e, n_arg(3, 10)))?,
        "rollback" => with(path, opt(512, 16), rollback)?,
        _ => Err(USAGE.into()),
    }
}
