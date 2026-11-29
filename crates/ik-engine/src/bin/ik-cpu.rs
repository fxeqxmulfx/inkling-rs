//! The CPU engine's speed and correctness: `ik-cpu ppl <checkpoint dir> <text file> [n_tokens] [skip] [batch]` (batch > 1:
//! that many tokens at a time), `ik-cpu gen <checkpoint dir> [prompt] [n]`: decode speed by greedy sampling; IK_CPU_PROF
//! prints the time of the parts of a step, IK_CORES=n the threads of each node.
use std::time::Instant;

use ik_engine::cpu_engine::{CpuEngine, CpuOptions, Want};

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn show(prof: &ik_engine::cpu_engine::Prof, what: &str) {
    if prof.parts.is_empty() {
        return;
    }
    let mut v = prof.parts.clone();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = v.iter().map(|p| p.1).sum();
    println!("{what}: {} steps, {:.2} ms a step ({:.1} ms a token)", prof.steps, total / prof.steps.max(1) as f64 * 1e3, total / prof.tokens.max(1) as f64 * 1e3);
    for (n, s) in v {
        println!("  {n:14} {:7.3} ms a step  {:5.1}%", s / prof.steps.max(1) as f64 * 1e3, 100.0 * s / total);
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let per_node = std::env::var("IK_CORES").ok().and_then(|v| v.parse().ok());
    let mode = a.get(1).map(String::as_str).unwrap_or("");
    let path = std::path::Path::new(a.get(2).ok_or("usage: ik-cpu ppl|gen <checkpoint dir> ..")?);
    let n_arg = |i: usize, d: usize| -> usize { a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d) };
    match mode {
        "ppl" => {
            let n = n_arg(4, 1024);
            let skip = n_arg(5, 64);
            let batch = n_arg(6, 1);
            let t = Instant::now();
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: n + 8, per_node, batch: batch.max(1) })?;
            println!("loaded in {:.1} s, {} threads", t.elapsed().as_secs_f64(), e.threads());
            let tok = e.tokenizer()?;
            let text = std::fs::read_to_string(&a[3]).map_err(|x| x.to_string())?;
            let ids = tok.encode(&text, false);
            let n = n.min(ids.len());
            let t0 = Instant::now();
            let (mut nll, mut cnt) = (0f64, 0usize);
            let mut i = 0;
            while i + 1 < n {
                let m = batch.min(n - 1 - i);
                let got = e.forward(&ids[i..i + m], Want::All)?;
                assert_eq!(got, m);
                for j in 0..m {
                    if i + j + 1 >= skip {
                        let l = e.logits(j);
                        let mx = l.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                        let lse = mx as f64 + l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
                        nll += lse - l[ids[i + j + 1] as usize] as f64;
                        cnt += 1;
                    }
                }
                i += m;
            }
            println!("{} tokens scored of {n}: ppl {:.4}, mean nll {:.5} ({:.1} s)", cnt, (nll / cnt as f64).exp(), nll / cnt as f64, t0.elapsed().as_secs_f64());
            show(&e.prof, "parts");
            let pr = ik_engine::cpu_experts::probes();
            let b: Vec<f64> = ik_engine::cpu_experts::BUSY.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64).collect();
            println!("gate_up regions: threads busy {:.1}% of wall x threads", 100.0 * b[1] / b[0].max(1.0));
            println!("expert batch phases (ms a call, calls; from the start): {:?}", pr.iter().map(|(n, c)| (*n as f64 / 1e6 / (*c).max(1) as f64, *c)).collect::<Vec<_>>());
        }
        "gen" => {
            let default_prompt = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement policies.<|end_message|><|message_model|><|content_text|>".to_string();
            let prompt = a.get(3).filter(|s| !s.is_empty()).cloned().unwrap_or(default_prompt);
            let n_gen = n_arg(4, 128);
            let t = Instant::now();
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: 8192, per_node, batch: 64 })?;
            println!("loaded in {:.1} s, {} threads", t.elapsed().as_secs_f64(), e.threads());
            let tok = e.tokenizer()?;
            let ids = tok.encode(&prompt, true);
            let t1 = Instant::now();
            let mut i = 0;
            while i < ids.len() {
                let m = 64.min(ids.len() - i);
                e.forward(&ids[i..i + m], if i + m == ids.len() { Want::Last } else { Want::None })?;
                i += m;
            }
            println!("prompt: {} tokens in {:.2} s ({:.1} t/s)", ids.len(), t1.elapsed().as_secs_f64(), ids.len() as f64 / t1.elapsed().as_secs_f64());
            let mut out = vec![];
            let mut prof_seen = e.prof.clone();
            e.prof = Default::default();
            let t2 = Instant::now();
            let mut lap = Instant::now();
            for g in 0..n_gen {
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
            let dt = t2.elapsed().as_secs_f64();
            println!("{} tokens in {dt:.2} s: {:.2} t/s", out.len(), out.len() as f64 / dt);
            println!("{}", tok.decode(&out, false));
            show(&e.prof, "decode");
            prof_seen.parts.clear();
        }
        "logits" => {
            // the logits of a text's first tokens, one at a time, written to a file: `logits <dir> <text file> <n> <out>`
            let n = n_arg(4, 64);
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: n + 8, per_node, batch: 1 })?;
            let tok = e.tokenizer()?;
            let text = std::fs::read_to_string(&a[3]).map_err(|x| x.to_string())?;
            let ids = &tok.encode(&text, false)[..n];
            let mut out: Vec<u8> = vec![];
            for &t in ids {
                e.forward(&[t], Want::All)?;
                out.extend(e.logits(0).iter().flat_map(|v| v.to_le_bytes()));
            }
            std::fs::write(&a[5], out).map_err(|e| e.to_string())?;
        }
        "xdump" => {
            // the engine's states over a generated sequence, for experiments in numpy: `xdump <dir> <out dir> [n]`
            let n = n_arg(4, 400);
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: n + 64, per_node, batch: 8 })?;
            let tok = e.tokenizer()?;
            let default_prompt = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement policies.<|end_message|><|message_model|><|content_text|>";
            let mut ids = tok.encode(default_prompt, true);
            let mut i = 0;
            while i < ids.len() {
                let m = 8.min(ids.len() - i);
                e.forward(&ids[i..i + m], Want::Last)?;
                i += m;
            }
            while ids.len() < n {
                let t = argmax(e.logits(0));
                ids.push(t);
                e.forward(&[t], Want::Last)?;
            }
            println!("{}", tok.decode(&ids[41..], false).chars().take(300).collect::<String>());
            let b: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            std::fs::write(format!("{}/ids.u32", a[3]), b).map_err(|e| e.to_string())?;
            println!("{} tokens", ids.len());
        }
        "rollback" => {
            // what follows a prompt, directly and after a branch that was rolled back: the same KV before it, the same
            // batches, so only the state that rollback brings back is in question
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: 512, per_node, batch: 16 })?;
            let tok = e.tokenizer()?;
            if a.iter().any(|x| x == "--draft") {
                e.load_draft()?;
            }
            let ids: Vec<u32> = tok.encode(&std::fs::read_to_string("/usr/share/common-licenses/GPL-3").map_err(|e| e.to_string())?, false).into_iter().take(200).collect();
            let p3 = [&ids[..90], &ids[150..170]].concat();
            let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            for prompt in 0..4 {
                e.reset();
                e.feed_progress(&p3, &mut |_, _| {})?;
                let direct = e.extend(&ids[20..30], &mut |_| {})?;
                let mut again = vec![];
                for rep in 0..6 {
                    assert_eq!(e.rollback(0)?, 110);
                    if rep % 2 == 1 {
                        // a branch of other tokens, long enough to go round the rings
                        let _ = e.extend(&ids[rep * 7..rep * 7 + 25], &mut |_| {})?;
                        assert_eq!(e.rollback(0)?, 110);
                    }
                    again.push(e.extend(&ids[20..30], &mut |_| {})?);
                }
                let d: Vec<String> = again.iter().map(|l| format!("{:.4}", diff(l, &direct))).collect();
                let m: Vec<String> = (1..again.len()).map(|i| format!("{:.4}", diff(&again[i], &again[0]))).collect();
                println!("prompt {prompt}: to the direct extension {} | among themselves {}", d.join(" "), m.join(" "));
            }
        }
        "repeat" => {
            // how far apart the logits of the same tokens are: after a reset, and on engines of their own
            let opt = || CpuOptions { n_ctx: 512, per_node, batch: n_arg(3, 16) };
            let nt = n_arg(4, 90);
            let mut runs: Vec<(String, Vec<f32>)> = vec![];
            for eng in 0..3 {
                let mut f = CpuEngine::new(path, opt())?;
                let tok = f.tokenizer()?;
                let ids: Vec<u32> = tok.encode(&std::fs::read_to_string("/usr/share/common-licenses/GPL-3").map_err(|e| e.to_string())?, false).into_iter().take(nt).collect();
                for rep in 0..3 {
                    f.reset();
                    runs.push((format!("engine {eng} run {rep}"), f.feed_progress(&ids, &mut |_, _| {})?.0));
                }
            }
            for (i, (name, l)) in runs.iter().enumerate() {
                let row: Vec<String> = runs[..i].iter().map(|(_, w)| format!("{:.4}", l.iter().zip(w).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))).collect();
                println!("{name}: argmax {} differences from those before: {}", argmax(l), row.join(" "));
            }
        }
        "check" => {
            // the sequence's ways back (extension, rollback, checkpoint) against the same tokens fed at once. One engine
            // at a time: the references are computed first, and their engine dropped
            let rss = || std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("RssAnon")).map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<usize>().unwrap_or(0) >> 10));
            let opt = || CpuOptions { n_ctx: 512, per_node, batch: 16 };
            let mut f = CpuEngine::new(path, opt())?;
            let threads = f.threads();
            let tok = f.tokenizer()?;
            let ids: Vec<u32> = tok.encode(&std::fs::read_to_string("/usr/share/common-licenses/GPL-3").map_err(|e| e.to_string())?, false).into_iter().take(200).collect();
            let p3 = [&ids[..90], &ids[150..170]].concat();
            let p4 = [&p3[..], &ids[20..30]].concat();
            let p5 = [&p4[..], &ids[33..34]].concat();
            // each reference several times: logits differ by rounding (threads take attention segments as they come, and
            // batches split the work differently) and, where a router's choice is nearly tied, by more
            let refs = n_arg(3, 10);
            let mut fresh = |toks: &[u32]| -> Result<Vec<Vec<f32>>, String> {
                (0..refs)
                    .map(|r| {
                        f.reset();
                        // half of them as one prompt, half with the last tokens one at a time
                        let one = if r % 2 == 0 { 0 } else { 1 + r / 2 };
                        let (mut l, _) = f.feed_progress(&toks[..toks.len() - one], &mut |_, _| {})?;
                        for &t in &toks[toks.len() - one..] {
                            l = f.decode(t)?;
                        }
                        Ok(l)
                    })
                    .collect()
            };
            let want = [fresh(&ids[..90])?, fresh(&ids[..100])?, fresh(&p3)?, fresh(&p4)?, fresh(&p5)?, fresh(&ids[120..160])?];
            println!("resident with an engine: {:?} MiB", rss());
            drop(f);
            println!("after it is dropped:     {:?} MiB", rss());
            let mut e = CpuEngine::new(path, opt())?;
            println!("with a second engine:    {:?} MiB, {} threads (the first had {threads})", rss(), e.threads());
            assert_eq!(e.threads(), threads);
            if a.iter().any(|x| x == "--draft") {
                e.load_draft()?;
            }
            let mut bad = 0;
            let mut report = |what: &str, l: &[f32], w: &[Vec<f32>]| {
                let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let to: Vec<f32> = w.iter().map(|r| diff(l, r)).collect();
                // how far each reference is from the nearest other: what is usual
                let usual: Vec<f32> = (0..w.len()).map(|i| (0..w.len()).filter(|&j| j != i).map(|j| diff(&w[i], &w[j])).fold(f32::MAX, f32::min)).collect();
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
            // (1) a prompt, then one that extends it: reused
            let (_, r) = e.feed_progress(&ids[..50], &mut |_, _| {})?;
            assert_eq!(r, 0);
            let (l, r) = e.feed_progress(&ids[..90], &mut |_, _| {})?;
            assert_eq!(r, 50, "the sequence extends");
            report("extension", &l, &want[0]);
            // (2) decode along: the same as feeding
            let mut l = vec![];
            for &t in &ids[90..100] {
                l = e.decode(t)?;
            }
            report("decode", &l, &want[1]);
            // (3) a prompt that starts with the last one's: rolled back to its end (and the decoded tokens dropped)
            let (l, r) = e.feed_progress(&p3, &mut |_, _| {})?;
            assert_eq!(r, 90, "back to the prompt's end");
            report("rollback by the prompt", &l, &want[2]);
            // (4) a branch with rollback(): the snapshot is the end of the last prompt fed
            assert_eq!(e.snapshot_pos(), Some(110));
            let _ = e.extend(&ids[0..20], &mut |_| {})?;
            assert_eq!(e.rollback(0)?, 110);
            let l = e.extend(&ids[20..30], &mut |_| {})?;
            report("rollback and extend", &l, &want[3]);
            // (5) checkpoint, branch, back
            e.checkpoint()?;
            let _ = e.extend(&ids[100..130], &mut |_| {})?;
            e.back_to_checkpoint()?;
            assert_eq!(e.tokens, p4);
            let l = e.decode(ids[33])?;
            report("checkpoint and back", &l, &want[4]);
            // (6) a new prompt that shares nothing: starts over
            let (l, r) = e.feed_progress(&ids[120..160], &mut |_, _| {})?;
            assert_eq!(r, 0);
            report("another prompt", &l, &want[5]);
            if bad > 0 {
                return Err(format!("{bad} of 6 differ"));
            }
        }
        "tokstat" => {
            // how often ids under some rank occur, and how well copying from the context predicts the next tokens
            let e = CpuEngine::new(path, CpuOptions { n_ctx: 64, per_node, batch: 8 })?;
            let tok = e.tokenizer()?;
            let text = std::fs::read_to_string(&a[3]).map_err(|x| x.to_string())?;
            let ids = tok.encode(&text, false);
            for t in [16384u32, 32768, 65536, 98304, 131072] {
                let c = ids.iter().filter(|&&i| i < t).count();
                println!("ids below {t}: {:.1}%", 100.0 * c as f64 / ids.len() as f64);
            }
            // prompt lookup with the last 3 tokens: at each place where the last 3 occurred before, propose what followed
            for gram in [2usize, 3, 4] {
                let mut idx: std::collections::HashMap<&[u32], usize> = Default::default();
                let (mut tried, mut len_sum, mut steps, mut tokens) = (0usize, 0usize, 0usize, 0usize);
                let mut i = gram;
                while i < ids.len() {
                    // index: grams ending before i
                    let key = &ids[i - gram..i];
                    let prev = idx.get(key).copied();
                    let mut accepted = 0;
                    if let Some(p) = prev {
                        tried += 1;
                        while accepted < 7 && p + accepted < i && i + accepted < ids.len() && ids[p + accepted] == ids[i + accepted] {
                            accepted += 1;
                        }
                    }
                    let acc = accepted;
                    len_sum += acc;
                    steps += 1;
                    let adv = acc + 1;
                    tokens += adv;
                    for j in 0..adv {
                        let at = i + j;
                        if at < ids.len() && at >= gram {
                            let k = &ids[at - gram..at];
                            idx.insert(k, at);
                        }
                    }
                    i += adv;
                }
                println!("lookup {gram}-gram: {} of {} steps had a match, {:.2} tokens a step", tried, steps, tokens as f64 / steps as f64);
                let _ = len_sum;
            }
        }
        "draft" => {
            // the draft's teacher-forced accuracy on a text: `draft <dir> <text file> [n] [k]`
            let n = n_arg(4, 1024);
            let k = n_arg(5, 7);
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: n + 64, per_node, batch: 64 })?;
            println!("draft: {}", e.load_draft()?);
            let tok = e.tokenizer()?;
            // the text: a file's, or (@gen) what the model writes after a chat prompt, greedily
            let (ids, n) = if let Some(f) = a[3].strip_prefix("@ids:") {
                let b = std::fs::read(f).map_err(|e| e.to_string())?;
                let ids: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let n = n.min(ids.len());
                (ids, n)
            } else if a[3] == "@gen" {
                let default_prompt = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement policies.<|end_message|><|message_model|><|content_text|>";
                let mut ids = tok.encode(default_prompt, true);
                let mut e1 = CpuEngine::new(path, CpuOptions { n_ctx: n + 64, per_node, batch: 64 })?;
                e1.forward(&ids, Want::Last)?;
                while ids.len() < n {
                    let t = argmax(e1.logits(0));
                    ids.push(t);
                    e1.forward(&[t], Want::Last)?;
                }
                let m = ids.len();
                (ids, m)
            } else {
                let text = std::fs::read_to_string(&a[3]).map_err(|x| x.to_string())?;
                let ids = tok.encode(&text, false);
                let n = n.min(ids.len());
                (ids, n)
            };
            let mut hit = vec![0usize; k + 1];
            let mut base = vec![0usize; k + 1];
            let mut tried = vec![0usize; k + 1];
            let mut chain = vec![0usize; k + 1];
            // the accepted prefix lengths when the draft's own tokens are used
            let mut i = 0;
            while i + 8 + k < n {
                e.forward(&ids[i..i + 8], Want::None)?;
                i += 8;
                let anchor = ids[i];
                if let Some((tk, bs)) = e.draft_propose(anchor, k)? {
                    if std::env::var("IK_DRAFT_SHOW").is_ok() {
                        println!("n0 {i}: true {:?} chain {:?} base {:?}", &ids[i + 1..i + 1 + k], tk, bs);
                    }
                    let mut ok = true;
                    for j in 0..k {
                        tried[j + 1] += 1;
                        hit[j + 1] += usize::from(tk[j] == ids[i + 1 + j]);
                        base[j + 1] += usize::from(bs[j] == ids[i + 1 + j]);
                        ok &= tk[j] == ids[i + 1 + j];
                        if ok {
                            chain[j + 1] += 1;
                        }
                    }
                }
            }
            for j in 1..=k {
                println!("mask {j}: {} positions, the true token predicted: {:.1}% (base logits alone {:.1}%), all up to here right {:.1}%", tried[j], 100.0 * hit[j] as f64 / tried[j] as f64, 100.0 * base[j] as f64 / tried[j] as f64, 100.0 * chain[j] as f64 / tried[j] as f64);
            }
            let _ = &mut tried;
        }
        "spec" => {
            // speculative decoding, greedy: `spec <dir> [prompt] [n] [k] [draft: 1]`
            let default_prompt = "<|message_user|><|content_text|>Write a detailed technical explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity, and replacement policies.<|end_message|><|message_model|><|content_text|>".to_string();
            let prompt = a.get(3).filter(|s| !s.is_empty()).cloned().unwrap_or(default_prompt);
            let n_gen = n_arg(4, 128);
            let k = n_arg(5, 7);
            let t = Instant::now();
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: 8192, per_node, batch: 64 })?;
            let has = e.load_draft()?;
            println!("loaded in {:.1} s, {} threads, draft: {has}", t.elapsed().as_secs_f64(), e.threads());
            let tok = e.tokenizer()?;
            let ids = tok.encode(&prompt, true);
            let t1 = Instant::now();
            let mut i = 0;
            while i < ids.len() {
                let m = 64.min(ids.len() - i);
                e.forward(&ids[i..i + m], if i + m == ids.len() { Want::Last } else { Want::None })?;
                i += m;
            }
            println!("prompt: {} tokens in {:.2} s ({:.1} t/s)", ids.len(), t1.elapsed().as_secs_f64(), ids.len() as f64 / t1.elapsed().as_secs_f64());
            let mut anchor = argmax(e.logits(0));
            let mut out: Vec<u32> = vec![anchor];
            let mut hist = vec![0usize; k + 2];
            let mut proposed = 0usize;
            let t2 = Instant::now();
            let mut steps = 0usize;
            let t_step0 = Instant::now();
            while out.len() < n_gen && !tok.eos.contains(&anchor) {
                let got = e.spec_step(anchor, k, &mut |_, l, _| argmax(l))?;
                steps += 1;
                hist[got.len() - 1] += 1;
                proposed += k;
                anchor = *got.last().unwrap();
                out.extend_from_slice(&got);
            }
            let dt = t2.elapsed().as_secs_f64();
            let _ = t_step0;
            let kept: usize = hist.iter().enumerate().map(|(i, c)| i * c).sum();
            println!("{} tokens in {dt:.2} s: {:.2} t/s; {steps} steps ({:.1} ms a step), {:.2} tokens a step, {:.1}% of the drafts kept", out.len(), out.len() as f64 / dt, dt / steps as f64 * 1e3, (out.len() - 1) as f64 / steps as f64, 100.0 * kept as f64 / proposed.max(1) as f64);
            println!("  drafts kept per step (0..): {hist:?}");
            if let Some(st) = e.draft_stats() {
                let n = st.proposals.max(1) as f64;
                println!("  draft: {} proposals, ms each: backbone {:.2}, unembed+candidates {:.2}, chain {:.2}, context {:.2} (per step)", st.proposals, 1e3 * st.backbone / n, 1e3 * st.unembed / n, 1e3 * st.chain / n, 1e3 * st.context / n);
            }
            println!("{}", tok.decode(&out, false).chars().take(600).collect::<String>());
            show(&e.prof, "decode");
        }
        "cmp" => {
            // the same text one token at a time and in batches: how far apart the logits are
            let n = n_arg(4, 64);
            let batches: Vec<usize> = a.get(5).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![2, 8, 32]);
            let mut e = CpuEngine::new(path, CpuOptions { n_ctx: n + 8, per_node, batch: *batches.iter().max().unwrap() })?;
            let tok = e.tokenizer()?;
            let text = std::fs::read_to_string(&a[3]).map_err(|x| x.to_string())?;
            let ids = &tok.encode(&text, false)[..n];
            let mut base: Vec<Vec<f32>> = vec![];
            for &t in ids {
                e.forward(&[t], Want::All)?;
                base.push(e.logits(0).to_vec());
            }
            for b in batches {
                e.reset();
                let mut worst = (0f32, 0);
                let mut sum_d = 0f64;
                let mut kl_sum = 0f64;
                let mut top_flips = 0;
                let mut i = 0;
                while i < n {
                    let m = b.min(n - i);
                    e.forward(&ids[i..i + m], Want::All)?;
                    for j in 0..m {
                        let (x, y) = (&base[i + j], e.logits(j));
                        let mx = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                        let my = y.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                        let (sx, sy): (f64, f64) = (x.iter().map(|&v| ((v - mx) as f64).exp()).sum(), y.iter().map(|&v| ((v - my) as f64).exp()).sum());
                        let mut kl = 0f64;
                        for (a, b) in x.iter().zip(y) {
                            let p = ((a - mx) as f64).exp() / sx;
                            let q = ((b - my) as f64).exp() / sy;
                            if p > 1e-12 {
                                kl += p * (p.max(1e-30).ln() - q.max(1e-30).ln());
                            }
                        }
                        kl_sum += kl;
                        let d = x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        if d > worst.0 {
                            worst = (d, i + j);
                        }
                        sum_d += d as f64;
                        top_flips += usize::from(argmax(x) != argmax(y));
                    }
                    i += m;
                }
                println!("batch {b:3}: worst logit difference {:.4} (token {}), mean of the tokens' worst {:.4}, mean KL {:.2e}, {} of {} top tokens differ", worst.0, worst.1, sum_d / n as f64, kl_sum / n as f64, top_flips, n);
            }
        }
        _ => return Err("usage: ik-cpu ppl|gen|cmp ..".into()),
    }
    Ok(())
}
