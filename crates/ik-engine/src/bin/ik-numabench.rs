//! Speed of the CPU engine's building blocks on this machine: `ik-numabench <checkpoint dir>`.
use std::sync::Arc;
use std::time::Instant;

use ik_engine::checkpoint::Checkpoint;
use ik_engine::dense::Dense;
use ik_engine::numa::{NodeMem, Topology};
use ik_engine::team::Team;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let simd = ik_engine::cpu_math::Simd::detect().ok_or("needs AVX2, FMA and F16C")?;
    let topo = Topology::detect();
    let per = std::env::var("IK_CORES").ok().and_then(|v| v.parse().ok());
    println!("nodes: {:?}", topo.nodes.iter().map(Vec::len).collect::<Vec<_>>());
    let team = Team::new(&topo, per)?;
    println!("team of {} threads", team.len());
    let t = Instant::now();
    for _ in 0..20000 {
        team.run(|_| {});
    }
    println!("an empty region takes {:.2} us", t.elapsed().as_secs_f64() * 1e6 / 20000.0);
    let t = Instant::now();
    let n = 20000;
    for _ in 0..n {
        team.for_items(&[28, 28], |_, _| {});
    }
    println!("a region of 28 items a node takes {:.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    let ck = Checkpoint::open(std::path::Path::new(&a[1]))?;
    let mem: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 4 << 30)).collect::<Result<_, _>>()?);
    let tload = Instant::now();
    let mut mats = vec![];
    for l in 0..24 {
        for (name, rows, k) in [("wq_du", 3072, 2304), ("gate_attn", 3072, 2304), ("wr_du", 384, 2304), ("wk_dv", 1024, 2304), ("wv_dv", 1024, 2304), ("wo_ud", 2304, 3072)] {
            let m = Dense::load(&ck, &mem, &team, &[(&format!("model.llm.layers.{l}.attn.{name}.weight"), rows, rows)], k)?;
            mats.push((format!("{l}.{name}"), m));
        }
    }
    println!("loaded {:.2} GB in {:.1} s ({} MiB used a node)", mats.iter().map(|m| m.1.bytes()).sum::<usize>() as f64 / 1e9, tload.elapsed().as_secs_f64(), mem[0].used() >> 20);
    // the placement: a sample of the rows of each part is on the node it should be
    {
        let mut wrong = 0;
        let mut n = 0;
        for (_, m) in &mats {
            for node in 0..team.nodes {
                let (a, b, p) = m.part(node);
                let bytes = (b - a) * m.k * 2;
                for q in 0..16 {
                    let addr = (p as usize + bytes / 16 * q) as *const u8;
                    if let Some(got) = ik_engine::numa::node_of(addr) {
                        n += 1;
                        wrong += usize::from(got != node);
                    }
                }
            }
        }
        println!("{wrong} of {n} parts on another node than their own");
    }
    // the share of the weights on huge pages, as the kernel counts them
    if let Ok(sm) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        for l in sm.lines().filter(|l| l.starts_with("AnonHuge") || l.starts_with("Rss:")) {
            println!("  {l}");
        }
    }
    let mut x = ik_engine::abuf::ABuf::<f32>::new(3072);
    x.copy_from_slice(&(0..3072).map(|i| ((i * 37 % 100) as f32 - 50.0) / 50.0).collect::<Vec<f32>>());
    let mut y = ik_engine::abuf::ABuf::<f32>::new(3072);
    for (name, m) in mats.iter().take(6) {
        // one matrix again and again, which is in the caches: not what a decode step reads
        let t = Instant::now();
        for _ in 0..200 {
            m.gemv(&team, simd, &x, &mut y);
        }
        let s = t.elapsed().as_secs_f64() / 200.0;
        println!("  cached {name:14} {}x{}: {:.1} us, {:.1} GB/s", m.rows, m.k, s * 1e6, m.bytes() as f64 / s / 1e9);
    }
    for l in [1, 2, 3, 5, 8] {
        for name in ["wo_ud", "wq_du"] {
            let (_, m) = mats.iter().find(|(n, _)| n == &format!("{l}.{name}")).unwrap();
            let t = Instant::now();
            for _ in 0..200 {
                m.gemv(&team, simd, &x, &mut y);
            }
            let s = t.elapsed().as_secs_f64() / 200.0;
            println!("  cached {l}.{name}: {:.1} us, {:.1} GB/s", s * 1e6, m.bytes() as f64 / s / 1e9);
        }
    }
    // synthetic matrices of other shapes: ~14 MB each, random normal BF16 values
    let mem2: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 1 << 30)).collect::<Result<_, _>>()?);
    for (rows, k) in [(3072, 2304), (2304, 3072), (2048, 3456), (1152, 6144), (4608, 1536), (2304, 2304)] {
        let mut seed = 0x1234_5678u32;
        let bytes: Vec<u8> = (0..rows * k)
            .flat_map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let v = ((seed >> 8) & 0x7FFF) as u16 | (((seed >> 3) & 1) << 15) as u16;
                let w = 0x3C00 | (v & 0x3FF) | (v & 0x8000);
                w.to_le_bytes()
            })
            .collect();
        let m = Dense::from_segments(&mem2, &team, &[&bytes], k)?;
        let xs: Vec<f32> = (0..k).map(|i| ((i * 37 % 100) as f32 - 50.0) / 50.0).collect();
        let mut ys = vec![0f32; rows];
        let t = Instant::now();
        for _ in 0..200 {
            m.gemv(&team, simd, &xs, &mut ys);
        }
        let s = t.elapsed().as_secs_f64() / 200.0;
        println!("  synthetic {}x{}: {:.1} us, {:.1} GB/s", rows, k, s * 1e6, m.bytes() as f64 / s / 1e9);
    }
    {
        let (_, m) = mats.iter().find(|(n, _)| n == "0.wo_ud").unwrap();
        for reps in 0..3 {
            let xs: Vec<f32> = (0..3072 + 64).map(|i| ((i * 37 % 100) as f32 - 50.0) / 50.0).collect();
            let mut ys = vec![0f32; 2304 + 1024];
            let (xo, yo) = (reps * 16, 64);
            let t = Instant::now();
            for _ in 0..200 {
                m.gemv(&team, simd, &xs[xo..xo + 3072], &mut ys[yo..yo + 2304]);
            }
            let s = t.elapsed().as_secs_f64() / 200.0;
            println!("  wo real data, fresh x, y (offset {xo}): {:.1} us, {:.1} GB/s", s * 1e6, m.bytes() as f64 / s / 1e9);
        }
    }
    // the real wo and wq of layer 0 in a fresh arena
    let mem3: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 1 << 30)).collect::<Result<_, _>>()?);
    for nm in ["wo_ud", "wq_du", "wo_ud"] {
        let (rows, k) = if nm == "wo_ud" { (2304, 3072) } else { (3072, 2304) };
        let m = Dense::load(&ck, &mem3, &team, &[(&format!("model.llm.layers.0.attn.{nm}.weight"), rows, rows)], k)?;
        let t = Instant::now();
        for _ in 0..200 {
            m.gemv(&team, simd, &x, &mut y);
        }
        let s = t.elapsed().as_secs_f64() / 200.0;
        println!("  fresh arena {nm}: {:.1} us, {:.1} GB/s", s * 1e6, m.bytes() as f64 / s / 1e9);
    }
    // cold: every layer's matrices in turn
    let mut total = 0;
    let t = Instant::now();
    for _ in 0..8 {
        for (_, m) in &mats {
            m.gemv(&team, simd, &x, &mut y);
            total += m.bytes();
        }
    }
    let s = t.elapsed().as_secs_f64();
    println!("streaming through all layers: {:.1} GB/s ({:.1} ms per pass of {:.2} GB)", total as f64 / s / 1e9, s / 8.0 * 1e3, total as f64 / 8.0 / 1e9);
    Ok(())
}
