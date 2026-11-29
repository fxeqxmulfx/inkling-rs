//! The experts' step alone: `ik-exbench <checkpoint dir> [layer] [seconds]`: one token's 8 experts at random, again and
//! again, with the time and the rate of each stage.
use std::sync::Arc;
use std::time::Instant;

use ik_engine::checkpoint::Checkpoint;
use ik_engine::cpu_experts::{CpuExperts, Scratch};
use ik_engine::cpu_math::Simd;
use ik_engine::hp::Hp;
use ik_engine::numa::{NodeMem, Topology};
use ik_engine::team::Team;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let layer: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let secs: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let simd = Simd::detect().ok_or("needs AVX2, FMA and F16C")?;
    let per = std::env::var("IK_CORES").ok().and_then(|v| v.parse().ok());
    let team = Team::new(&Topology::detect(), per)?;
    let ck = Arc::new(Checkpoint::open(std::path::Path::new(&a[1]))?);
    let hp = Hp::from_config(&ck.config)?;
    // the experts of the layers up to the one wanted
    let mem: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 12 << 30)).collect::<Result<_, _>>()?);
    let t = Instant::now();
    let ex = CpuExperts::load(&ck, &hp, &mem, &team, simd)?;
    println!("experts loaded in {:.1} s", t.elapsed().as_secs_f64());
    let n = hp.n_embd;
    let x: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    let mut sc = Scratch::new(n, hp.n_ff_exp);
    let mut out = vec![0f32; n];
    let mut seed = 12345u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let bytes = ex.expert_bytes(layer) * 8;
    let mut n_runs = 0u64;
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < secs {
        let mut ids: [u32; 8] = std::array::from_fn(|_| rnd() % 128);
        ids.sort_unstable();
        let wts = [0.125f32; 8];
        ex.token(&team, layer, &ids, &wts, &x, &mut sc, &mut out);
        n_runs += 1;
    }
    let dt = t.elapsed().as_secs_f64() / n_runs as f64;
    println!("layer {layer} ({:?}): {:.1} us a token, {:.1} MB, {:.1} GB/s  (check {:.3})", ex.fmt(layer), dt * 1e6, bytes as f64 / 1e6, bytes as f64 / dt / 1e9, out[0]);
    Ok(())
}
