//! The experts on real weights against f64: `ik-exverify <checkpoint dir> [layer] [expert...]`. For random activations it
//! compares the CPU engine's `token` (8 experts, uniform weights) with Σ over experts of down (situ(gate_up x)) in f64 from
//! the checkpoint's own bytes.
use std::sync::Arc;

use ik_engine::checkpoint::{Checkpoint, Dtype};
use ik_engine::cpu_experts::{CpuExperts, Scratch};
use ik_engine::cpu_math::Simd;
use ik_engine::experts::{Fmt, Mat};
use ik_engine::hp::Hp;
use ik_engine::numa::{NodeMem, Topology};
use ik_engine::team::Team;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let layer: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let simd = Simd::detect().ok_or("needs AVX2, FMA and F16C")?;
    let team = Team::new(&Topology::detect(), None)?;
    let ck = Arc::new(Checkpoint::open(std::path::Path::new(&a[1]))?);
    let hp = Hp::from_config(&ck.config)?;
    let mem: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, 12 << 30)).collect::<Result<_, _>>()?);
    let ex = CpuExperts::load(&ck, &hp, &mem, &team, simd)?;
    let (n, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    let fmt = ex.fmt(layer);
    let name = |w: &str, part: &str| format!("model.llm.layers.{layer}.mlp.experts.{w}_{part}");
    let (qt, st, per_byte, block) = match fmt {
        Fmt::NvFp4 => (Dtype::U8, Dtype::F8E4M3, 2, 16),
        Fmt::MxFp8 => (Dtype::F8E4M3, Dtype::U8, 1, 32),
    };
    // each expert's factor
    let mut fac = [vec![1f32; ne], vec![1f32; ne]];
    if fmt == Fmt::NvFp4 {
        for (m, w) in ["w13", "w2"].into_iter().enumerate() {
            let amax = ck.floats(&name(w, "weight_amax"))?;
            let d = ck.floats(&name(w, "weight_outer_scale_denominator"))?[0];
            fac[m] = amax.iter().map(|a| a / d).collect();
        }
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut sc = Scratch::new(n, nff);
    for trial in 0..3 {
        // an activation like the model's: RMSNorm of a random vector
        let x: Vec<f32> = (0..n).map(|_| ((rnd() % 2000) as f32 / 1000.0 - 1.0) * 1.7).collect();
        let ids: [u32; 8] = std::array::from_fn(|k| ((trial * 17 + k * 13) % ne) as u32);
        let wts = [0.125f32; 8];
        let mut out = vec![0f32; n];
        ex.token(&team, layer, &ids, &wts, &x, &mut sc, &mut out);
        // the reference in f64
        let mut want = vec![0f64; n];
        for &e in &ids {
            let e = e as usize;
            let qt_rows = |w: &str, rows: usize, k: usize| -> Result<(Vec<u8>, Vec<u8>), String> {
                let q = ck.get(&name(w, "weight"), qt, &[ne, rows, k / per_byte])?;
                let s = ck.get(&name(w, "weight_scale"), st, &[ne, rows, k / block])?;
                let (qb, sb) = (rows * k / per_byte, rows * k / block);
                Ok((q[e * qb..(e + 1) * qb].to_vec(), s[e * sb..(e + 1) * sb].to_vec()))
            };
            let (gq, gs) = qt_rows("w13", 2 * nff, n)?;
            let (dq, ds) = qt_rows("w2", n, nff)?;
            let gu = Mat { fmt, q: &gq, s: &gs, factor: 1.0, rows: 2 * nff, k: n };
            let dn = Mat { fmt, q: &dq, s: &ds, factor: 1.0, rows: n, k: nff };
            let mut row = vec![0f32; n.max(nff)];
            let h: Vec<f64> = (0..2 * nff)
                .map(|r| {
                    gu.dequant_row(r, &mut row[..n]);
                    row[..n].iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * fac[0][e] as f64
                })
                .collect();
            let act: Vec<f64> = (0..nff)
                .map(|i| {
                    let (g, u) = (h[2 * i], h[2 * i + 1]);
                    (4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * 25.0 * (u / 25.0).tanh()) * (hp.situ_beta as f64 / 4.0) * (hp.situ_lb as f64 / 25.0)
                })
                .collect();
            for (r, w) in want.iter_mut().enumerate() {
                dn.dequant_row(r, &mut row[..nff]);
                *w += 0.125 * fac[1][e] as f64 * row[..nff].iter().zip(&act).map(|(a, b)| *a as f64 * b).sum::<f64>();
            }
        }
        let worst = out.iter().zip(&want).map(|(o, w)| (*o as f64 - w).abs()).fold(0f64, f64::max);
        let norm = (want.iter().map(|w| w * w).sum::<f64>() / n as f64).sqrt();
        println!("layer {layer} ({fmt:?}) trial {trial}: worst abs error {worst:.2e}, rms of the output {norm:.3}, worst relative to rms {:.2e}", worst / norm);
    }
    Ok(())
}
