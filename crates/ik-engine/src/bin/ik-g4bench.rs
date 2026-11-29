//! The experts' kernels alone, one thread: the checkpoint's NVFP4 order against the CPU engine's layout (g4.rs), rows of
//! K values, NP tokens at once. `ik-g4bench [K] [MB of rows]`.
use std::hint::black_box;
use std::time::Instant;

use ik_engine::cpu::{dot_row, order_x, x_pos};
use ik_engine::cpu_batch::dot_rows;
use ik_engine::experts::{Fmt, Mat};
use ik_engine::g4;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let k: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(2304);
    let mb: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    // only the variants whose name has this
    let only = a.get(3).cloned().unwrap_or_default();
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let rows = ((mb * 1e6) as usize / (k / 2 + k / 16)).max(1);
    println!("k {k}, {rows} rows, {:.2} MB of codes and scales (the new layout)", rows as f64 * (k / 2 + k / 16) as f64 / 1e6);
    let q: Vec<u8> = (0..rows * k / 2).map(|_| rnd() as u8).collect();
    let s: Vec<u8> = (0..rows * k / 16).map(|_| 0x20 + (rnd() % 24) as u8).collect();
    let (mut dq, mut ds) = (vec![0u8; q.len()], vec![0u8; s.len()]);
    for r in 0..rows {
        g4::relayout_row(k, &q[r * k / 2..(r + 1) * k / 2], &s[r * k / 16..(r + 1) * k / 16], &mut dq[r * k / 2..(r + 1) * k / 2], &mut ds[r * k / 16..(r + 1) * k / 16]);
    }
    let x: Vec<f32> = (0..k).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect();
    let mut xo = vec![0f32; k];
    g4::order_x(&x, &mut xo);
    // the old order of x for the NVFP4 kernels (see x_pos)
    let xn: Vec<f32> = {
        let mut o = vec![0f32; k];
        order_x(Fmt::NvFp4, &x, &mut o);
        let _ = x_pos(Fmt::NvFp4, 0);
        o
    };
    let m = Mat { fmt: Fmt::NvFp4, q: &q, s: &s, factor: 1.0, rows, k };
    let weights = (rows * k) as f64;
    let time = |name: &str, np: usize, mut f: Box<dyn FnMut()>| {
        if !name.contains(&only[..]) {
            return;
        }
        // warm up, then time at least 0.4 s
        for _ in 0..2 {
            f();
        }
        let t = Instant::now();
        let mut n = 0u64;
        while t.elapsed().as_secs_f64() < 0.4 {
            f();
            n += 1;
        }
        let dt = t.elapsed().as_secs_f64() / n as f64;
        let gw = weights * np as f64 / dt / 1e9;
        println!("  {name:34} {:8.2} us  {:6.2} ns a (row, token)  {:6.2} Gweights/s  {:6.2} GB/s of codes and scales", dt * 1e6, dt * 1e9 / (rows * np) as f64, gw, weights * 0.5625 / dt / 1e9);
    };
    // the old T=1 kernel
    {
        let xn = xn.clone();
        time("dot_nvfp4 (checkpoint order), np 1", 1, Box::new(move || {
            let mut s = 0f32;
            for r in 0..rows {
                s += dot_row(&m, r, &xn);
            }
            black_box(s);
        }));
    }
    for np in [1usize, 2, 3, 4] {
        let (q2, s2) = (dq.clone(), ds.clone());
        let xs: Vec<Vec<f32>> = (0..np).map(|_| xo.clone()).collect();
        time(&format!("g4 dots, np {np}"), np, Box::new(move || {
            let xp: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut out = vec![0f32; 32 * np];
            let mut s = 0f32;
            let mut r = 0;
            while r < rows {
                let nr = (rows - r).min(32);
                // SAFETY: the buffers hold k / 2 and k / 16 bytes a row, and k floats a token
                unsafe { g4::rows(k, q2.as_ptr().add(r * k / 2), s2.as_ptr().add(r * k / 16), nr, &xp, &mut out[..nr * np]) };
                s += out[0];
                r += nr;
            }
            black_box(s);
        }));
    }
    // the old batched kernel (for context): rows decoded to f32, tiles
    let m = Mat { fmt: Fmt::NvFp4, q: &q, s: &s, factor: 1.0, rows, k };
    for np in [1usize, 2, 3, 4] {
        let xs: Vec<Vec<f32>> = (0..np).map(|_| x.clone()).collect();
        let mref = Mat { ..m };
        time(&format!("dot_rows (old batch), np {np}"), np, Box::new(move || {
            let xr: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
            let mut out = vec![0f32; 48 * 4];
            let mut s = 0f32;
            let mut r = 0;
            while r < rows {
                let nr = (rows - r).min(48);
                dot_rows(&mref, r, nr, &xr, &mut out[..nr * np]);
                s += out[0];
                r += nr;
            }
            black_box(s);
        }));
    }
}
