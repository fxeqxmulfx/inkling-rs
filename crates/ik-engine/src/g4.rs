//! The layout of the NVFP4 experts that the CPU engine computes with, and its kernels.
//!
//! The checkpoint keeps the 16 codes of a block of 16 values together (8 bytes), and a block has one scale. A row of k
//! values (k a multiple of 128) is here in groups of 8 blocks, 128 values: the codes of the 8 blocks are interleaved
//! over the 8 lanes of a vector, and a block's 16 values are one lane of 16 vectors. A lane's sum over them, times the
//! block's scale, gives the block's part of the product: the 8 scales are one vector. So the kernels need no widening of
//! scales or broadcasts of them, and a decode of 64 codes is 4 shuffles, 4 unpacks and 4 shifts (the checkpoint's order
//! needs 18 shuffles). The codes of a group are 64 bytes (two chunks of 32), and its scales 8 bytes, recoded (see
//! [`scale_code`]).
//!
//! The activations are in the same order ([`order_x`]): the vector of value i of a block is the 8 lanes of x of blocks
//! 0..8.

use crate::experts::{FP4X2, e4m3_abs};

/// Lane j's byte positions in a chunk of 32 bytes: those of vectors 0..4 of a set of 4, low nibbles in one, high in
/// the other (see [`kernels::dots`]).
const fn pos(j: usize, v: usize) -> usize {
    let base = if j < 4 { 2 * j } else { 2 * j + 8 };
    base + [0, 1, 8, 9][v]
}

/// The scale of a block, E4M3 magnitude, as the kernels decode it: the f32 (c << 20) + (118 << 23), which is the value
/// of a 3-bit mantissa c & 7 and an exponent of c >> 3, 0 for -9, exactly. Blocks whose scale is 0 have codes 0 (see
/// [`relayout_row`]).
pub fn scale_code(s: u8) -> u8 {
    static TABLE: std::sync::LazyLock<[u8; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|s| scale_code_of(s as u8)));
    TABLE[s as usize]
}

fn scale_code_of(s: u8) -> u8 {
    let v = e4m3_abs(s);
    if v == 0.0 {
        return 0;
    }
    let e = v.log2().floor() as i32;
    let m = (v / 2f32.powi(e) - 1.0) * 8.0;
    debug_assert!((0..8).contains(&(m as i32)) && m.fract() == 0.0);
    ((e + 9) * 8 + m as i32) as u8
}

/// A block's scale as the kernels use it.
#[inline]
pub fn scale_value(code: u8) -> f32 {
    f32::from_bits(((code as u32) << 20) + (118 << 23))
}

/// Recodes a row of `k` values (codes `q`, k / 2 bytes, scales `s`, k / 16) into the layout, at `dq` and `ds` of the same
/// sizes. A block whose scale is 0 has its codes zeroed (its product is 0 whichever they are).
pub fn relayout_row(k: usize, q: &[u8], s: &[u8], dq: &mut [u8], ds: &mut [u8]) {
    assert!(k.is_multiple_of(128) && q.len() == k / 2 && s.len() == k / 16 && dq.len() == k / 2 && ds.len() == k / 16);
    for g in 0..k / 128 {
        let (cq, cs) = (&q[64 * g..64 * g + 64], &s[8 * g..8 * g + 8]);
        let (out, dst) = (&mut dq[64 * g..64 * g + 64], &mut ds[8 * g..8 * g + 8]);
        let mut words = [0u64; 8];
        for j in 0..8 {
            dst[j] = scale_code(cs[j]);
            // a block's 16 codes, the nibbles of its 8 bytes in order
            words[j] = if e4m3_abs(cs[j]) == 0.0 { 0 } else { u64::from_le_bytes(cq[8 * j..8 * j + 8].try_into().unwrap()) };
        }
        for c in 0..2 {
            for (j, &w) in words.iter().enumerate() {
                let x = (w >> (32 * c)) as u32;
                for v in 0..4 {
                    let lo = (x >> (4 * v)) & 15;
                    let hi = (x >> (16 + 4 * v)) & 15;
                    out[32 * c + pos(j, v)] = (lo | hi << 4) as u8;
                }
            }
        }
    }
}

/// `x` (k values) in the order that [`dots`] takes it, into out[..k].
pub fn order_x(x: &[f32], out: &mut [f32]) {
    assert!(x.len().is_multiple_of(128) && out.len() >= x.len());
    for (xg, og) in x.chunks_exact(128).zip(out.chunks_exact_mut(128)) {
        for i in 0..16 {
            for j in 0..8 {
                og[8 * i + j] = xg[16 * j + i];
            }
        }
    }
}

/// Where value `i` of the activations goes in the order that [`dots`] takes it.
#[inline]
pub fn x_pos(i: usize) -> usize {
    (i & !127) | ((i & 15) << 3) | ((i >> 4) & 7)
}

/// The row's product with the activations `x` in their natural order: its definition, in the layout's terms (k a
/// multiple of 128; `q` and `s` as [`relayout_row`] makes them).
pub fn dot_ref(k: usize, q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f64;
    for g in 0..k / 128 {
        for j in 0..8 {
            let mut sum = 0f64;
            for i in 0..16 {
                let c = i / 8;
                let (v, hi) = ((i % 8) % 4, i % 8 >= 4);
                let b = q[64 * g + 32 * c + pos(j, v)];
                let code = if hi { b >> 4 } else { b & 15 };
                sum += FP4X2[code as usize] as f64 * 0.5 * x[128 * g + 16 * j + i] as f64;
            }
            acc += sum * scale_value(s[8 * g + j]) as f64;
        }
    }
    acc as f32
}

/// The dots of `rows` consecutive rows of `k` values (their codes at `q`, k / 2 bytes each, and scales at `s`, k / 16)
/// with up to 4 tokens' activations (`x[t]`, k values each in the order of [`order_x`]), into out[row * x.len() + t].
///
/// # Safety
/// The CPU has AVX2, FMA and F16C; `q` and `s` hold k / 2 and k / 16 bytes a row, and each of `x` k floats.
pub unsafe fn rows(k: usize, q: *const u8, s: *const u8, rows: usize, x: &[*const f32], out: &mut [f32]) {
    #[repr(align(32))]
    struct A(#[allow(dead_code)] [f32; 32]);
    let mut acc = std::mem::MaybeUninit::<A>::uninit();
    let groups = k / 128;
    let np = x.len();
    assert!(k.is_multiple_of(128) && groups > 0 && (1..=4).contains(&np) && out.len() >= rows * np);
    if rows == 0 {
        return;
    }
    let (xp, o, acc) = (x.as_ptr(), out.as_mut_ptr(), acc.as_mut_ptr() as *mut f32);
    let args = [q as usize, s as usize, groups, rows, o as usize, acc as usize];
    // SAFETY: as the caller says; the scratch holds 4 tokens' sums, 8 floats each, at a multiple of 32; the kernel reads
    // the words of `args` and the pointers of `xp`
    unsafe {
        match np {
            1 => kernels::rows::<1, 4>(args.as_ptr(), xp),
            2 => kernels::rows::<2, 4>(args.as_ptr(), xp),
            3 => kernels::rows::<3, 2>(args.as_ptr(), xp),
            _ => kernels::rows::<4, 2>(args.as_ptr(), xp),
        }
    }
}

/// The kernels, in kernite's x86: AVX2, FMA and F16C.
#[kernite_macros::kernels]
pub mod kernels {
    /// For `vpshufb`, in both lanes: the high byte of the bf16 of each E2M1 code (sign c & 8, magnitude c & 7), which
    /// is its value exactly: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    pub const E2M1_HI: [u8; 32] = [
        0x00, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0, 0x00, 0x3f, 0x3f,
        0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0,
    ];

    /// The low bytes of the same bf16s: those of codes 0-7 are those of 8-15, so 8 bytes, which `vpbroadcastq` puts in
    /// both halves of both lanes.
    pub const E2M1_LO: u64 = 0xc080_4000_c080_0000;

    /// The upper half of each 32-bit lane.
    pub const UPPER: [u32; 8] = [0xffff_0000; 8];

    /// What the recoded scales are added to: 118 << 23 (see `scale_code`).
    pub const BIAS: [u32; 8] = [0x3b00_0000; 8];

    /// The sum of the 8 floats of `sum`, into its float; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// `nrows` rows of the layout . the activations of NP tokens (in the layout's order): the words at `args` are the
    /// codes' address `q` (64 bytes a group and `groups` groups a row, row after row) and that of their scales `s` (8
    /// bytes a group), `groups`, `nrows`, the address `out` of the dots [rows][NP] and `acc`, the scratch of 8 floats for
    /// each token, at a multiple of 32. The tokens' vectors are at the addresses at `xp`. `groups` and `nrows` are 1 or more.
    ///
    /// A chunk of 32 bytes is 64 codes: its low nibbles give the bf16s of 4 vectors, and its high ones of 4 more, by two
    /// table lookups each and unpacking them into words; a word is a lane's bf16, whose low half of a dword gives one
    /// vector and the high half the next. The group's 16 vectors are each a value of each block, in lane j of block j:
    /// the 8 vectors of a chunk go to C chains of FMAs for one token, so that the chains, of several groups at once,
    /// keep the FMA units busy. A group's sums are added up, times the blocks' scales, to the sums of the row in `acc`.
    #[instances((1, 4), (2, 4), (3, 2), (4, 2))]
    pub unsafe extern "sysv64" fn rows<const NP: usize, const C: usize>(args: *const usize, xp: *const *const f32) {
        let (q, s, out, acc, groups, nrows): (gpr, gpr, gpr, gpr, gpr, gpr);
        mov(q, [args]);
        mov(s, [args + 8]);
        mov(groups, [args + 16]);
        mov(nrows, [args + 24]);
        mov(out, [args + 32]);
        mov(acc, [args + 40]);
        let (tlo, thi, nib): (ymm, ymm, ymm);
        let (m, n, l, t): (ymm, ymm, ymm, ymm);
        let a: [ymm; NP * C];
        let r1: [ymm; 1];
        let x: [gpr; NP];
        let (rew, cnt): (gpr, gpr);
        vpbroadcastq(tlo, [E2M1_LO]);
        vmovdqa(thi, [E2M1_HI]);
        vpbroadcastb(nib, [15u8]);
        for i in 0..NP {
            mov(x[i], [xp + 8 * i]);
        }
        mov(rew, groups);
        shl(rew, 9);
        label(row);
        if NP == 1 {
            vpxor(r1[0].xmm, r1[0].xmm, r1[0].xmm);
        } else {
            vpxor(m.xmm, m.xmm, m.xmm);
            for i in 0..NP {
                vmovups([acc + 32 * i], m);
            }
        }
        mov(cnt, groups);
        label(group);
        prefetcht0([q + 2048]);
        for c in 0..2 {
            note("the chunk's 64 codes: the low nibbles, then the high ones");
            vmovdqu(m, [q + 32 * c]);
            for h in 0..2 {
                if h == 0 {
                    vpand(n, m, nib);
                } else {
                    vpsrlw(m, m, 4);
                    vpand(n, m, nib);
                }
                note("the bf16s' low and high bytes, and the words of them");
                vpshufb(l, tlo, n);
                vpshufb(n, thi, n);
                vpunpckhbw(t, l, n);
                vpunpcklbw(l, l, n);
                note("the 4 vectors: the dwords' low words, shifted to the high half, and their high words");
                vpslld(n, l, 16);
                for i in 0..NP {
                    if c == 0 && h == 0 {
                        vmulps(a[i * C], n, [x[i] + 32 * (8 * c + 4 * h)]);
                    } else {
                        vfmadd231ps(a[i * C], n, [x[i] + 32 * (8 * c + 4 * h)]);
                    }
                }
                vpand(l, l, [UPPER]);
                for i in 0..NP {
                    if c == 0 && h == 0 {
                        vmulps(a[i * C + 1], l, [x[i] + 32 * (8 * c + 4 * h) + 32]);
                    } else if C == 4 {
                        vfmadd231ps(a[i * C + 1], l, [x[i] + 32 * (8 * c + 4 * h) + 32]);
                    } else {
                        vfmadd231ps(a[i * C + 1], l, [x[i] + 32 * (8 * c + 4 * h) + 32]);
                    }
                }
                vpslld(n, t, 16);
                for i in 0..NP {
                    if C == 4 {
                        if c == 0 && h == 0 {
                            vmulps(a[i * C + 2], n, [x[i] + 32 * (8 * c + 4 * h) + 64]);
                        } else {
                            vfmadd231ps(a[i * C + 2], n, [x[i] + 32 * (8 * c + 4 * h) + 64]);
                        }
                    } else {
                        vfmadd231ps(a[i * C], n, [x[i] + 32 * (8 * c + 4 * h) + 64]);
                    }
                }
                vpand(t, t, [UPPER]);
                for i in 0..NP {
                    if C == 4 {
                        if c == 0 && h == 0 {
                            vmulps(a[i * C + 3], t, [x[i] + 32 * (8 * c + 4 * h) + 96]);
                        } else {
                            vfmadd231ps(a[i * C + 3], t, [x[i] + 32 * (8 * c + 4 * h) + 96]);
                        }
                    } else {
                        vfmadd231ps(a[i * C + 1], t, [x[i] + 32 * (8 * c + 4 * h) + 96]);
                    }
                }
            }
        }
        note("the group's sums, each token's, times the blocks' scales, onto the row's sums");
        vpmovzxbd(n, [s]);
        vpslld(n, n, 20);
        vpaddd(n, n, [BIAS]);
        for i in 0..NP {
            if C == 4 {
                vaddps(a[4 * i], a[4 * i], a[4 * i + 1]);
                vaddps(a[4 * i + 2], a[4 * i + 2], a[4 * i + 3]);
                vaddps(a[4 * i], a[4 * i], a[4 * i + 2]);
            } else {
                vaddps(a[2 * i], a[2 * i], a[2 * i + 1]);
            }
            if NP == 1 {
                vfmadd231ps(r1[0], n, a[0]);
            } else {
                vmovups(l, [acc + 32 * i]);
                if C == 4 {
                    vfmadd231ps(l, n, a[4 * i]);
                } else {
                    vfmadd231ps(l, n, a[2 * i]);
                }
                vmovups([acc + 32 * i], l);
            }
        }
        add(q, 64);
        add(s, 8);
        for i in 0..NP {
            add(x[i], 512);
        }
        dec(cnt);
        jne(group);
        for i in 0..NP {
            if NP == 1 {
                hsum(r1[0], n);
                vmovss([out + 4 * i], r1[0].xmm);
            } else {
                vmovups(m, [acc + 32 * i]);
                hsum(m, n);
                vmovss([out + 4 * i], m.xmm);
            }
            sub(x[i], rew);
        }
        add(out, 4 * NP);
        dec(nrows);
        jne(row);
        ret();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::rnd;
    use crate::cpu_math::Simd;

    fn random_row(k: usize, odd_scales: bool, seed: &mut u64) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let q: Vec<u8> = (0..k / 2).map(|_| rnd(seed) as u8).collect();
        let s: Vec<u8> = (0..k / 16).map(|_| if odd_scales && rnd(seed) % 8 == 0 { (rnd(seed) % 8) as u8 } else { 0x20 + (rnd(seed) % 24) as u8 }).collect();
        let x: Vec<f32> = (0..k).map(|_| (rnd(seed) % 2000) as f32 / 1000.0 - 1.0).collect();
        (q, s, x)
    }

    /// The row by its definition in the checkpoint's order, in f64.
    fn reference(q: &[u8], s: &[u8], x: &[f32]) -> f64 {
        let mut acc = 0f64;
        for (b, &sc) in s.iter().enumerate() {
            for i in 16 * b..16 * b + 16 {
                let c = (q[i / 2] >> (4 * (i % 2))) & 15;
                acc += FP4X2[c as usize] as f64 * 0.5 * e4m3_abs(sc) as f64 * x[i] as f64;
            }
        }
        acc
    }

    #[test]
    fn scale_codes_are_exact() {
        for s in 0..128u8 {
            let v = e4m3_abs(s);
            if v == 0.0 {
                assert_eq!(scale_code(s), 0);
            } else {
                assert_eq!(scale_value(scale_code(s)), v, "scale {s}");
            }
        }
    }

    #[test]
    fn layout_matches_the_definition() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for k in [128, 256, 1152, 2304] {
            for odd in [false, true] {
                let (q, s, x) = random_row(k, odd, &mut seed);
                let (mut dq, mut ds) = (vec![0u8; k / 2], vec![0u8; k / 16]);
                relayout_row(k, &q, &s, &mut dq, &mut ds);
                let want = reference(&q, &s, &x);
                let got = dot_ref(k, &dq, &ds, &x) as f64;
                assert!((got - want).abs() <= 1e-6 * (1.0 + want.abs()), "k {k}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn kernels_match_the_reference() {
        let Some(_simd) = Simd::detect() else { return };
        let mut seed = 0xfeed_face_cafe_beefu64;
        for k in [128, 256, 1152, 2304] {
            for trial in 0..4 {
                let (q, s, x0) = random_row(k, trial % 2 == 0, &mut seed);
                let (mut dq, mut ds) = (vec![0u8; k / 2], vec![0u8; k / 16]);
                relayout_row(k, &q, &s, &mut dq, &mut ds);
                // 4 tokens of their own activations
                let xs: Vec<Vec<f32>> = (0..4)
                    .map(|t| if t == 0 { x0.clone() } else { (0..k).map(|_| (rnd(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect() })
                    .collect();
                let ordered: Vec<Vec<f32>> = xs
                    .iter()
                    .map(|x| {
                        let mut o = vec![0f32; k];
                        order_x(x, &mut o);
                        for (i, &v) in x.iter().enumerate() {
                            assert_eq!(o[x_pos(i)], v);
                        }
                        o
                    })
                    .collect();
                for np in 1..=4 {
                    let xp: Vec<*const f32> = ordered[..np].iter().map(|o| o.as_ptr()).collect();
                    let mut out = vec![0f32; np];
                    // SAFETY: the buffers hold what dots reads, and the CPU has the features (detect)
                    unsafe { rows(k, dq.as_ptr(), ds.as_ptr(), 1, &xp, &mut out) };
                    for t in 0..np {
                        let want = reference(&q, &s, &xs[t]);
                        let l1: f64 = (0..k)
                            .map(|i| {
                                let c = (q[i / 2] >> (4 * (i % 2))) & 15;
                                (FP4X2[c as usize] as f64 * 0.5 * e4m3_abs(s[i / 16]) as f64 * xs[t][i] as f64).abs()
                            })
                            .sum();
                        assert!((out[t] as f64 - want).abs() <= 2e-6 * (1.0 + l1), "k {k} np {np} token {t}: {} vs {want}", out[t]);
                    }
                }
            }
        }
    }
}
