//! NVFP4 matrices. The checkpoint keeps a row in blocks of 16 values: a block's E2M1 codes in 8 bytes, element `2j` in
//! the low nibble of byte `j`, and its E4M3 scale in a byte of its own; the expert's factor multiplies them all.
//!
//! The layout takes a row in groups of 8 blocks, 128 values, of 72 bytes: 64 of codes, interleaved so that lane `j` of
//! each of 16 vectors is block `j`'s, and the 8 blocks' scales, recoded by [`scale_code`]. A lane's sum over the 16
//! vectors, times its block's scale, is the block's part of the product, so the 8 scales are one vector, and a decode
//! of 64 codes is 4 shuffles, 4 unpacks and 4 shifts. [`order`] puts the activations in the same order.

use std::array;

/// The bytes of a group: 64 of codes, then 8 of scales.
pub const GROUP: usize = 72;

/// The value of E2M1 code `c`: the sign `c & 8` and the magnitude `c & 7` of 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
pub fn e2m1(c: u8) -> f32 {
    let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(c & 7)];
    if c & 8 == 0 { m } else { -m }
}

/// The magnitude of E4M3 scale `s`, its sign left out: `2^(e - 7) (1 + m / 8)`, or `m 2^-9` where `e` is 0.
pub fn e4m3_abs(s: u8) -> f32 {
    let (e, m) = (i32::from(s >> 3 & 15), f32::from(s & 7));
    if e == 0 { m * 2f32.powi(-9) } else { 2f32.powi(e - 7) * (1.0 + m / 8.0) }
}

/// A scale as the kernel reads it, a byte: `(e + 9) 8 + m` of its magnitude `2^e (1 + m / 8)`, of which the kernel
/// makes the float `(code << 20) + (118 << 23)`, [`scale_value`], exactly. A scale of 0 is code 0, and the layout makes
/// the codes of its block 0, so that the block adds 0.
pub fn scale_code(s: u8) -> u8 {
    let (e, m) = (s >> 3 & 15, s & 7);
    if e > 0 {
        (e + 2) * 8 + m
    } else if m == 0 {
        0
    } else {
        // m 2^-9 is 2^(top - 9) (1 + rest / 8), `top` the highest bit of m.
        let top = 7 - m.leading_zeros() as u8;
        top * 8 + ((m << (3 - top)) - 8)
    }
}

/// The float the kernel makes of a scale's code.
pub fn scale_value(code: u8) -> f32 {
    f32::from_bits((u32::from(code) << 20) + (118 << 23))
}

/// Where the kernel finds lane `j` of vector `v` of a set of 4 in a chunk of 32 bytes, the low nibble of one vector's
/// code and the high nibble of the next set's.
const fn pos(j: usize, v: usize) -> usize {
    let base = if j < 4 { 2 * j } else { 2 * j + 8 };
    base + [0, 1, 8, 9][v]
}

/// A matrix of `rows` rows of `k` values in the layout, from the checkpoint's `codes` [rows][k / 2] and `scales`
/// [rows][k / 16]. `k` is a multiple of 128.
pub fn layout(rows: usize, k: usize, codes: &[u8], scales: &[u8]) -> Vec<u8> {
    assert!(k.is_multiple_of(128), "an NVFP4 row of {k} values is no whole number of groups of 128");
    assert!(codes.len() == rows * k / 2 && scales.len() == rows * k / 16, "{rows} rows of {k} values in NVFP4");
    let mut out = vec![0; rows * k / 128 * GROUP];
    for ((q, s), o) in
        codes.as_chunks::<64>().0.iter().zip(scales.as_chunks::<8>().0).zip(out.as_chunks_mut::<GROUP>().0)
    {
        let blocks: [u64; 8] = array::from_fn(|j| {
            let bytes = array::from_fn(|b| q[8 * j + b]);
            if s[j] & 0x7f == 0 { 0 } else { u64::from_le_bytes(bytes) }
        });
        // Chunk `c` holds values 8c to 8c + 7 of each block: those of vector `v` and `v + 4` share a byte.
        for c in 0..2 {
            for (j, &b) in blocks.iter().enumerate() {
                let x = (b >> (32 * c)) as u32;
                for v in 0..4 {
                    let (lo, hi) = (x >> (4 * v) & 15, x >> (16 + 4 * v) & 15);
                    o[32 * c + pos(j, v)] = (lo | hi << 4) as u8;
                }
            }
        }
        for (o, &s) in o[64..].iter_mut().zip(s) {
            *o = scale_code(s);
        }
    }
    out
}

/// The activations of `x.len()` tokens, 1, 2 or 4, each of `k` values, in the layout's order, into `out` [k x.len()]:
/// vector `i` of group `g` of token `t` is the 8 floats at `8 ((16 g + i) np + t)`, whose lane `j` is value `i` of block
/// `j` of the group.
pub fn order(x: &[&[f32]], out: &mut [f32]) {
    let (np, k) = (x.len(), x.first().map_or(0, |x| x.len()));
    assert!(matches!(np, 1 | 2 | 4) && k.is_multiple_of(128), "{np} tokens of {k} values");
    assert!(x.iter().all(|x| x.len() == k) && out.len() == k * np, "{np} tokens of {k} values into {}", out.len());
    for (t, x) in x.iter().enumerate() {
        for (g, x) in x.as_chunks::<128>().0.iter().enumerate() {
            for i in 0..16 {
                for j in 0..8 {
                    out[8 * ((16 * g + i) * np + t) + j] = x[16 * j + i];
                }
            }
        }
    }
}

/// `y[r][t] = factor (row r . token t)` for the rows of a matrix in the layout, `w`, and the activations of `np` tokens
/// in its order, `x` from [`order`]: as many rows as `y` has room for, while `w` has them.
pub fn rows(w: &[u8], x: &[f32], y: &mut [f32], np: usize, factor: f32) {
    match np {
        1 => kernels::rows::<1>(w, x, y, factor),
        2 => kernels::rows::<2>(w, x, y, factor),
        4 => kernels::rows::<4>(w, x, y, factor),
        _ => panic!("the product takes 1, 2 or 4 tokens, not {np}"),
    }
}

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of the 8 floats of `sum`, into its first; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// The rows of a matrix in the layout, `w` [rows][groups][72], times the activations of `NP` tokens in its order,
    /// `x` [groups][16][NP][8], into `y` [rows][NP], each times `factor`: as many rows as `y` has room for, each of as
    /// many groups as `x` holds, while `w` has them.
    ///
    /// A chunk of 32 bytes is 64 codes: its low nibbles give the bf16s of 4 vectors, and its high ones of 4 more, by
    /// two table lookups each, the high and the low bytes, unpacked into words; the low word of each lane, shifted up,
    /// is a vector's float, and the high one, masked, the next's. Each token has 4 / NP chains of FMAs, so that 4 run
    /// at once. A group's sums, times its 8 scales, go to the row's.
    #[instances(1, 2, 4)]
    pub extern "sysv64" fn rows<const NP: usize>(w: &[u8], x: &[f32], y: &mut [f32], factor: f32) {
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let (tlo, thi, nib, m, n, l, t): (ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let a: [ymm; 4];
        let s: [ymm; NP];
        note("the low and the high bytes of the bf16s of the 16 codes, and the mask of a nibble");
        vpbroadcastq(tlo, [[0xc080_4000_c080_0000u64]]);
        vmovdqu(
            thi,
            [[
                0x00u8, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0, 0x00,
                0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0,
            ]],
        );
        vpbroadcastb(nib, [15u8]);
        zero(i);
        zero(r);
        label(row);
        lea(end, [r + NP]);
        cmp(end, y.len);
        ja(done);
        for p in 0..NP {
            zero(s[p]);
        }
        zero(k);
        label(group);
        lea(end, [k + 128 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 72]);
        cmp(end, w.len);
        ja(done);
        for c in 0..2 {
            note("the chunk's 64 codes: the low nibbles, then the high ones");
            vmovdqu(m, [w + i + 32 * c]);
            for h in 0..2 {
                if h == 1 {
                    vpsrlw(m, m, 4);
                }
                vpand(n, m, nib);
                vpshufb(l, tlo, n);
                vpshufb(n, thi, n);
                vpunpckhbw(t, l, n);
                vpunpcklbw(l, l, n);
                for v in 0..4 {
                    // Vector `v` of the 4: the low words of `l`, its high ones, the low words of `t`, its high ones.
                    if v == 0 {
                        vpslld(n, l, 16);
                    } else if v == 1 {
                        vpand(l, l, [[0xffff_0000u32; 8]]);
                    } else if v == 2 {
                        vpslld(n, t, 16);
                    } else {
                        vpand(t, t, [[0xffff_0000u32; 8]]);
                    }
                    let at = 8 * c + 4 * h + v;
                    for p in 0..NP {
                        let chain = p * (4 / NP) + at % (4 / NP);
                        if at < 4 / NP {
                            if v == 0 || v == 2 {
                                vmulps(a[chain], n, [x + k * 4 + 32 * (at * NP + p)]);
                            } else if v == 1 {
                                vmulps(a[chain], l, [x + k * 4 + 32 * (at * NP + p)]);
                            } else {
                                vmulps(a[chain], t, [x + k * 4 + 32 * (at * NP + p)]);
                            }
                        } else if v == 0 || v == 2 {
                            vfmadd231ps(a[chain], n, [x + k * 4 + 32 * (at * NP + p)]);
                        } else if v == 1 {
                            vfmadd231ps(a[chain], l, [x + k * 4 + 32 * (at * NP + p)]);
                        } else {
                            vfmadd231ps(a[chain], t, [x + k * 4 + 32 * (at * NP + p)]);
                        }
                    }
                }
            }
        }
        note("the group's sums of each token, times the blocks' scales, onto the row's");
        vpmovzxbd(n, [w + i + 64]);
        vpslld(n, n, 20);
        vpaddd(n, n, [[0x3b00_0000u32; 8]]);
        for p in 0..NP {
            for c in 1..4 / NP {
                vaddps(a[p * (4 / NP)], a[p * (4 / NP)], a[p * (4 / NP) + c]);
            }
            vfmadd231ps(s[p], n, a[p * (4 / NP)]);
        }
        add(i, 72);
        add(k, 128 * NP);
        jmp(group);
        label(stored);
        for p in 0..NP {
            hsum(s[p], m);
            vmulss(s[p].xmm, s[p].xmm, factor);
            vmovss([y + r * 4 + 4 * p], s[p].xmm);
        }
        add(r, NP);
        jmp(row);
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The product of a row of the checkpoint's NVFP4, `codes` and `scales`, with `x`, in f64.
    fn dot(codes: &[u8], scales: &[u8], x: &[f32], factor: f32) -> f64 {
        let mut sum = 0.0;
        for (i, &x) in x.iter().enumerate() {
            let c = codes[i / 2] >> (4 * (i % 2)) & 15;
            sum += f64::from(e2m1(c)) * f64::from(e4m3_abs(scales[i / 16])) * f64::from(x);
        }
        sum * f64::from(factor)
    }

    /// Bytes from a seed, the same on every machine: xorshift64*.
    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn a_scale_code_is_the_scale_exactly() {
        for s in 0..=0x7e_u8 {
            if s != 0 {
                assert_eq!(scale_value(scale_code(s)), e4m3_abs(s), "{s:#x}");
            }
        }
    }

    /// Each row of a matrix, times 1, 2 and 4 tokens, as the checkpoint's codes and scales say, up to the rounding of
    /// floats; a scale of 0, which the checkpoint has where a block is all 0, and negative ones among them.
    #[test]
    fn the_kernel_gives_each_row_times_each_token() {
        let (count, k) = (5, 384);
        let codes = bytes(1, count * k / 2);
        let mut scales: Vec<u8> = bytes(2, count * k / 16).iter().map(|s| s & 0x7f).collect();
        scales[3] = 0;
        scales[7] = 0x80 | 0x38;
        let w = layout(count, k, &codes, &scales);
        let x: Vec<Vec<f32>> =
            (0..4).map(|t| bytes(3 + t, k).iter().map(|&b| f32::from(b) / 64.0 - 2.0).collect()).collect();
        for np in [1, 2, 4] {
            let xs: Vec<&[f32]> = x.iter().take(np).map(Vec::as_slice).collect();
            let mut ordered = vec![0.0; k * np];
            order(&xs, &mut ordered);
            let mut y = vec![f32::NAN; count * np];
            rows(&w, &ordered, &mut y, np, 0.75);
            for r in 0..count {
                for (t, x) in xs.iter().enumerate() {
                    let want = dot(&codes[r * k / 2..][..k / 2], &scales[r * k / 16..][..k / 16], x, 0.75);
                    let got = f64::from(y[r * np + t]);
                    assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "np {np} row {r} token {t}: {got} {want}");
                }
            }
        }
    }
}
