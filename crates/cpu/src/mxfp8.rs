//! MXFP8 matrices. The checkpoint keeps a row's E4M3 codes in order, a byte each, and a UE8M0 scale, `2^(s - 127)`, for
//! each block of 32.
//!
//! The layout takes a row in groups of 8 blocks, 256 values, of 264 bytes: 256 of codes, value `i` of block `j` at
//! byte `8 i + j`, so that each 8 bytes are a vector whose lane `j` is block `j`'s, and the 8 blocks' scales. A lane's
//! sum over the 32 vectors, times its block's scale, is the block's part of the product. [`order`] puts the activations
//! in the same order.

/// The bytes of a group: 256 of codes, then 8 of scales.
pub const GROUP: usize = 264;

/// The value of E4M3 code `c`: the sign `c & 0x80`, and the magnitude `2^(e - 7) (1 + m / 8)`, or `m 2^-9` where `e` is
/// 0.
pub fn e4m3(c: u8) -> f32 {
    let m = crate::nvfp4::e4m3_abs(c);
    if c & 0x80 == 0 { m } else { -m }
}

/// A matrix of `rows` rows of `k` values in the layout, from the checkpoint's `codes` [rows][k] and `scales`
/// [rows][k / 32]. `k` is a multiple of 256.
pub fn layout(rows: usize, k: usize, codes: &[u8], scales: &[u8]) -> Vec<u8> {
    assert!(k.is_multiple_of(256), "an MXFP8 row of {k} values is no whole number of groups of 256");
    assert!(codes.len() == rows * k && scales.len() == rows * k / 32, "{rows} rows of {k} values in MXFP8");
    let mut out = vec![0; rows * k / 256 * GROUP];
    for ((q, s), o) in
        codes.as_chunks::<256>().0.iter().zip(scales.as_chunks::<8>().0).zip(out.as_chunks_mut::<GROUP>().0)
    {
        for i in 0..32 {
            for j in 0..8 {
                o[8 * i + j] = q[32 * j + i];
            }
        }
        o[256..].copy_from_slice(s);
    }
    out
}

/// The activations of `x.len()` tokens, 1, 2 or 4, each of `k` values, in the layout's order, into `out` [k x.len()]:
/// vector `i` of group `g` of token `t` is the 8 floats at `8 ((32 g + i) np + t)`, whose lane `j` is value `i` of block
/// `j` of the group.
pub fn order(x: &[&[f32]], out: &mut [f32]) {
    let (np, k) = (x.len(), x.first().map_or(0, |x| x.len()));
    assert!(matches!(np, 1 | 2 | 4) && k.is_multiple_of(256), "{np} tokens of {k} values");
    assert!(x.iter().all(|x| x.len() == k) && out.len() == k * np, "{np} tokens of {k} values into {}", out.len());
    for (t, x) in x.iter().enumerate() {
        for (g, x) in x.as_chunks::<256>().0.iter().enumerate() {
            for i in 0..32 {
                for j in 0..8 {
                    out[8 * ((32 * g + i) * np + t) + j] = x[32 * j + i];
                }
            }
        }
    }
}

/// `y[r][t] = factor (row r . token t)` for the rows of a matrix in the layout, `w`, and the activations of `np` tokens
/// in its order, `x` from [`order`]: as many rows as `y` has room for, while `w` has them. A scale of `2^120` or more
/// is not taken.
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

    /// The rows of a matrix in the layout, `w` [rows][groups][264], times the activations of `NP` tokens in its order,
    /// `x` [groups][32][NP][8], into `y` [rows][NP], each times `factor`: as many rows as `y` has room for, each of as
    /// many groups as `x` holds, while `w` has them.
    ///
    /// A chunk of 32 bytes is 4 vectors. A code in the high byte of an f16, shifted right by one with its sign and its
    /// second bit cleared, is its value times 2^-8, exactly, and `vcvtph2ps` makes it a float; the scale's float is of
    /// the exponent `s + 8`, which gives the 2^8 back. Each token has 4 / NP chains of FMAs, so that 4 run at once. A
    /// group's sums, times its 8 scales, go to the row's.
    #[instances(1, 2, 4)]
    pub extern "sysv64" fn rows<const NP: usize>(w: &[u8], x: &[f32], y: &mut [f32], factor: f32) {
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let (z, mask, m, lo, hi, f): (ymm, ymm, ymm, ymm, ymm, ymm);
        let a: [ymm; 4];
        let s: [ymm; NP];
        zero(z);
        vpbroadcastw(mask, [0xbf80u16]);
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
        lea(end, [k + 256 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 264]);
        cmp(end, w.len);
        ja(done);
        for q in 0..8 {
            note("the chunk's 4 vectors as f16s: the low bytes of each lane, then the high ones");
            vmovdqu(m, [w + i + 32 * q]);
            vpunpcklbw(lo, z, m);
            vpunpckhbw(hi, z, m);
            vpsraw(lo, lo, 1);
            vpand(lo, lo, mask);
            vpsraw(hi, hi, 1);
            vpand(hi, hi, mask);
            for v in 0..4 {
                // Vector `v` of the 4: the low lane of `lo`, of `hi`, then their high lanes.
                if v == 0 {
                    vcvtph2ps(f, lo.xmm);
                } else if v == 1 {
                    vcvtph2ps(f, hi.xmm);
                } else if v == 2 {
                    vextracti128(lo.xmm, lo, 1);
                    vcvtph2ps(f, lo.xmm);
                } else {
                    vextracti128(hi.xmm, hi, 1);
                    vcvtph2ps(f, hi.xmm);
                }
                let at = 4 * q + v;
                for p in 0..NP {
                    let chain = p * (4 / NP) + at % (4 / NP);
                    if at < 4 / NP {
                        vmulps(a[chain], f, [x + k * 4 + 32 * (at * NP + p)]);
                    } else {
                        vfmadd231ps(a[chain], f, [x + k * 4 + 32 * (at * NP + p)]);
                    }
                }
            }
        }
        note("the group's sums of each token, times the blocks' scales, onto the row's");
        vpmovzxbd(m, [w + i + 256]);
        vpaddd(m, m, [[8u32; 8]]);
        vpslld(m, m, 23);
        for p in 0..NP {
            for c in 1..4 / NP {
                vaddps(a[p * (4 / NP)], a[p * (4 / NP)], a[p * (4 / NP) + c]);
            }
            vfmadd231ps(s[p], m, a[p * (4 / NP)]);
        }
        add(i, 264);
        add(k, 256 * NP);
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

    /// Each row of a matrix, times 1, 2 and 4 tokens, as the checkpoint's codes and scales say, up to the rounding of
    /// floats; the subnormal codes among them, and the least scale and large ones.
    #[test]
    fn the_kernel_gives_each_row_times_each_token() {
        let (count, k) = (3, 512);
        // E4M3's NaN, 0x7f and 0xff, is no weight's code.
        let codes: Vec<u8> = bytes(1, count * k).iter().map(|&c| if c & 0x7f == 0x7f { 0x7e } else { c }).collect();
        let mut scales: Vec<u8> = bytes(2, count * k / 32).iter().map(|s| 100 + s % 40).collect();
        scales[0] = 0;
        scales[1] = 200;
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
                    let mut want = 0.0;
                    for (i, &x) in x.iter().enumerate() {
                        let scale = 2f64.powi(i32::from(scales[r * k / 32 + i / 32]) - 127);
                        want += f64::from(e4m3(codes[r * k + i])) * scale * f64::from(x);
                    }
                    want *= 0.75;
                    let got = f64::from(y[r * np + t]);
                    assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "np {np} row {r} token {t}: {got} {want}");
                }
            }
        }
    }
}
