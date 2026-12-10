//! MXFP8 matrices. The checkpoint keeps a row's E4M3 codes in order, a byte each, and a UE8M0 scale, `2^(s - 127)`, for
//! each block of 32.
//!
//! The layout keeps a group of 64 values, 2 blocks, in 66 bytes: 64 of codes, value `8 j + v` of the group at byte `8
//! v + j`, so that each 8 bytes are a vector whose lane `j` is values `8 j + v`, and the 2 blocks' scales.

/// The bytes of a group: 64 of codes, then 2 of scales.
pub const GROUP: usize = 66;

/// The value of E4M3 code `c`: the sign `c & 0x80`, and the magnitude `2^(e - 7) (1 + m / 8)`, or `m 2^-9` where `e` is
/// 0.
pub fn e4m3(c: u8) -> f32 {
    let m = crate::nvfp4::e4m3_abs(c);
    if c & 0x80 == 0 { m } else { -m }
}

/// A row of a multiple of 64 values in the layout, into `out`, from the checkpoint's `codes` and `scales` of it.
pub(crate) fn lay(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    let groups = scales.len() / 2;
    assert!(codes.len() == 64 * groups && scales.len() == 2 * groups && out.len() == GROUP * groups);
    for ((q, s), o) in
        codes.as_chunks::<64>().0.iter().zip(scales.as_chunks::<2>().0).zip(out.as_chunks_mut::<GROUP>().0)
    {
        for j in 0..8 {
            for v in 0..8 {
                o[8 * v + j] = q[8 * j + v];
            }
        }
        o[64..].copy_from_slice(s);
    }
}

/// `y[r][t] = factor (row r . token t)`, as [`Format::rows`](crate::Format::rows) says. A scale of `2^120` or more is
/// not taken.
pub(crate) fn rows(w: &[u8], x: &[f32], y: &mut [f32], np: usize, factor: f32) {
    match np {
        1 => kernels::rows::<1>(w, x, y, factor),
        2 => kernels::rows::<2>(w, x, y, factor),
        4 => kernels::rows::<4>(w, x, y, factor),
        _ => panic!("the product takes 1, 2 or 4 tokens, not {np}"),
    }
}

#[kernite_macros::kernels]
mod kernels {
    /// The sum of the 8 floats of `sum`, into its first; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// The rows of a matrix in the layout, `w` `[rows][groups][66]`, times the activations of `NP` tokens in its order,
    /// `x` `[groups][8][NP][8]`, into `y` `[rows][NP]`, each times `factor`: as many rows as `y` has room for, each of
    /// as many groups as `x` holds, while `w` has them.
    ///
    /// A chunk of 32 bytes is 4 vectors. A code in the high byte of an f16, shifted right by one with its sign and its
    /// second bit cleared, is its value times 2^-8, exactly, and `vcvtph2ps` makes it a float; the scale's float is of
    /// the exponent `s + 8`, which gives the 2^8 back. Each token has 4 / NP chains of FMAs, so that 4 run at once. A
    /// group's sums, times its scales, each lane's that of its block, go to the row's. As it reads a chunk it asks for
    /// the bytes 512 on, which the CPU fetches late else: a node's step of one expert of a token took 104 microseconds
    /// without and 83 with.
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
        lea(end, [k + 64 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 66]);
        cmp(end, w.len);
        ja(done);
        for q in 0..2 {
            note("the chunk's 4 vectors as f16s: the low bytes of each lane, then the high ones");
            vmovdqu(m, [w + i + 32 * q]);
            prefetcht0([w + i + 32 * q + 512]);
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
        note("the group's sums of each token, times the blocks' scales, four lanes each, onto the row's");
        vpbroadcastw(m, [w + i + 64]);
        vpshufb(
            m,
            m,
            [[
                0x8080_8000u32,
                0x8080_8000,
                0x8080_8000,
                0x8080_8000,
                0x8080_8001,
                0x8080_8001,
                0x8080_8001,
                0x8080_8001,
            ]],
        );
        vpaddd(m, m, [[8u32; 8]]);
        vpslld(m, m, 23);
        for p in 0..NP {
            for c in 1..4 / NP {
                vaddps(a[p * (4 / NP)], a[p * (4 / NP)], a[p * (4 / NP) + c]);
            }
            vfmadd231ps(s[p], m, a[p * (4 / NP)]);
        }
        add(i, 66);
        add(k, 64 * NP);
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
    use crate::Format;
    use crate::tests::{bytes, check};

    /// Each row, as the checkpoint's codes and scales say; the subnormal codes among them, and the least scale and
    /// large ones.
    #[test]
    fn the_kernel_gives_each_row_times_each_token() {
        let (count, k) = (3, 320);
        // E4M3's NaN, 0x7f and 0xff, is no weight's code.
        let codes: Vec<u8> = bytes(1, count * k).iter().map(|&c| if c & 0x7f == 0x7f { 0x7e } else { c }).collect();
        let mut scales: Vec<u8> = bytes(2, count * k / 32).iter().map(|s| 100 + s % 40).collect();
        scales[0] = 0;
        scales[1] = 200;
        let value = |r: usize, i: usize| {
            f64::from(e4m3(codes[r * k + i])) * 2f64.powi(i32::from(scales[(r * k + i) / 32]) - 127)
        };
        check(Format::Mxfp8, count, k, &codes, &scales, value);
    }
}
