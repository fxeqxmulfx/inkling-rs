//! NVFP4 matrices. The checkpoint keeps a row in blocks of 16 values: a block's E2M1 codes in 8 bytes, value `2 b` in
//! the low nibble of byte `b`, and its E4M3 scale in a byte of its own; the expert's factor multiplies them all.
//!
//! The layout keeps a group of 64 values, 4 blocks, in 36 bytes: 32 of codes, in which byte [`pos`]`(j, v)` has value
//! `8 j + v` of the group in its low nibble and `8 j + v + 4` in its high one, and the 4 blocks' scales, recoded by
//! [`scale_code`]. A decode of a group is 4 shuffles, 4 unpacks and 4 shifts: the shuffles give the bf16s of the codes,
//! and an unpack and a shift a vector of floats of them, whose lane `j` is value `8 j + v`.

/// The bytes of a group: 32 of codes, then 4 of scales.
pub const GROUP: usize = 36;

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

/// The byte of a group's codes whose nibbles are lane `j`'s values `v` and `v + 4`: the decode takes the bytes of each
/// half of the 32 two at a time, and the pairs 8 bytes apart.
pub const fn pos(j: usize, v: usize) -> usize {
    let base = if j < 4 { 2 * j } else { 2 * j + 8 };
    base + [0, 1, 8, 9][v]
}

/// A row of a multiple of 64 values in the layout, into `out`, from the checkpoint's `codes` and `scales` of it.
pub(crate) fn lay(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    let groups = scales.len() / 4;
    assert!(codes.len() == 32 * groups && scales.len() == 4 * groups && out.len() == GROUP * groups);
    for ((q, s), o) in
        codes.as_chunks::<32>().0.iter().zip(scales.as_chunks::<4>().0).zip(out.as_chunks_mut::<GROUP>().0)
    {
        for j in 0..8 {
            let x = if s[j / 2] & 0x7f == 0 { 0 } else { u32::from_le_bytes([0, 1, 2, 3].map(|b| q[4 * j + b])) };
            for v in 0..4 {
                o[pos(j, v)] = (x >> (4 * v) & 15 | (x >> (4 * v + 16) & 15) << 4) as u8;
            }
        }
        for (o, &s) in o[32..].iter_mut().zip(s) {
            *o = scale_code(s);
        }
    }
}

/// `y[r][t] = factor (row r . token t)`, as [`Format::rows`](crate::Format::rows) says.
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

    /// The rows of a matrix in the layout, `w` `[rows][groups][36]`, times the activations of `NP` tokens in its order,
    /// `x` `[groups][8][NP][8]`, into `y` `[rows][NP]`, each times `factor`: as many rows as `y` has room for, each of
    /// as many groups as `x` holds, while `w` has them.
    ///
    /// The low nibbles of the 32 bytes of codes give the bf16s of 4 vectors, and their high ones of 4 more, by two
    /// table lookups each, of the high and the low bytes, unpacked into words; the low word of each lane, shifted up,
    /// is a vector's float, and the high one, masked, the next's. Each token has 4 / NP chains of FMAs, so that 4 run
    /// at once. A group's sums, times its scales, each lane's that of its block, go to the row's. As it reads a group's
    /// codes it asks for the bytes 512 on, which the CPU fetches late else: a node's step of one expert of a token took
    /// 65 microseconds without and 56 with.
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
        lea(end, [k + 64 * NP]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 36]);
        cmp(end, w.len);
        ja(done);
        note("the group's 64 codes: the low nibbles, then the high ones");
        vmovdqu(m, [w + i]);
        prefetcht0([w + i + 512]);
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
                let at = 4 * h + v;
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
        note("the group's sums of each token, times the blocks' scales, two lanes each, onto the row's");
        vpbroadcastd(n, [w + i + 32]);
        vpshufb(
            n,
            n,
            [[
                0x8080_8000u32,
                0x8080_8000,
                0x8080_8001,
                0x8080_8001,
                0x8080_8002,
                0x8080_8002,
                0x8080_8003,
                0x8080_8003,
            ]],
        );
        vpslld(n, n, 20);
        vpaddd(n, n, [[0x3b00_0000u32; 8]]);
        for p in 0..NP {
            for c in 1..4 / NP {
                vaddps(a[p * (4 / NP)], a[p * (4 / NP)], a[p * (4 / NP) + c]);
            }
            vfmadd231ps(s[p], n, a[p * (4 / NP)]);
        }
        add(i, 36);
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

    #[test]
    fn a_scale_code_is_the_scale_exactly() {
        for s in 1..=0x7e_u8 {
            assert_eq!(scale_value(scale_code(s)), e4m3_abs(s), "{s:#x}");
        }
    }

    /// Each row, as the checkpoint's codes and scales say; a scale of 0, which the checkpoint has where a block is all
    /// 0, and one with its sign, which is left out, among them.
    #[test]
    fn the_kernel_gives_each_row_times_each_token() {
        let (count, k) = (5, 320);
        let codes = bytes(1, count * k / 2);
        let mut scales: Vec<u8> = bytes(2, count * k / 16).iter().map(|s| s & 0x7f).collect();
        scales[3] = 0;
        scales[7] = 0x80 | 0x38;
        let value = |r: usize, i: usize| {
            let c = codes[(r * k + i) / 2] >> (4 * (i % 2)) & 15;
            f64::from(e2m1(c)) * f64::from(e4m3_abs(scales[(r * k + i) / 16]))
        };
        check(Format::Nvfp4, count, k, &codes, &scales, value);
    }
}
