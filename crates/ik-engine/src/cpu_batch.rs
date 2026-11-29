//! CPU expert rows against many tokens (prefill): each row is decoded once to f32, then multiplied with each token's
//! activations.

use crate::cpu::{dot_row_scalar, simd};
use crate::experts::{Fmt, Mat};
use crate::x86::kernels;

/// Vectors of k in a block of dot_rows: the block of 3 decoded rows (6 KB) stays in L1 while each group of 4 tokens
/// passes it.
const KB: usize = 64;

/// Three decoded rows of up to 4096 values, 512 vectors apart, at a multiple of 32 as the kernels read them.
#[repr(C, align(32))]
pub(crate) struct Rows(pub(crate) [f32; 3 * 4096]);

/// The sums of a tile of 3 rows and 4 tokens, [3][4] vectors of 8, at a multiple of 32.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct Tile(pub(crate) [f32; 96]);

/// out[j * xs.len() + i] = row r0 + j of `m` . xs[i], for the rows j in 0..nr and each token i (k values each), the
/// expert's factor left out. The rows are decoded 3 at a time, and taken against 4 tokens at a time with the 12 sums
/// in registers: 7 loads for 12 FMAs, and each token's vector loaded once for the 3 rows.
pub fn dot_rows(m: &Mat, r0: usize, nr: usize, xs: &[&[f32]], out: &mut [f32]) {
    let nt = xs.len();
    assert!(r0 + nr <= m.rows && out.len() >= nr * nt && xs.iter().all(|x| x.len() >= m.k), "rows {r0}+{nr} of {}, {} outputs for {nt} tokens", m.rows, out.len());
    #[cfg(target_arch = "x86_64")]
    if simd() && m.k <= 4096 && m.k % 64 == 0 {
        // SAFETY: the features are present; each x holds k values; a row's codes are k / 2 or k bytes, a multiple of
        // 32, and each decoded row is k / 8 vectors of the 512, at a multiple of 32; an NVFP4 row has a scale for each
        // 8 bytes of its codes (checked), an MXFP8 row the codes of its scales
        unsafe {
            let mut buf = std::mem::MaybeUninit::<Rows>::uninit();
            let wp = buf.as_mut_ptr() as *mut f32;
            let xp: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut acc = vec![Tile([0.0; 96]); nt.div_ceil(4)];
            for j in (0..nr).step_by(3) {
                let g = (nr - j).min(3);
                for i in 0..g {
                    let (q, s, w) = (m.qs(r0 + j + i), m.sc(r0 + j + i), wp.add(4096 * i));
                    match m.fmt {
                        Fmt::NvFp4 => {
                            assert!(s.len() * 8 >= q.len(), "{} scales for {} bytes of codes", s.len(), q.len());
                            kernels::row_nvfp4(q.as_ptr(), q.len(), s.as_ptr(), w)
                        }
                        Fmt::MxFp8 => kernels::row_mxfp8(q.as_ptr(), s.as_ptr(), s.len(), w),
                    }
                }
                rows_dot(wp, g, m.k / 8, &xp, &mut acc, &mut out[j * nt..(j + g) * nt]);
            }
            return;
        }
    }
    for j in 0..nr {
        for (i, x) in xs.iter().enumerate() {
            out[j * nt + i] = dot_row_scalar(m, r0 + j, x);
        }
    }
}

/// The g (1 to 3) rows of nv vectors at w (512 vectors apart) against the tokens at xp, into out [g][xp.len()]: by
/// blocks of KB vectors, and in each block by tiles of the g rows and 4 tokens, kernels::tile, whose sums wait in acc
/// between blocks.
///
/// # Safety
/// The CPU has AVX2 and FMA; the rows, at a multiple of 32, and the tokens hold nv vectors each.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn rows_dot(w: *const f32, g: usize, nv: usize, xp: &[*const f32], acc: &mut [Tile], out: &mut [f32]) {
    let nt = xp.len();
    acc.fill(Tile([0.0; 96]));
    for v0 in (0..nv).step_by(KB) {
        let n = (v0 + KB).min(nv) - v0;
        for (c, a) in acc.iter_mut().enumerate() {
            let x = &xp[4 * c..(4 * c + 4).min(nt)];
            let (p, off, a) = (x.as_ptr(), 32 * v0, a.0.as_mut_ptr());
            // SAFETY: as the caller says, for the g rows and the x.len() tokens of the tile
            unsafe {
                match (g, x.len()) {
                    (1, 1) => kernels::tile::<1, 1>(w, p, off, n, a),
                    (1, 2) => kernels::tile::<1, 2>(w, p, off, n, a),
                    (1, 3) => kernels::tile::<1, 3>(w, p, off, n, a),
                    (1, _) => kernels::tile::<1, 4>(w, p, off, n, a),
                    (2, 1) => kernels::tile::<2, 1>(w, p, off, n, a),
                    (2, 2) => kernels::tile::<2, 2>(w, p, off, n, a),
                    (2, 3) => kernels::tile::<2, 3>(w, p, off, n, a),
                    (2, _) => kernels::tile::<2, 4>(w, p, off, n, a),
                    (_, 1) => kernels::tile::<3, 1>(w, p, off, n, a),
                    (_, 2) => kernels::tile::<3, 2>(w, p, off, n, a),
                    (_, 3) => kernels::tile::<3, 3>(w, p, off, n, a),
                    _ => kernels::tile::<3, 4>(w, p, off, n, a),
                }
            }
        }
    }
    for (j, oj) in out.chunks_mut(nt).take(g).enumerate() {
        for (i, o) in oj.iter_mut().enumerate() {
            // SAFETY: the vector of row j and token i in its tile, at a multiple of 32
            *o = unsafe { kernels::sum8(acc[i / 4].0.as_ptr().add(32 * j + 8 * (i % 4))) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::{dot_f64, random_mat, random_x};

    /// dot_rows on 1 to 8 rows (groups of 3 and what is left) and 1 to 9 tokens (groups of 4 and what is left), rows
    /// from an offset, against f64.
    /// The rows that dot_rows decodes, against dequant_row: each of the 256 code bytes, with scales normal and
    /// subnormal, the same floats (an NVFP4 code of -0 is -0 here and 0 there)
    #[test]
    fn rows_decode_as_dequant() {
        if !simd() {
            return;
        }
        let mut seed = 0x0dec_0de5_u64;
        let k = 4096;
        for fmt in [Fmt::NvFp4, Fmt::MxFp8] {
            let (_, s) = random_mat(fmt, 2, k, true, &mut seed);
            let q: Vec<u8> = (0..fmt.parts(2, k).0).map(|i| i as u8).collect();
            let m = Mat { fmt, q: &q, s: &s, factor: 1.0, rows: 2, k };
            let mut buf = std::mem::MaybeUninit::<Rows>::uninit();
            let w = buf.as_mut_ptr() as *mut f32;
            let mut want = vec![0f32; k];
            for r in 0..2 {
                let (qr, sr) = (m.qs(r), m.sc(r));
                // SAFETY: the features are present; the row's codes are k / 2 or k bytes and its scales one per 16 or
                // 32 values, and buf holds k floats at a multiple of 32, which the kernel writes before they are read
                let got = unsafe {
                    match fmt {
                        Fmt::NvFp4 => kernels::row_nvfp4(qr.as_ptr(), qr.len(), sr.as_ptr(), w),
                        Fmt::MxFp8 => kernels::row_mxfp8(qr.as_ptr(), sr.as_ptr(), sr.len(), w),
                    }
                    std::slice::from_raw_parts(w, k)
                };
                m.dequant_row(r, &mut want);
                for (i, (g, v)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g,
                        v,
                        "{fmt:?} row {r} value {i}: code byte {:#x}",
                        qr[if fmt == Fmt::NvFp4 { i / 2 } else { i }]
                    );
                }
            }
        }
    }

    #[test]
    fn row_tiles_match_dequant() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for (fmt, k) in [(Fmt::NvFp4, 2304), (Fmt::NvFp4, 1152), (Fmt::MxFp8, 2304), (Fmt::MxFp8, 1152)] {
            let (q, s) = random_mat(fmt, 10, k, true, &mut seed);
            let m = Mat { fmt, q: &q, s: &s, factor: 1.0, rows: 10, k };
            let xs: Vec<Vec<f32>> = (0..9).map(|_| random_x(k, &mut seed)).collect();
            // every tile of 1 to 3 rows and 1 to 4 tokens
            for (nr, nt) in [(1, 1), (2, 3), (3, 4), (4, 5), (5, 8), (8, 9), (7, 2), (2, 2), (6, 7), (1, 3)] {
                let refs: Vec<&[f32]> = xs[..nt].iter().map(|x| &x[..]).collect();
                let mut out = vec![f32::NAN; nr * nt];
                dot_rows(&m, 2, nr, &refs, &mut out);
                for j in 0..nr {
                    for (i, x) in refs.iter().enumerate() {
                        let (want, l1) = dot_f64(&m, 2 + j, x);
                        let got = out[j * nt + i] as f64;
                        assert!((got - want).abs() <= 1e-5 * l1, "{fmt:?} k {k}, {nr} rows {nt} tokens: row {j} token {i}: {got} vs f64 {want} (sum of |w x| {l1})");
                    }
                }
            }
        }
    }
}
