//! CPU kernels of the experts that miss the GPU cache, AVX2: rows as the checkpoint has them (experts.rs), ModelOpt
//! NVFP4 and MXFP8, against f32 activations. The kernels decode the stored values exactly (through f16) and sum in f32.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::experts::{FP4X2, Fmt, Mat, e4m3, e4m3_abs, ue8m0};
use crate::x86::kernels;

#[inline]
pub(crate) fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
    #[allow(unreachable_code)]
    false
}

/// Where element i of the activations goes in the order that [`dot_row`] takes them for rows of `fmt`. NVFP4: in each
/// block of 16 its 8 even elements, then its 8 odd ones, as the kernel decodes the low and the high nibbles of a
/// block's bytes into vectors of their own. MXFP8: as they are.
#[inline]
pub fn x_pos(fmt: Fmt, i: usize) -> usize {
    match fmt {
        Fmt::NvFp4 => (i & !15) | ((i & 1) << 3) | ((i & 15) >> 1),
        Fmt::MxFp8 => i,
    }
}

/// `x` in the order that [`dot_row`] takes it for rows of `fmt` (see [`x_pos`]), into out[..x.len()].
pub fn order_x(fmt: Fmt, x: &[f32], out: &mut [f32]) {
    for (i, &v) in x.iter().enumerate() {
        out[x_pos(fmt, i)] = v;
    }
}

/// Row r of `m` . x (k values), the expert's factor left out (the caller applies m.scale()). x is in the order of
/// [`order_x`].
pub fn dot_row(m: &Mat, r: usize, x: &[f32]) -> f32 {
    assert!(x.len() >= m.k, "x of {} values for rows of {}", x.len(), m.k);
    #[cfg(target_arch = "x86_64")]
    if simd() && m.k % 64 == 0 {
        let (q, s) = (m.qs(r), m.sc(r));
        // SAFETY: the features are present; q holds k / 2 or k bytes of codes, s their scales, and x k values
        return unsafe {
            match m.fmt {
                Fmt::NvFp4 => kernels::dot_nvfp4(q.as_ptr(), q.len(), s.as_ptr(), x.as_ptr()),
                Fmt::MxFp8 => kernels::dot_mxfp8(q.as_ptr(), s.as_ptr(), s.len(), x.as_ptr()),
            }
        };
    }
    let xn: Vec<f32> = (0..m.k).map(|i| x[x_pos(m.fmt, i)]).collect();
    dot_row_scalar(m, r, &xn)
}

/// The scalar reference of [`dot_row`].
pub fn dot_row_scalar(m: &Mat, r: usize, x: &[f32]) -> f32 {
    match m.fmt {
        Fmt::NvFp4 => dot_nvfp4_ref(m.qs(r), m.sc(r), x),
        Fmt::MxFp8 => dot_mxfp8_ref(m.qs(r), m.sc(r), x),
    }
}

/// A BF16 row . x, summed in f32: the unembedding rows that the CPU team takes.
pub fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if simd() && w.len().is_multiple_of(32) {
        // SAFETY: the features are present; w and x hold the same number of values, a multiple of 32
        return unsafe { kernels::dot_bf16(w.as_ptr(), w.len(), x.as_ptr()) };
    }
    w.iter().zip(x).map(|(&b, &v)| f32::from_bits((b as u32) << 16) * v).sum()
}

/// An NVFP4 row (E2M1 codes q, two a byte, the low nibble first; E4M3 scales s, one per 16 values) . x.
pub fn dot_nvfp4_ref(q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (b, &sc) in s.iter().enumerate() {
        let sum: f32 = (16 * b..16 * b + 16).map(|i| FP4X2[((q[i / 2] >> (4 * (i % 2))) & 15) as usize] as f32 * 0.5 * x[i]).sum();
        acc += sum * e4m3_abs(sc);
    }
    acc
}

/// An MXFP8 row (E4M3 values q, UE8M0 scales s) . x.
pub fn dot_mxfp8_ref(q: &[u8], s: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (b, &sc) in s.iter().enumerate() {
        let sum: f32 = (32 * b..32 * b + 32).map(|i| e4m3(q[i]) * x[i]).sum();
        acc += sum * ue8m0(sc);
    }
    acc
}

/// For pshufb, in both 128-bit lanes: the high byte of the f16 of each E2M1 code times 2^-14, which is exact. The code
/// s e1 e0 m goes to s 0 0 0 e1 e0 m 0: the exponent e1 e0 over f16's bias of 15 against E2M1's 1, and with e1 e0 = 0
/// the subnormals of both (m/2 against m/2 2^-14).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn e2m1_lut() -> __m256i {
    let t = |c: u8| (((c & 8) << 4) | ((c & 7) << 1)) as i8;
    _mm256_setr_epi8(
        t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7), t(8), t(9), t(10), t(11), t(12), t(13), t(14), t(15),
        t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7), t(8), t(9), t(10), t(11), t(12), t(13), t(14), t(15),
    )
}

/// An NVFP4 scale byte's magnitude (sign ignored, as e4m3_abs) times the 2^14 that e2m1x64 takes off the values, so a
/// block's sum times it is the block's dot: normal ones the f32 of exponent e - 7 + 14 over their 3 mantissa bits,
/// subnormal ones m 2^-9 2^14.
pub(crate) const E4M3_X2_14: [f32; 128] = {
    let mut t = [0f32; 128];
    let mut v = 0;
    while v < 128 {
        t[v] = if v < 8 { (32 * v) as f32 } else { f32::from_bits(((v as u32) << 20) + (134 << 23)) };
        v += 1;
    }
    t
};

/// The 64 E2M1 values of 32 code bytes at q, each times 2^-14 (exactly, see e2m1_lut), as 8 vectors of 8 f32 in the
/// order of elements 0..8, 8..16, .., 56..64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
pub(crate) unsafe fn e2m1x64(q: *const u8, lut: __m256i) -> [__m256; 8] {
    unsafe {
        let (z, m4) = (_mm256_setzero_si256(), _mm256_set1_epi8(0xF));
        let r = _mm256_loadu_si256(q as *const __m256i);
        // the high bytes of the even elements and of the odd ones
        let ev = _mm256_shuffle_epi8(lut, _mm256_and_si256(r, m4));
        let od = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r, 4), m4));
        // in order: elements [0..16 | 32..48] and [16..32 | 48..64]
        let (a, b) = (_mm256_unpacklo_epi8(ev, od), _mm256_unpackhi_epi8(ev, od));
        // f16 of [0..8 | 32..40], [8..16 | 40..48], [16..24 | 48..56], [24..32 | 56..64]
        let (h0, h1) = (_mm256_unpacklo_epi8(z, a), _mm256_unpackhi_epi8(z, a));
        let (h2, h3) = (_mm256_unpacklo_epi8(z, b), _mm256_unpackhi_epi8(z, b));
        [
            _mm256_cvtph_ps(_mm256_castsi256_si128(h0)),
            _mm256_cvtph_ps(_mm256_castsi256_si128(h1)),
            _mm256_cvtph_ps(_mm256_castsi256_si128(h2)),
            _mm256_cvtph_ps(_mm256_castsi256_si128(h3)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(h2, 1)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(h3, 1)),
        ]
    }
}

/// The 32 E4M3 values at q as 4 vectors of 8 f32, each the value times 2^-8 (exactly: an E4M3 byte in the high byte of
/// an f16, shifted right by one with its sign, is that f16), in the order of elements 0..8, 8..16, 16..24, 24..32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
pub(crate) unsafe fn e4m3x32(q: *const u8) -> [__m256; 4] {
    unsafe {
        let (z, mask) = (_mm256_setzero_si256(), _mm256_set1_epi16(0xBF80u16 as i16));
        let raw = _mm256_loadu_si256(q as *const __m256i);
        // [0..8 | 16..24] and [8..16 | 24..32] as f16
        let lo = _mm256_and_si256(_mm256_srai_epi16(_mm256_unpacklo_epi8(z, raw), 1), mask);
        let hi = _mm256_and_si256(_mm256_srai_epi16(_mm256_unpackhi_epi8(z, raw), 1), mask);
        [
            _mm256_cvtph_ps(_mm256_castsi256_si128(lo)),
            _mm256_cvtph_ps(_mm256_castsi256_si128(hi)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(lo, 1)),
            _mm256_cvtph_ps(_mm256_extracti128_si256(hi, 1)),
        ]
    }
}

/// A UE8M0 scale times the 2^8 of e4m3x32: the f32 of exponent s + 8 (s is at most 246).
#[inline]
pub(crate) fn ue8m0_x256(s: u8) -> f32 {
    f32::from_bits((s as u32 + 8) << 23)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum(v: __m256) -> f32 {
    hsum128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn hsum128(s: __m128) -> f32 {
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// dst = src by non-temporal stores, which skip the read of dst's lines and leave them out of the caches: for host
/// copies that the GPU then reads by DMA while the other cores keep DRAM busy, where they copy about 1.7 times as fast
/// as memcpy. Call [`store_fence`] before the GPU may read dst.
pub fn copy_nt(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "copy_nt of {} bytes to {}", src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if simd() && (dst.as_ptr() as usize).is_multiple_of(32) {
        let n = dst.len() / 128 * 128;
        // SAFETY: AVX2 is there, dst is aligned for the stores, and both hold n bytes
        unsafe { kernels::copy_nt(dst.as_mut_ptr(), n, src.as_ptr()) };
        dst[n..].copy_from_slice(&src[n..]);
        return;
    }
    dst.copy_from_slice(src);
}

/// Orders the stores of [`copy_nt`] before the stores after it, such as the driver's for a DMA from dst.
pub fn store_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: sfence has no operands
    unsafe {
        _mm_sfence()
    };
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::x86::kernels::E4M3_ABS;

    /// copy_nt gives each byte of the source, at lengths around its 128-byte steps, and leaves the bytes past dst
    #[test]
    fn copy_nt_bytes() {
        let src: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let mut buf = vec![0u8; 5000 + 64];
        let base = buf.as_ptr().align_offset(32);
        for (off, len) in [(0, 0), (0, 31), (0, 128), (0, 129), (0, 4095), (32, 4096), (64, 4999), (3, 300)] {
            buf.fill(0xA5);
            copy_nt(&mut buf[base + off..base + off + len], &src[..len]);
            store_fence();
            assert_eq!(&buf[base + off..base + off + len], &src[..len], "off {off} len {len}");
            assert!(buf[base + off + len..].iter().all(|&b| b == 0xA5), "past the copy: off {off} len {len}");
        }
    }

    pub fn rnd(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Codes and scales of a random matrix of `rows` rows of k in `fmt`, with sane scales; NVFP4 ones all normal unless
    /// `odd`, then about one in 16 subnormal.
    pub fn random_mat(fmt: Fmt, rows: usize, k: usize, odd: bool, seed: &mut u64) -> (Vec<u8>, Vec<u8>) {
        let (qb, sb) = fmt.parts(rows, k);
        match fmt {
            Fmt::NvFp4 => {
                let q = (0..qb).map(|_| rnd(seed) as u8).collect();
                let mut s: Vec<u8> = (0..sb).map(|_| if odd && rnd(seed) % 16 == 0 { (rnd(seed) % 8) as u8 } else { 0x20 + (rnd(seed) % 24) as u8 }).collect();
                if odd {
                    // one subnormal scale in each row at least
                    for r in 0..rows {
                        s[r * sb / rows] = 3;
                    }
                }
                (q, s)
            }
            Fmt::MxFp8 => {
                let q = (0..qb)
                    .map(|_| loop {
                        let b = rnd(seed) as u8;
                        if b & 0x7F != 0x7F {
                            break b;
                        }
                    })
                    .collect();
                let s = (0..sb).map(|_| 110 + (rnd(seed) % 12) as u8).collect();
                (q, s)
            }
        }
    }

    /// dot_bf16 against the f64 sum of the rows it reads, within 1e-5 of the sum of |w x|, with and without SIMD
    #[test]
    fn bf16_dots_match_f64() {
        let mut seed = 0x05ee_db16_u64;
        for k in [32, 64, 2304, 2305] {
            let x = random_x(k, &mut seed);
            for _ in 0..8 {
                // normal BF16 values of either sign, exponents 2^-7..2^6
                let w: Vec<u16> = (0..k).map(|_| (rnd(&mut seed) as u16 & 0x807F) | (120 + (rnd(&mut seed) % 14) as u16) << 7).collect();
                let wf = |b: u16| f32::from_bits((b as u32) << 16) as f64;
                let want: f64 = w.iter().zip(&x).map(|(&b, &v)| wf(b) * v as f64).sum();
                let l1: f64 = w.iter().zip(&x).map(|(&b, &v)| (wf(b) * v as f64).abs()).sum();
                let got = dot_bf16(&w, &x);
                assert!((got as f64 - want).abs() <= 1e-5 * l1, "k {k}: {got} vs f64 {want} (sum of |w x| {l1})");
            }
        }
    }

    pub fn random_x(k: usize, seed: &mut u64) -> Vec<f32> {
        (0..k).map(|_| (rnd(seed) % 2000) as f32 / 1000.0 - 1.0).collect()
    }

    /// Row r of m . x in f64 from dequant_row, and the sum of |w x|, the scale of an f32 sum's rounding: within 1e-5 of
    /// it the kernels' sums are rounding, and one value decoded wrong is about 1/k of it.
    pub fn dot_f64(m: &Mat, r: usize, x: &[f32]) -> (f64, f64) {
        let mut w = vec![0f32; m.k];
        m.dequant_row(r, &mut w);
        let want = w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let l1 = w.iter().zip(x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
        (want, l1)
    }

    #[test]
    fn scale_table() {
        for v in 0..128u8 {
            assert_eq!(E4M3_X2_14[v as usize].to_bits(), (e4m3_abs(v) * 16384.0).to_bits(), "{v:#x}");
            assert_eq!(E4M3_ABS[v as usize].to_bits(), e4m3_abs(v).to_bits(), "{v:#x}");
        }
    }

    #[test]
    fn e2m1_bf16_table() {
        for c in 0..32 {
            let bf16 = (kernels::E2M1_HI[c] as u32) << 8 | (kernels::E2M1_LO >> (8 * (c % 8))) as u8 as u32;
            assert_eq!(f32::from_bits(bf16 << 16), FP4X2[c % 16] as f32 * 0.5, "code {c}");
        }
    }

    #[test]
    fn x_order() {
        for fmt in [Fmt::NvFp4, Fmt::MxFp8] {
            let mut seen = vec![false; 2304];
            for i in 0..2304 {
                let p = x_pos(fmt, i);
                assert!(p / 16 == i / 16 && !seen[p], "{fmt:?} {i} -> {p}");
                seen[p] = true;
            }
        }
    }

    #[test]
    fn decode_simd() {
        if !simd() {
            return;
        }
        let q: Vec<u8> = (0..=255u8).collect();
        // E2M1: all 256 code bytes, low nibble first (code 8 as -0)
        for c in 0..8 {
            let mut got = [0f32; 64];
            // SAFETY: the features are present; 32 bytes
            unsafe {
                let v = e2m1x64(q.as_ptr().add(32 * c), e2m1_lut());
                for (j, w) in v.iter().enumerate() {
                    _mm256_storeu_ps(got.as_mut_ptr().add(8 * j), *w);
                }
            }
            for (i, g) in got.iter().enumerate() {
                let b = q[32 * c + i / 2];
                let code = (b >> (4 * (i % 2))) & 15;
                assert_eq!(*g * 16384.0, FP4X2[code as usize] as f32 * 0.5, "byte {b:#x} nibble {}", i % 2);
            }
        }
        // MXFP8 values: all 256 bytes, the NaNs too (as 480, as e4m3 has them)
        for c in 0..8 {
            let mut got = [0f32; 32];
            // SAFETY: as above, 32 bytes
            unsafe {
                let v = e4m3x32(q.as_ptr().add(32 * c));
                for (j, w) in v.iter().enumerate() {
                    _mm256_storeu_ps(got.as_mut_ptr().add(8 * j), *w);
                }
            }
            for (i, g) in got.iter().enumerate() {
                let b = (32 * c + i) as u8;
                assert_eq!(g.to_bits(), (e4m3(b) / 256.0).to_bits(), "{b:#x}");
            }
        }
    }

    #[test]
    fn dots_match_dequant() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for (fmt, k) in [(Fmt::NvFp4, 2304), (Fmt::NvFp4, 1152), (Fmt::MxFp8, 2304), (Fmt::MxFp8, 1152)] {
            for odd in [false, true] {
                let (q, s) = random_mat(fmt, 3, k, odd, &mut seed);
                let m = Mat { fmt, q: &q, s: &s, factor: 1.0, rows: 3, k };
                let x = random_x(k, &mut seed);
                let mut xo = vec![0f32; k];
                order_x(fmt, &x, &mut xo);
                for r in 0..3 {
                    let (want, l1) = dot_f64(&m, r, &x);
                    for (name, got) in [("dot_row", dot_row(&m, r, &xo)), ("scalar", dot_row_scalar(&m, r, &x))] {
                        assert!((got as f64 - want).abs() <= 1e-5 * l1, "{fmt:?} k {k} row {r} {name}: {got} vs f64 {want} (sum of |w x| {l1})");
                    }
                }
            }
        }
    }
}
