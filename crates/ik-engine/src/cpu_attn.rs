//! Decode attention on the CPU over the full-attention KV rows that are in host memory, for attn_reduce to merge with
//! the GPU's chunks of the rows in VRAM. As attn_part: query head h (3 a KV head) scores the key of the row at
//! distance d as scale q.k, plus its relative bias where d is under the extent, less its sink; the partial of a set
//! of distances is m = max s, l = sum exp(s - m) and acc = sum exp(s - m) v.

use crate::cpu::simd;
#[cfg(target_arch = "x86_64")]
use crate::x86::kernels;

pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const DIM: usize = 128;
pub const N_REL: usize = 16;
/// f16 values of a K or V row: 8 KV heads of 128
pub const ROW: usize = KV_HEADS * DIM;

/// One token's queries.
pub struct Query<'a> {
    /// [24][128], clipped and times tau (clip_qr)
    pub q: &'a [f32],
    /// [24][16]
    pub r: &'a [f32],
    /// [24]
    pub sink: &'a [f32],
    /// the relative bias profiles, [16][extent] bf16
    pub proj: &'a [u16],
    pub extent: usize,
    pub scale: f32,
    /// the token's position: the row at distance d is pos - d
    pub pos: usize,
}

/// The softmax partial of a set of distances, for one head: m at byte 0, l at 4 and acc at 8, as kernels::values
/// writes them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Partial {
    pub m: f32,
    pub l: f32,
    pub acc: [f32; DIM],
}

impl Partial {
    pub const EMPTY: Partial = Partial { m: f32::NEG_INFINITY, l: 0.0, acc: [0.0; DIM] };

    /// self and o as one partial.
    pub fn merge(&mut self, o: &Partial) {
        if o.l == 0.0 {
            return;
        }
        if self.l == 0.0 {
            *self = *o;
            return;
        }
        let m = self.m.max(o.m);
        let (a, b) = ((self.m - m).exp(), (o.m - m).exp());
        self.l = self.l * a + o.l * b;
        for (x, y) in self.acc.iter_mut().zip(&o.acc) {
            *x = *x * a + *y * b;
        }
        self.m = m;
    }
}

pub fn f16_f32(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) as u32) << 31, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let mag = match e {
        // subnormal: m 2^-24
        0 => (m as f32 * 2f32.powi(-24)).to_bits(),
        31 => 0x7F80_0000 | (m << 13),
        _ => ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(s | mag)
}

pub fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// A query as kernels::scores takes it: the queries [24][128] times the scale, and the relative weights by profile
/// [16][24]. Made once per token, for the rows of a visit.
pub struct Prep {
    qs: Vec<f32>,
    rt: Vec<f32>,
}

impl Prep {
    pub fn new(qy: &Query) -> Prep {
        Prep {
            qs: qy.q[..HEADS * DIM].iter().map(|&x| x * qy.scale).collect(),
            rt: (0..N_REL * HEADS).map(|i| qy.r[i % HEADS * N_REL + i / HEADS]).collect(),
        }
    }

    /// The query `qy`, of which it is, as the kernels take it.
    fn scored<'a>(&'a self, qy: &'a Query) -> Scored<'a> {
        Scored { qs: &self.qs, rt: &self.rt, sink: qy.sink, proj: qy.proj, extent: qy.extent, pos: qy.pos }
    }
}

/// `rows` of a query that was prepared: the queries' scaling and transposition are not done again.
///
/// # Safety
/// As `rows`, and `prep` is of `qy`.
pub unsafe fn rows_prep(qy: &Query, prep: &Prep, k: *const u16, v: *const u16, lo: usize, hi: usize, out: &mut [Partial; HEADS]) {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: as the caller says
        return unsafe { rows_avx2(&prep.scored(qy), k, v, lo, hi, out) };
    }
    // SAFETY: as the caller says
    unsafe { rows_scalar(qy, k, v, lo, hi, out) }
}

/// One token's queries as kernels::scores takes them.
pub struct Scored<'a> {
    /// the queries [24][128] times the scale
    pub qs: &'a [f32],
    /// the relative weights by profile, [16][24]
    pub rt: &'a [f32],
    /// [24]
    pub sink: &'a [f32],
    /// the relative bias profiles, [16][extent] bf16
    pub proj: &'a [u16],
    pub extent: usize,
    /// the token's position: the row at distance d is pos - d
    pub pos: usize,
}

/// `rows` of a query as the kernels take it.
///
/// # Safety
/// Rows pos - hi + 1 ..= pos - lo of k and v hold ROW f16 values each, readable.
#[cfg(target_arch = "x86_64")]
pub unsafe fn rows_scored(_: crate::cpu_math::Simd, s: &Scored, k: *const u16, v: *const u16, lo: usize, hi: usize, out: &mut [Partial; HEADS]) {
    assert!(lo <= hi && hi <= s.pos + 1 && s.qs.len() >= HEADS * DIM && s.rt.len() >= HEADS * N_REL && s.sink.len() >= HEADS && s.proj.len() >= N_REL * s.extent);
    // SAFETY: the CPU has AVX2, FMA and F16C (Simd); the rows as the caller says
    unsafe { rows_avx2(s, k, v, lo, hi, out) }
}

/// Rows scored at a time: their scores, then one rescale of each head's sums, then their values.
const BLOCK: usize = 32;
/// While a row is scored, its V row is fetched for the block's values, and the K row this many rows on for the scores:
/// two rows fill a 4 KiB page, where the hardware prefetcher stops. ik-cpuattn with 8 threads: 30.5 GB/s without the
/// fetches, 33.5 with K 2 rows ahead (31.8 at 1, 32.9 at 4, 31.5 at 16); DRAM gives 33 to 34.
const AHEAD: usize = 2;

/// The partials of the 24 heads over distances lo..hi, merged into `out`. k and v are row 0 of the caches.
///
/// # Safety
/// Rows pos - hi + 1 ..= pos - lo of k and v hold ROW f16 values each, readable.
pub unsafe fn rows(qy: &Query, k: *const u16, v: *const u16, lo: usize, hi: usize, out: &mut [Partial; HEADS]) {
    assert!(lo <= hi && hi <= qy.pos + 1 && qy.q.len() >= HEADS * DIM && qy.r.len() >= HEADS * N_REL && qy.sink.len() >= HEADS && qy.proj.len() >= N_REL * qy.extent);
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: the CPU has AVX2, FMA and F16C; the rows as the caller says
        return unsafe { rows_avx2(&Prep::new(qy).scored(qy), k, v, lo, hi, out) };
    }
    // SAFETY: as the caller says
    unsafe { rows_scalar(qy, k, v, lo, hi, out) }
}

/// The relative bias of head h at distance d: under the extent, its r times the profiles at d.
fn bias(qy: &Query, h: usize, d: usize) -> f32 {
    if d >= qy.extent {
        return 0.0;
    }
    (0..N_REL).map(|rr| qy.r[h * N_REL + rr] * bf16_f32(qy.proj[rr * qy.extent + d])).sum()
}

/// rows, one value at a time.
unsafe fn rows_scalar(qy: &Query, k: *const u16, v: *const u16, lo: usize, hi: usize, out: &mut [Partial; HEADS]) {
    let qs: Vec<f32> = qy.q[..HEADS * DIM].iter().map(|&x| x * qy.scale).collect();
    let mut s = [[0f32; HEADS]; BLOCK];
    let mut d0 = lo;
    while d0 < hi {
        let nb = (hi - d0).min(BLOCK);
        for (b, sb) in s.iter_mut().enumerate().take(nb) {
            let d = d0 + b;
            for (h, x) in sb.iter_mut().enumerate() {
                // SAFETY: the row is readable (the caller)
                let kh = unsafe { k.add((qy.pos - d) * ROW + h / 3 * DIM) };
                let dot: f32 = (0..DIM).map(|i| qs[h * DIM + i] * f16_f32(unsafe { *kh.add(i) })).sum();
                *x = dot + bias(qy, h, d) - qy.sink[h];
            }
        }
        // each head: the new max, its sums rescaled once, then the block's weights
        for (h, o) in out.iter_mut().enumerate() {
            let bm = s[..nb].iter().map(|sb| sb[h]).fold(f32::NEG_INFINITY, f32::max);
            let m = o.m.max(bm);
            if o.l != 0.0 && m > o.m {
                let a = (o.m - m).exp();
                o.l *= a;
                o.acc.iter_mut().for_each(|x| *x *= a);
            }
            o.m = m;
            for sb in s[..nb].iter_mut() {
                sb[h] = (sb[h] - m).exp();
                o.l += sb[h];
            }
        }
        for (b, sb) in s.iter().enumerate().take(nb) {
            for (h, o) in out.iter_mut().enumerate() {
                // SAFETY: as above
                let vh = unsafe { v.add((qy.pos - d0 - b) * ROW + h / 3 * DIM) };
                for (i, a) in o.acc.iter_mut().enumerate() {
                    *a += sb[h] * f16_f32(unsafe { *vh.add(i) });
                }
            }
        }
        d0 += nb;
    }
}

/// What kernels::scores reads of a query and a set of distances, a word each.
#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct Scoring {
    /// the queries [24][128] times the scale
    qs: *const f32,
    /// r as [16][24]: a row's bias is the sum over rr of its profile value times rt[rr]
    rt: *const f32,
    sink: *const f32,
    proj: *const u16,
    extent: usize,
    /// lo + AHEAD: a row at this distance or more fetches the K row AHEAD rows on
    ahead: usize,
}

/// A block's scores, 24 a row, and the 24 vectors of a row's dots that kernels::scores sums 8 to a vector.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Block {
    s: [[f32; HEADS]; BLOCK],
    hv: [[f32; 8]; HEADS],
}

/// rows with AVX2, by kernite's kernels: a row's 24 scores as 3 vectors of 8 heads, their exps 8 at a time, and the
/// values of a block in tiles of 3 heads by 32 dims that stay in registers over its rows. The rows go in rising
/// addresses, from distance hi - 1 down: in falling ones the DRAM gave 30.7 GB/s, not 33.5.
///
/// # Safety
/// The CPU has AVX2, FMA and F16C; rows pos - hi + 1 ..= pos - lo of k and v hold ROW f16 values each, readable.
#[cfg(target_arch = "x86_64")]
unsafe fn rows_avx2(qy: &Scored, k: *const u16, v: *const u16, lo: usize, hi: usize, out: &mut [Partial; HEADS]) {
    let a = Scoring {
        qs: qy.qs.as_ptr(),
        rt: qy.rt.as_ptr(),
        sink: qy.sink.as_ptr(),
        proj: qy.proj.as_ptr(),
        extent: qy.extent,
        ahead: lo + AHEAD,
    };
    // the 24 maxes, then the 24 sums
    let mut ml = [0f32; 2 * HEADS];
    for (h, o) in out.iter().enumerate() {
        (ml[h], ml[HEADS + h]) = (o.m, o.l);
    }
    // the K or V row at distance d
    let row = |p: *const u16, d: usize| p.wrapping_add((qy.pos - d) * ROW);
    let mut block = std::mem::MaybeUninit::<Block>::uninit();
    let s = block.as_mut_ptr() as *mut f32;
    let mut f = [0f32; HEADS];
    // SAFETY: as the caller says; each kernel reads the rows of the block, from distance d1 - 1 down, and the scores
    // it is given, which kernels::scores writes first; out is 24 partials as repr(C) lays them out
    unsafe {
        if hi > lo {
            kernels::fetch(row(k, hi - 1), (hi - lo).min(AHEAD));
        }
        // row b of a block at distance d1 - 1 - b
        let mut d1 = hi;
        while d1 > lo {
            let nb = (d1 - lo).min(BLOCK);
            kernels::scores(&a as *const Scoring as *const usize, row(k, d1 - 1), row(v, d1 - 1), nb, d1 - 1, s);
            kernels::softmax(ml.as_mut_ptr(), s, nb, f.as_mut_ptr());
            kernels::values(s, row(v, d1 - 1), nb, f.as_ptr(), out.as_mut_ptr() as *mut f32);
            d1 -= nb;
        }
    }
    for (h, o) in out.iter_mut().enumerate() {
        (o.m, o.l) = (ml[h], ml[HEADS + h]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::rnd;

    /// A random normal f16 of magnitude 2^-4 .. 2^2.
    fn rnd_f16(seed: &mut u64) -> u16 {
        let x = rnd(seed);
        ((x as u16) & 0x8000) | ((11 + (x >> 16) % 6) as u16) << 10 | ((x >> 32) as u16 & 1023)
    }

    #[test]
    fn f16_decodes() {
        for (h, want) in [(0x3C00u16, 1.0f32), (0xC000, -2.0), (0x0001, 2f32.powi(-24)), (0x8001, -(2f32.powi(-24))), (0x03FF, 1023.0 * 2f32.powi(-24)), (0x7BFF, 65504.0), (0x7C00, f32::INFINITY), (0x3555, 0.33325195)] {
            assert_eq!(f16_f32(h), want, "{h:#x}");
        }
        assert!(f16_f32(0x7E00).is_nan());
    }

    /// The 24 heads' normalized outputs and log-sum-exps over distances 0..=pos in f64, with nothing but scalar
    /// arithmetic.
    fn reference(qy: &Query, k: &[u16], v: &[u16]) -> Vec<(f64, Vec<f64>)> {
        (0..HEADS)
            .map(|h| {
                let g = h / 3;
                let sc: Vec<f64> = (0..=qy.pos)
                    .map(|d| {
                        let row = qy.pos - d;
                        let mut s: f64 = (0..DIM).map(|i| qy.q[h * DIM + i] as f64 * qy.scale as f64 * f16_f32(k[row * ROW + g * DIM + i]) as f64).sum();
                        if d < qy.extent {
                            s += (0..N_REL).map(|r| qy.r[h * N_REL + r] as f64 * bf16_f32(qy.proj[r * qy.extent + d]) as f64).sum::<f64>();
                        }
                        s - qy.sink[h] as f64
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let l: f64 = sc.iter().map(|s| (s - m).exp()).sum();
                let out = (0..DIM).map(|i| sc.iter().enumerate().map(|(d, s)| (s - m).exp() * f16_f32(v[(qy.pos - d) * ROW + g * DIM + i]) as f64).sum::<f64>() / l).collect();
                (m + l.ln(), out)
            })
            .collect()
    }

    #[test]
    fn rows_match_f64() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let (pos, extent) = (300, 64);
        let k: Vec<u16> = (0..(pos + 1) * ROW).map(|_| rnd_f16(&mut seed)).collect();
        let v: Vec<u16> = (0..(pos + 1) * ROW).map(|_| rnd_f16(&mut seed)).collect();
        let f = |seed: &mut u64, n: usize, a: f32| -> Vec<f32> { (0..n).map(|_| ((rnd(seed) % 2001) as f32 / 1000.0 - 1.0) * a).collect() };
        let (q, r, sink) = (f(&mut seed, HEADS * DIM, 0.3), f(&mut seed, HEADS * N_REL, 1.0), f(&mut seed, HEADS, 2.0));
        let proj: Vec<u16> = (0..N_REL * extent).map(|_| (f(&mut seed, 1, 1.0)[0].to_bits() >> 16) as u16).collect();
        let qy = Query { q: &q, r: &r, sink: &sink, proj: &proj, extent, scale: 1.0 / (DIM as f32).sqrt(), pos };
        let want = reference(&qy, &k, &v);
        // in uneven pieces, merged: the scalar way and the one this CPU takes
        type Rows = unsafe fn(&Query, *const u16, *const u16, usize, usize, &mut [Partial; HEADS]);
        for (way, f) in [("scalar", rows_scalar as Rows), ("rows", rows as Rows)] {
            let mut all = [Partial::EMPTY; HEADS];
            for (lo, hi) in [(0, 5), (5, 70), (70, 71), (71, pos + 1)] {
                let mut p = [Partial::EMPTY; HEADS];
                unsafe { f(&qy, k.as_ptr(), v.as_ptr(), lo, hi, &mut p) };
                for (a, b) in all.iter_mut().zip(&p) {
                    a.merge(b);
                }
            }
            for (h, (p, (lse, out))) in all.iter().zip(&want).enumerate() {
                let got = p.m as f64 + (p.l as f64).ln();
                assert!((got - lse).abs() < 1e-5 * lse.abs().max(1.0), "{way}, head {h}: log-sum-exp {got} vs f64 {lse}");
                for i in 0..DIM {
                    let g = p.acc[i] as f64 / p.l as f64;
                    assert!((g - out[i]).abs() < 1e-5, "{way}, head {h} dim {i}: {g} vs f64 {}", out[i]);
                }
            }
        }
    }
}
