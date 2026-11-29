//! The vector math of the CPU engine, in AVX2, FMA and F16C: what runs on whole vectors of a layer (norms, residual
//! mixes, the loop's controllers, the short convolutions, the activation, the gates), on one thread each. The
//! matrices' products are elsewhere (dense.rs, cpu_experts.rs).
//!
//! The functions are methods of [`Simd`], which only [`Simd::detect`] gives, and only where the CPU has the features,
//! so that they are safe to call.
#![allow(clippy::missing_safety_doc)]

use std::arch::x86_64::*;

/// Proof that the CPU has AVX2, FMA and F16C.
#[derive(Clone, Copy, Debug)]
pub struct Simd(());

impl Simd {
    /// The proof, or None on a CPU without the features.
    pub fn detect() -> Option<Simd> {
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")).then_some(Simd(()))
    }

    /// a . b.
    pub fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        // SAFETY: self proves the features; the slices hold as many values
        unsafe { dot(a, b) }
    }

    /// The sum of the squares of a.
    pub fn sum_sq(&self, a: &[f32]) -> f32 {
        // SAFETY: self proves the features
        unsafe { dot(a, a) }
    }

    /// y = x / sqrt(mean(x²) + eps) × w, w one per value where given.
    pub fn rms_norm(&self, x: &[f32], w: Option<&[f32]>, y: &mut [f32], eps: f32) {
        assert_eq!(x.len(), y.len());
        assert!(w.is_none_or(|w| w.len() == x.len()));
        // SAFETY: self proves the features; the slices are of one length
        unsafe { rms_norm(x, w, y, eps) }
    }

    /// y += a x.
    pub fn axpy(&self, y: &mut [f32], a: f32, x: &[f32]) {
        assert_eq!(x.len(), y.len());
        // SAFETY: self proves the features; the slices hold as many values
        unsafe { axpy(y, a, x) }
    }

    /// y = x.
    pub fn copy(&self, y: &mut [f32], x: &[f32]) {
        y.copy_from_slice(x);
    }

    /// The weights of the residual mix of `states` (each n values) by query `q`: for each state x_j, its rms's inverse
    /// rs_j = 1/sqrt(mean(x_j²) + 1e-6), the score s_j = (x_j . q) rs_j / sqrt(n), then the softmax of the scores.
    /// `rs` gets rs_j.
    pub fn mix_weights(&self, states: &[&[f32]], q: &[f32], rs: &mut [f32], p: &mut [f32]) {
        let n = q.len();
        assert!(rs.len() >= states.len() && p.len() >= states.len() && states.iter().all(|s| s.len() == n));
        let mut best = f32::NEG_INFINITY;
        for (j, x) in states.iter().enumerate() {
            // SAFETY: self proves the features; the slices hold n values
            let (ss, dq) = unsafe { dot2(x, q) };
            rs[j] = 1.0 / (ss / n as f32 + 1e-6).sqrt();
            p[j] = dq * rs[j] / (n as f32).sqrt();
            best = best.max(p[j]);
        }
        let mut sum = 0.0;
        for v in p[..states.len()].iter_mut() {
            *v = (*v - best).exp();
            sum += *v;
        }
        for v in p[..states.len()].iter_mut() {
            *v /= sum;
        }
    }

    /// out = sum over j of c_j x_j, over vectors of n values.
    pub fn combine(&self, states: &[&[f32]], c: &[f32], out: &mut [f32]) {
        assert!(c.len() >= states.len());
        assert!(states.iter().all(|s| s.len() == out.len()));
        // SAFETY: self proves the features; the states hold as many values as out
        unsafe { combine(states, c, out) }
    }

    /// out = the mix of `states` by query q (see mix_weights).
    pub fn mix(&self, states: &[&[f32]], q: &[f32], out: &mut [f32]) {
        let mut rs = [0f32; 32];
        let mut p = [0f32; 32];
        assert!(states.len() <= 32);
        self.mix_weights(states, q, &mut rs, &mut p);
        for (w, r) in p.iter_mut().zip(&rs) {
            *w *= r;
        }
        self.combine(states, &p[..states.len()], out);
    }

    /// The activation of an expert: from its gate and up values, interleaved [g0, u0, g1, u1, ...] in `gu`,
    /// a[i] = β tanh(g/β) sigmoid(g) λ tanh(u/λ).
    pub fn situ(&self, gu: &[f32], beta: f32, lb: f32, a: &mut [f32]) {
        assert_eq!(gu.len(), 2 * a.len());
        // SAFETY: self proves the features; a holds half as many values as gu
        unsafe { situ(gu, beta, lb, a) }
    }

    /// y = x × sigmoid(g).
    pub fn mul_sigmoid(&self, x: &[f32], g: &[f32], y: &mut [f32]) {
        assert!(x.len() == g.len() && x.len() == y.len());
        // SAFETY: self proves the features; the slices are of one length
        unsafe { mul_sigmoid(x, g, y) }
    }

    /// x = cap tanh(x / cap).
    pub fn softcap(&self, x: &mut [f32], cap: f32) {
        // SAFETY: self proves the features
        unsafe { softcap(x, cap) }
    }

    /// out[c] = cur − tanh(F gate) cur + tanh(G gate) msg, for the channels c0.. of `out`: F and G are the rows of the
    /// 64 channels' weights stored by columns, `stride` floats to each of the 64 (the transpose of the checkpoint's
    /// [stride][64]). `cur` and `msg` are the channels' values.
    #[allow(clippy::too_many_arguments)]
    pub fn ctrl_out(&self, cur: &[f32], msg: &[f32], gate: &[f32], gain_t: &[f32], forget_t: &[f32], stride: usize, c0: usize, out: &mut [f32]) {
        let n = cur.len();
        assert!(msg.len() == n && out.len() == n && gate.len() == 64 && gain_t.len() == 64 * stride && forget_t.len() == 64 * stride && c0 + n <= stride);
        // SAFETY: self proves the features; the lengths are checked above
        unsafe { ctrl_out(cur, msg, gate, gain_t, forget_t, stride, c0, out) }
    }

    /// The outputs of a short convolution of C channels, for one token: o[c] = (w0 h0 + w1 h1 + w2 h2 + w3 x + [x] +
    /// the dynamic taps' terms) × scale, where h0..h2 are the 3 inputs before x, oldest first.
    /// `w` is [4][C] (w[0] the oldest's). `taps`: the dynamic taps of head (c / 128), [C / 128][4], for full attention.
    #[allow(clippy::too_many_arguments)]
    pub fn conv4(&self, h: [&[f32]; 3], x: &[f32], w: &[f32], taps: Option<&[f32]>, head_dim: usize, scale: f32, o: &mut [f32]) {
        let n = x.len();
        assert!(h.iter().all(|h| h.len() == n) && o.len() == n && w.len() == 4 * n);
        if let Some(t) = taps {
            assert_eq!(t.len(), n / head_dim * 4);
        }
        // SAFETY: self proves the features; the lengths are checked above
        unsafe { conv4(h, x, w, taps, head_dim, scale, o) }
    }

    /// Clips each head's `dim` values of `k` [heads][dim] to the norm `thr`: k ×= min(1, thr / (‖k‖ + 1e-6)), and the
    /// norms of `v`: v ×= 1 / sqrt(mean(v²) + eps). The values are `head_dim` at a time.
    pub fn kv_norm(&self, k: &mut [f32], v: &mut [f32], head_dim: usize, thr: f32, eps: f32) {
        assert_eq!(k.len(), v.len());
        for (kh, vh) in k.chunks_exact_mut(head_dim).zip(v.chunks_exact_mut(head_dim)) {
            // SAFETY: self proves the features; the slices hold head_dim values
            unsafe {
                let norm = dot(kh, kh).sqrt() + 1e-6;
                let f = (thr / norm).clamp(0.0, 1.0);
                scale_by(kh, f);
                let vs = (dot(vh, vh) / head_dim as f32 + eps).sqrt();
                scale_by(vh, 1.0 / vs);
            }
        }
    }

    /// Rows of `d` values of x, each times a row of the scales `s`, clipped to the norm thr, times post, into y:
    /// y[r] = v f post, v = x[r] s[r], f = min(1, thr / (‖v‖ + 1e-6)).
    pub fn clip_rows(&self, x: &[f32], s: &[f32], d: usize, thr: f32, post: f32, y: &mut [f32]) {
        assert!(x.len() == s.len() && x.len() == y.len() && x.len().is_multiple_of(d));
        for ((xr, sr), yr) in x.chunks_exact(d).zip(s.chunks_exact(d)).zip(y.chunks_exact_mut(d)) {
            // SAFETY: self proves the features; the rows hold d values each
            unsafe {
                let ss = mul_into(xr, sr, yr);
                let f = (thr / (ss.sqrt() + 1e-6)).clamp(0.0, 1.0) * post;
                scale_by(yr, f);
            }
        }
    }

    /// The f16s of x at y.
    pub fn to_f16(&self, x: &[f32], y: &mut [u16]) {
        assert_eq!(x.len(), y.len());
        // SAFETY: self proves the features (F16C); the slices are of one length
        unsafe { to_f16(x, y) }
    }

    /// The f32s of the BF16 row at `w` (each the f32 of the same high bits).
    pub fn bf16_row(&self, w: &[u16], out: &mut [f32]) {
        assert_eq!(w.len(), out.len());
        // SAFETY: self proves the features; the slices are of one length
        unsafe { bf16_row(w, out) }
    }

    /// y = the sigmoid of x.
    pub fn sigmoid(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        // SAFETY: self proves the features; the slices are of one length
        unsafe { sigmoid(x, y) }
    }

    /// y = the hyperbolic tangent of x.
    pub fn tanh(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        // SAFETY: self proves the features; the slices are of one length
        unsafe { tanh_into(x, y) }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (j, s) in acc.iter_mut().enumerate() {
                *s = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8 * j)), _mm256_loadu_ps(pb.add(i + 8 * j)), *s);
            }
            i += 32;
        }
        let mut s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        while i + 8 <= n {
            s = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s);
            i += 8;
        }
        let mut r = hsum(s);
        while i < n {
            r += a[i] * b[i];
            i += 1;
        }
        r
    }
}

/// (x . x, x . q) over the same values.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2(x: &[f32], q: &[f32]) -> (f32, f32) {
    unsafe {
        let n = x.len();
        let (px, pq) = (x.as_ptr(), q.as_ptr());
        let (mut s0, mut s1, mut d0, mut d1) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 16 <= n {
            let a = _mm256_loadu_ps(px.add(i));
            let b = _mm256_loadu_ps(px.add(i + 8));
            s0 = _mm256_fmadd_ps(a, a, s0);
            s1 = _mm256_fmadd_ps(b, b, s1);
            d0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(pq.add(i)), d0);
            d1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(pq.add(i + 8)), d1);
            i += 16;
        }
        let (mut ss, mut dd) = (hsum(_mm256_add_ps(s0, s1)), hsum(_mm256_add_ps(d0, d1)));
        while i < n {
            ss += x[i] * x[i];
            dd += x[i] * q[i];
            i += 1;
        }
        (ss, dd)
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm(x: &[f32], w: Option<&[f32]>, y: &mut [f32], eps: f32) {
    unsafe {
        let n = x.len();
        let ss = dot(x, x);
        let f = _mm256_set1_ps(1.0 / (ss / n as f32 + eps).sqrt());
        let (px, py) = (x.as_ptr(), y.as_mut_ptr());
        let mut i = 0;
        match w {
            Some(w) => {
                let pw = w.as_ptr();
                while i + 8 <= n {
                    let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(px.add(i)), f), _mm256_loadu_ps(pw.add(i)));
                    _mm256_storeu_ps(py.add(i), v);
                    i += 8;
                }
                let f = _mm256_cvtss_f32(f);
                while i < n {
                    y[i] = x[i] * f * w[i];
                    i += 1;
                }
            }
            None => {
                while i + 8 <= n {
                    _mm256_storeu_ps(py.add(i), _mm256_mul_ps(_mm256_loadu_ps(px.add(i)), f));
                    i += 8;
                }
                let f = _mm256_cvtss_f32(f);
                while i < n {
                    y[i] = x[i] * f;
                    i += 1;
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    unsafe {
        let n = y.len();
        let (py, px) = (y.as_mut_ptr(), x.as_ptr());
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(py.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(px.add(i)), _mm256_loadu_ps(py.add(i))));
            i += 8;
        }
        while i < n {
            y[i] += a * x[i];
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn combine(states: &[&[f32]], c: &[f32], out: &mut [f32]) {
    unsafe {
        let n = out.len();
        let po = out.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let mut acc = _mm256_mul_ps(_mm256_set1_ps(c[0]), _mm256_loadu_ps(states[0].as_ptr().add(i)));
            for (s, &cj) in states.iter().zip(c).skip(1) {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(cj), _mm256_loadu_ps(s.as_ptr().add(i)), acc);
            }
            _mm256_storeu_ps(po.add(i), acc);
            i += 8;
        }
        while i < n {
            out[i] = states.iter().zip(c).map(|(s, &cj)| s[i] * cj).sum();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn scale_by(x: &mut [f32], f: f32) {
    unsafe {
        let n = x.len();
        let p = x.as_mut_ptr();
        let fv = _mm256_set1_ps(f);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), fv));
            i += 8;
        }
        while i < n {
            x[i] *= f;
            i += 1;
        }
    }
}

/// y = x ⊙ s; gives the sum of squares of y.
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_into(x: &[f32], s: &[f32], y: &mut [f32]) -> f32 {
    unsafe {
        let n = x.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(i)), _mm256_loadu_ps(s.as_ptr().add(i)));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), v);
            acc = _mm256_fmadd_ps(v, v, acc);
            i += 8;
        }
        let mut r = hsum(acc);
        while i < n {
            y[i] = x[i] * s[i];
            r += y[i] * y[i];
            i += 1;
        }
        r
    }
}

/// e^x for x where the result is a normal f32 or less than 1 ulp of infinity; x below −87.3 gives 1.2e-38.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp_ps(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0)), _mm256_set1_ps(-87.3));
    let n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let mut r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let y = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    let y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
    let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(y, _mm256_castsi256_ps(e))
}

/// tanh x = 1 − 2 / (e^2x + 1), x clamped to ±15.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn tanh_ps(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(15.0)), _mm256_set1_ps(-15.0));
    let e = exp_ps(_mm256_add_ps(x, x));
    let d = _mm256_add_ps(e, _mm256_set1_ps(1.0));
    _mm256_fnmadd_ps(_mm256_div_ps(_mm256_set1_ps(2.0), d), _mm256_set1_ps(1.0), _mm256_set1_ps(1.0))
}

/// 1 / (1 + e^−x).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn sigmoid_ps(x: __m256) -> __m256 {
    let e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
    _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_add_ps(e, _mm256_set1_ps(1.0)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn situ(gu: &[f32], beta: f32, lb: f32, a: &mut [f32]) {
    unsafe {
        let n = a.len();
        let pg = gu.as_ptr();
        let pa = a.as_mut_ptr();
        let (bv, ib, lv, il) = (_mm256_set1_ps(beta), _mm256_set1_ps(1.0 / beta), _mm256_set1_ps(lb), _mm256_set1_ps(1.0 / lb));
        let mut i = 0;
        while i + 8 <= n {
            // g and u of 8 pairs, deinterleaved
            let lo = _mm256_loadu_ps(pg.add(2 * i));
            let hi = _mm256_loadu_ps(pg.add(2 * i + 8));
            let g = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, 0x88)), 0xd8));
            let u = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(lo, hi, 0xdd)), 0xd8));
            let t = _mm256_mul_ps(tanh_ps(_mm256_mul_ps(g, ib)), bv);
            let t = _mm256_mul_ps(t, sigmoid_ps(g));
            let y = _mm256_mul_ps(tanh_ps(_mm256_mul_ps(u, il)), lv);
            _mm256_storeu_ps(pa.add(i), _mm256_mul_ps(t, y));
            i += 8;
        }
        while i < n {
            let (g, u) = (gu[2 * i], gu[2 * i + 1]);
            a[i] = beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp())) * lb * (u / lb).tanh();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mul_sigmoid(x: &[f32], g: &[f32], y: &mut [f32]) {
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(i)), sigmoid_ps(_mm256_loadu_ps(g.as_ptr().add(i))));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), v);
            i += 8;
        }
        while i < n {
            y[i] = x[i] / (1.0 + (-g[i]).exp());
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softcap(x: &mut [f32], cap: f32) {
    unsafe {
        let n = x.len();
        let p = x.as_mut_ptr();
        let (cv, ic) = (_mm256_set1_ps(cap), _mm256_set1_ps(1.0 / cap));
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_mul_ps(tanh_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(i)), ic)), cv);
            _mm256_storeu_ps(p.add(i), v);
            i += 8;
        }
        while i < n {
            x[i] = cap * (x[i] / cap).tanh();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid(x: &[f32], y: &mut [f32]) {
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(y.as_mut_ptr().add(i), sigmoid_ps(_mm256_loadu_ps(x.as_ptr().add(i))));
            i += 8;
        }
        while i < n {
            y[i] = 1.0 / (1.0 + (-x[i]).exp());
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_into(x: &[f32], y: &mut [f32]) {
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(y.as_mut_ptr().add(i), tanh_ps(_mm256_loadu_ps(x.as_ptr().add(i))));
            i += 8;
        }
        while i < n {
            y[i] = x[i].tanh();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ctrl_out(cur: &[f32], msg: &[f32], gate: &[f32], gain_t: &[f32], forget_t: &[f32], stride: usize, c0: usize, out: &mut [f32]) {
    unsafe {
        let n = cur.len();
        let mut i = 0;
        while i + 8 <= n {
            let (mut f, mut g) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for (j, &gj) in gate.iter().enumerate() {
                let gv = _mm256_set1_ps(gj);
                f = _mm256_fmadd_ps(gv, _mm256_loadu_ps(forget_t.as_ptr().add(j * stride + c0 + i)), f);
                g = _mm256_fmadd_ps(gv, _mm256_loadu_ps(gain_t.as_ptr().add(j * stride + c0 + i)), g);
            }
            let (tf, tg) = (tanh_ps(f), tanh_ps(g));
            let c = _mm256_loadu_ps(cur.as_ptr().add(i));
            let m = _mm256_loadu_ps(msg.as_ptr().add(i));
            // c − tf c + tg m
            let r = _mm256_fnmadd_ps(tf, c, c);
            let r = _mm256_fmadd_ps(tg, m, r);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            let (mut f, mut g) = (0f32, 0f32);
            for (j, &gj) in gate.iter().enumerate() {
                f += gj * forget_t[j * stride + c0 + i];
                g += gj * gain_t[j * stride + c0 + i];
            }
            out[i] = cur[i] - f.tanh() * cur[i] + g.tanh() * msg[i];
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn conv4(h: [&[f32]; 3], x: &[f32], w: &[f32], taps: Option<&[f32]>, head_dim: usize, scale: f32, o: &mut [f32]) {
    unsafe {
        let n = x.len();
        let sc = _mm256_set1_ps(scale);
        let (p0, p1, p2, px) = (h[0].as_ptr(), h[1].as_ptr(), h[2].as_ptr(), x.as_ptr());
        let (w0, w1, w2, w3) = (w.as_ptr(), w.as_ptr().add(n), w.as_ptr().add(2 * n), w.as_ptr().add(3 * n));
        let mut i = 0;
        while i + 8 <= n {
            let (h0, h1, h2, xv) = (_mm256_loadu_ps(p0.add(i)), _mm256_loadu_ps(p1.add(i)), _mm256_loadu_ps(p2.add(i)), _mm256_loadu_ps(px.add(i)));
            let mut r = _mm256_mul_ps(_mm256_loadu_ps(w0.add(i)), h0);
            r = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i)), h1, r);
            r = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(i)), h2, r);
            r = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(i)), xv, r);
            if let Some(t) = taps {
                // the 4 taps of the head that channel i is of; a vector of 8 lies in one head
                let hd = i / head_dim;
                let tp = t.as_ptr().add(hd * 4);
                r = _mm256_fmadd_ps(xv, _mm256_set1_ps(*tp), r);
                r = _mm256_fmadd_ps(h2, _mm256_set1_ps(*tp.add(1)), r);
                r = _mm256_fmadd_ps(h1, _mm256_set1_ps(*tp.add(2)), r);
                r = _mm256_fmadd_ps(h0, _mm256_set1_ps(*tp.add(3)), r);
            }
            r = _mm256_add_ps(r, xv);
            _mm256_storeu_ps(o.as_mut_ptr().add(i), _mm256_mul_ps(r, sc));
            i += 8;
        }
        while i < n {
            let mut r = w[i] * h[0][i] + w[n + i] * h[1][i] + w[2 * n + i] * h[2][i] + w[3 * n + i] * x[i];
            if let Some(t) = taps {
                let hd = i / head_dim;
                r += x[i] * t[4 * hd] + h[2][i] * t[4 * hd + 1] + h[1][i] * t[4 * hd + 2] + h[0][i] * t[4 * hd + 3];
            }
            o[i] = (r + x[i]) * scale;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn to_f16(x: &[f32], y: &mut [u16]) {
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            let h = _mm256_cvtps_ph(_mm256_loadu_ps(x.as_ptr().add(i)), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(y.as_mut_ptr().add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            y[i] = half::f16::from_f32(x[i]).to_bits();
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_row(w: &[u16], out: &mut [f32]) {
    unsafe {
        let n = w.len();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(w.as_ptr().add(i) as *const __m128i)), 16);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_castsi256_ps(v));
            i += 8;
        }
        while i < n {
            out[i] = f32::from_bits((w[i] as u32) << 16);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u32 << 23) as f32) - 1.0
    }

    fn vec_of(n: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| rnd(seed) * scale).collect()
    }

    fn simd() -> Simd {
        Simd::detect().expect("AVX2, FMA and F16C")
    }

    #[track_caller]
    fn close(a: &[f32], b: &[f32], tol: f32) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol * y.abs().max(1.0), "{i}: {x} vs {y}");
        }
    }

    #[test]
    fn transcendental_accuracy() {
        let s = simd();
        // exp by the sigmoid and the tanh over the ranges that the engine has
        for n in [1usize, 7, 8, 33, 1000] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 / n as f32 - 0.5) * 60.0).collect();
            let mut y = vec![0f32; n];
            s.sigmoid(&x, &mut y);
            let want: Vec<f32> = x.iter().map(|&v| (1.0 / (1.0 + (-(v as f64)).exp())) as f32).collect();
            close(&y, &want, 2e-7);
            s.tanh(&x, &mut y);
            let want: Vec<f32> = x.iter().map(|&v| (v as f64).tanh() as f32).collect();
            close(&y, &want, 3e-7);
        }
    }

    #[test]
    fn dots_and_norms() {
        let s = simd();
        let mut seed = 0x1234_5678_9abc_def1;
        for n in [8usize, 16, 100, 2304, 1001] {
            let (a, b) = (vec_of(n, 2.0, &mut seed), vec_of(n, 2.0, &mut seed));
            let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let got = s.dot(&a, &b) as f64;
            assert!((got - want).abs() < 1e-3 * n as f64 * 0.1, "{got} vs {want}");
            let w = vec_of(n, 1.0, &mut seed);
            let mut y = vec![0f32; n];
            s.rms_norm(&a, Some(&w), &mut y, 1e-6);
            let ms = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / n as f64;
            let want: Vec<f32> = a.iter().zip(&w).map(|(x, w)| (*x as f64 / (ms + 1e-6).sqrt() * *w as f64) as f32).collect();
            close(&y, &want, 1e-5);
            let mut z = vec![0f32; n];
            s.rms_norm(&a, None, &mut z, 1e-6);
            let want: Vec<f32> = a.iter().map(|x| (*x as f64 / (ms + 1e-6).sqrt()) as f32).collect();
            close(&z, &want, 1e-5);
        }
    }

    #[test]
    fn mixes() {
        let s = simd();
        let mut seed = 0xdead_beef_1234_5678;
        for ns in [1usize, 2, 5, 11] {
            for n in [8usize, 64, 2304] {
                let st: Vec<Vec<f32>> = (0..ns).map(|_| vec_of(n, 3.0, &mut seed)).collect();
                let q = vec_of(n, 1.0, &mut seed);
                let refs: Vec<&[f32]> = st.iter().map(|v| &v[..]).collect();
                let mut out = vec![0f32; n];
                s.mix(&refs, &q, &mut out);
                // reference in f64
                let rs: Vec<f64> = st.iter().map(|v| 1.0 / (v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / n as f64 + 1e-6).sqrt()).collect();
                let sc: Vec<f64> = st.iter().zip(&rs).map(|(v, r)| v.iter().zip(&q).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>() * r / (n as f64).sqrt()).collect();
                let best = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|v| (v - best).exp()).collect();
                let t: f64 = e.iter().sum();
                let want: Vec<f32> = (0..n).map(|i| (0..ns).map(|j| e[j] / t * rs[j] * st[j][i] as f64).sum::<f64>() as f32).collect();
                close(&out, &want, 1e-5);
            }
        }
    }

    #[test]
    fn situ_matches_formula() {
        let s = simd();
        let mut seed = 0x77;
        for m in [8usize, 24, 1152, 13] {
            let gu = vec_of(2 * m, 8.0, &mut seed);
            let mut a = vec![0f32; m];
            s.situ(&gu, 4.0, 25.0, &mut a);
            let want: Vec<f32> = (0..m)
                .map(|i| {
                    let (g, u) = (gu[2 * i] as f64, gu[2 * i + 1] as f64);
                    (4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * 25.0 * (u / 25.0).tanh()) as f32
                })
                .collect();
            close(&a, &want, 1e-5);
        }
    }

    #[test]
    fn gates_caps_controls() {
        let s = simd();
        let mut seed = 0x99;
        let n = 2304;
        let (x, g) = (vec_of(n, 2.0, &mut seed), vec_of(n, 5.0, &mut seed));
        let mut y = vec![0f32; n];
        s.mul_sigmoid(&x, &g, &mut y);
        let want: Vec<f32> = x.iter().zip(&g).map(|(x, g)| (*x as f64 / (1.0 + (-*g as f64).exp())) as f32).collect();
        close(&y, &want, 1e-6);
        let mut c = vec_of(n, 40.0, &mut seed);
        let want: Vec<f32> = c.iter().map(|v| (30.0 * (*v as f64 / 30.0).tanh()) as f32).collect();
        s.softcap(&mut c, 30.0);
        // 1 - 2 / (e^2x + 1) has the absolute error of its 1 - 2 / y: 6e-8, times the cap
        close(&c, &want, 4e-6);
        // the controller's output
        let gate = vec_of(64, 1.0, &mut seed);
        let (gt, ft) = (vec_of(64 * n, 0.05, &mut seed), vec_of(64 * n, 0.05, &mut seed));
        let (cur, msg) = (vec_of(n, 2.0, &mut seed), vec_of(n, 2.0, &mut seed));
        let mut out = vec![0f32; n];
        s.ctrl_out(&cur, &msg, &gate, &gt, &ft, n, 0, &mut out);
        // the channels in parts
        let mut part = vec![0f32; n];
        for c0 in (0..n).step_by(512) {
            let m = 512.min(n - c0);
            s.ctrl_out(&cur[c0..c0 + m], &msg[c0..c0 + m], &gate, &gt, &ft, n, c0, &mut part[c0..c0 + m]);
        }
        assert_eq!(part, out);
        let want: Vec<f32> = (0..n)
            .map(|c| {
                let dg: f64 = (0..64).map(|j| gate[j] as f64 * gt[j * n + c] as f64).sum();
                let df: f64 = (0..64).map(|j| gate[j] as f64 * ft[j * n + c] as f64).sum();
                (cur[c] as f64 - df.tanh() * cur[c] as f64 + dg.tanh() * msg[c] as f64) as f32
            })
            .collect();
        close(&out, &want, 1e-5);
    }

    #[test]
    fn convolutions_clips_and_halves() {
        let s = simd();
        let mut seed = 0x55;
        let n = 1024;
        let h: Vec<Vec<f32>> = (0..3).map(|_| vec_of(n, 2.0, &mut seed)).collect();
        let (x, w) = (vec_of(n, 2.0, &mut seed), vec_of(4 * n, 1.0, &mut seed));
        let taps = vec_of(32, 1.0, &mut seed);
        for dy in [false, true] {
            let mut o = vec![0f32; n];
            s.conv4([&h[0], &h[1], &h[2]], &x, &w, dy.then_some(&taps[..]), 128, 0.4, &mut o);
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let mut r = w[i] as f64 * h[0][i] as f64 + w[n + i] as f64 * h[1][i] as f64 + w[2 * n + i] as f64 * h[2][i] as f64 + w[3 * n + i] as f64 * x[i] as f64;
                    if dy {
                        let t = &taps[(i / 128) * 4..];
                        r += x[i] as f64 * t[0] as f64 + h[2][i] as f64 * t[1] as f64 + h[1][i] as f64 * t[2] as f64 + h[0][i] as f64 * t[3] as f64;
                    }
                    ((r + x[i] as f64) * 0.4) as f32
                })
                .collect();
            close(&o, &want, 1e-5);
        }
        // clips
        let (mut k, mut v) = (vec_of(1024, 5.0, &mut seed), vec_of(1024, 5.0, &mut seed));
        let (k0, v0) = (k.clone(), v.clone());
        s.kv_norm(&mut k, &mut v, 128, 3.0, 1e-6);
        for h in 0..8 {
            let kr = &k0[h * 128..(h + 1) * 128];
            let norm: f64 = kr.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt() + 1e-6;
            let f = (3.0 / norm).clamp(0.0, 1.0);
            let vs = (v0[h * 128..(h + 1) * 128].iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / 128.0 + 1e-6).sqrt();
            for i in 0..128 {
                assert!((k[h * 128 + i] as f64 - kr[i] as f64 * f).abs() < 1e-4);
                assert!((v[h * 128 + i] as f64 - v0[h * 128 + i] as f64 / vs).abs() < 1e-4);
            }
        }
        let (x, sc) = (vec_of(24 * 128, 2.0, &mut seed), vec_of(24 * 128, 1.5, &mut seed));
        let mut y = vec![0f32; x.len()];
        s.clip_rows(&x, &sc, 128, 4.0, 1.7, &mut y);
        for r in 0..24 {
            let v: Vec<f64> = (0..128).map(|i| x[r * 128 + i] as f64 * sc[r * 128 + i] as f64).collect();
            let f = (4.0 / (v.iter().map(|x| x * x).sum::<f64>().sqrt() + 1e-6)).clamp(0.0, 1.0) * 1.7;
            for i in 0..128 {
                assert!((y[r * 128 + i] as f64 - v[i] * f).abs() < 1e-4);
            }
        }
        let z = vec_of(1000, 4.0, &mut seed);
        let mut hz = vec![0u16; 1000];
        s.to_f16(&z, &mut hz);
        for (a, b) in z.iter().zip(&hz) {
            assert_eq!(half::f16::from_f32(*a).to_bits(), *b);
        }
        let w: Vec<u16> = (0..2304u32).map(|i| (i * 7919) as u16).collect();
        let mut f = vec![0f32; w.len()];
        s.bf16_row(&w, &mut f);
        for (a, b) in w.iter().zip(&f) {
            assert_eq!(f32::from_bits((*a as u32) << 16).to_bits(), b.to_bits());
        }
    }

    #[test]
    fn axpy_and_combine() {
        let s = simd();
        let mut seed = 0x31;
        let n = 2304;
        let x = vec_of(n, 2.0, &mut seed);
        let mut y = vec_of(n, 2.0, &mut seed);
        let y0 = y.clone();
        s.axpy(&mut y, 0.7, &x);
        for i in 0..n {
            assert!((y[i] - (y0[i] + 0.7 * x[i])).abs() < 1e-5);
        }
    }
}
