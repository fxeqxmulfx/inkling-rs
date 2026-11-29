//! The vector math that a place's threads do on ranges of channels, in kernite's x86: partial sums of dot products, the
//! residual mixes, the loop's controllers, the short convolutions, the norms, the gates and the activation. The functions
//! take [`Simd`], which only a CPU with AVX2, FMA and F16C gives, and lengths that are multiples of 8.

use crate::cpu_math::Simd;

/// The kernels.
#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of the 8 floats of `sum`, into its float; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// e^x in each lane of `x`, from -87.3 to 88, into `x`, by Cephes' expf: x = n ln 2 + r, e^r by its polynomial;
    /// `n`, `r` and `y` are scratch.
    fn exp8(x: ymm, n: ymm, r: ymm, y: ymm) {
        vmulps(n, x, [[std::f32::consts::LOG2_E; 8]]);
        vroundps(n, n, 8);
        vmovaps(r, x);
        vfnmadd231ps(r, n, [[0.693_359_4f32; 8]]);
        vfnmadd231ps(r, n, [[-2.121_944_4e-4f32; 8]]);
        vmovaps(y, [[1.987_569_1e-4f32; 8]]);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            vfmadd213ps(y, r, [[c; 8]]);
        }
        vmulps(x, r, r);
        vfmadd213ps(y, x, r);
        vaddps(y, y, [[1.0f32; 8]]);
        vcvtps2dq(n, n);
        vpaddd(n, n, [[127i32; 8]]);
        vpslld(n, n, 23);
        vmulps(x, y, n);
    }

    /// tanh x = 1 - 2 / (e^2x + 1) in each lane of `x`, into `x`, of x at -15 to 15; `n`, `r` and `y` are scratch.
    fn tanh8(x: ymm, n: ymm, r: ymm, y: ymm) {
        vminps(x, x, [[15.0f32; 8]]);
        vmaxps(x, x, [[-15.0f32; 8]]);
        vaddps(x, x, x);
        exp8(x, n, r, y);
        vaddps(x, x, [[1.0f32; 8]]);
        vmovaps(y, [[2.0f32; 8]]);
        vdivps(x, y, x);
        vmovaps(y, [[1.0f32; 8]]);
        vsubps(x, y, x);
    }

    /// 1 / (1 + e^-x) in each lane of `x`, into `x`; `n`, `r` and `y` are scratch.
    fn sigmoid8(x: ymm, n: ymm, r: ymm, y: ymm) {
        zero(n);
        vsubps(x, n, x);
        vminps(x, x, [[88.0f32; 8]]);
        vmaxps(x, x, [[-87.3f32; 8]]);
        exp8(x, n, r, y);
        vaddps(x, x, [[1.0f32; 8]]);
        vmovaps(y, [[1.0f32; 8]]);
        vdivps(x, y, x);
    }

    /// Adds x . x to the float at `out`, and x . q to the next, for each of the Q queries whose addresses are at `q`:
    /// `n` floats each, a multiple of 16 and more than none.
    #[instances(0, 1, 2, 3, 4)]
    pub unsafe extern "sysv64" fn dots<const Q: usize>(x: *const f32, q: *const *const f32, n: usize, out: *mut f32) {
        let s: [ymm; 2 * (Q + 1)];
        for v in 0..2 * (Q + 1) {
            zero(s[v]);
        }
        let qp: [gpr; Q];
        for j in 0..Q {
            mov(qp[j], [q + 8 * j]);
        }
        let i: gpr;
        shl(n, 2);
        zero(i);
        label(step);
        for v in 0..2 {
            let a: ymm;
            vmovups(a, [x + i + 32 * v]);
            vfmadd231ps(s[v], a, a);
            for j in 0..Q {
                vfmadd231ps(s[2 * j + 2 + v], a, [qp[j] + i + 32 * v]);
            }
        }
        add(i, 64);
        cmp(i, n);
        jb(step);
        let high: ymm;
        for j in 0..Q + 1 {
            vaddps(s[2 * j], s[2 * j], s[2 * j + 1]);
            hsum(s[2 * j], high);
            vaddss(s[2 * j].xmm, s[2 * j].xmm, [out + 4 * j]);
            vmovss([out + 4 * j], s[2 * j].xmm);
        }
        ret();
    }

    /// y = the sum of c[j] x[j] over the S vectors whose addresses are at `x`, and the sum of its squares: `n` floats each,
    /// a multiple of 16 and more than none. If NT is 1, y is at a multiple of 32 and written past the caches.
    #[instances(
        (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1),
    )]
    pub unsafe extern "sysv64" fn combine<const S: usize, const NT: usize>(
        x: *const *const f32,
        c: *const f32,
        n: usize,
        y: *mut f32,
    ) -> f32 {
        let cv: [ymm; S];
        let xp: [gpr; S];
        for j in 0..S {
            vbroadcastss(cv[j], [c + 4 * j]);
            mov(xp[j], [x + 8 * j]);
        }
        let sum: [ymm; 2];
        zero(sum[0]);
        zero(sum[1]);
        let i: gpr;
        shl(n, 2);
        zero(i);
        label(step);
        let r: [ymm; 2];
        for v in 0..2 {
            vmulps(r[v], cv[0], [xp[0] + i + 32 * v]);
        }
        for j in 1..S {
            for v in 0..2 {
                vfmadd231ps(r[v], cv[j], [xp[j] + i + 32 * v]);
            }
        }
        for v in 0..2 {
            if NT == 1 {
                vmovntps([y + i + 32 * v], r[v]);
            } else {
                vmovups([y + i + 32 * v], r[v]);
            }
            vfmadd231ps(sum[v], r[v], r[v]);
        }
        add(i, 64);
        cmp(i, n);
        jb(step);
        vaddps(sum[0], sum[0], sum[1]);
        hsum(sum[0], sum[1]);
        ret(sum[0].xmm);
    }

    /// y = x f w, of `n` floats each, a multiple of 8 and more than none, with y at a multiple of 32 and written past the
    /// caches.
    pub unsafe extern "sysv64" fn scaled_nt(x: *const f32, f: f32, w: *const f32, y: *mut f32, n: usize) {
        let (fv, v): (ymm, ymm);
        let i: gpr;
        vbroadcastss(fv, f);
        shl(n, 2);
        zero(i);
        label(step);
        vmulps(v, fv, [x + i]);
        vmulps(v, v, [w + i]);
        vmovntps([y + i], v);
        add(i, 32);
        cmp(i, n);
        jb(step);
        ret();
    }

    /// y = x, as `scaled_nt`.
    pub unsafe extern "sysv64" fn copy_nt(x: *const f32, y: *mut f32, n: usize) {
        let v: ymm;
        let i: gpr;
        shl(n, 2);
        zero(i);
        label(step);
        vmovups(v, [x + i]);
        vmovntps([y + i], v);
        add(i, 32);
        cmp(i, n);
        jb(step);
        ret();
    }

    /// The stores past the caches before it are seen before the stores after it.
    pub extern "sysv64" fn fence() {
        sfence();
        ret();
    }

    /// y = x f w, as far as each has 8 values more.
    pub extern "sysv64" fn scaled(x: &[f32], f: f32, w: &[f32], y: &mut [f32]) {
        let (fv, v): (ymm, ymm);
        let (i, j): (gpr, gpr);
        vbroadcastss(fv, f);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        cmp(j, w.len);
        ja(done);
        cmp(j, y.len);
        ja(done);
        vmulps(v, fv, [x + i * 4]);
        vmulps(v, v, [w + i * 4]);
        vmovups([y + i * 4], v);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }

    /// x = x f, as far as it has 8 values more.
    pub extern "sysv64" fn scale(x: &mut [f32], f: f32) {
        let (fv, v): (ymm, ymm);
        let (i, j): (gpr, gpr);
        vbroadcastss(fv, f);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        vmulps(v, fv, [x + i * 4]);
        vmovups([x + i * 4], v);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }

    /// A short convolution of `n` channels, a multiple of 8 and more than none: o = (w0 h0 + w1 h1 + w2 h2 + w3 x + the
    /// dynamic taps' terms, if TAPS is 1, + x) scale, and an addend if ADD is 1. The addresses of h0, h1, h2, x, w0, w1,
    /// w2, w3, o, the 4 taps and the addend are at `a`.
    #[instances((0, 0), (0, 1), (1, 0), (1, 1))]
    pub unsafe extern "sysv64" fn conv<const TAPS: usize, const ADD: usize>(a: *const usize, n: usize, scale: f32) {
        let (h, w): ([gpr; 3], [gpr; 4]);
        let (x, o, i): (gpr, gpr, gpr);
        for j in 0..3 {
            mov(h[j], [a + 8 * j]);
        }
        mov(x, [a + 24]);
        for j in 0..4 {
            mov(w[j], [a + 32 + 8 * j]);
        }
        mov(o, [a + 64]);
        let sc: ymm;
        vbroadcastss(sc, scale);
        let t: [ymm; 4 * TAPS];
        if TAPS == 1 {
            let p: gpr;
            mov(p, [a + 72]);
            for j in 0..4 {
                vbroadcastss(t[j], [p + 4 * j]);
            }
        }
        mov(a, [a + 80]);
        shl(n, 2);
        zero(i);
        label(step);
        let (r, xv): (ymm, ymm);
        let hv: [ymm; 3];
        vmovups(hv[0], [h[0] + i]);
        vmulps(r, hv[0], [w[0] + i]);
        for j in 1..3 {
            vmovups(hv[j], [h[j] + i]);
            vfmadd231ps(r, hv[j], [w[j] + i]);
        }
        vmovups(xv, [x + i]);
        vfmadd231ps(r, xv, [w[3] + i]);
        if TAPS == 1 {
            vfmadd231ps(r, xv, t[0]);
            for j in 0..3 {
                vfmadd231ps(r, hv[2 - j], t[j + 1]);
            }
        }
        vaddps(r, r, xv);
        vmulps(r, r, sc);
        if ADD == 1 {
            vaddps(r, r, [a + i]);
        }
        vmovups([o + i], r);
        add(i, 32);
        cmp(i, n);
        jb(step);
        ret();
    }

    /// The output of a controller for a block of 32 channels: out = cur - tanh(F gate) cur + tanh(G gate) msg, with the
    /// BF16 weights at `w`, for each of the 64 gates 32 gains and 32 forget weights, as `ctrl_blocks` orders them: a
    /// BF16 unpacked after a zero is the f32 of the same bits.
    pub unsafe extern "sysv64" fn ctrl(
        w: *const u16,
        gate: *const f32,
        cur: *const f32,
        msg: *const f32,
        out: *mut f32,
    ) {
        let (gain, forget): ([ymm; 4], [ymm; 4]);
        let (none, g, a): (ymm, ymm, ymm);
        let count: gpr;
        for v in 0..4 {
            zero(gain[v]);
            zero(forget[v]);
        }
        vpxor(none.xmm, none.xmm, none.xmm);
        mov(count, 64);
        label(step);
        vbroadcastss(g, [gate]);
        for v in 0..2 {
            vpunpcklwd(a, none, [w + 32 * v]);
            vfmadd231ps(gain[2 * v], g, a);
            vpunpckhwd(a, none, [w + 32 * v]);
            vfmadd231ps(gain[2 * v + 1], g, a);
        }
        for v in 0..2 {
            vpunpcklwd(a, none, [w + 64 + 32 * v]);
            vfmadd231ps(forget[2 * v], g, a);
            vpunpckhwd(a, none, [w + 64 + 32 * v]);
            vfmadd231ps(forget[2 * v + 1], g, a);
        }
        add(w, 128);
        add(gate, 4);
        dec(count);
        jne(step);
        let (n, r, y): (ymm, ymm, ymm);
        for v in 0..4 {
            tanh8(forget[v], n, r, y);
            tanh8(gain[v], n, r, y);
            let c: ymm;
            vmovups(c, [cur + 32 * v]);
            vfnmadd213ps(forget[v], c, c);
            vfmadd231ps(forget[v], gain[v], [msg + 32 * v]);
            vmovups([out + 32 * v], forget[v]);
        }
        ret();
    }

    /// An expert's activation: a[i] = beta tanh(g / beta) sigmoid(g) lb tanh(u / lb), from its gate and up values
    /// interleaved, [g0, u0, g1, u1, ..], as far as `gu` has 16 more and `a` 8.
    pub extern "sysv64" fn situ(gu: &[f32], a: &mut [f32], beta: f32, lb: f32) {
        let (bv, ib, lv, il): (ymm, ymm, ymm, ymm);
        let (g, u, s, n, r, y): (ymm, ymm, ymm, ymm, ymm, ymm);
        let (i, j, k, l): (gpr, gpr, gpr, gpr);
        vbroadcastss(bv, beta);
        vbroadcastss(lv, lb);
        vmovaps(n, [[1.0f32; 8]]);
        vdivps(ib, n, bv);
        vdivps(il, n, lv);
        zero(i);
        zero(k);
        label(step);
        lea(j, [i + 8]);
        cmp(j, a.len);
        ja(done);
        lea(l, [k + 16]);
        cmp(l, gu.len);
        ja(done);
        vmovups(y, [gu + k * 4]);
        vmovups(u, [gu + k * 4 + 32]);
        vshufps(g, y, u, 0x88);
        vshufps(u, y, u, 0xdd);
        vpermpd(g, g, 0xd8);
        vpermpd(u, u, 0xd8);
        vmovaps(s, g);
        sigmoid8(s, n, r, y);
        vmulps(g, g, ib);
        tanh8(g, n, r, y);
        vmulps(g, g, bv);
        vmulps(g, g, s);
        vmulps(u, u, il);
        tanh8(u, n, r, y);
        vmulps(u, u, lv);
        vmulps(g, g, u);
        vmovups([a + i * 4], g);
        mov(i, j);
        mov(k, l);
        jmp(step);
        label(done);
        ret();
    }

    /// x = x sigmoid(g), as far as each has 8 values more.
    pub extern "sysv64" fn mul_sigmoid(x: &mut [f32], g: &[f32]) {
        let (s, n, r, y): (ymm, ymm, ymm, ymm);
        let (i, j): (gpr, gpr);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        cmp(j, g.len);
        ja(done);
        vmovups(s, [g + i * 4]);
        sigmoid8(s, n, r, y);
        vmulps(s, s, [x + i * 4]);
        vmovups([x + i * 4], s);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }

    /// x = sigmoid(x), as far as it has 8 values more.
    pub extern "sysv64" fn sigmoid(x: &mut [f32]) {
        let (s, n, r, y): (ymm, ymm, ymm, ymm);
        let (i, j): (gpr, gpr);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        vmovups(s, [x + i * 4]);
        sigmoid8(s, n, r, y);
        vmovups([x + i * 4], s);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }

    /// x = cap tanh(x / cap), as far as it has 8 values more.
    pub extern "sysv64" fn softcap(x: &mut [f32], cap: f32) {
        let (cv, ic, s, n, r, y): (ymm, ymm, ymm, ymm, ymm, ymm);
        let (i, j): (gpr, gpr);
        vbroadcastss(cv, cap);
        vmovaps(n, [[1.0f32; 8]]);
        vdivps(ic, n, cv);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        vmulps(s, ic, [x + i * 4]);
        tanh8(s, n, r, y);
        vmulps(s, s, cv);
        vmovups([x + i * 4], s);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }

    /// The f16s of x, as far as each has 8 values more.
    pub extern "sysv64" fn to_f16(x: &[f32], y: &mut [u16]) {
        let v: ymm;
        let (i, j): (gpr, gpr);
        zero(i);
        label(step);
        lea(j, [i + 8]);
        cmp(j, x.len);
        ja(done);
        cmp(j, y.len);
        ja(done);
        vmovups(v, [x + i * 4]);
        vcvtps2ph([y + i * 2], v, 0);
        mov(i, j);
        jmp(step);
        label(done);
        ret();
    }
}

/// Adds x . x to out[0], and x . q to out[1 + j] for each query j. The lengths are multiples of 16.
pub fn dots(_: Simd, x: &[f32], qs: &[&[f32]], out: &mut [f32]) {
    assert!(x.len().is_multiple_of(16) && qs.iter().all(|q| q.len() == x.len()) && out.len() > qs.len());
    let p: [*const f32; 4] = std::array::from_fn(|j| qs.get(j).map_or(std::ptr::null(), |q| q.as_ptr()));
    let (x, q, n, o) = (x.as_ptr(), p.as_ptr(), x.len(), out.as_mut_ptr());
    if n == 0 {
        return;
    }
    // SAFETY: Simd proves the features; the queries hold as many values as x, and out a sum of each and one more
    unsafe {
        match qs.len() {
            0 => kernels::dots::<0>(x, q, n, o),
            1 => kernels::dots::<1>(x, q, n, o),
            2 => kernels::dots::<2>(x, q, n, o),
            3 => kernels::dots::<3>(x, q, n, o),
            4 => kernels::dots::<4>(x, q, n, o),
            more => panic!("{more} queries"),
        }
    }
}

/// Where a vector is written to: through the caches, or past them, for one that all threads read next. The lines that
/// many threads have just written cost each thread that reads them about 100 ns a line, as they are in the caches of so
/// many cores; those that are in none cost next to nothing. A thread that writes past the caches ends by [`fence`].
#[derive(Clone, Copy, PartialEq)]
pub enum To {
    Cache,
    Memory,
}

/// What the thread has written past the caches is there for the others once it has ended its part of a launch.
pub fn fence(_: Simd) {
    kernels::fence();
}

/// y = the sum of c[j] x[j], and the sum of its squares. The lengths are multiples of 16, and x is of 15 vectors at most.
pub fn combine(_: Simd, x: &[&[f32]], c: &[f32], to: To, y: &mut [f32]) -> f32 {
    const PART: usize = 256;
    let n = y.len();
    assert!((1..=15).contains(&x.len()) && c.len() >= x.len() && n.is_multiple_of(16) && x.iter().all(|x| x.len() == n));
    assert!(to == To::Cache || y.as_ptr().align_offset(32) == 0);
    let mut sum = 0.0;
    for from in (0..n).step_by(PART) {
        let len = PART.min(n - from);
        let mut some = [0f32; PART];
        // SAFETY: Simd proves the features, and the vectors hold `len` values from `from` on, as y does
        unsafe {
            let y = y.as_mut_ptr().add(from);
            let at = |x: &[f32]| x.as_ptr().add(from);
            if x.len() <= 8 {
                let p: [*const f32; 8] = std::array::from_fn(|j| x.get(j).map_or(std::ptr::null(), |x| at(x)));
                sum += combine_some(x.len(), p.as_ptr(), c.as_ptr(), len, to, y);
            } else {
                // the sum of 8 of them, and it and the others'
                let (first, rest) = x.split_at(8);
                let p: [*const f32; 8] = std::array::from_fn(|j| at(first[j]));
                combine_some(8, p.as_ptr(), c.as_ptr(), len, To::Cache, some.as_mut_ptr());
                let p: [*const f32; 8] = std::array::from_fn(|j| match j {
                    0 => some.as_ptr(),
                    _ => rest.get(j - 1).map_or(std::ptr::null(), |x| at(x)),
                });
                let c: [f32; 8] = std::array::from_fn(|j| if j == 0 { 1.0 } else { c.get(7 + j).copied().unwrap_or(0.0) });
                sum += combine_some(rest.len() + 1, p.as_ptr(), c.as_ptr(), len, to, y);
            }
        }
    }
    sum
}

/// [`kernels::combine`] of `s` vectors.
///
/// # Safety
/// As the kernel's.
unsafe fn combine_some(s: usize, p: *const *const f32, c: *const f32, n: usize, to: To, y: *mut f32) -> f32 {
    // SAFETY: the caller's
    unsafe {
        match (s, to) {
            (1, To::Cache) => kernels::combine::<1, 0>(p, c, n, y),
            (2, To::Cache) => kernels::combine::<2, 0>(p, c, n, y),
            (3, To::Cache) => kernels::combine::<3, 0>(p, c, n, y),
            (4, To::Cache) => kernels::combine::<4, 0>(p, c, n, y),
            (5, To::Cache) => kernels::combine::<5, 0>(p, c, n, y),
            (6, To::Cache) => kernels::combine::<6, 0>(p, c, n, y),
            (7, To::Cache) => kernels::combine::<7, 0>(p, c, n, y),
            (_, To::Cache) => kernels::combine::<8, 0>(p, c, n, y),
            (1, To::Memory) => kernels::combine::<1, 1>(p, c, n, y),
            (2, To::Memory) => kernels::combine::<2, 1>(p, c, n, y),
            (3, To::Memory) => kernels::combine::<3, 1>(p, c, n, y),
            (4, To::Memory) => kernels::combine::<4, 1>(p, c, n, y),
            (5, To::Memory) => kernels::combine::<5, 1>(p, c, n, y),
            (6, To::Memory) => kernels::combine::<6, 1>(p, c, n, y),
            (7, To::Memory) => kernels::combine::<7, 1>(p, c, n, y),
            (_, To::Memory) => kernels::combine::<8, 1>(p, c, n, y),
        }
    }
}

/// The sum of the squares of x.
pub fn sum_sq(simd: Simd, x: &[f32]) -> f32 {
    let mut s = [0.0];
    dots(simd, x, &[], &mut s);
    s[0]
}

/// y = x f w, written past the caches: y is at a multiple of 32.
pub fn scaled_nt(_: Simd, x: &[f32], f: f32, w: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && w.len() == x.len() && x.len().is_multiple_of(8) && y.as_ptr().align_offset(32) == 0);
    if !y.is_empty() {
        // SAFETY: Simd proves the features; the slices are of one length, and y is at a multiple of 32
        unsafe { kernels::scaled_nt(x.as_ptr(), f, w.as_ptr(), y.as_mut_ptr(), y.len()) }
    }
}

/// y = x, written past the caches: y is at a multiple of 32.
pub fn copy_nt(_: Simd, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && x.len().is_multiple_of(8) && y.as_ptr().align_offset(32) == 0);
    if !y.is_empty() {
        // SAFETY: as in `scaled_nt`
        unsafe { kernels::copy_nt(x.as_ptr(), y.as_mut_ptr(), y.len()) }
    }
}

/// y = x f w.
pub fn scaled(_: Simd, x: &[f32], f: f32, w: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && w.len() == x.len() && x.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::scaled(x, f, w, y) }
}

/// x *= f.
pub fn scale(_: Simd, x: &mut [f32], f: f32) {
    assert!(x.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::scale(x, f) }
}

/// A short convolution of a range of channels, for one token: o = (w0 h0 + w1 h1 + w2 h2 + w3 x + [the dynamic taps'
/// terms] + x) scale, where h0..h2 are the 3 inputs before x, oldest first, and w0 the oldest's weights.
pub fn conv(_: Simd, h: [&[f32]; 3], x: &[f32], w: [&[f32]; 4], taps: Option<&[f32; 4]>, scale: f32, o: &mut [f32]) {
    let n = o.len();
    assert!(n.is_multiple_of(8) && x.len() == n && h.iter().all(|h| h.len() == n) && w.iter().all(|w| w.len() == n));
    if n == 0 {
        return;
    }
    let t = taps.map_or(std::ptr::null(), |t| t.as_ptr());
    let o = o.as_mut_ptr();
    let a = [h[0].as_ptr(), h[1].as_ptr(), h[2].as_ptr(), x.as_ptr(), w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(), o, t, o].map(|p| p as usize);
    // SAFETY: Simd proves the features; the slices hold n values, and the taps 4
    unsafe {
        match taps {
            None => kernels::conv::<0, 0>(a.as_ptr(), n, scale),
            Some(_) => kernels::conv::<1, 0>(a.as_ptr(), n, scale),
        }
    }
}

/// As [`conv`] with no dynamic taps, and `add` added to it, or what `o` has, if there is none.
pub fn conv_add(_: Simd, h: [&[f32]; 3], x: &[f32], w: [&[f32]; 4], scale: f32, add: Option<&[f32]>, o: &mut [f32]) {
    let n = o.len();
    assert!(n.is_multiple_of(8) && x.len() == n && h.iter().all(|h| h.len() == n) && w.iter().all(|w| w.len() == n) && add.is_none_or(|a| a.len() == n));
    if n == 0 {
        return;
    }
    let o = o.as_mut_ptr();
    let add = add.map_or(o as *const f32, |a| a.as_ptr());
    let a = [h[0].as_ptr(), h[1].as_ptr(), h[2].as_ptr(), x.as_ptr(), w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(), o, std::ptr::null(), add].map(|p| p as usize);
    // SAFETY: Simd proves the features; the slices hold n values
    unsafe { kernels::conv::<0, 1>(a.as_ptr(), n, scale) }
}

/// Channels of a block of a controller's output weights.
pub const CTRL: usize = 32;
/// The gates of a controller.
pub const GATES: usize = 64;
/// BF16 values of a block: for each gate, the gains of its channels and their forget weights.
pub const CTRL_BLOCK: usize = GATES * 2 * CTRL;

/// The weights of a controller's output by blocks of channels, from the checkpoint's [channels][gates]: `at(channel,
/// gate)` gives a gain and a forget weight. Each 16 values are in the order that unpacking them, the low half of each
/// lane and then the high one, gives 8 channels and then 8 more.
pub fn ctrl_blocks(channels: usize, at: impl Fn(usize, usize) -> [u16; 2], out: &mut [u16]) {
    assert!(channels.is_multiple_of(CTRL) && out.len() == channels / CTRL * CTRL_BLOCK);
    // the place of the channel c of 16: of 0..8, 4 in the low half of each lane, and of 8..16 in the high half
    let pos = |c: usize| (c & 3) | (c & 4) << 1 | (c & 8) >> 1;
    for (b, block) in out.chunks_exact_mut(CTRL_BLOCK).enumerate() {
        for (g, row) in block.chunks_exact_mut(2 * CTRL).enumerate() {
            let (gain, forget) = row.split_at_mut(CTRL);
            for c in 0..CTRL {
                let [a, f] = at(b * CTRL + c, g);
                gain[(c & !15) | pos(c & 15)] = a;
                forget[(c & !15) | pos(c & 15)] = f;
            }
        }
    }
}

/// The output of a controller for a block of channels: out = cur − tanh(F gate) cur + tanh(G gate) msg.
pub fn ctrl_out(_: Simd, w: &[u16], gate: &[f32], cur: &[f32], msg: &[f32], out: &mut [f32]) {
    assert!(w.len() == CTRL_BLOCK && gate.len() == GATES && cur.len() == CTRL && msg.len() == CTRL && out.len() == CTRL);
    // SAFETY: Simd proves the features; the lengths are those of the kernel's
    unsafe { kernels::ctrl(w.as_ptr(), gate.as_ptr(), cur.as_ptr(), msg.as_ptr(), out.as_mut_ptr()) }
}

/// The activation of an expert, see [`kernels::situ`].
pub fn situ(_: Simd, gu: &[f32], beta: f32, lb: f32, a: &mut [f32]) {
    assert!(gu.len() == 2 * a.len() && a.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::situ(gu, a, beta, lb) }
}

/// x *= sigmoid(g).
pub fn mul_sigmoid(_: Simd, x: &mut [f32], g: &[f32]) {
    assert!(x.len() == g.len() && x.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::mul_sigmoid(x, g) }
}

/// x = sigmoid(x).
pub fn sigmoid(_: Simd, x: &mut [f32]) {
    assert!(x.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::sigmoid(x) }
}

/// x = cap tanh(x / cap), of any length.
pub fn softcap(_: Simd, x: &mut [f32], cap: f32) {
    let (whole, rest) = x.split_at_mut(x.len() & !7);
    // SAFETY: Simd proves the features
    unsafe { kernels::softcap(whole, cap) }
    if !rest.is_empty() {
        let mut last = [0.0; 8];
        last[..rest.len()].copy_from_slice(rest);
        // SAFETY: as above
        unsafe { kernels::softcap(&mut last, cap) }
        rest.copy_from_slice(&last[..rest.len()]);
    }
}

/// The f16s of x at y.
pub fn to_f16(_: Simd, x: &[f32], y: &mut [u16]) {
    assert!(x.len() == y.len() && x.len().is_multiple_of(8));
    // SAFETY: Simd proves the features
    unsafe { kernels::to_f16(x, y) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::tests::rnd;

    fn simd() -> Simd {
        Simd::detect().expect("AVX2, FMA and F16C")
    }

    fn vec_of(n: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| ((rnd(seed) >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale).collect()
    }

    /// `n` floats at a multiple of 32.
    fn aligned(n: usize) -> crate::abuf::ABuf<f32> {
        crate::abuf::ABuf::new(n)
    }

    #[track_caller]
    fn close(got: &[f32], want: impl IntoIterator<Item = f64>, by: f64) {
        let mut want = want.into_iter();
        for (i, (g, w)) in got.iter().zip(&mut want).enumerate() {
            assert!((*g as f64 - w).abs() <= by * w.abs().max(1.0), "{i}: {g} and {w}");
        }
        assert!(want.next().is_none());
    }

    #[test]
    fn dots_add_to_what_is_there() {
        let mut seed = 7;
        for nq in 0..5 {
            for n in [0, 16, 96, 1152] {
                let x = vec_of(n, 2.0, &mut seed);
                let qs: Vec<Vec<f32>> = (0..nq).map(|_| vec_of(n, 1.0, &mut seed)).collect();
                let refs: Vec<&[f32]> = qs.iter().map(|q| &q[..]).collect();
                let mut out = vec![1.0; nq + 1];
                dots(simd(), &x, &refs, &mut out);
                let want = |q: &[f32]| 1.0 + x.iter().zip(q).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
                close(&out, [want(&x)].into_iter().chain(qs.iter().map(|q| want(q))), 1e-5);
            }
        }
    }

    #[test]
    fn combinations_are_sums() {
        let mut seed = 9;
        for ns in 1..=15 {
            for n in [0, 48, 1152] {
                let x: Vec<Vec<f32>> = (0..ns).map(|_| vec_of(n, 2.0, &mut seed)).collect();
                let c = vec_of(ns, 1.0, &mut seed);
                let refs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
                let want: Vec<f64> = (0..n).map(|i| x.iter().zip(&c).map(|(x, c)| x[i] as f64 * *c as f64).sum()).collect();
                for to in [To::Cache, To::Memory] {
                    let mut y = aligned(n);
                    let ss = combine(simd(), &refs, &c, to, &mut y);
                    fence(simd());
                    close(&y, want.iter().copied(), 1e-5);
                    close(&[ss], [want.iter().map(|v| v * v).sum::<f64>()], 1e-4);
                }
            }
        }
    }

    #[test]
    fn convolutions_are_the_formula() {
        let mut seed = 5;
        let n = 128;
        let h: Vec<Vec<f32>> = (0..3).map(|_| vec_of(n, 2.0, &mut seed)).collect();
        let (x, add) = (vec_of(n, 2.0, &mut seed), vec_of(n, 2.0, &mut seed));
        let w: Vec<Vec<f32>> = (0..4).map(|_| vec_of(n, 1.0, &mut seed)).collect();
        let t = [0.3f32, -0.2, 0.7, 0.1];
        let want = |taps: bool, add: Option<&[f32]>| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let mut r = (0..3).map(|j| w[j][i] as f64 * h[j][i] as f64).sum::<f64>() + (w[3][i] as f64 + 1.0) * x[i] as f64;
                    if taps {
                        r += x[i] as f64 * t[0] as f64 + h[2][i] as f64 * t[1] as f64 + h[1][i] as f64 * t[2] as f64 + h[0][i] as f64 * t[3] as f64;
                    }
                    r * 0.4f32 as f64 + add.map_or(0.0, |a| a[i] as f64)
                })
                .collect()
        };
        let (hs, ws) = ([&h[0][..], &h[1], &h[2]], [&w[0][..], &w[1], &w[2], &w[3]]);
        let mut o = vec![0.0; n];
        conv(simd(), hs, &x, ws, None, 0.4, &mut o);
        close(&o, want(false, None), 1e-5);
        conv(simd(), hs, &x, ws, Some(&t), 0.4, &mut o);
        close(&o, want(true, None), 1e-5);
        conv_add(simd(), hs, &x, ws, 0.4, Some(&add), &mut o);
        close(&o, want(false, Some(&add)), 1e-5);
        let mut o = add.clone();
        conv_add(simd(), hs, &x, ws, 0.4, None, &mut o);
        close(&o, want(false, Some(&add)), 1e-5);
    }

    /// The blocks give what cpu_math.rs's controller gives of the same weights as f32.
    #[test]
    fn controllers_are_those_of_the_transposed_weights() {
        let mut seed = 11;
        let n = 128;
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let (gain, forget): (Vec<u16>, Vec<u16>) = (0..n * GATES).map(|_| (bf(vec_of(1, 0.2, &mut seed)[0]), bf(vec_of(1, 0.2, &mut seed)[0]))).unzip();
        let mut blocks = vec![0; n / CTRL * CTRL_BLOCK];
        ctrl_blocks(n, |c, g| [gain[c * GATES + g], forget[c * GATES + g]], &mut blocks);
        let of = |w: &[u16]| -> Vec<f32> { (0..GATES * n).map(|i| f32::from_bits((w[i % n * GATES + i / n] as u32) << 16)).collect() };
        let (gain_t, forget_t) = (of(&gain), of(&forget));
        let (gate, cur, msg) = (vec_of(GATES, 1.0, &mut seed), vec_of(n, 2.0, &mut seed), vec_of(n, 2.0, &mut seed));
        let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
        simd().ctrl_out(&cur, &msg, &gate, &gain_t, &forget_t, n, 0, &mut want);
        for b in 0..n / CTRL {
            let r = b * CTRL..(b + 1) * CTRL;
            ctrl_out(simd(), &blocks[b * CTRL_BLOCK..(b + 1) * CTRL_BLOCK], &gate, &cur[r.clone()], &msg[r.clone()], &mut got[r]);
        }
        close(&got, want.iter().map(|v| *v as f64), 1e-6);
    }

    /// The kernels give what cpu_math.rs's do.
    #[test]
    fn gates_caps_norms_and_halves() {
        let mut seed = 3;
        let n = 2304;
        let (x, w) = (vec_of(n, 2.0, &mut seed), vec_of(n, 20.0, &mut seed));
        let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
        scaled(simd(), &x, 0.5, &w, &mut got);
        assert!((0..n).all(|i| got[i] == x[i] * 0.5 * w[i]));
        let mut past = aligned(n);
        scaled_nt(simd(), &x, 0.5, &w, &mut past);
        fence(simd());
        assert_eq!(past[..], got);
        copy_nt(simd(), &x, &mut past);
        fence(simd());
        assert_eq!(past[..], x);
        got.copy_from_slice(&x);
        scale(simd(), &mut got, 3.0);
        assert!((0..n).all(|i| got[i] == x[i] * 3.0));
        got.copy_from_slice(&x);
        mul_sigmoid(simd(), &mut got, &w);
        simd().mul_sigmoid(&x, &w, &mut want);
        close(&got, want.iter().map(|v| *v as f64), 1e-6);
        got.copy_from_slice(&w);
        sigmoid(simd(), &mut got);
        simd().sigmoid(&w, &mut want);
        close(&got, want.iter().map(|v| *v as f64), 1e-6);
        for len in [n, 13] {
            got.copy_from_slice(&w);
            softcap(simd(), &mut got[..len], 30.0);
            close(&got[..len], w[..len].iter().map(|v| 30.0 * (*v as f64 / 30.0).tanh()), 4e-6);
        }
        let mut a = vec![0.0; n / 2];
        situ(simd(), &w, 4.0, 25.0, &mut a);
        let f = |g: f64, u: f64| 4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * 25.0 * (u / 25.0).tanh();
        close(&a, w.chunks_exact(2).map(|p| f(p[0] as f64, p[1] as f64)), 1e-5);
        let mut h = vec![0; n];
        to_f16(simd(), &w, &mut h);
        assert!((0..n).all(|i| half::f16::from_f32(w[i]).to_bits() == h[i]));
        assert!((sum_sq(simd(), &x) as f64 - x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>()).abs() < 1e-2);
    }
}
