//! The experts' activation of a pair of gate and up rows, `beta tanh(g / beta) sigmoid(g) lb tanh(u / lb)`.

/// The activations of the pairs in `gu`, in blocks of 16: 8 gates and then their 8 ups, into `a`, 8 a block.
pub fn situ(gu: &[f32], a: &mut [f32], beta: f32, lb: f32) {
    assert!(a.len().is_multiple_of(8) && gu.len() == 2 * a.len(), "{} gates and ups of {} pairs", gu.len(), a.len());
    kernels::situ(gu, a, 2.0 / beta, 2.0 / lb, beta * lb);
}

#[kernite_macros::kernels]
mod kernels {
    /// `e^x - 1` in each lane of `x`, into `x`, for x in -88 to 88, by Cephes' expf: `x = n ln 2 + r`, `e^r - 1 = r +
    /// r^2 p(r)`, and `e^x - 1 = (e^r - 1) 2^n + 2^n - 1`, which keeps its precision near 0; `n`, `r` and `y` are
    /// scratch.
    fn em1(x: ymm, n: ymm, r: ymm, y: ymm) {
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
        vcvtps2dq(n, n);
        vpaddd(n, n, [[127i32; 8]]);
        vpslld(n, n, 23);
        vsubps(x, n, [[1.0f32; 8]]);
        vfmadd231ps(x, y, n);
    }

    /// The activations of the pairs in `gu`, in blocks of 8 gates and then their 8 ups, into `a`, 8 a block: as many
    /// blocks as `a` has room for, while `gu` has them. Of `e1 = e^(g scale_g) - 1`, `e2 = e^-g - 1` and `e3 = e^(u
    /// scale_u) - 1`, with `scale_g = 2 / beta` and `scale_u = 2 / lb`, the activation is `product e1 e3 / ((e1 + 2)
    /// (e2 + 2) (e3 + 2))`, with `product = beta lb`. The exponents of e1 and e3 are clamped to -20 to 20, past which
    /// the tanh is 1 to a float, and that of e2 to -20 to 80, past which the activation is less than the least float.
    pub extern "sysv64" fn situ(gu: &[f32], a: &mut [f32], scale_g: f32, scale_u: f32, product: f32) {
        let (i, j, end): (gpr, gpr, gpr);
        let (sg, su, pr, e1, e2, e3, n, r, y): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        vbroadcastss(sg, scale_g);
        vbroadcastss(su, scale_u);
        vbroadcastss(pr, product);
        zero(i);
        zero(j);
        label(block);
        lea(end, [i + 8]);
        cmp(end, a.len);
        ja(done);
        lea(end, [j + 16]);
        cmp(end, gu.len);
        ja(done);
        vmulps(e1, sg, [gu + j * 4]);
        vmaxps(e1, e1, [[-20.0f32; 8]]);
        vminps(e1, e1, [[20.0f32; 8]]);
        vmovups(e2, [gu + j * 4]);
        vxorps(e2, e2, [[0x8000_0000u32; 8]]);
        vmaxps(e2, e2, [[-20.0f32; 8]]);
        vminps(e2, e2, [[80.0f32; 8]]);
        vmulps(e3, su, [gu + j * 4 + 32]);
        vmaxps(e3, e3, [[-20.0f32; 8]]);
        vminps(e3, e3, [[20.0f32; 8]]);
        em1(e1, n, r, y);
        em1(e2, n, r, y);
        em1(e3, n, r, y);
        vaddps(n, e1, [[2.0f32; 8]]);
        vaddps(r, e2, [[2.0f32; 8]]);
        vmulps(n, n, r);
        vaddps(r, e3, [[2.0f32; 8]]);
        vmulps(n, n, r);
        vmulps(e1, e1, e3);
        vmulps(e1, e1, pr);
        vdivps(e1, e1, n);
        vmovups([a + i * 4], e1);
        add(i, 8);
        add(j, 16);
        jmp(block);
        label(done);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tests::floats;

    /// The activation in f64.
    pub(crate) fn exact(g: f32, u: f32, beta: f32, lb: f32) -> f64 {
        let (g, u, beta, lb) = (f64::from(g), f64::from(u), f64::from(beta), f64::from(lb));
        beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lb * (u / lb).tanh()
    }

    /// Gates and ups from -80 to 80, and near 0, to a few parts in a million of the activation.
    #[test]
    fn the_kernel_gives_the_activation() {
        let (beta, lb) = (4.0, 25.0);
        let mut gu: Vec<f32> = floats(1, 2048).iter().map(|x| 40.0 * x).collect();
        gu[0] = 0.0;
        gu[1] = 1e-6;
        gu[8] = -1e-5;
        gu[17] = 3e-7;
        let mut a = vec![f32::NAN; 1024];
        situ(&gu, &mut a, beta, lb);
        for (b, (gu, a)) in gu.as_chunks::<16>().0.iter().zip(a.as_chunks::<8>().0).enumerate() {
            for (c, &got) in a.iter().enumerate() {
                let want = exact(gu[c], gu[8 + c], beta, lb);
                let got = f64::from(got);
                assert!((got - want).abs() <= 4e-6 * want.abs() + 1e-30, "block {b} pair {c}: {got} {want}");
            }
        }
    }
}
