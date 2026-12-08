//! The dense products of a token: a BF16 matrix, as the checkpoint stores it, times an f32 vector, which the product
//! may norm first.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r]`, the dot product of row `r` of `w` and the input, for each `r < rows`. The input is `x`, `quads` runs of 8
    /// floats, of `P = 0`; `x / sqrt(mean(x²) + eps) g` of `P = 1`; and of `P = 2` two halves, `x` and `x2`, each normed
    /// so by its own mean and `g`. A row is `max(P, 1) quads` runs of 8 BF16 values, of 16 bytes, which `w` holds as
    /// words, two values each, the first in the low half: of `P = 2`, those of `x`, then those of `x2`.
    ///
    /// A block has `R` rows, the `ctaid.y`th `R`, and whole warps, 16 at most, which share each row: thread `tid.x`
    /// sums its runs `tid.x` and every `ntid.x` after, a run of each row at a time, so that a warp reads 512 bytes of a
    /// row at once, and a short matrix has as many warps reading as a tall one; and, of a normed input, its runs'
    /// squares and the runs times `g`. Then the lanes trade halves of their sums by shuffles until each has its own
    /// row's, `tid.x % R`, and add up those of the lanes of the same row; the warps' sums meet in shared memory, and the
    /// first `R` threads add them up, scale them by the inputs' norms and write them. A block whose rows are not all
    /// below `rows` sums none.
    ///
    /// A grid of more than one block along z makes as many products, `products`, side by side: product `ctaid.z` has rows
    /// `ctaid.z rows` on of `w` and of `y`, and its inputs `zx` runs of 8 on in `x`, and `zx2` in `x2`, of the `xs`
    /// runs `x` has and the `xs2` of `x2`: a run past them is 0. So do a block's rows from `second` on, and again
    /// from `third`, which are multiples of `R`, with `g` `zg` runs on, of the `gs` it has: three inputs of one
    /// matrix's rows, each its own norm.
    ///
    /// A grid of more than one block along x takes as many tokens, each as a grid of one takes it: token `ctaid.x`'s
    /// inputs are `tx` runs on in `x` and `tx2` in `x2`, of the `xs` and `xs2` runs that the two have, and its products
    /// `ty` floats on in `y`, of which a product's rows past `ty` are not written.
    #[instances((2, 0), (8, 0), (32, 0), (2, 1), (8, 1), (32, 1), (2, 2), (8, 2), (32, 2))]
    pub extern "ptx-kernel" fn gemv<const R: usize, const P: usize>(
        w: *const u32,
        x: *const f32,
        x2: *const f32,
        g: *const f32,
        y: *mut f32,
        rows: u32,
        quads: u32,
        eps: f32,
        zx: u32,
        zx2: u32,
        xs: u32,
        xs2: u32,
        products: u32,
        second: u32,
        third: u32,
        zg: u32,
        gs: u32,
        tx: u32,
        tx2: u32,
        ty: u32,
    ) {
        let sums: shared<[f32; 512]>;
        let sums2: shared<[f32; 512]>;
        let squares: shared<[f32; 1024]>;
        let (t, size, row, z, token): (u32, u32, u32, u32, u32);
        mov.u32(token, ctaid.x);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(row, ctaid.y);
        mul.lo.u32(row, row, R as u32);
        mov.u32(z, ctaid.z);
        // The sums of each row, of the first half and of the second, and the squares of each half.
        let acc: [f32; 64];
        let ss: [f32; 2];
        for h in 0..2 {
            mov.f32(ss[h], 0.0);
            for r in 0..R {
                mov.f32(acc[h * R + r], 0.0);
            }
        }
        let (q, e, last): (u32, u32, u32);
        let past: pred;
        // Which of the three inputs the block's rows take: before `second`, before `third`, or from it on.
        let ins: [pred; 3];
        setp.lt.u32(ins[0], row, second);
        setp.lt.u32(ins[1], row, third);
        setp.ge.and.u32(ins[1], row, second, ins[1]);
        setp.ge.u32(ins[2], row, third);
        add.u32(last, row, R as u32 - 1);
        setp.ge.u32(past, last, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(summed);
        }
        for h in 0..1 + P / 2 {
            mov.u32(q, t);
            label(top);
            setp.ge.u32(past, q, quads);
            if past {
                bra(half_summed);
            }
            let xv: [f32; 8];
            let (at_x, xq, xt): (u64, u32, u32);
            let has: pred;
            for i in 0..8 {
                mov.f32(xv[i], 0.0);
            }
            if h == 0 {
                // The run of each input, of which the block's alone loads.
                mad.lo.u32(xq, z, zx, q);
                mad.lo.u32(xt, token, tx, xq);
                for j in 0..3 {
                    setp.ge.u32(has, xt, xs);
                    if has {
                        bra(past_x);
                    }
                    mad.wide.u32(at_x, xt, 32, x);
                    if ins[j] {
                        ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at_x]);
                        ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at_x + 16]);
                    }
                    add.u32(xt, xt, zx);
                }
                label(past_x);
            } else {
                mad.lo.u32(xq, z, zx2, q);
                mad.lo.u32(xt, token, tx2, xq);
                setp.lt.u32(has, xt, xs2);
                mad.wide.u32(at_x, xt, 32, x2);
                if has {
                    ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at_x]);
                    ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at_x + 16]);
                }
            }
            if P > 0 {
                let gv: [f32; 8];
                let (at_g, gq): (u64, u32);
                for i in 0..8 {
                    mov.f32(gv[i], 0.0);
                }
                mov.u32(gq, q);
                for j in 0..3 {
                    setp.ge.u32(has, gq, gs);
                    if has {
                        bra(past_g);
                    }
                    mad.wide.u32(at_g, gq, 32, g);
                    if ins[j] {
                        ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at_g]);
                        ld.global.nc.v4.f32((gv[4], gv[5], gv[6], gv[7]), [at_g + 16]);
                    }
                    add.u32(gq, gq, zg);
                }
                label(past_g);
                for i in 0..8 {
                    fma.rn.f32(ss[h], xv[i], xv[i], ss[h]);
                    mul.rn.f32(xv[i], xv[i], gv[i]);
                }
            }
            for r in 0..R {
                let (p, at_w): (u32, u64);
                add.u32(p, row, r as u32);
                mad.lo.u32(p, z, rows, p);
                if P == 2 {
                    mad.lo.u32(p, p, 2, h as u32);
                }
                mad.lo.u32(e, p, quads, q);
                mad.wide.u32(at_w, e, 16, w);
                let v: [u32; 4];
                ld.global.nc.v4.u32((v[0], v[1], v[2], v[3]), [at_w]);
                for j in 0..4 {
                    let (lo, hi): (f32, f32);
                    let b: u32;
                    shl.b32(b, v[j], 16);
                    mov.b32(lo, b);
                    and.b32(b, v[j], 0xffff0000);
                    mov.b32(hi, b);
                    fma.rn.f32(acc[h * R + r], lo, xv[2 * j], acc[h * R + r]);
                    fma.rn.f32(acc[h * R + r], hi, xv[2 * j + 1], acc[h * R + r]);
                }
            }
            add.u32(q, q, size);
            bra(top);
            label(half_summed);
        }
        label(summed);
        // Each round halves the sums a lane has: it keeps the half of its rows whose bit is its own, and adds the
        // other lane's sums of them, which takes the half it gives. Then the lanes of a row add up their sums, and of a
        // normed input all the lanes their squares.
        for h in 0..1 + P / 2 {
            for half in [16usize, 8, 4, 2, 1] {
                if half < R {
                    let (bit, mine): (u32, pred);
                    and.b32(bit, t, half as u32);
                    setp.ne.u32(mine, bit, 0);
                    for i in 0..half {
                        let (keep, give, got): (f32, f32, f32);
                        selp.f32(keep, acc[h * R + i + half], acc[h * R + i], mine);
                        selp.f32(give, acc[h * R + i], acc[h * R + i + half], mine);
                        shfl.sync.bfly.b32(got, give, half as u32, 31, 0xffffffff);
                        add.rn.f32(acc[h * R + i], keep, got);
                    }
                }
            }
            for apart in [1usize, 2, 4, 8, 16] {
                let got: f32;
                if apart >= R {
                    shfl.sync.bfly.b32(got, acc[h * R + 0], apart as u32, 31, 0xffffffff);
                    add.rn.f32(acc[h * R + 0], acc[h * R + 0], got);
                }
                if P > 0 {
                    shfl.sync.bfly.b32(got, ss[h], apart as u32, 31, 0xffffffff);
                    add.rn.f32(ss[h], ss[h], got);
                }
            }
        }
        // Each thread's sums at `tid.x` of the shared sums; the first `R` threads add up each row's, and of a normed
        // input the first lane's squares of each warp.
        let (base, base2, base_s, mine): (u32, u32, u32, u32);
        mov.u32(base, sums);
        mov.u32(base2, sums2);
        mov.u32(base_s, squares);
        setp.ge.u32(past, t, 512);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], acc[0]);
        if P == 2 {
            mad.lo.u32(mine, t, 4, base2);
            st.shared.f32([mine], acc[R]);
        }
        if P > 0 {
            for h in 0..1 + P / 2 {
                add.u32(mine, t, 512 * h as u32);
                mad.lo.u32(mine, mine, 4, base_s);
                st.shared.f32([mine], ss[h]);
            }
        }
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, t, R as u32);
        if past {
            ret();
        }
        let (total, v): (f32, f32);
        let totals: [f32; 2];
        let (j, at): (u32, u32);
        for h in 0..1 + P / 2 {
            mov.f32(totals[h], 0.0);
            mov.u32(j, t);
            label(adding);
            setp.ge.u32(past, j, size);
            if past {
                bra(added);
            }
            setp.ge.u32(past, j, 512);
            if past {
                bra(added);
            }
            if h == 0 {
                mad.lo.u32(at, j, 4, base);
            } else {
                mad.lo.u32(at, j, 4, base2);
            }
            ld.shared.f32(v, [at]);
            add.rn.f32(totals[h], totals[h], v);
            add.u32(j, j, 32);
            bra(adding);
            label(added);
        }
        mov.f32(total, totals[0]);
        if P > 0 {
            // Each half's sum times the inverse of its rms, `1 / sqrt(squares / k + eps)`.
            let (f, sq): (f32, f32);
            let k: u32;
            shl.b32(k, quads, 3);
            cvt.rn.f32.u32(f, k);
            mov.f32(total, 0.0);
            for h in 0..1 + P / 2 {
                mov.f32(sq, 0.0);
                for warp in 0..16 {
                    let has: pred;
                    setp.lt.u32(has, 32 * warp as u32, size);
                    if has {
                        ld.shared.f32(v, [base_s + 4 * (512 * h + 32 * warp) as u32]);
                        add.rn.f32(sq, sq, v);
                    }
                }
                div.rn.f32(sq, sq, f);
                add.rn.f32(sq, sq, eps);
                sqrt.rn.f32(sq, sq);
                div.rn.f32(v, totals[h], sq);
                add.rn.f32(total, total, v);
            }
        }
        // Only a row below `rows`, of a product below `products`.
        let (own, at_y): (u32, u64);
        add.u32(own, row, t);
        setp.ge.u32(past, own, rows);
        if past {
            ret();
        }
        setp.ge.u32(past, z, products);
        if past {
            ret();
        }
        mad.lo.u32(own, z, rows, own);
        setp.ge.u32(past, own, ty);
        if past {
            ret();
        }
        mad.lo.u32(own, token, ty, own);
        mad.wide.u32(at_y, own, 4, y);
        st.global.f32([at_y], total);
    }
}
