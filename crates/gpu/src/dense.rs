//! The dense products of tokens each alone: a BF16 matrix, as the checkpoint stores it, times an f32 vector of each,
//! which the product may norm first; `gemv` on the CUDA cores, of a block for a token, and `gemv_mma` on the tensor
//! cores, of a block for 8 tokens, which takes them as fast as one.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r]`, the dot product of row `r` of `w` and the input, for each `r < rows`. The input is `x`, `quads` runs of
    /// 8 floats, of `P = 0`; `x / sqrt(mean(x²) + eps) g` of `P = 1`; and of `P = 2` two halves, `x` and `x2`, each
    /// normed so by its own mean and `g`. A row is `max(P, 1) quads` runs of 8 BF16 values, of 16 bytes, which `w`
    /// holds as words, two values each, the first in the low half: of `P = 2`, those of `x`, then those of `x2`.
    ///
    /// A block has `R` rows, the `ctaid.y`th `R`, and whole warps, 16 at most, which share each row: thread `tid.x`
    /// sums its runs `tid.x` and every `ntid.x` after, a run of each row at a time, so that a warp reads 512 bytes of a
    /// row at once, and a short matrix has as many warps reading as a tall one; and, of a normed input, its runs'
    /// squares and the runs times `g`. Then the lanes trade halves of their sums by shuffles until each has its own
    /// row's, `tid.x % R`, and add up those of the lanes of the same row; the warps' sums meet in shared memory, and
    /// the first `R` threads add them up, scale them by the inputs' norms and write them. A block whose rows are not
    /// all below `rows` sums none.
    ///
    /// A grid of more than one block along z makes as many products, `products`, side by side: product `ctaid.z` has
    /// rows `ctaid.z rows` on of `w` and of `y`, and its inputs `zx` runs of 8 on in `x`, and `zx2` in `x2`, of the
    /// `xs` runs `x` has and the `xs2` of `x2`: a run past them is 0. So do a block's rows from `second` on, and again
    /// from `third`, which are multiples of `R`, with `g` `zg` runs on, of the `gs` it has: three inputs of one
    /// matrix's rows, each its own norm.
    ///
    /// A block takes token `ctaid.x`, of the `tokens` there are: token `i`'s inputs are `i tx` runs on in `x` and
    /// `i tx2` in `x2`, of the `xs` and `xs2` runs that the two have, and its products `i ty` floats on in `y`, of
    /// which a product's rows past `ty` are not written. Its sums, `(1 + P / 2) R`, are 64 at most.
    #[instances((2, 0), (4, 0), (8, 0), (32, 0), (2, 1), (4, 1), (8, 1), (32, 1), (4, 2))]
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
        tokens: u32,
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
        // The sums of each row, of the first half and of the second, and the squares of each half: the sum of row `r`
        // of half `h` is `acc[h R + r]`, and its squares `ss[h]`.
        let acc: [f32; 64];
        let ss: [f32; 2];
        for h in 0..2 {
            mov.f32(ss[h], 0.0);
        }
        for h in 0..1 + P / 2 {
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
            // The token's run of 8 inputs, of which the block's alone loads.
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
                    let a = h * R + r;
                    fma.rn.f32(acc[a], lo, xv[2 * j], acc[a]);
                    fma.rn.f32(acc[a], hi, xv[2 * j + 1], acc[a]);
                }
            }
            add.u32(q, q, size);
            bra(top);
            label(half_summed);
        }
        label(summed);
        // Each round halves the sums a lane has: it keeps the half of its rows whose bit is its own, and adds the other
        // lane's sums of them, which takes the half it gives. Then the lanes of a row add up their sums,
        // and of a normed input all the lanes their squares.
        for h in 0..1 + P / 2 {
            let a = h * R;
            for half in [16usize, 8, 4, 2, 1] {
                if half < R {
                    let (bit, mine): (u32, pred);
                    and.b32(bit, t, half as u32);
                    setp.ne.u32(mine, bit, 0);
                    for i in 0..half {
                        let (keep, give, got): (f32, f32, f32);
                        selp.f32(keep, acc[a + i + half], acc[a + i], mine);
                        selp.f32(give, acc[a + i], acc[a + i + half], mine);
                        shfl.sync.bfly.b32(got, give, half as u32, 31, 0xffffffff);
                        add.rn.f32(acc[a + i], keep, got);
                    }
                }
            }
            for apart in [1usize, 2, 4, 8, 16] {
                let got: f32;
                if apart >= R {
                    shfl.sync.bfly.b32(got, acc[a], apart as u32, 31, 0xffffffff);
                    add.rn.f32(acc[a], acc[a], got);
                }
                if P > 0 {
                    shfl.sync.bfly.b32(got, ss[h], apart as u32, 31, 0xffffffff);
                    add.rn.f32(ss[h], ss[h], got);
                }
            }
        }
        // Each thread's sums at `tid.x` of the shared sums; the first `R` threads add up each row's, and of a normed
        // input the first lane's squares of each warp, and write them.
        let (base, base2, base_s, mine): (u32, u32, u32, u32);
        mov.u32(base, sums);
        mov.u32(base2, sums2);
        mov.u32(base_s, squares);
        let (total, v): (f32, f32);
        let totals: [f32; 2];
        let (j, at): (u32, u32);
        let (own, at_y): (u32, u64);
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
            bra(written);
        }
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
        // Only a row below `rows`, of a product below `products`, of a token below `tokens`.
        add.u32(own, row, t);
        setp.ge.u32(past, own, rows);
        if past {
            bra(written);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(written);
        }
        setp.ge.u32(past, token, tokens);
        if past {
            bra(written);
        }
        mad.lo.u32(own, z, rows, own);
        setp.ge.u32(past, own, ty);
        if past {
            bra(written);
        }
        mad.lo.u32(own, token, ty, own);
        mad.wide.u32(at_y, own, 4, y);
        st.global.f32([at_y], total);
        label(written);
    }

    /// `y[r]`, the dot product of row `r` of `w` and the input, for each `r < rows`, of each token, on the tensor
    /// cores. The input is `x`, `quads` runs of 8 floats, of `P = 0`; `x / sqrt(mean(x²) + eps) g` of `P = 1`; and of
    /// `P = 2` two halves, `x` and `x2`, each normed so by its own mean and `g`. A row is `max(P, 1) quads` runs of 8
    /// BF16 values, of 16 bytes, which `w` holds as words, two values each, the first in the low half: of `P = 2`,
    /// those of `x`, then those of `x2`.
    ///
    /// A block is `[4][8][W]`, `W` warps of `[4][8]`, so that lane `c + 4 g`, `c = tid.x` and `g = tid.y`, has the
    /// parts of the tiles that `mma` of `m16n8k16` gives it: it has 16 rows, `16 ctaid.x` on, of 8 tokens, `8 ctaid.y`
    /// on, of which token `g` is the lane's. Each round of 64 values of the rows, warp `tid.z` has 16 of them: the lane
    /// loads words `8 c..` of the warp's of rows `g` and `g + 8`, and its token's 16 floats of the same values, which
    /// it splits into three BF16 pairs each, whose sum each pair is, so that the products are of f32 inputs; `mma`
    /// takes them as values `2 c` and `2 c + 8` of the tiles, as it takes the rows' and the tokens' in the same places.
    /// The products of a token, each a column of the tiles, are the same whatever the other columns are, and whichever
    /// column it is, so that a token's are the same of any count of tokens, bit for bit. The lanes of a token add up
    /// their squares by shuffles, and the warps' sums and squares meet in shared memory, where the first 16 threads of
    /// each token add up each row's, in the warps' order, scale them by the inputs' norms and write them. A row past
    /// `rows` is 0.
    ///
    /// A grid of more than one block along z makes as many products, `products`, side by side: product `ctaid.z` has
    /// rows `ctaid.z rows` on of `w` and of `y`, and its inputs `zx` runs of 8 on in `x`, and `zx2` in `x2`, of the
    /// `xs` runs `x` has and the `xs2` of `x2`: a run past them is 0. So do a block's rows from `second` on, and again
    /// from `third`, which are multiples of 16, with `g` `zg` runs on, of the `gs` it has: three inputs of one matrix's
    /// rows, each its own norm. Token `i`'s inputs are `i tx` runs on in `x` and `i tx2` in `x2`, and its products
    /// `i ty` floats on in `y`, of which a product's rows past `ty` are not written.
    ///
    /// Of `S = 1`, a block whose tile of rows `keep[ctaid.x]` marks 0 sums nothing and writes nothing: the first
    /// thread loads the mark and puts it in shared memory, where each thread reads it past a barrier. `S = 0` reads
    /// no `keep`.
    #[instances((8, 0, 0), (8, 1, 0), (8, 2, 0), (16, 0, 0), (16, 1, 0), (16, 2, 0), (8, 1, 1))]
    pub extern "ptx-kernel" fn gemv_mma<const W: usize, const P: usize, const S: usize>(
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
        tokens: u32,
        keep: *const u32,
    ) {
        let sums: shared<[f32; 128 * W * (1 + P / 2)], 16>;
        let squares: shared<[f32; 256]>;
        let marked: shared<[u32; 4], 16>;
        let (c, lane_g, warp, first, token, z, q, e, e1, row): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(lane_g, tid.y);
        mov.u32(warp, tid.z);
        mov.u32(first, ctaid.x);
        mul.lo.u32(first, first, 16);
        mov.u32(token, ctaid.y);
        mad.lo.u32(token, token, 8, lane_g);
        mov.u32(z, ctaid.z);
        if S == 1 {
            let (mark, at_mark, tile): (u32, u32, u32);
            let skip: pred;
            let at_k: u64;
            mov.u32(at_mark, marked);
            mov.u32(tile, ctaid.x);
            mad.wide.u32(at_k, tile, 4, keep);
            setp.ge.u32(skip, c, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, lane_g, 1);
            if skip {
                bra(marked_it);
            }
            setp.ge.u32(skip, warp, 1);
            if skip {
                bra(marked_it);
            }
            ld.global.nc.u32(mark, [at_k]);
            st.shared.u32([at_mark], mark);
            label(marked_it);
            bar.sync(0);
            ld.shared.u32(mark, [at_mark]);
            setp.eq.u32(skip, mark, 0);
            if skip {
                bra(skipped);
            }
        }
        // The weights, which a step reads once, leave L2 first, so that what the kernels after read again stays.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        // Of each half, the sums of the lane's parts of the tiles, the BF16 parts of the inputs apart, and the squares
        // of its token's inputs.
        let acc: [f32; 8];
        let low: [f32; 8];
        let ss: [f32; 2];
        for i in 0..8 {
            mov.f32(acc[i], 0.0);
            mov.f32(low[i], 0.0);
        }
        for h in 0..2 {
            mov.f32(ss[h], 0.0);
        }
        setp.ge.u32(past, first, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(summed);
        }
        for h in 0..1 + P / 2 {
            mov.u32(q, 0);
            label(top);
            setp.ge.u32(past, q, quads);
            if past {
                bra(half_summed);
            }
            // Of rows g and g + 8, words `8 c..` of the warp's part of the round.
            let a: [bf16x2; 16];
            for i in 0..16 {
                cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            }
            for half in 0..2 {
                let o = 8 * half;
                let (p, at2): (u32, u64);
                add.u32(row, first, (8 * half) as u32);
                add.u32(row, row, lane_g);
                setp.ge.u32(past, row, rows);
                if past {
                    bra(w_loaded);
                }
                mad.lo.u32(e, warp, 8, q);
                mad.lo.u32(e, c, 2, e);
                add.u32(e1, e, 1);
                setp.ge.u32(past, e, quads);
                if past {
                    bra(w_loaded);
                }
                mad.lo.u32(p, z, rows, row);
                if P == 2 {
                    mad.lo.u32(p, p, 2, h as u32);
                }
                mad.lo.u32(p, p, quads, e);
                mad.wide.u32(at, p, 16, w);
                ld.global.nc.L2__cache_hint.v4.b32((a[o], a[o + 1], a[o + 2], a[o + 3]), [at], stream);
                setp.ge.u32(past, e1, quads);
                if past {
                    bra(w_loaded);
                }
                add.u64(at2, at, 16);
                ld.global.nc.L2__cache_hint.v4.b32((a[o + 4], a[o + 5], a[o + 6], a[o + 7]), [at2], stream);
                label(w_loaded);
            }
            // The token's 16 inputs of the warp's part of the round, runs `q + 8 tid.z + 2 c` and the next.
            let xv: [f32; 16];
            for i in 0..16 {
                mov.f32(xv[i], 0.0);
            }
            mad.lo.u32(e, warp, 8, q);
            mad.lo.u32(e, c, 2, e);
            add.u32(e1, e, 1);
            setp.ge.u32(past, e, quads);
            if past {
                bra(x_loaded);
            }
            setp.ge.u32(past, token, tokens);
            if past {
                bra(x_loaded);
            }
            let (xt, xt1): (u32, u32);
            if h == 0 {
                // Of the one of the three inputs that the block's rows take: the third from `third` on, the second
                // from `second`, as `second` is no more than `third`, the first before. A load of each, under its own
                // predicate, into the same registers, would wait for the one before.
                mad.lo.u32(xt, z, zx, e);
                mad.lo.u32(xt, token, tx, xt);
                for j in [2u32, 1, 0] {
                    let xj: u32;
                    if j == 2 {
                        setp.lt.u32(past, first, third);
                        if past {
                            bra(not_this);
                        }
                    }
                    if j == 1 {
                        setp.lt.u32(past, first, second);
                        if past {
                            bra(not_this);
                        }
                    }
                    mad.lo.u32(xj, zx, j, xt);
                    setp.ge.u32(past, xj, xs);
                    if past {
                        bra(x_read);
                    }
                    mad.wide.u32(at, xj, 32, x);
                    ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at]);
                    ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at + 16]);
                    setp.ge.u32(past, e1, quads);
                    if past {
                        bra(x_read);
                    }
                    add.u32(xt1, xj, 1);
                    setp.ge.u32(past, xt1, xs);
                    if past {
                        bra(x_read);
                    }
                    ld.global.nc.v4.f32((xv[8], xv[9], xv[10], xv[11]), [at + 32]);
                    ld.global.nc.v4.f32((xv[12], xv[13], xv[14], xv[15]), [at + 48]);
                    bra(x_read);
                    label(not_this);
                }
                label(x_read);
            } else {
                mad.lo.u32(xt, z, zx2, e);
                mad.lo.u32(xt, token, tx2, xt);
                setp.ge.u32(past, xt, xs2);
                if past {
                    bra(x2_loaded);
                }
                mad.wide.u32(at, xt, 32, x2);
                ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at]);
                ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at + 16]);
                setp.ge.u32(past, e1, quads);
                if past {
                    bra(x2_loaded);
                }
                add.u32(xt1, xt, 1);
                setp.ge.u32(past, xt1, xs2);
                if past {
                    bra(x2_loaded);
                }
                ld.global.nc.v4.f32((xv[8], xv[9], xv[10], xv[11]), [at + 32]);
                ld.global.nc.v4.f32((xv[12], xv[13], xv[14], xv[15]), [at + 48]);
                label(x2_loaded);
            }
            if P > 0 {
                // Their weights, of the block's input, and their squares; then the inputs times the weights.
                let gv: [f32; 16];
                let gq: u32;
                for i in 0..16 {
                    mov.f32(gv[i], 0.0);
                }
                for j in [2u32, 1, 0] {
                    if j == 2 {
                        setp.lt.u32(past, first, third);
                        if past {
                            bra(not_these);
                        }
                    }
                    if j == 1 {
                        setp.lt.u32(past, first, second);
                        if past {
                            bra(not_these);
                        }
                    }
                    mad.lo.u32(gq, zg, j, e);
                    setp.ge.u32(past, gq, gs);
                    if past {
                        bra(g_loaded);
                    }
                    mad.wide.u32(at, gq, 32, g);
                    ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at]);
                    ld.global.nc.v4.f32((gv[4], gv[5], gv[6], gv[7]), [at + 16]);
                    setp.ge.u32(past, e1, quads);
                    if past {
                        bra(g_loaded);
                    }
                    add.u32(xt1, gq, 1);
                    setp.ge.u32(past, xt1, gs);
                    if past {
                        bra(g_loaded);
                    }
                    ld.global.nc.v4.f32((gv[8], gv[9], gv[10], gv[11]), [at + 32]);
                    ld.global.nc.v4.f32((gv[12], gv[13], gv[14], gv[15]), [at + 48]);
                    bra(g_loaded);
                    label(not_these);
                }
                label(g_loaded);
                for i in 0..16 {
                    fma.rn.f32(ss[h], xv[i], xv[i], ss[h]);
                    mul.rn.f32(xv[i], xv[i], gv[i]);
                }
            }
            label(x_loaded);
            // Each pair of inputs as three BF16 pairs whose sum it is: the nearest, and the nearest of what is left,
            // twice.
            let (hi, lo, lo2): ([bf16x2; 8], [bf16x2; 8], [bf16x2; 8]);
            for p in 0..8 {
                let (r0, r1, f0, f1): (f32, f32, f32, f32);
                let (u, b): (u32, u32);
                cvt.rn.bf16x2.f32(hi[p], xv[2 * p + 1], xv[2 * p]);
                mov.b32(u, hi[p]);
                shl.b32(b, u, 16);
                mov.b32(f0, b);
                and.b32(b, u, 0xffff0000);
                mov.b32(f1, b);
                sub.rn.f32(r0, xv[2 * p], f0);
                sub.rn.f32(r1, xv[2 * p + 1], f1);
                cvt.rn.bf16x2.f32(lo[p], r1, r0);
                mov.b32(u, lo[p]);
                shl.b32(b, u, 16);
                mov.b32(f0, b);
                and.b32(b, u, 0xffff0000);
                mov.b32(f1, b);
                sub.rn.f32(r0, r0, f0);
                sub.rn.f32(r1, r1, f1);
                cvt.rn.bf16x2.f32(lo2[p], r1, r0);
            }
            for j in 0..4 {
                let k = 4 * h;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                    (a[2 * j], a[8 + 2 * j], a[2 * j + 1], a[8 + 2 * j + 1]),
                    (hi[2 * j], hi[2 * j + 1]),
                    (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (low[k], low[k + 1], low[k + 2], low[k + 3]),
                    (a[2 * j], a[8 + 2 * j], a[2 * j + 1], a[8 + 2 * j + 1]),
                    (lo[2 * j], lo[2 * j + 1]),
                    (low[k], low[k + 1], low[k + 2], low[k + 3]),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (low[k], low[k + 1], low[k + 2], low[k + 3]),
                    (a[2 * j], a[8 + 2 * j], a[2 * j + 1], a[8 + 2 * j + 1]),
                    (lo2[2 * j], lo2[2 * j + 1]),
                    (low[k], low[k + 1], low[k + 2], low[k + 3]),
                );
            }
            add.u32(q, q, 8 * W as u32);
            bra(top);
            label(half_summed);
        }
        label(summed);
        // The 4 lanes of a token add up their squares, each a step of a butterfly.
        if P > 0 {
            for h in 0..1 + P / 2 {
                for apart in [1u32, 2] {
                    let got: f32;
                    shfl.sync.bfly.b32(got, ss[h], apart, 31, 0xffffffff);
                    add.rn.f32(ss[h], ss[h], got);
                }
            }
        }
        // Each lane's sums of each half, of rows g and g + 8 and tokens 2 c and 2 c + 1, at
        // `((32 tid.z + 4 g + c) (1 + P / 2) + h) 4` of the shared sums; and of each warp, the squares of each half of
        // its token g, at `(8 tid.z + g) 2 + h` of the shared squares, by its first lane of the token.
        let (base, base_s, mine, v): (u32, u32, u32, f32);
        mov.u32(base, sums);
        mov.u32(base_s, squares);
        mad.lo.u32(e, warp, 8, lane_g);
        mad.lo.u32(e1, e, 4, c);
        for h in 0..1 + P / 2 {
            let k = 4 * h;
            for i in 0..4 {
                add.rn.f32(acc[k + i], acc[k + i], low[k + i]);
            }
            mad.lo.u32(mine, e1, (1 + P / 2) as u32, h as u32);
            mad.lo.u32(mine, mine, 16, base);
            st.shared.v4.f32([mine], (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]));
        }
        if P > 0 {
            setp.gt.u32(past, c, 0);
            if past {
                bra(squared);
            }
            for h in 0..1 + P / 2 {
                mad.lo.u32(mine, e, 2, h as u32);
                mad.lo.u32(mine, mine, 4, base_s);
                st.shared.f32([mine], ss[h]);
            }
            label(squared);
        }
        bar.sync(0);
        // Row `r = c + 4 tid.z` of the block's, of token g: of each warp, of lane `4 (r % 8) + g / 2`, the
        // `4 (1 + P / 2) h + 2 (r / 8) + g % 2`th sum, added in the warps' order.
        let (r, low3, upper, pair, odd, own): (u32, u32, u32, u32, u32, u32);
        let totals: [f32; 2];
        let total: f32;
        mad.lo.u32(r, warp, 4, c);
        setp.ge.u32(past, r, 16);
        if past {
            bra(written);
        }
        and.b32(low3, r, 7);
        shr.b32(upper, r, 3);
        shr.b32(pair, lane_g, 1);
        and.b32(odd, lane_g, 1);
        setp.gt.u32(past, low3, 7);
        if past {
            bra(written);
        }
        setp.gt.u32(past, upper, 1);
        if past {
            bra(written);
        }
        setp.gt.u32(past, pair, 3);
        if past {
            bra(written);
        }
        setp.gt.u32(past, odd, 1);
        if past {
            bra(written);
        }
        for h in 0..1 + P / 2 {
            mov.f32(totals[h], 0.0);
            for at_w in 0..W {
                mad.lo.u32(e, low3, 4, pair);
                add.u32(e, e, (32 * at_w) as u32);
                mad.lo.u32(e, e, (1 + P / 2) as u32, h as u32);
                mad.lo.u32(e, e, 2, upper);
                mad.lo.u32(e, e, 2, odd);
                mad.lo.u32(e, e, 4, base);
                ld.shared.f32(v, [e]);
                add.rn.f32(totals[h], totals[h], v);
            }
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
                for at_w in 0..W {
                    mad.lo.u32(e, lane_g, 2, h as u32);
                    add.u32(e, e, (16 * at_w) as u32);
                    mad.lo.u32(e, e, 4, base_s);
                    ld.shared.f32(v, [e]);
                    add.rn.f32(sq, sq, v);
                }
                div.rn.f32(sq, sq, f);
                add.rn.f32(sq, sq, eps);
                sqrt.rn.f32(sq, sq);
                div.rn.f32(v, totals[h], sq);
                add.rn.f32(total, total, v);
            }
        }
        // Only a row below `rows`, of a product below `products`, of a token below `tokens`, below `ty`.
        add.u32(row, first, r);
        setp.ge.u32(past, row, rows);
        if past {
            bra(written);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(written);
        }
        setp.ge.u32(past, token, tokens);
        if past {
            bra(written);
        }
        mad.lo.u32(own, z, rows, row);
        setp.ge.u32(past, own, ty);
        if past {
            bra(written);
        }
        mad.lo.u32(own, token, ty, own);
        mad.wide.u32(at, own, 4, y);
        st.global.f32([at], total);
        label(written);
        label(skipped);
    }

    /// The 6-bit sketch of each of the `rows` rows of BF16 `w`, each `chunks` runs of 16 values, a multiple of 9, 144
    /// at most, as [`gemv_mma`] takes them of `P = 1`: of each row, its scale `s`, its greatest magnitude over 124, so
    /// that each value is near `s` times a multiple of 4, `4 v`, `v` its value over `4 s` rounded to the nearest whole
    /// number; and `e`, a bound of how far the sketch's product of any input `z` is from the row's, as a multiple of
    /// `|z|`: `((1 + c) |w - 4 s v| + c |w|) (1 + 2^-10)`, where `c` covers the rounding of both products and what
    /// the input's two parts of 8 bits that [`screen`] takes leave of it.
    ///
    /// The `v`, each of 6 bits as two's complement, of 16 values a run: into `low` `[rows][chunks][2]`, the low 4 bits,
    /// those of values `i` and `4 + i` in the two halves of byte `i` of the first word, and of `8 + i` and `12 + i` of
    /// the second; into `high` `[rows][chunks]`, the high 2 bits, those of `i`, `4 + i`, `8 + i` and `12 + i` in byte
    /// `i`, from the low bits up. So `4 v` of values `4 k` to `4 k + 3` are the bytes of a word of 4 whole numbers of 8
    /// bits, which a few shifts and masks make of them. A block of a warp has a row, `ctaid.x`, of which lane `tid.x`
    /// has the 9 runs from `9 tid.x` on, where the row has them; it reads them twice, for the greatest magnitude and
    /// then for the sketch.
    pub extern "ptx-kernel" fn sketch(
        w: *const u32,
        low: *mut u32,
        high: *mut u32,
        s: *mut f32,
        e: *mut f32,
        rows: u32,
        chunks: u32,
        c: f32,
    ) {
        let (lane, row, j, i): (u32, u32, u32, u32);
        let (past, none): (pred, pred);
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, lane, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        // Lanes past the row's runs have none.
        mad.lo.u32(j, lane, 9, 9);
        setp.gt.u32(none, j, chunks);
        // The row's greatest magnitude, and the sum of its squares.
        let (most, w2, mag, got): (f32, f32, f32, f32);
        mov.f32(most, 0.0);
        mov.f32(w2, 0.0);
        if none {
            bra(measured);
        }
        for m in 0..9 {
            let a: [u32; 8];
            mad.lo.u32(j, lane, 9, m as u32);
            mad.lo.u32(i, row, chunks, j);
            mad.wide.u32(at, i, 32, w);
            ld.global.nc.v4.u32((a[0], a[1], a[2], a[3]), [at]);
            ld.global.nc.v4.u32((a[4], a[5], a[6], a[7]), [at + 16]);
            for k in 0..8 {
                let (b, v): (u32, [f32; 2]);
                shl.b32(b, a[k], 16);
                mov.b32(v[0], b);
                and.b32(b, a[k], 0xffff_0000);
                mov.b32(v[1], b);
                for h in 0..2 {
                    abs.f32(mag, v[h]);
                    max.f32(most, most, mag);
                    fma.rn.f32(w2, v[h], v[h], w2);
                }
            }
        }
        label(measured);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, most, apart, 31, 0xffffffff);
            max.f32(most, most, got);
            shfl.sync.bfly.b32(got, w2, apart, 31, 0xffffffff);
            add.rn.f32(w2, w2, got);
        }
        // The scale of `v` and its inverse, of a magnitude `1e-30` at least, so that a row of 0s has `v` 0s; each
        // value's `v`, and the squares of what the sketch leaves of the values, which the bound takes whatever `v` is.
        let (scale, inv, d2, r, qf, floor): (f32, f32, f32, f32, f32, f32);
        div.rn.f32(scale, most, 31.0);
        max.f32(floor, most, 1e-30);
        div.rn.f32(inv, 31.0, floor);
        mov.f32(d2, 0.0);
        let (js, is): (u32, u32);
        let (at_low, at_high): (u64, u64);
        mad.lo.u32(js, lane, 9, 9);
        setp.gt.u32(past, js, chunks);
        if past {
            bra(stored);
        }
        for m in 0..9 {
            let a: [u32; 8];
            mad.lo.u32(js, lane, 9, m as u32);
            mad.lo.u32(is, row, chunks, js);
            mad.wide.u32(at, is, 32, w);
            ld.global.nc.v4.u32((a[0], a[1], a[2], a[3]), [at]);
            ld.global.nc.v4.u32((a[4], a[5], a[6], a[7]), [at + 16]);
            let (n0, n1, hi): (u32, u32, u32);
            mov.u32(n0, 0);
            mov.u32(n1, 0);
            mov.u32(hi, 0);
            for k in 0..8 {
                for h in 0..2 {
                    // Value `2 k + h` of the run, `t` its `v` as 6 bits.
                    let (b, t, part): (u32, u32, u32);
                    let (v, qi): (f32, s32);
                    if h == 0 {
                        shl.b32(b, a[k], 16);
                    }
                    if h == 1 {
                        and.b32(b, a[k], 0xffff_0000);
                    }
                    mov.b32(v, b);
                    mul.rn.f32(qf, v, inv);
                    cvt.rni.f32.f32(qf, qf);
                    min.f32(qf, qf, 31.0);
                    max.f32(qf, qf, -31.0);
                    mul.rn.f32(r, scale, qf);
                    sub.rn.f32(r, v, r);
                    fma.rn.f32(d2, r, r, d2);
                    cvt.rzi.s32.f32(qi, qf);
                    mov.b32(t, qi);
                    // Value `2 k + h` is of byte `(2 k + h) % 4` and of the `(2 k + h) / 4`th of its nibbles.
                    and.b32(part, t, 15);
                    if (2 * k + h) / 4 == 0 {
                        bfi.b32(n0, part, n0, (8 * ((2 * k + h) % 4)) as u32, 4);
                    }
                    if (2 * k + h) / 4 == 1 {
                        bfi.b32(n0, part, n0, (8 * ((2 * k + h) % 4) + 4) as u32, 4);
                    }
                    if (2 * k + h) / 4 == 2 {
                        bfi.b32(n1, part, n1, (8 * ((2 * k + h) % 4)) as u32, 4);
                    }
                    if (2 * k + h) / 4 == 3 {
                        bfi.b32(n1, part, n1, (8 * ((2 * k + h) % 4) + 4) as u32, 4);
                    }
                    shr.b32(part, t, 4);
                    and.b32(part, part, 3);
                    bfi.b32(hi, part, hi, (8 * ((2 * k + h) % 4) + 2 * ((2 * k + h) / 4)) as u32, 2);
                }
            }
            mad.wide.u32(at_low, is, 8, low);
            st.global.v2.u32([at_low], (n0, n1));
            mad.wide.u32(at_high, is, 4, high);
            st.global.u32([at_high], hi);
        }
        label(stored);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, d2, apart, 31, 0xffffffff);
            add.rn.f32(d2, d2, got);
        }
        setp.ge.u32(past, lane, 1);
        if past {
            ret();
        }
        let (bound, quarter): (f32, f32);
        sqrt.rn.f32(d2, d2);
        sqrt.rn.f32(w2, w2);
        add.rn.f32(bound, c, 1.0);
        mul.rn.f32(bound, bound, d2);
        fma.rn.f32(bound, c, w2, bound);
        mul.rn.f32(bound, bound, 1.000_976_6);
        mul.rn.f32(quarter, scale, 0.25);
        mad.wide.u32(at, row, 4, s);
        st.global.f32([at], quarter);
        mad.wide.u32(at, row, 4, e);
        st.global.f32([at], bound);
    }

    /// Each token's input as [`screen`] takes it, of `x` `[tokens][8 quads]`: `z = x g / sqrt(mean(x²) + eps)`, as
    /// [`gemv_mma`] norms it of `P = 1`, in two parts of whole numbers of 8 bits, `z ~ h a + l b`, `h` the greatest
    /// magnitude of `z` over 127, `a` `z / h` rounded to the nearest, `l = h / 254`, and `b` what `h a` leaves of `z`
    /// over `l`, rounded so: into `xq` `[tokens][quads][2][2]`, of each run the words of `a`, then of `b`, 4 a word,
    /// the first in the low byte; and `h`, `l` and `(1 + 2^-6) |z|` into the first 3 of `xs` `[tokens][4]`. A block a
    /// token, `ctaid.x`, of a thread a run, 288 runs at most, which the block's whole warps cover.
    pub extern "ptx-kernel" fn sketch_input(
        x: *const f32,
        g: *const f32,
        xq: *mut u32,
        xs: *mut f32,
        quads: u32,
        eps: f32,
    ) {
        let red: shared<[f32; 1024]>;
        let (t, token, i, base, mine, size): (u32, u32, u32, u32, u32, u32);
        let (past, has): (pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(token, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(base, red);
        mad.lo.u32(mine, t, 4, base);
        setp.lt.u32(has, t, quads);
        let (xv, gv, z): ([f32; 8], [f32; 8], [f32; 8]);
        for k in 0..8 {
            mov.f32(xv[k], 0.0);
            mov.f32(gv[k], 0.0);
        }
        mad.lo.u32(i, token, quads, t);
        mad.wide.u32(at, i, 32, x);
        if has {
            ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at]);
            ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at + 16]);
        }
        mad.wide.u32(at, t, 32, g);
        if has {
            ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at]);
            ld.global.nc.v4.f32((gv[4], gv[5], gv[6], gv[7]), [at + 16]);
        }
        // The block's sum of the squares, through shared memory, the warps' in order.
        let (ss, got, v, sq, f): (f32, f32, f32, f32, f32);
        mov.f32(ss, 0.0);
        for k in 0..8 {
            fma.rn.f32(ss, xv[k], xv[k], ss);
        }
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, ss, apart, 31, 0xffffffff);
            add.rn.f32(ss, ss, got);
        }
        setp.ge.u32(past, t, 1024);
        if past {
            bra(stored_ss);
        }
        st.shared.f32([mine], ss);
        label(stored_ss);
        bar.sync(0);
        mov.f32(ss, 0.0);
        for w in 0..32 {
            let some: pred;
            setp.lt.u32(some, 32 * w as u32, size);
            if some {
                ld.shared.f32(v, [base + 128 * w as u32]);
                add.rn.f32(ss, ss, v);
            }
        }
        bar.sync(0);
        shl.b32(i, quads, 3);
        cvt.rn.f32.u32(f, i);
        div.rn.f32(sq, ss, f);
        add.rn.f32(sq, sq, eps);
        sqrt.rn.f32(sq, sq);
        // `z`, its squares and its greatest magnitude, of the block through shared memory again.
        let (zz, most, mag): (f32, f32, f32);
        mov.f32(zz, 0.0);
        mov.f32(most, 0.0);
        for k in 0..8 {
            mul.rn.f32(z[k], xv[k], gv[k]);
            div.rn.f32(z[k], z[k], sq);
            fma.rn.f32(zz, z[k], z[k], zz);
            abs.f32(mag, z[k]);
            max.f32(most, most, mag);
        }
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, zz, apart, 31, 0xffffffff);
            add.rn.f32(zz, zz, got);
            shfl.sync.bfly.b32(got, most, apart, 31, 0xffffffff);
            max.f32(most, most, got);
        }
        if past {
            bra(stored_zz);
        }
        st.shared.f32([mine], zz);
        label(stored_zz);
        bar.sync(0);
        mov.f32(zz, 0.0);
        for w in 0..32 {
            let some: pred;
            setp.lt.u32(some, 32 * w as u32, size);
            if some {
                ld.shared.f32(v, [base + 128 * w as u32]);
                add.rn.f32(zz, zz, v);
            }
        }
        bar.sync(0);
        if past {
            bra(stored_most);
        }
        st.shared.f32([mine], most);
        label(stored_most);
        bar.sync(0);
        mov.f32(most, 0.0);
        for w in 0..32 {
            let some: pred;
            setp.lt.u32(some, 32 * w as u32, size);
            if some {
                ld.shared.f32(v, [base + 128 * w as u32]);
                max.f32(most, most, v);
            }
        }
        // The parts: `h` and its inverse, 0 where `z` is all 0, and `l` and its.
        let (h, l, inv_h, inv_l, qf, r): (f32, f32, f32, f32, f32, f32);
        let zero: pred;
        div.rn.f32(h, most, 127.0);
        div.rn.f32(l, h, 254.0);
        div.rn.f32(inv_h, 127.0, most);
        div.rn.f32(inv_l, 1.0, l);
        setp.eq.f32(zero, most, 0.0);
        if zero {
            mov.f32(inv_h, 0.0);
            mov.f32(inv_l, 0.0);
        }
        let (wa, wb): ([u32; 2], [u32; 2]);
        for p in 0..2 {
            mov.u32(wa[p], 0);
            mov.u32(wb[p], 0);
            for k in 0..4 {
                let (qi, b): (s32, u32);
                mul.rn.f32(qf, z[4 * p + k], inv_h);
                cvt.rni.f32.f32(qf, qf);
                min.f32(qf, qf, 127.0);
                max.f32(qf, qf, -127.0);
                cvt.rzi.s32.f32(qi, qf);
                mov.b32(b, qi);
                bfi.b32(wa[p], b, wa[p], 8 * k as u32, 8);
                mul.rn.f32(r, h, qf);
                sub.rn.f32(r, z[4 * p + k], r);
                mul.rn.f32(qf, r, inv_l);
                cvt.rni.f32.f32(qf, qf);
                min.f32(qf, qf, 127.0);
                max.f32(qf, qf, -127.0);
                cvt.rzi.s32.f32(qi, qf);
                mov.b32(b, qi);
                bfi.b32(wb[p], b, wb[p], 8 * k as u32, 8);
            }
        }
        setp.ge.u32(past, t, quads);
        if past {
            ret();
        }
        mad.lo.u32(i, token, quads, t);
        mad.wide.u32(at, i, 16, xq);
        st.global.v4.u32([at], (wa[0], wa[1], wb[0], wb[1]));
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        let norm: f32;
        sqrt.rn.f32(norm, zz);
        mul.rn.f32(norm, norm, 1.015_625);
        mad.wide.u32(at, token, 16, xs);
        st.global.v4.f32([at], (h, l, norm, 0.0));
    }

    /// Of the rows of a matrix whose 6-bit sketch [`sketch`] gives, `low`, `high`, `s` and `e`, of `rows` rows of
    /// `chunks` runs of 16 values, 144 at most, each token's bounds of its products with the rows below `n`, of its
    /// input as [`sketch_input`] gives it, `xq` and `xs`: `p - E` and `p + E`, `p = s (h a.4v + l b.4v)` the sketch's
    /// product, the dot products of whole numbers exact, and `E = e (1 + 2^-6) |z| (1 + 2^-10)`, which is more than how far the
    /// row's own product is from it. Of each tile of 16 rows, `ctaid.x`, the greatest of each over its rows, into `lo`
    /// and `hi` `[tokens][tiles]`, of 8 tokens at most; -inf of a tile of no row below `n`; `p + E` +inf of a row whose
    /// bound is not a number, of weights that are not.
    ///
    /// A block is `[16][2][8]`: 16 lanes a row, `16 ctaid.x + 2 tid.z + tid.y`, of which lane `tid.x` has the row's
    /// runs of 16 values `tid.x` and every 16th after, as the token's parts; each row's bounds meet in shared memory.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn screen(
        low: *const u32,
        high: *const u32,
        s: *const f32,
        e: *const f32,
        xq: *const u32,
        xs: *const f32,
        lo: *mut f32,
        hi: *mut f32,
        rows: u32,
        n: u32,
        chunks: u32,
        tiles: u32,
        tokens: u32,
    ) {
        let bounds: shared<[f32; 256], 16>;
        let (lane, y, z, tile, row, own, ck, i, base): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(y, tid.y);
        mov.u32(z, tid.z);
        mov.u32(tile, ctaid.x);
        mov.u32(base, bounds);
        mad.lo.u32(own, z, 2, y);
        mad.lo.u32(row, tile, 16, own);
        // The sketch, which a step reads once, leaves L2 first.
        let stream: b64;
        createpolicy.fractional.L2__evict_first.b64(stream, 1.0);
        let (packed, wq): ([u32; 27], [u32; 36]);
        for m in 0..27 {
            mov.u32(packed[m], 0);
        }
        setp.ge.u32(past, lane, 16);
        if past {
            bra(weighed);
        }
        setp.ge.u32(past, own, 16);
        if past {
            bra(weighed);
        }
        setp.ge.u32(past, row, rows);
        if past {
            bra(weighed);
        }
        for m in 0..9 {
            add.u32(ck, lane, 16 * m as u32);
            setp.ge.u32(past, ck, chunks);
            if past {
                bra(weighed);
            }
            let at_high: u64;
            mad.lo.u32(i, row, chunks, ck);
            mad.wide.u32(at, i, 8, low);
            ld.global.nc.L2__cache_hint.v2.u32((packed[3 * m], packed[3 * m + 1]), [at], stream);
            mad.wide.u32(at_high, i, 4, high);
            ld.global.nc.L2__cache_hint.u32(packed[3 * m + 2], [at_high], stream);
        }
        label(weighed);
        // Each run's `4 v` as 4 words of 4 bytes, of its low 4 bits shifted up 2 and its high 2 bits up 6.
        for m in 0..9 {
            let (n0, n1, h, part): (u32, u32, u32, u32);
            mov.u32(n0, packed[3 * m]);
            mov.u32(n1, packed[3 * m + 1]);
            mov.u32(h, packed[3 * m + 2]);
            and.b32(wq[4 * m], n0, 0x0f0f_0f0f);
            shl.b32(wq[4 * m], wq[4 * m], 2);
            and.b32(part, h, 0x0303_0303);
            shl.b32(part, part, 6);
            or.b32(wq[4 * m], wq[4 * m], part);
            shr.b32(wq[4 * m + 1], n0, 2);
            and.b32(wq[4 * m + 1], wq[4 * m + 1], 0x3c3c_3c3c);
            and.b32(part, h, 0x0c0c_0c0c);
            shl.b32(part, part, 4);
            or.b32(wq[4 * m + 1], wq[4 * m + 1], part);
            and.b32(wq[4 * m + 2], n1, 0x0f0f_0f0f);
            shl.b32(wq[4 * m + 2], wq[4 * m + 2], 2);
            and.b32(part, h, 0x3030_3030);
            shl.b32(part, part, 2);
            or.b32(wq[4 * m + 2], wq[4 * m + 2], part);
            shr.b32(wq[4 * m + 3], n1, 2);
            and.b32(wq[4 * m + 3], wq[4 * m + 3], 0x3c3c_3c3c);
            and.b32(part, h, 0xc0c0_c0c0);
            or.b32(wq[4 * m + 3], wq[4 * m + 3], part);
        }
        let (scale, bound): (f32, f32);
        mov.f32(scale, 0.0);
        mov.f32(bound, 0.0);
        let at_e: u64;
        mad.wide.u32(at, row, 4, s);
        mad.wide.u32(at_e, row, 4, e);
        setp.ge.u32(past, row, rows);
        if !past {
            ld.global.nc.f32(scale, [at]);
            ld.global.nc.f32(bound, [at_e]);
        }
        let none: pred;
        setp.ge.u32(none, row, n);
        for t in 0..8u32 {
            setp.ge.u32(past, t, tokens);
            if past {
                bra(screened);
            }
            // The sums of the products of the row's runs and the token's two parts of them, whole numbers, exact.
            let (sa, sb, got): (s32, s32, s32);
            mov.s32(sa, 0);
            mov.s32(sb, 0);
            for m in 0..9 {
                let (xa, xb): ([u32; 4], [u32; 4]);
                add.u32(ck, lane, 16 * m as u32);
                setp.ge.u32(past, ck, chunks);
                if past {
                    bra(parted);
                }
                mov.u32(i, t);
                mad.lo.u32(i, i, chunks, ck);
                mad.wide.u32(at, i, 32, xq);
                ld.global.nc.v4.u32((xa[0], xa[1], xb[0], xb[1]), [at]);
                ld.global.nc.v4.u32((xa[2], xa[3], xb[2], xb[3]), [at + 16]);
                for u in 0..4 {
                    dp4a.s32.s32(sa, wq[4 * m + u], xa[u], sa);
                    dp4a.s32.s32(sb, wq[4 * m + u], xb[u], sb);
                }
            }
            label(parted);
            for apart in [8u32, 4, 2, 1] {
                shfl.sync.bfly.b32(got, sa, apart, 31, 0xffffffff);
                add.s32(sa, sa, got);
                shfl.sync.bfly.b32(got, sb, apart, 31, 0xffffffff);
                add.s32(sb, sb, got);
            }
            // The first lane of the row: its bounds, -inf of a row of none.
            let (xh, xl, xn, xw, fa, fb, p, bnd, low, high): (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32);
            mov.u32(i, t);
            mad.wide.u32(at, i, 16, xs);
            ld.global.nc.v4.f32((xh, xl, xn, xw), [at]);
            cvt.rn.f32.s32(fa, sa);
            cvt.rn.f32.s32(fb, sb);
            mul.rn.f32(p, xh, fa);
            fma.rn.f32(p, xl, fb, p);
            mul.rn.f32(p, scale, p);
            mul.rn.f32(bnd, bound, xn);
            mul.rn.f32(bnd, bnd, 1.000_976_6);
            sub.rn.f32(low, p, bnd);
            add.rn.f32(high, p, bnd);
            // A row of a bound that is not a number, of weights that are not, may hold any logit: `min` takes the
            // other.
            min.f32(high, high, f32::INFINITY);
            if none {
                mov.f32(low, f32::NEG_INFINITY);
                mov.f32(high, f32::NEG_INFINITY);
            }
            setp.ge.u32(past, lane, 1);
            if past {
                bra(kept);
            }
            setp.ge.u32(past, y, 2);
            if past {
                bra(kept);
            }
            setp.ge.u32(past, z, 8);
            if past {
                bra(kept);
            }
            add.u32(i, own, 16 * t);
            mad.lo.u32(i, i, 4, base);
            st.shared.f32([i], low);
            st.shared.f32([i + 512], high);
            label(kept);
        }
        label(screened);
        bar.sync(0);
        // Thread `t` of the first 8, of each token, the tile's greatest bounds.
        let t: u32;
        mov.u32(t, lane);
        setp.ge.u32(past, y, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, z, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        setp.ge.u32(past, t, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, tile, tiles);
        if past {
            ret();
        }
        let (low, high, v): (f32, f32, f32);
        mov.f32(low, f32::NEG_INFINITY);
        mov.f32(high, f32::NEG_INFINITY);
        for r in 0..16u32 {
            mad.lo.u32(i, t, 16, r);
            mad.lo.u32(i, i, 4, base);
            ld.shared.f32(v, [i]);
            max.f32(low, low, v);
            ld.shared.f32(v, [i + 512]);
            max.f32(high, high, v);
        }
        mad.lo.u32(i, t, tiles, tile);
        mad.wide.u32(at, i, 4, lo);
        st.global.f32([at], low);
        mad.wide.u32(at, i, 4, hi);
        st.global.f32([at], high);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Buffer, Cuda, Grid};

    use super::kernels::Kernels;

    /// The products of `gemv` are within the rounding of f32 of the matrix's times the input, normed or not, of each
    /// count of rows a block, of a count of tokens, past whose products it writes nothing. It runs where a GPU is.
    #[test]
    fn each_count_of_rows_sums_as_the_reference() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut u = numbers(11);
        let (rows, eps) = (64, 1e-5);
        for (cols, tokens) in [(2304usize, 11usize), (3072, 3), (9216, 5)] {
            let (halves, words) = matrix(rows * cols, &mut u);
            let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
            let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
            let (w, xg, gg) = (cuda.upload(&words).unwrap(), cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let threads = 32 * cols.div_ceil(256).clamp(1, 16);
            let quads = (cols / 8) as u32;
            let run = |r: usize, p: usize| -> Vec<f32> {
                let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows]).unwrap();
                let grid =
                    Grid { blocks: [tokens as u32, (rows / r) as u32, 1], threads: [threads as u32, 1, 1], shared: 0 };
                let (rw, xs, n, one) = (rows as u32, tokens as u32 * quads, tokens as u32, u32::MAX);
                macro_rules! go {
                    ($r:literal, $p:literal) => {
                        k.gemv::<$r, $p>(
                            grid, &w, &xg, &xg, &gg, &mut y, rw, quads, eps, 0, 0, xs, 0, 1, one, one, 0, quads, quads,
                            quads, rw, n,
                        )
                    };
                }
                match (r, p) {
                    (2, 0) => go!(2, 0),
                    (8, 0) => go!(8, 0),
                    (32, 0) => go!(32, 0),
                    (2, 1) => go!(2, 1),
                    (8, 1) => go!(8, 1),
                    (32, 1) => go!(32, 1),
                    _ => unreachable!(),
                }
                .unwrap();
                y.read().unwrap()
            };
            for p in [0, 1] {
                // Each token's products and the sum of the magnitudes of their terms, in f64.
                let mut want = vec![(0.0f64, 0.0f64); tokens * rows];
                for (i, row) in want.iter_mut().enumerate() {
                    let (tok, r) = (i / rows, i % rows);
                    let xt = &x[tok * cols..(tok + 1) * cols];
                    let scale = if p == 1 { norm(xt, eps) } else { 1.0 };
                    for (c, &v) in xt.iter().enumerate() {
                        let gc = if p == 1 { f64::from(g[c]) * scale } else { 1.0 };
                        let term = value(halves[r * cols + c]) * f64::from(v) * gc;
                        *row = (row.0 + term, row.1 + term.abs());
                    }
                }
                for r in [2, 8, 32] {
                    let got = run(r, p);
                    for (i, &(want, size)) in want.iter().enumerate() {
                        let far = (f64::from(got[i]) - want).abs();
                        assert!(far <= 1e-5 * size, "{rows}x{cols}, P {p}, R {r}: {} of {want}, at {i}", got[i]);
                    }
                    assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{rows}x{cols}, P {p}, R {r}");
                }
            }
        }
    }

    /// What no product writes.
    const BEYOND: f32 = 12345.0;

    /// Numbers from -0.5 to 0.5.
    fn numbers(mut s: u64) -> impl FnMut() -> f32 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        }
    }

    /// `n` BF16 values, and the words of two each that `gemv_mma` reads.
    fn matrix(n: usize, u: &mut impl FnMut() -> f32) -> (Vec<u16>, Vec<u32>) {
        let halves: Vec<u16> = (0..n).map(|_| (u().to_bits() >> 16) as u16).collect();
        let words = halves.chunks(2).map(|h| h[0] as u32 | (h[1] as u32) << 16).collect();
        (halves, words)
    }

    /// The value of a BF16.
    fn value(h: u16) -> f64 {
        f64::from(f32::from_bits((h as u32) << 16))
    }

    /// `1 / sqrt(mean(x²) + eps)`.
    fn norm(x: &[f32], eps: f32) -> f64 {
        1.0 / (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64 + f64::from(eps)).sqrt()
    }

    /// The grid of `gemv_mma` of `rows` rows of `tokens` and `products`, of `warps` warps a block.
    fn grid(rows: usize, tokens: usize, products: usize, warps: usize) -> Grid {
        let blocks = [rows.div_ceil(16), tokens.div_ceil(8), products].map(|n| n as u32);
        Grid { blocks, threads: [4, 8, warps as u32], shared: 0 }
    }

    /// The products of `gemv_mma` are within f32's rounding of the matrix's times the input, normed or not, of each
    /// count of warps a block, and of a count of runs of 8 that is not even; a token's, bit for bit, are those of a
    /// launch of it alone; and past the tokens' products, and past the rows, it writes nothing. It runs where a GPU is.
    #[test]
    fn each_token_sums_alone_as_among_others() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut u = numbers(11);
        let (rows, eps) = (72, 1e-5);
        for (cols, tokens) in [(2304usize, 11usize), (2312, 3), (9216, 5)] {
            let (halves, words) = matrix(rows * cols, &mut u);
            let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
            let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
            let (w, xg, gg) = (cuda.upload(&words).unwrap(), cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let quads = (cols / 8) as u32;
            let run = |warps: usize, p: usize, x: &Buffer<f32>, n: usize| -> Vec<f32> {
                let mut y = cuda.upload(&vec![BEYOND; (n + 1) * rows]).unwrap();
                let grid = grid(rows, n, 1, warps);
                let (rw, xs, n, one) = (rows as u32, n as u32 * quads, n as u32, u32::MAX);
                macro_rules! go {
                    ($w:literal, $p:literal) => {
                        k.gemv_mma::<$w, $p, 0>(
                            grid, &w, x, x, &gg, &mut y, rw, quads, eps, 0, 0, xs, 0, 1, one, one, 0, quads, quads,
                            quads, rw, n, &w,
                        )
                    };
                }
                match (warps, p) {
                    (8, 0) => go!(8, 0),
                    (8, 1) => go!(8, 1),
                    (16, 0) => go!(16, 0),
                    (16, 1) => go!(16, 1),
                    _ => unreachable!(),
                }
                .unwrap();
                y.read().unwrap()
            };
            for p in [0, 1] {
                // Each token's products and the sum of the magnitudes of their terms, in f64.
                let mut want = vec![(0.0f64, 0.0f64); tokens * rows];
                for (i, row) in want.iter_mut().enumerate() {
                    let (tok, r) = (i / rows, i % rows);
                    let xt = &x[tok * cols..(tok + 1) * cols];
                    let scale = if p == 1 { norm(xt, eps) } else { 1.0 };
                    for (c, &v) in xt.iter().enumerate() {
                        let gc = if p == 1 { f64::from(g[c]) * scale } else { 1.0 };
                        let term = value(halves[r * cols + c]) * f64::from(v) * gc;
                        *row = (row.0 + term, row.1 + term.abs());
                    }
                }
                for warps in [8, 16] {
                    let what = format!("{rows}x{cols}, P {p}, {warps} warps");
                    let got = run(warps, p, &xg, tokens);
                    for (i, &(want, size)) in want.iter().enumerate() {
                        let far = (f64::from(got[i]) - want).abs();
                        assert!(far <= 1e-6 * size, "{what}: {} of {want}, at {i}", got[i]);
                    }
                    assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
                    for t in 0..tokens {
                        let alone = run(warps, p, &cuda.upload(&x[t * cols..(t + 1) * cols]).unwrap(), 1);
                        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&alone[..rows]), bits(&got[t * rows..(t + 1) * rows]), "{what}, token {t}");
                    }
                }
            }
        }
    }

    /// Of two halves of inputs, each normed by its own mean, the products of 2 matrices side by side, each of its own
    /// inputs; and of a matrix whose rows from `second` on take a second input and from `third` on a third, each normed
    /// by its own weights: each is within f32's rounding of its reference. It runs where a GPU is.
    #[test]
    fn halves_products_and_three_inputs_are_their_references() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut u = numbers(13);
        let (cols, tokens, eps, one) = (2304usize, 3usize, 1e-5f32, u32::MAX);
        let quads = cols / 8;
        let check = |got: &[f32], want: &[(f64, f64)], what: &str| {
            for (i, (&got, &(want, size))) in got.iter().zip(want).enumerate() {
                assert!((f64::from(got) - want).abs() <= 1e-6 * size, "{what}: {got} of {want}, at {i}");
            }
        };
        // Two products of 32 rows, each row two halves, of inputs `[token][product][cols]` in `x` and in `x2`.
        let (rows, products) = (32usize, 2usize);
        let (halves, words) = matrix(products * rows * 2 * cols, &mut u);
        let x: Vec<f32> = (0..tokens * products * cols).map(|_| 4.0 * u()).collect();
        let x2: Vec<f32> = (0..tokens * products * cols).map(|_| 4.0 * u()).collect();
        let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
        let mut want = vec![(0.0, 0.0); tokens * products * rows];
        for t in 0..tokens {
            for z in 0..products {
                let ins = [&x, &x2].map(|x| &x[(t * products + z) * cols..][..cols]);
                let scales = ins.map(|x| norm(x, eps));
                for r in 0..rows {
                    let out: &mut (f64, f64) = &mut want[(t * products + z) * rows + r];
                    for h in 0..2 {
                        for c in 0..cols {
                            let wv = value(halves[((z * rows + r) * 2 + h) * cols + c]);
                            let term = wv * f64::from(ins[h][c]) * f64::from(g[c]) * scales[h];
                            *out = (out.0 + term, out.1 + term.abs());
                        }
                    }
                }
            }
        }
        let (w, xg, x2g, gg) = (
            cuda.upload(&words).unwrap(),
            cuda.upload(&x).unwrap(),
            cuda.upload(&x2).unwrap(),
            cuda.upload(&g).unwrap(),
        );
        let [rw, q, ty, n, zs, all] =
            [rows, quads, products * rows, tokens, products, tokens * products * quads].map(|v| v as u32);
        for warps in [8, 16] {
            let mut y = cuda.upload(&vec![BEYOND; tokens * products * rows]).unwrap();
            let grid = grid(rows, tokens, products, warps);
            let (tx, zx) = (zs * q, q);
            match warps {
                8 => k.gemv_mma::<8, 2, 0>(
                    grid, &w, &xg, &x2g, &gg, &mut y, rw, q, eps, zx, zx, all, all, zs, one, one, 0, q, tx, tx, ty, n,
                    &w,
                ),
                _ => k.gemv_mma::<16, 2, 0>(
                    grid, &w, &xg, &x2g, &gg, &mut y, rw, q, eps, zx, zx, all, all, zs, one, one, 0, q, tx, tx, ty, n,
                    &w,
                ),
            }
            .unwrap();
            check(&y.read().unwrap(), &want, &format!("two halves, {warps} warps"));
        }
        // 48 rows, those from 16 on of the second input and from 32 on of the third, of inputs `[token][3][cols]`, each
        // of its own weights.
        let rows = 48;
        let (halves, words) = matrix(rows * cols, &mut u);
        let x: Vec<f32> = (0..tokens * 3 * cols).map(|_| 4.0 * u()).collect();
        let g: Vec<f32> = (0..3 * cols).map(|_| 1.0 + u()).collect();
        let mut want = vec![(0.0, 0.0); tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                let j = r / 16;
                let (xj, gj) = (&x[(t * 3 + j) * cols..][..cols], &g[j * cols..][..cols]);
                let scale = norm(xj, eps);
                let out: &mut (f64, f64) = &mut want[t * rows + r];
                for c in 0..cols {
                    let term = value(halves[r * cols + c]) * f64::from(xj[c]) * f64::from(gj[c]) * scale;
                    *out = (out.0 + term, out.1 + term.abs());
                }
            }
        }
        let (w, xg, gg) = (cuda.upload(&words).unwrap(), cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
        let [rw, xs, gs, tx] = [rows, tokens * 3 * quads, 3 * quads, 3 * quads].map(|v| v as u32);
        for warps in [8, 16] {
            let mut y = cuda.upload(&vec![BEYOND; tokens * rows]).unwrap();
            let grid = grid(rows, tokens, 1, warps);
            match warps {
                8 => k.gemv_mma::<8, 1, 0>(
                    grid, &w, &xg, &xg, &gg, &mut y, rw, q, eps, q, 0, xs, 0, 1, 16, 32, q, gs, tx, 0, rw, n, &w,
                ),
                _ => k.gemv_mma::<16, 1, 0>(
                    grid, &w, &xg, &xg, &gg, &mut y, rw, q, eps, q, 0, xs, 0, 1, 16, 32, q, gs, tx, 0, rw, n, &w,
                ),
            }
            .unwrap();
            check(&y.read().unwrap(), &want, &format!("three inputs, {warps} warps"));
        }
    }
}
