//! The dense products of a token: a BF16 matrix, as the checkpoint stores it, times an f32 vector.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r]`, the dot product of row `r` of `w` and `x`, for each `r < rows`. A row is `k` BF16 values, in `quads =
    /// k / 8` runs of 16 bytes, which `w` holds as words, two values each, the first in the low half. A block has `R`
    /// rows, the `ctaid.y`th `R`, and whole warps, 16 at most, which share each row: thread `tid.x` sums its runs
    /// `tid.x` and every `ntid.x` after, a run of each row at a time, so that a warp reads 512 bytes of a row at once,
    /// and a short matrix has as many warps reading as a tall one. Then the lanes trade halves of their sums by
    /// shuffles until each has its own row's, `tid.x % R`, and add up those of the lanes of the same row; the warps'
    /// sums meet in shared memory, and the first `R` threads add them up and write them. A block whose rows are not all
    /// below `rows` sums none.
    #[instances(2, 8, 32)]
    pub extern "ptx-kernel" fn gemv<const R: usize>(w: *const u32, x: *const f32, y: *mut f32, rows: u32, quads: u32) {
        let sums: shared<[f32; 512]>;
        let (t, size, row): (u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(row, ctaid.y);
        mul.lo.u32(row, row, R as u32);
        let acc: [f32; R];
        for r in 0..R {
            mov.f32(acc[r], 0.0);
        }
        let (q, e, last): (u32, u32, u32);
        let past: pred;
        mov.u32(q, t);
        add.u32(last, row, R as u32 - 1);
        setp.ge.u32(past, last, rows);
        if past {
            bra(summed);
        }
        label(top);
        setp.ge.u32(past, q, quads);
        if past {
            bra(summed);
        }
        let xs: [f32; 8];
        let at_x: u64;
        mad.wide.u32(at_x, q, 32, x);
        ld.global.nc.v4.f32((xs[0], xs[1], xs[2], xs[3]), [at_x]);
        ld.global.nc.v4.f32((xs[4], xs[5], xs[6], xs[7]), [at_x + 16]);
        for r in 0..R {
            let (p, at_w): (u32, u64);
            add.u32(p, row, r as u32);
            mad.lo.u32(e, p, quads, q);
            mad.wide.u32(at_w, e, 16, w);
            let v: [u32; 4];
            ld.global.nc.v4.u32((v[0], v[1], v[2], v[3]), [at_w]);
            for j in 0..4 {
                let (lo, hi): (f32, f32);
                let h: u32;
                shl.b32(h, v[j], 16);
                mov.b32(lo, h);
                and.b32(h, v[j], 0xffff0000);
                mov.b32(hi, h);
                fma.rn.f32(acc[r], lo, xs[2 * j], acc[r]);
                fma.rn.f32(acc[r], hi, xs[2 * j + 1], acc[r]);
            }
        }
        add.u32(q, q, size);
        bra(top);
        label(summed);
        // Each round halves the sums a lane has: it keeps the half of its rows whose bit is its own, and adds the
        // other lane's sums of them, which takes the half it gives. Then the lanes of a row add up their sums.
        for half in [16usize, 8, 4, 2, 1] {
            if half < R {
                let (bit, mine): (u32, pred);
                and.b32(bit, t, half as u32);
                setp.ne.u32(mine, bit, 0);
                for i in 0..half {
                    let (keep, give, got): (f32, f32, f32);
                    selp.f32(keep, acc[i + half], acc[i], mine);
                    selp.f32(give, acc[i], acc[i + half], mine);
                    shfl.sync.bfly.b32(got, give, half as u32, 31, 0xffffffff);
                    add.rn.f32(acc[i], keep, got);
                }
            }
        }
        for apart in [1usize, 2, 4, 8, 16] {
            if apart >= R {
                let got: f32;
                shfl.sync.bfly.b32(got, acc[0], apart as u32, 31, 0xffffffff);
                add.rn.f32(acc[0], acc[0], got);
            }
        }
        // Each thread's sum of its row at `tid.x` of the shared sums; the first `R` threads add up each row's.
        let (base, mine): (u32, u32);
        mov.u32(base, sums);
        setp.ge.u32(past, t, 512);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], acc[0]);
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, t, R as u32);
        if past {
            ret();
        }
        let (total, v): (f32, f32);
        let (j, at): (u32, u32);
        mov.f32(total, 0.0);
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
        mad.lo.u32(at, j, 4, base);
        ld.shared.f32(v, [at]);
        add.rn.f32(total, total, v);
        add.u32(j, j, 32);
        bra(adding);
        label(added);
        // Only a row below `rows`.
        let (own, at_y): (u32, u64);
        add.u32(own, row, t);
        setp.ge.u32(past, own, rows);
        if past {
            ret();
        }
        mad.wide.u32(at_y, own, 4, y);
        st.global.f32([at_y], total);
    }
}
