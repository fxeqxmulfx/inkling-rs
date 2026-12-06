//! The dense products of a token: a BF16 matrix, as the checkpoint stores it, times an f32 vector.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r]`, the dot product of row `r` of `w` and `x`, for each `r < rows`. A row is `k` BF16 values, in `quads =
    /// k / 8` runs of 16 bytes, which `w` holds as words, two values each, the first in the low half. A warp has 32
    /// rows, the `ctaid.y * ntid.y + tid.y`th 32, and each lane a run of each row at a time, so that a warp reads 512
    /// bytes of a row at once. Then the lanes trade halves of their sums by shuffles until each has its own row's,
    /// `tid.x`, which it writes. A warp whose rows are not all below `rows` sums none.
    pub extern "ptx-kernel" fn gemv(w: *const u32, x: *const f32, y: *mut f32, rows: u32, quads: u32) {
        let (lane, warp, row): (u32, u32, u32);
        mov.u32(lane, tid.x);
        mov.u32(warp, ctaid.y);
        let (size, t): (u32, u32);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(warp, warp, size, t);
        shl.b32(row, warp, 5);
        let acc: [f32; 32];
        for r in 0..32 {
            mov.f32(acc[r], 0.0);
        }
        let (q, e, last): (u32, u32, u32);
        let past: pred;
        mov.u32(q, lane);
        add.u32(last, row, 31);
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
        for r in 0..32 {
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
        add.u32(q, q, 32);
        bra(top);
        label(summed);
        // Each round halves the sums a lane has: it keeps the half of its rows whose bit is its own, and adds the
        // other lane's sums of them, which takes the half it gives.
        for half in [16u32, 8, 4, 2, 1] {
            let (bit, mine): (u32, pred);
            and.b32(bit, lane, half);
            setp.ne.u32(mine, bit, 0);
            for i in 0..half as usize {
                let (keep, give, got): (f32, f32, f32);
                selp.f32(keep, acc[i + half as usize], acc[i], mine);
                selp.f32(give, acc[i], acc[i + half as usize], mine);
                shfl.sync.bfly.b32(got, give, half, 31, 0xffffffff);
                add.rn.f32(acc[i], keep, got);
            }
        }
        // Only a lane of the first 32 of a row of the block, and a row below `rows`.
        let (own, at_y): (u32, u64);
        add.u32(own, row, lane);
        setp.ge.u32(past, lane, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, own, rows);
        if past {
            ret();
        }
        mad.wide.u32(at_y, own, 4, y);
        st.global.f32([at_y], acc[0]);
    }
}
