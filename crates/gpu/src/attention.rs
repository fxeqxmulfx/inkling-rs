//! The attention of a decode step, over K and V rows in f16: a kv head's 3 query heads score its keys by chunks of 64,
//! each chunk's softmax partial goes to memory, and a second kernel merges the chunks of each head.
//!
//! The caches hold a position's row before the rows of the positions before it, so that the keys of a launch, rows
//! `row0..row0 + count`, are at distances `dist..dist + count` from the query, both growing. A ring of the
//! sliding-window layers' rows takes two launches where the window wraps. The chunks of a launch are `chunk0..` of the
//! partials.

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
    }

    /// The relative bias of each distance and head, `bias[d][h] = r[h] . proj[.][d]`, for `d < extent`: `r` is
    /// `[heads][16]` and `proj` the BF16 profiles `[16][extent]`. A thread has a distance of a head, `ctaid.y`.
    pub extern "ptx-kernel" fn rel_bias(r: *const f32, proj: *const u16, bias: *mut f32, extent: u32) {
        let (d, h, e, k): (u32, u32, u32, u32);
        let (block, size, t): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(d, block, size, t);
        mov.u32(h, ctaid.y);
        let past: pred;
        setp.ge.u32(past, d, extent);
        if past {
            ret();
        }
        setp.ge.u32(past, h, 24);
        if past {
            ret();
        }
        let (sum, rv, pv): (f32, f32, f32);
        let (p, bits): (u16, u32);
        let at: u64;
        mov.f32(sum, 0.0);
        for j in 0..16 {
            mad.lo.u32(e, h, 16, j as u32);
            mad.wide.u32(at, e, 4, r);
            ld.global.nc.f32(rv, [at]);
            mov.u32(k, j as u32);
            mad.lo.u32(e, k, extent, d);
            mad.wide.u32(at, e, 2, proj);
            ld.global.nc.u16(p, [at]);
            cvt.u32.u16(bits, p);
            shl.b32(bits, bits, 16);
            mov.b32(pv, bits);
            fma.rn.f32(sum, rv, pv, sum);
        }
        mad.lo.u32(e, d, 24, h);
        mad.wide.u32(at, e, 4, bias);
        st.global.f32([at], sum);
    }

    /// The softmax partials of chunk `ctaid.y` of 128 keys, of kv head `ctaid.x` and its 3 query heads, by a block of
    /// 128 threads. Key `i < count` is row `row0 + i` of the caches `k` and `v`, of `quads` runs of 8 halves each, at
    /// distance `dist + i` from the query. Head `h`'s score of it is `scale q[h] . k`, plus `bias[d][h]` where the
    /// distance `d` is under `extent`, less `sink[h]`. The partial of query head `j` of the kv head goes to `acc_j`,
    /// the chunk's `sum exp(s - m) v`, at row `(chunk0 + ctaid.y) * 8 + ctaid.x`; its most score `m` and sum `l = sum
    /// exp(s - m)` of each of the 3 heads go to the first 6 floats of the same row of `ml`, the 3 `m` first.
    ///
    /// Each thread loads a key of the chunk, scores it, and puts its values in shared memory, so that every load of the
    /// cache is made at once; the block's most scores, by shuffles, give each key its 3 weights, which it puts there
    /// too; then each thread sums a dimension of the values out of shared memory. A thread past the chunk's keys has
    /// scores -inf and values 0.
    pub extern "ptx-kernel" fn partials(
        k: *const u16,
        v: *const u16,
        q: *const f32,
        bias: *const f32,
        sink: *const f32,
        acc_0: *mut f32,
        acc_1: *mut f32,
        acc_2: *mut f32,
        ml: *mut f32,
        quads: u32,
        row0: u32,
        count: u32,
        dist: u32,
        extent: u32,
        chunk0: u32,
        scale: f32,
    ) {
        // The chunk's values, `[key][136]`, a key's 128 and 8 more that keep 8 keys' 16 bytes in other banks; each key's
        // 3 weights, `[key][4]`; each thread's warp's most scores, `[3][128]`.
        let vals: shared<[u16; 17408], 16>;
        let weights: shared<[f32; 512], 16>;
        let most: shared<[f32; 384]>;
        let (t, size, g, c, i, e, row, d, mine): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let (at, at_q): (u64, u64);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(g, ctaid.x);
        mov.u32(c, ctaid.y);
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        // The keys of the chunk: 128, or as many as are left.
        let (first, left): (u32, u32);
        shl.b32(first, c, 7);
        setp.ge.u32(past, first, count);
        if past {
            ret();
        }
        sub.u32(left, count, first);
        // Phase 1: the thread's key, its scores, and its values into `vals`.
        let s: [f32; 3];
        for h in 0..3 {
            mov.f32(s[h], 0.0);
        }
        let (valid, near): (pred, pred);
        add.u32(i, first, t);
        setp.lt.u32(valid, i, count);
        add.u32(row, row0, i);
        let vh: [f16; 128];
        for r in 0..16 {
            let kh: [f16; 8];
            mad.lo.u32(e, row, quads, r as u32);
            mad.lo.u32(e, g, 16, e);
            mad.wide.u32(at, e, 16, k);
            mad.wide.u32(at_q, e, 16, v);
            for j in 0..8 {
                mov.b16(kh[j], 0);
                mov.b16(vh[8 * r + j], 0);
            }
            if valid {
                ld.global.nc.v4.b16((kh[0], kh[1], kh[2], kh[3]), [at]);
                ld.global.nc.v4.b16((kh[4], kh[5], kh[6], kh[7]), [at + 8]);
                ld.global.nc.v4.b16((vh[8 * r], vh[8 * r + 1], vh[8 * r + 2], vh[8 * r + 3]), [at_q]);
                ld.global.nc.v4.b16((vh[8 * r + 4], vh[8 * r + 5], vh[8 * r + 6], vh[8 * r + 7]), [at_q + 8]);
            }
            let kf: [f32; 8];
            for j in 0..8 {
                cvt.f32.f16(kf[j], kh[j]);
            }
            for h in 0..3 {
                let qs: [f32; 8];
                mad.lo.u32(e, g, 3, h as u32);
                mad.lo.u32(e, e, 16, r as u32);
                mad.wide.u32(at, e, 32, q);
                ld.global.nc.v4.f32((qs[0], qs[1], qs[2], qs[3]), [at]);
                ld.global.nc.v4.f32((qs[4], qs[5], qs[6], qs[7]), [at + 16]);
                for j in 0..8 {
                    fma.rn.f32(s[h], qs[j], kf[j], s[h]);
                }
            }
        }
        for h in 0..3 {
            let sk: f32;
            mul.rn.f32(s[h], s[h], scale);
            mad.lo.u32(e, g, 3, h as u32);
            mad.wide.u32(at, e, 4, sink);
            ld.global.nc.f32(sk, [at]);
            sub.rn.f32(s[h], s[h], sk);
        }
        // The relative bias, where the distance is under the extent.
        add.u32(d, dist, i);
        setp.lt.u32(near, d, extent);
        for h in 0..3 {
            let b: f32;
            mad.lo.u32(e, g, 3, h as u32);
            mad.lo.u32(e, d, 24, e);
            mad.wide.u32(at, e, 4, bias);
            mov.f32(b, 0.0);
            if near {
                ld.global.nc.f32(b, [at]);
            }
            add.rn.f32(s[h], s[h], b);
        }
        let (m, got): ([f32; 3], f32);
        for h in 0..3 {
            selp.f32(s[h], s[h], f32::NEG_INFINITY, valid);
            mov.f32(m[h], s[h]);
            for half in [16u32, 8, 4, 2, 1] {
                shfl.sync.bfly.b32(got, m[h], half, 31, 0xffffffff);
                max.f32(m[h], m[h], got);
            }
        }
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        mov.u32(mine, vals);
        mad.lo.u32(mine, t, 272, mine);
        for r in 0..16 {
            st.shared.v4.b16([mine + 16 * r as u32], (vh[8 * r], vh[8 * r + 1], vh[8 * r + 2], vh[8 * r + 3]));
            st.shared.v4.b16([mine + 16 * r as u32 + 8], (vh[8 * r + 4], vh[8 * r + 5], vh[8 * r + 6], vh[8 * r + 7]));
        }
        mov.u32(mine, most);
        mad.lo.u32(mine, t, 4, mine);
        for h in 0..3 {
            st.shared.f32([mine + 512 * h as u32], m[h]);
        }
        label(stored);
        bar.sync(0);
        // The block's most score of each head, of the first lane of each of its warps; then the key's weights.
        let base: u32;
        mov.u32(base, most);
        for h in 0..3 {
            for w in 0..4 {
                let (has, x): (pred, f32);
                setp.lt.u32(has, 32 * w as u32, size);
                if has {
                    ld.shared.f32(x, [base + 512 * h as u32 + 128 * w as u32]);
                    max.f32(m[h], m[h], x);
                }
            }
        }
        let p: [f32; 4];
        mov.f32(p[3], 0.0);
        for h in 0..3 {
            let x: f32;
            sub.rn.f32(x, s[h], m[h]);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(p[h], x);
        }
        setp.ge.u32(past, t, 128);
        if past {
            bra(weighed);
        }
        mov.u32(mine, weights);
        mad.lo.u32(mine, t, 16, mine);
        st.shared.v4.f32([mine], (p[0], p[1], p[2], p[3]));
        label(weighed);
        bar.sync(0);
        // Phase 2: dimension `t` of the values, 4 keys at a time.
        let (l, acc): ([f32; 3], [f32; 3]);
        for h in 0..3 {
            mov.f32(l[h], 0.0);
            mov.f32(acc[h], 0.0);
        }
        let (j, at_v, at_w, vs, ws): (u32, u32, u32, u32, u32);
        mov.u32(vs, vals);
        mov.u32(ws, weights);
        mov.u32(j, 0);
        label(summing);
        setp.ge.u32(past, j, left);
        if past {
            bra(summed);
        }
        setp.gt.u32(past, j, 124);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, t, 128);
        if past {
            bra(summed);
        }
        for u in 0..4 {
            let (vh1, pw, vf): (f16, [f32; 4], f32);
            add.u32(e, j, u as u32);
            mad.lo.u32(at_v, e, 136, t);
            mad.lo.u32(at_v, at_v, 2, vs);
            ld.shared.b16(vh1, [at_v]);
            mad.lo.u32(at_w, e, 16, ws);
            ld.shared.v4.f32((pw[0], pw[1], pw[2], pw[3]), [at_w]);
            cvt.f32.f16(vf, vh1);
            for h in 0..3 {
                add.rn.f32(l[h], l[h], pw[h]);
                fma.rn.f32(acc[h], pw[h], vf, acc[h]);
            }
        }
        add.u32(j, j, 4);
        bra(summing);
        label(summed);
        // Only the threads of the block's 128 dimensions write.
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        let out: u32;
        add.u32(out, chunk0, c);
        mad.lo.u32(out, out, 8, g);
        mad.lo.u32(e, out, 128, t);
        mad.wide.u32(at, e, 4, acc_0);
        st.global.f32([at], acc[0]);
        mad.wide.u32(at, e, 4, acc_1);
        st.global.f32([at], acc[1]);
        mad.wide.u32(at, e, 4, acc_2);
        st.global.f32([at], acc[2]);
        // m of the 3 heads, then l, by the first 6 threads.
        setp.ge.u32(past, t, 6);
        if past {
            ret();
        }
        let (pick, which): (f32, pred);
        mov.f32(pick, l[2]);
        for h in 0..3 {
            setp.eq.u32(which, t, h as u32);
            if which {
                mov.f32(pick, m[h]);
            }
        }
        for h in 0..2 {
            setp.eq.u32(which, t, h as u32 + 3);
            if which {
                mov.f32(pick, l[h]);
            }
        }
        mad.wide.u32(at, e, 4, ml);
        st.global.f32([at], pick);
    }

    /// Head `h = 3 ctaid.x + ctaid.y` of the attention: the partials of its `chunks` merged, the term of score 0 added,
    /// and the output times the sigmoid of `gate`'s, into `out`. The partials of a kv head's query heads are `acc_0`,
    /// `acc_1` and `acc_2`. A block is `[16][1][8]`, the grid `[8][3]`: a thread has dimension `d = 16 tid.z + tid.x`,
    /// which goes to `1024 ctaid.y + 128 tid.z + 16 ctaid.x + tid.x` of `out`, the order of the dimensions that the
    /// output's projection takes, and that `flash` writes.
    pub extern "ptx-kernel" fn reduce(
        acc_0: *const f32,
        acc_1: *const f32,
        acc_2: *const f32,
        ml: *const f32,
        gate: *const f32,
        out: *mut f32,
        chunks: u32,
    ) {
        let (t, g, j, c, e, row, h): (u32, u32, u32, u32, u32, u32, u32);
        let (past, which): (pred, pred);
        let at: u64;
        mov.u32(g, ctaid.x);
        mov.u32(j, ctaid.y);
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        // The dimension.
        mov.u32(t, tid.z);
        setp.ge.u32(past, t, 8);
        if past {
            ret();
        }
        mov.u32(e, tid.x);
        setp.ge.u32(past, e, 16);
        if past {
            ret();
        }
        mad.lo.u32(t, t, 16, e);
        let (m, l, a, cm, cl, ca, best, x, y): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
        mov.f32(m, f32::NEG_INFINITY);
        mov.f32(l, 0.0);
        mov.f32(a, 0.0);
        mov.u32(c, 0);
        label(each);
        setp.ge.u32(past, c, chunks);
        if past {
            bra(merged);
        }
        mad.lo.u32(row, c, 8, g);
        mad.lo.u32(e, row, 128, j);
        mad.wide.u32(at, e, 4, ml);
        ld.global.nc.f32(cm, [at]);
        ld.global.nc.f32(cl, [at + 12]);
        mad.lo.u32(e, row, 128, t);
        mov.f32(ca, 0.0);
        mad.wide.u32(at, e, 4, acc_0);
        setp.eq.u32(which, j, 0);
        if which {
            ld.global.nc.f32(ca, [at]);
        }
        mad.wide.u32(at, e, 4, acc_1);
        setp.eq.u32(which, j, 1);
        if which {
            ld.global.nc.f32(ca, [at]);
        }
        mad.wide.u32(at, e, 4, acc_2);
        setp.eq.u32(which, j, 2);
        if which {
            ld.global.nc.f32(ca, [at]);
        }
        // A chunk of no keys has l = 0, and changes nothing.
        let empty: pred;
        setp.eq.f32(empty, cl, 0.0);
        if empty {
            bra(next);
        }
        max.f32(best, m, cm);
        sub.rn.f32(x, m, best);
        mul.rn.f32(x, x, 1.442_695);
        ex2.approx.f32(x, x);
        sub.rn.f32(y, cm, best);
        mul.rn.f32(y, y, 1.442_695);
        ex2.approx.f32(y, y);
        mul.rn.f32(l, l, x);
        fma.rn.f32(l, cl, y, l);
        mul.rn.f32(a, a, x);
        fma.rn.f32(a, ca, y, a);
        mov.f32(m, best);
        label(next);
        add.u32(c, c, 1);
        bra(each);
        label(merged);
        // f = exp(m - mm) / (exp(-mm) + l exp(m - mm)), mm = max(m, 0); 0 where there is no key.
        let (mm, f, total): (f32, f32, f32);
        max.f32(mm, m, 0.0);
        neg.f32(x, mm);
        mul.rn.f32(x, x, 1.442_695);
        ex2.approx.f32(x, x);
        sub.rn.f32(y, m, mm);
        mul.rn.f32(y, y, 1.442_695);
        ex2.approx.f32(y, y);
        fma.rn.f32(total, l, y, x);
        div.rn.f32(f, y, total);
        let none: pred;
        setp.eq.f32(none, l, 0.0);
        if none {
            mov.f32(f, 0.0);
        }
        mul.rn.f32(a, a, f);
        // The gate: times its sigmoid, 1 / (1 + exp(-x)).
        mad.lo.u32(h, g, 3, j);
        mad.lo.u32(e, h, 128, t);
        mad.wide.u32(at, e, 4, gate);
        ld.global.nc.f32(x, [at]);
        mul.rn.f32(x, x, -1.442_695);
        ex2.approx.f32(x, x);
        add.rn.f32(x, x, 1.0);
        div.rn.f32(a, a, x);
        // `tid.x + 16 ctaid.x` along x, `ctaid.y` along y and `tid.z` along z.
        mov.u32(e, ctaid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(e, e, 16, t);
        mov.u32(t, ctaid.y);
        mad.lo.u32(e, t, 1024, e);
        mov.u32(t, tid.z);
        mad.lo.u32(e, t, 128, e);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], a);
    }
}
