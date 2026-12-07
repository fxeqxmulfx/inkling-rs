//! The attention of a decode step, over K and V rows in f16: a kv head's 3 query heads score its keys by chunks of 128,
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

    /// Of two sums of 32 lanes each, the lanes' halves `HALF` apart added: a lane with `up` keeps `other`'s half and
    /// sends `keep`'s, one without keeps `keep`'s and sends `other`'s, so that the two sums take a shuffle.
    fn fold<const HALF: u32>(keep: f32, other: f32, up: pred) {
        let (send, mine, got): (f32, f32, f32);
        selp.f32(send, keep, other, up);
        selp.f32(mine, other, keep, up);
        shfl.sync.bfly.b32(got, send, HALF, 31, 0xffffffff);
        add.rn.f32(keep, mine, got);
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

    /// The softmax partials of chunk `ctaid.z` of 128 keys, of kv head `ctaid.y` and its 3 query heads, by a block of 4
    /// warps, `[32][4]`. Key `i < count` is row `row0 + i` of the caches `k` and `v`, of `quads` runs of 8 halves each,
    /// at distance `dist + i` from the query. Head `h`'s score of it is `scale q[h] . k`, plus `bias[d][h]` where the
    /// distance `d` is under `extent`, less `sink[h]`. The partial of query head `j` of the kv head goes to `acc_j`, the
    /// chunk's `sum exp(s - m) v`, at row `(chunk0 + ctaid.z) * 8 + ctaid.y`; its most score `m` and sum `l = sum
    /// exp(s - m)` of each of the 3 heads go to the first 6 floats of the same row of `ml`, the 3 `m` first.
    ///
    /// Warp `tid.y` has keys `32 tid.y..` of the chunk, and lane `tid.x` dimensions `4 tid.x..` of each, so that a
    /// warp's loads of a row are one run of 256 bytes, all made at once. Shuffles fold the lanes' parts of the scores,
    /// each halving what a lane holds, until lane `l` has key `l`'s; the block's most scores, through shared memory,
    /// give each key its 3 weights; each lane sums its 4 dimensions of its warp's keys, and the block adds the 4 warps'
    /// sums out of shared memory. A key past the chunk's has scores -inf and values 0.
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
        // Each thread's warp's most scores, then its sums; each key's weights; each warp's sums of the values.
        let most: shared<[f32; 512], 16>;
        let sums: shared<[f32; 512], 16>;
        let weights: shared<[f32; 512], 16>;
        let (accs0, accs1, accs2): (shared<[f32; 512], 16>, shared<[f32; 512], 16>, shared<[f32; 512], 16>);
        let (lane, w, g, c, e, first, kb, key, row): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(w, tid.y);
        mov.u32(g, ctaid.y);
        mov.u32(c, ctaid.z);
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        shl.b32(first, c, 7);
        setp.ge.u32(past, first, count);
        if past {
            ret();
        }
        mad.lo.u32(kb, w, 32, first);
        // The lane's 4 dimensions of the 3 heads' queries.
        let qs: [f32; 12];
        for h in 0..3 {
            mad.lo.u32(e, g, 3, h as u32);
            mad.lo.u32(e, e, 32, lane);
            mad.wide.u32(at, e, 16, q);
            ld.global.nc.v4.f32((qs[4 * h], qs[4 * h + 1], qs[4 * h + 2], qs[4 * h + 3]), [at]);
        }
        // The rows of the warp's 32 keys, all loads at once: K and V, 4 halves each.
        let (kh, vh): ([f16; 128], [f16; 128]);
        for i in 0..32 {
            let (valid, at_v): (pred, u64);
            add.u32(key, kb, i as u32);
            setp.lt.u32(valid, key, count);
            add.u32(row, row0, key);
            mul.lo.u32(e, row, quads);
            mad.lo.u32(e, g, 16, e);
            mad.lo.u32(e, e, 2, lane);
            mad.wide.u32(at, e, 8, k);
            mad.wide.u32(at_v, e, 8, v);
            for j in 0..4 {
                mov.b16(kh[4 * i + j], 0);
                mov.b16(vh[4 * i + j], 0);
            }
            if valid {
                ld.global.nc.v4.b16((kh[4 * i], kh[4 * i + 1], kh[4 * i + 2], kh[4 * i + 3]), [at]);
                ld.global.nc.v4.b16((vh[4 * i], vh[4 * i + 1], vh[4 * i + 2], vh[4 * i + 3]), [at_v]);
            }
        }
        // The lanes' parts of each key's scores, folded as they come: key `j` in the order of `i` reversed in its
        // bits, so that lane `l` ends with the scores of key `l`.
        let ups: [pred; 5];
        for b in 0..5 {
            let bit: u32;
            and.b32(bit, lane, 16 >> b);
            setp.ne.u32(ups[b], bit, 0);
        }
        let (t, l0, l1, l2, l3, l4): ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]);
        for i in 0..32 {
            let j = (i % 2) * 16 + (i / 2 % 2) * 8 + (i / 4 % 2) * 4 + (i / 8 % 2) * 2 + i / 16;
            let kf: [f32; 4];
            for x in 0..4 {
                cvt.f32.f16(kf[x], kh[4 * j + x]);
            }
            for h in 0..3 {
                mul.rn.f32(t[h], qs[4 * h], kf[0]);
                for x in 1..4 {
                    fma.rn.f32(t[h], qs[4 * h + x], kf[x], t[h]);
                }
            }
            if i % 2 == 0 {
                for h in 0..3 {
                    mov.f32(l0[h], t[h]);
                }
            }
            if i % 2 == 1 {
                for h in 0..3 {
                    fold::<16>(l0[h], t[h], ups[0]);
                    mov.f32(t[h], l0[h]);
                }
            }
            if i % 4 == 1 {
                for h in 0..3 {
                    mov.f32(l1[h], t[h]);
                }
            }
            if i % 4 == 3 {
                for h in 0..3 {
                    fold::<8>(l1[h], t[h], ups[1]);
                    mov.f32(t[h], l1[h]);
                }
            }
            if i % 8 == 3 {
                for h in 0..3 {
                    mov.f32(l2[h], t[h]);
                }
            }
            if i % 8 == 7 {
                for h in 0..3 {
                    fold::<4>(l2[h], t[h], ups[2]);
                    mov.f32(t[h], l2[h]);
                }
            }
            if i % 16 == 7 {
                for h in 0..3 {
                    mov.f32(l3[h], t[h]);
                }
            }
            if i % 16 == 15 {
                for h in 0..3 {
                    fold::<2>(l3[h], t[h], ups[3]);
                    mov.f32(t[h], l3[h]);
                }
            }
            if i == 15 {
                for h in 0..3 {
                    mov.f32(l4[h], t[h]);
                }
            }
            if i == 31 {
                for h in 0..3 {
                    fold::<1>(l4[h], t[h], ups[4]);
                }
            }
        }
        // The lane's key: its scores, scaled, less the sinks, with the relative bias where it is near.
        let s: [f32; 3];
        let (valid, near): (pred, pred);
        add.u32(key, kb, lane);
        setp.lt.u32(valid, key, count);
        add.u32(e, dist, key);
        setp.lt.u32(near, e, extent);
        for h in 0..3 {
            let (sk, b): (f32, f32);
            mul.rn.f32(s[h], l4[h], scale);
            mad.lo.u32(row, g, 3, h as u32);
            mad.wide.u32(at, row, 4, sink);
            ld.global.nc.f32(sk, [at]);
            sub.rn.f32(s[h], s[h], sk);
            mad.lo.u32(row, e, 24, row);
            mad.wide.u32(at, row, 4, bias);
            mov.f32(b, 0.0);
            if near {
                ld.global.nc.f32(b, [at]);
            }
            add.rn.f32(s[h], s[h], b);
            selp.f32(s[h], s[h], f32::NEG_INFINITY, valid);
        }
        // The warp's most scores, then the block's.
        let (m, got): ([f32; 3], f32);
        for h in 0..3 {
            mov.f32(m[h], s[h]);
            for half in [16u32, 8, 4, 2, 1] {
                shfl.sync.bfly.b32(got, m[h], half, 31, 0xffffffff);
                max.f32(m[h], m[h], got);
            }
        }
        let (mine, base): (u32, u32);
        mad.lo.u32(mine, w, 32, lane);
        shl.b32(mine, mine, 4);
        mov.u32(base, most);
        add.u32(base, base, mine);
        st.shared.v4.f32([base], (m[0], m[1], m[2], m[2]));
        bar.sync(0);
        let size: u32;
        mov.u32(size, ntid.y);
        mov.u32(base, most);
        for x in 1..4 {
            let (has, o): (pred, [f32; 4]);
            setp.lt.u32(has, x as u32, size);
            if has {
                ld.shared.v4.f32((o[0], o[1], o[2], o[3]), [base + 512 * x as u32]);
                for h in 0..3 {
                    max.f32(m[h], m[h], o[h]);
                }
            }
        }
        // Each other warp's, of its lane 0; and the warp's own first.
        let o: [f32; 4];
        ld.shared.v4.f32((o[0], o[1], o[2], o[3]), [base]);
        for h in 0..3 {
            max.f32(m[h], m[h], o[h]);
        }
        let p: [f32; 4];
        mov.f32(p[3], 0.0);
        for h in 0..3 {
            let x: f32;
            sub.rn.f32(x, s[h], m[h]);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(p[h], x);
        }
        mov.u32(base, weights);
        add.u32(base, base, mine);
        st.shared.v4.f32([base], (p[0], p[1], p[2], p[3]));
        bar.sync(0);
        // The values, weighed: key `i` of the warp's at its lane's place.
        let (l, acc): ([f32; 3], [f32; 12]);
        for h in 0..3 {
            mov.f32(l[h], 0.0);
        }
        for x in 0..12 {
            mov.f32(acc[x], 0.0);
        }
        let ws: u32;
        mov.u32(ws, weights);
        shl.b32(e, w, 9);
        add.u32(ws, ws, e);
        for i in 0..32 {
            let (pw, vf): ([f32; 4], [f32; 4]);
            ld.shared.v4.f32((pw[0], pw[1], pw[2], pw[3]), [ws + 16 * i as u32]);
            for x in 0..4 {
                cvt.f32.f16(vf[x], vh[4 * i + x]);
            }
            for h in 0..3 {
                add.rn.f32(l[h], l[h], pw[h]);
                for x in 0..4 {
                    fma.rn.f32(acc[4 * h + x], pw[h], vf[x], acc[4 * h + x]);
                }
            }
        }
        for h in 0..3 {
            if h == 0 {
                mov.u32(base, accs0);
            }
            if h == 1 {
                mov.u32(base, accs1);
            }
            if h == 2 {
                mov.u32(base, accs2);
            }
            add.u32(base, base, mine);
            st.shared.v4.f32([base], (acc[4 * h], acc[4 * h + 1], acc[4 * h + 2], acc[4 * h + 3]));
        }
        mov.u32(base, sums);
        add.u32(base, base, mine);
        st.shared.v4.f32([base], (l[0], l[1], l[2], l[2]));
        bar.sync(0);
        // Dimension `32 tid.y + tid.x` of the block's sums.
        let (d, at_a, sum): (u32, [u32; 3], [f32; 3]);
        mad.lo.u32(d, w, 32, lane);
        mov.u32(at_a[0], accs0);
        mov.u32(at_a[1], accs1);
        mov.u32(at_a[2], accs2);
        for h in 0..3 {
            mad.lo.u32(at_a[h], d, 4, at_a[h]);
        }
        mov.u32(base, sums);
        for h in 0..3 {
            mov.f32(sum[h], 0.0);
            mov.f32(l[h], 0.0);
        }
        for x in 0..4 {
            let (has, a, o): (pred, f32, [f32; 4]);
            setp.lt.u32(has, x as u32, size);
            if has {
                ld.shared.v4.f32((o[0], o[1], o[2], o[3]), [base + 512 * x as u32]);
            }
            for h in 0..3 {
                mov.f32(a, 0.0);
                if has {
                    ld.shared.f32(a, [at_a[h] + 512 * x as u32]);
                    add.rn.f32(l[h], l[h], o[h]);
                }
                add.rn.f32(sum[h], sum[h], a);
            }
        }
        // Only the threads of the block's 128 dimensions write.
        setp.ge.u32(past, lane, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, w, 4);
        if past {
            ret();
        }
        let out: u32;
        add.u32(out, chunk0, c);
        mad.lo.u32(out, out, 8, g);
        mad.lo.u32(e, out, 128, d);
        mad.wide.u32(at, e, 4, acc_0);
        st.global.f32([at], sum[0]);
        mad.wide.u32(at, e, 4, acc_1);
        st.global.f32([at], sum[1]);
        mad.wide.u32(at, e, 4, acc_2);
        st.global.f32([at], sum[2]);
        setp.ge.u32(past, d, 6);
        if past {
            ret();
        }
        let (pick, which): (f32, pred);
        mov.f32(pick, l[2]);
        for h in 0..3 {
            setp.eq.u32(which, d, h as u32);
            if which {
                mov.f32(pick, m[h]);
            }
        }
        for h in 0..2 {
            setp.eq.u32(which, d, h as u32 + 3);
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
