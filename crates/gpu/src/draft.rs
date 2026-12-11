//! The drafter's kernels, DSpark's, as `ik_model::draft` has it in plain Rust: the mixes of the taps, the heads of a
//! row normed and rotated into the caches of the context, the attention of a block's rows over them, and the steps of
//! the head between the dense products that kernite-dense's `gemv` makes.
//!
//! The caches of a layer's keys and values are f16, `[cap][kv heads][128]`, the row of position `p` `p % cap`.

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

    /// The greatest `v` of the 32 lanes of the warp, into each lane's `v`.
    fn warp_max(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            max.f32(v, v, w);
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

    /// `e^v`, into `v`.
    fn exp(v: f32) {
        mul.rn.f32(v, v, 1.442_695);
        ex2.approx.f32(v, v);
    }

    /// `tanh(v)`, into `v`: `(1 - e) / (1 + e)` of `e = exp(-2 |v|)`, with the sign of `v`.
    fn tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        div.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// The sine and cosine of `a`, into `s` and `c`: `a` less the whole turns nearest it, in two parts of 2 pi, so
    /// that the angles of far positions keep their fraction of a turn.
    fn sincos(a: f32, s: f32, c: f32) {
        let (k, r): (f32, f32);
        mul.rn.f32(k, a, 0.159_154_94);
        cvt.rni.f32.f32(k, k);
        mul.rn.f32(k, k, -1.0);
        fma.rn.f32(r, k, 6.283_185_5, a);
        fma.rn.f32(r, k, -1.748_455_5e-7, r);
        sin.approx.f32(s, r);
        cos.approx.f32(c, r);
    }

    /// The mixes of the taps: of channel `i < n` of token `ctaid.y < tokens`, `sum_k weights[ctaid.z][k]
    /// taps[k][ctaid.y] [i]` over the `targets` taps in order, into `out[ctaid.z][ctaid.y][i]`. `taps` is
    /// `[targets][stride][n]`, of which the first `tokens` of each tap's run are taken, and `weights`
    /// `[nctaid.z][targets]`. A thread a channel.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn fuse(
        taps: *const f32,
        weights: *const f32,
        out: *mut f32,
        n: u32,
        tokens: u32,
        stride: u32,
        targets: u32,
    ) {
        let (block, size, t, i, z, k, e): (u32, u32, u32, u32, u32, u32, u32);
        let (m, a, x): (f32, f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(t, ctaid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        mov.f32(m, 0.0);
        mov.u32(k, 0);
        label(mixing);
        setp.ge.u32(past, k, targets);
        if past {
            bra(mixed);
        }
        mad.lo.u32(e, z, targets, k);
        mad.wide.u32(at, e, 4, weights);
        ld.global.nc.f32(a, [at]);
        mad.lo.u32(e, k, stride, t);
        mad.lo.u32(e, e, n, i);
        mad.wide.u32(at, e, 4, taps);
        ld.global.nc.f32(x, [at]);
        fma.rn.f32(m, a, x, m);
        add.u32(k, k, 1);
        bra(mixing);
        label(mixed);
        mad.lo.u32(e, z, tokens, t);
        mad.lo.u32(e, e, n, i);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], m);
    }

    /// The heads of a `kind` of token `ctaid.y < tokens`, of 128 floats each, `stride` floats on from the token
    /// before's in `x`, the queries', the keys' and the values' one after another: of `kind` 0 query `ctaid.x <
    /// qheads`, of 1 key `ctaid.x < kvheads` and of 2 value `ctaid.x < kvheads`, head `first + ctaid.x` of `x`. A query
    /// or a key is normed by its rms with `eps`, times `qn` or `kn`, and rotated by its position `pos + ctaid.y`: value
    /// `i` of its first half and value `i` of its second turned by the position times `inv[i]`. A query goes to `q`
    /// `[tokens][qheads][128]`, a key and a value to row `row0 + ctaid.y` of `kc` and `vc` `[.][kvheads][128]`, as f16:
    /// a ring's rows where it wraps take two launches. A block of 128 threads, a thread a value.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn rows(
        x: *const f32,
        qn: *const f32,
        kn: *const f32,
        inv: *const f32,
        q: *mut f32,
        kc: *mut u16,
        vc: *mut u16,
        stride: u32,
        tokens: u32,
        kind: u32,
        first: u32,
        qheads: u32,
        kvheads: u32,
        pos: u32,
        row0: u32,
        eps: f32,
    ) {
        let values: shared<[f32; 128]>;
        let sums: shared<[f32; 128]>;
        let (d, h, t, e, p, row, mine, base, partner, i): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (inside, past, low): (pred, pred, pred);
        let (v, sq, f, w, other, a, s, c, y): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
        let half: f16;
        let at: u64;
        mov.u32(d, tid.x);
        mov.u32(h, ctaid.x);
        mov.u32(t, ctaid.y);
        setp.lt.u32(inside, d, 128);
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        setp.gt.u32(past, kind, 2);
        if past {
            ret();
        }
        add.u32(p, pos, t);
        add.u32(row, row0, t);
        add.u32(i, first, h);
        mul.lo.u32(e, t, stride);
        mad.lo.u32(e, i, 128, e);
        add.u32(e, e, d);
        mad.wide.u32(at, e, 4, x);
        mov.f32(v, 0.0);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        // A value's head as it is.
        setp.lt.u32(past, kind, 2);
        if past {
            bra(normed);
        }
        setp.ge.u32(past, h, kvheads);
        if past {
            ret();
        }
        mad.lo.u32(e, row, kvheads, h);
        mad.lo.u32(e, e, 128, d);
        mad.wide.u32(at, e, 2, vc);
        cvt.rn.f16.f32(half, v);
        if inside {
            st.global.b16([at], half);
        }
        ret();
        label(normed);
        // Of a query's or a key's, the head's norm: each warp's sum of squares, then the 4 warps'.
        mul.rn.f32(sq, v, v);
        warp_sum(sq);
        mov.u32(base, sums);
        mad.lo.u32(mine, d, 4, base);
        if inside {
            st.shared.f32([mine], sq);
        }
        bar.sync(0);
        mov.f32(sq, 0.0);
        for j in 0..4 {
            ld.shared.f32(f, [base + 128 * j]);
            add.rn.f32(sq, sq, f);
        }
        mul.rn.f32(f, sq, 0.007_812_5);
        add.rn.f32(f, f, eps);
        sqrt.rn.f32(f, f);
        rcp.rn.f32(f, f);
        and.b32(i, d, 63);
        mov.f32(w, 0.0);
        setp.lt.u32(past, kind, 1);
        if past {
            bra(query_norm);
        }
        mad.wide.u32(at, d, 4, kn);
        if inside {
            ld.global.nc.f32(w, [at]);
        }
        bra(weighed);
        label(query_norm);
        mad.wide.u32(at, d, 4, qn);
        if inside {
            ld.global.nc.f32(w, [at]);
        }
        label(weighed);
        mul.rn.f32(y, v, f);
        mul.rn.f32(y, y, w);
        // Turned with the value of the other half.
        mov.u32(base, values);
        mad.lo.u32(mine, d, 4, base);
        if inside {
            st.shared.f32([mine], y);
        }
        bar.sync(0);
        // The other half's value: past the last barrier, a thread past the head's values ends.
        add.u32(partner, d, 64);
        and.b32(partner, partner, 127);
        setp.ge.u32(past, partner, 128);
        if past {
            ret();
        }
        setp.ge.u32(past, d, 128);
        if past {
            ret();
        }
        mad.lo.u32(mine, partner, 4, base);
        ld.shared.f32(other, [mine]);
        setp.ge.u32(past, i, 64);
        if past {
            ret();
        }
        mad.wide.u32(at, i, 4, inv);
        ld.global.nc.f32(a, [at]);
        cvt.rn.f32.u32(f, p);
        mul.rn.f32(a, a, f);
        sincos(a, s, c);
        setp.lt.u32(low, d, 64);
        mul.rn.f32(y, y, c);
        mul.rn.f32(other, other, s);
        if low {
            sub.rn.f32(y, y, other);
        }
        setp.ge.u32(past, d, 64);
        if past {
            add.rn.f32(y, y, other);
        }
        setp.lt.u32(past, kind, 1);
        if past {
            bra(query);
        }
        setp.ge.u32(past, h, kvheads);
        if past {
            ret();
        }
        mad.lo.u32(e, row, kvheads, h);
        mad.lo.u32(e, e, 128, d);
        mad.wide.u32(at, e, 2, kc);
        cvt.rn.f16.f32(half, y);
        if inside {
            st.global.b16([at], half);
        }
        ret();
        label(query);
        setp.ge.u32(past, h, qheads);
        if past {
            ret();
        }
        mad.lo.u32(e, t, qheads, h);
        mad.lo.u32(e, e, 128, d);
        mad.wide.u32(at, e, 4, q);
        if inside {
            st.global.f32([at], y);
        }
    }

    /// The softmax partials of the queries of `rows` rows over chunk `ctaid.y` of `per` keys, a multiple of 32, of kv
    /// head `ctaid.x`
    /// and its 3 query heads. Key `i < count` is row `row0 + i` of the caches `k` and `v` `[.][kvheads][128]`, f16,
    /// and query head `h` of row `r` is `q[r][h]`, `[rows][3 kvheads][128]`. Of each query, the chunk's `sum exp(s -
    /// m) v` of query head `3 ctaid.x + j` goes to `acc_j` at its place, chunk `chunk0 + ctaid.y`, in `[chunks]
    /// [kvheads][rows][128]`, and its most score `m` and `l = sum exp(s - m)` to `ms` and `ls` `[chunks][kvheads][rows]
    /// [3]`. A score is `scale q . k`. A ring's keys where it wraps take two launches.
    ///
    /// Warp `tid.y` has row `tid.y`, and lane `tid.x` dimensions `4 tid.x..` of each head: the warp takes the
    /// chunk's keys 32 at a time, all loads at once, which the other warps' loads find in L1. Shuffles fold the lanes'
    /// parts of the scores until lane `l` has key `l`'s, and the softmax of each head goes on as the keys come.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn attend(
        q: *const f32,
        k: *const u16,
        v: *const u16,
        acc_0: *mut f32,
        acc_1: *mut f32,
        acc_2: *mut f32,
        ms: *mut f32,
        ls: *mut f32,
        kvheads: u32,
        rows: u32,
        row0: u32,
        count: u32,
        per: u32,
        chunk0: u32,
        scale: f32,
    ) {
        let (lane, r, g, c, e, start, end, kb, key, row, qh): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(r, tid.y);
        mov.u32(g, ctaid.x);
        mov.u32(c, ctaid.y);
        setp.ge.u32(past, g, kvheads);
        if past {
            ret();
        }
        mul.lo.u32(start, c, per);
        setp.ge.u32(past, start, count);
        if past {
            ret();
        }
        add.u32(end, start, per);
        mul.lo.u32(qh, kvheads, 3);
        // The lane's 4 dimensions of the 3 heads' queries.
        let qs: [f32; 12];
        for h in 0..3 {
            mad.lo.u32(e, r, qh, h as u32);
            mad.lo.u32(e, g, 3, e);
            mad.lo.u32(e, e, 32, lane);
            mad.wide.u32(at, e, 16, q);
            ld.global.nc.v4.f32((qs[4 * h], qs[4 * h + 1], qs[4 * h + 2], qs[4 * h + 3]), [at]);
        }
        let ups: [pred; 5];
        for b in 0..5 {
            let bit: u32;
            and.b32(bit, lane, 16 >> b);
            setp.ne.u32(ups[b], bit, 0);
        }
        let (m, l, a): ([f32; 3], [f32; 3], [f32; 12]);
        for h in 0..3 {
            mov.f32(m[h], f32::NEG_INFINITY);
            mov.f32(l[h], 0.0);
        }
        for x in 0..12 {
            mov.f32(a[x], 0.0);
        }
        mov.u32(kb, start);
        label(keys);
        setp.ge.u32(past, kb, end);
        if past {
            bra(done);
        }
        setp.ge.u32(past, kb, count);
        if past {
            bra(done);
        }
        // Of fewer keys than 2^30, as a cache has.
        setp.ge.u32(past, kb, 0x4000_0000);
        if past {
            bra(done);
        }
        // The rows of the 32 keys, all loads at once: K and V, 4 halves each.
        let (kh, vh): ([f16; 128], [f16; 128]);
        for i in 0..32 {
            let (valid, at_v): (pred, u64);
            add.u32(key, kb, i as u32);
            setp.lt.u32(valid, key, count);
            add.u32(row, row0, key);
            mad.lo.u32(e, row, kvheads, g);
            mad.lo.u32(e, e, 32, lane);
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
        // The lane's key's scores, and the softmax so far of each head rescaled to the new most.
        let (valid, s, p, most, alpha, sum): (pred, [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]);
        add.u32(key, kb, lane);
        setp.lt.u32(valid, key, count);
        for h in 0..3 {
            mul.rn.f32(s[h], l4[h], scale);
            selp.f32(s[h], s[h], f32::NEG_INFINITY, valid);
            mov.f32(most[h], s[h]);
            warp_max(most[h]);
            max.f32(most[h], most[h], m[h]);
            sub.rn.f32(alpha[h], m[h], most[h]);
            exp(alpha[h]);
            sub.rn.f32(p[h], s[h], most[h]);
            exp(p[h]);
            mov.f32(sum[h], p[h]);
            warp_sum(sum[h]);
            fma.rn.f32(l[h], l[h], alpha[h], sum[h]);
            mov.f32(m[h], most[h]);
            for x in 0..4 {
                mul.rn.f32(a[4 * h + x], a[4 * h + x], alpha[h]);
            }
        }
        // Each key's weights from its lane, times its values.
        for j in 0..32 {
            let (w, vf): ([f32; 3], [f32; 4]);
            for h in 0..3 {
                shfl.sync.idx.b32(w[h], p[h], j as u32, 31, 0xffffffff);
            }
            for x in 0..4 {
                cvt.f32.f16(vf[x], vh[4 * j + x]);
            }
            for h in 0..3 {
                for x in 0..4 {
                    fma.rn.f32(a[4 * h + x], w[h], vf[x], a[4 * h + x]);
                }
            }
        }
        add.u32(kb, kb, 32);
        bra(keys);
        label(done);
        // The block's rows and lanes write: each lane its dimensions of each head, and lane `h` of the 3 heads the
        // head's most score and sum.
        setp.ge.u32(past, lane, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        add.u32(c, c, chunk0);
        mad.lo.u32(c, c, kvheads, g);
        mad.lo.u32(c, c, rows, r);
        mad.lo.u32(e, c, 32, lane);
        mad.wide.u32(at, e, 16, acc_0);
        st.global.v4.f32([at], (a[0], a[1], a[2], a[3]));
        mad.wide.u32(at, e, 16, acc_1);
        st.global.v4.f32([at], (a[4], a[5], a[6], a[7]));
        mad.wide.u32(at, e, 16, acc_2);
        st.global.v4.f32([at], (a[8], a[9], a[10], a[11]));
        let (which, pick_m, pick_l): (pred, f32, f32);
        mov.f32(pick_m, m[0]);
        mov.f32(pick_l, l[0]);
        for h in 1..3 {
            setp.eq.u32(which, lane, h as u32);
            selp.f32(pick_m, m[h], pick_m, which);
            selp.f32(pick_l, l[h], pick_l, which);
        }
        setp.ge.u32(past, lane, 3);
        if past {
            ret();
        }
        mad.lo.u32(e, c, 3, lane);
        mad.wide.u32(at, e, 4, ms);
        st.global.f32([at], pick_m);
        mad.wide.u32(at, e, 4, ls);
        st.global.f32([at], pick_l);
    }

    /// The attention of query head `3 ctaid.x + ctaid.z`, of kv head `ctaid.x < kvheads`, of row `ctaid.y < rows`:
    /// the partials of its `chunks`, as `attend` writes them, merged, into `out[ctaid.y][3 ctaid.x + ctaid.z][128]`
    /// `[rows][3 kvheads][128]`. A block of 128 threads, a thread a dimension.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn merge(
        acc_0: *const f32,
        acc_1: *const f32,
        acc_2: *const f32,
        ms: *const f32,
        ls: *const f32,
        out: *mut f32,
        kvheads: u32,
        rows: u32,
        chunks: u32,
    ) {
        let (d, g, r, j, c, e, f): (u32, u32, u32, u32, u32, u32, u32);
        let (most, sum, o, mc, lc, x, w): (f32, f32, f32, f32, f32, f32, f32);
        let (past, is_0, is_1, is_2): (pred, pred, pred, pred);
        let (at, at_1, at_2): (u64, u64, u64);
        mov.u32(d, tid.x);
        mov.u32(g, ctaid.x);
        mov.u32(r, ctaid.y);
        mov.u32(j, ctaid.z);
        setp.eq.u32(is_0, j, 0);
        setp.eq.u32(is_1, j, 1);
        setp.eq.u32(is_2, j, 2);
        setp.ge.u32(past, d, 128);
        if past {
            ret();
        }
        setp.ge.u32(past, g, kvheads);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        mov.f32(most, f32::NEG_INFINITY);
        mov.u32(c, 0);
        label(scan);
        setp.ge.u32(past, c, chunks);
        if past {
            bra(scanned);
        }
        mad.lo.u32(e, c, kvheads, g);
        mad.lo.u32(e, e, rows, r);
        mad.lo.u32(e, e, 3, j);
        mad.wide.u32(at, e, 4, ms);
        ld.global.nc.f32(mc, [at]);
        max.f32(most, most, mc);
        add.u32(c, c, 1);
        bra(scan);
        label(scanned);
        mov.f32(sum, 0.0);
        mov.f32(o, 0.0);
        mov.u32(c, 0);
        label(sums);
        setp.ge.u32(past, c, chunks);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, c, kvheads, g);
        mad.lo.u32(e, e, rows, r);
        mad.lo.u32(e, e, 3, j);
        mad.wide.u32(at, e, 4, ms);
        ld.global.nc.f32(mc, [at]);
        mad.wide.u32(at, e, 4, ls);
        ld.global.nc.f32(lc, [at]);
        sub.rn.f32(w, mc, most);
        exp(w);
        fma.rn.f32(sum, lc, w, sum);
        mad.lo.u32(f, c, kvheads, g);
        mad.lo.u32(f, f, rows, r);
        mad.lo.u32(f, f, 128, d);
        mad.wide.u32(at, f, 4, acc_0);
        mad.wide.u32(at_1, f, 4, acc_1);
        mad.wide.u32(at_2, f, 4, acc_2);
        mov.f32(x, 0.0);
        if is_0 {
            ld.global.nc.f32(x, [at]);
        }
        if is_1 {
            ld.global.nc.f32(x, [at_1]);
        }
        if is_2 {
            ld.global.nc.f32(x, [at_2]);
        }
        fma.rn.f32(o, x, w, o);
        add.u32(c, c, 1);
        bra(sums);
        label(summed);
        div.rn.f32(o, o, sum);
        mad.lo.u32(e, r, kvheads, g);
        mad.lo.u32(e, e, 3, j);
        mad.lo.u32(e, e, 128, d);
        mad.wide.u32(at, e, 4, out);
        st.global.f32([at], o);
    }

    /// `x[i] += y[i]` of each `i < count`. A thread a float.
    pub extern "ptx-kernel" fn add(x: *mut f32, y: *const f32, count: u32) {
        let (block, size, t, i): (u32, u32, u32, u32);
        let (a, b): (f32, f32);
        let past: pred;
        let (at, at_y): (u64, u64);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        mad.wide.u32(at, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        ld.global.f32(a, [at]);
        ld.global.nc.f32(b, [at_y]);
        add.rn.f32(a, a, b);
        st.global.f32([at], a);
    }

    /// The SwiGLU of each of `tokens` (along y): of `i < ff`, `g sigmoid(g) u` of the token's gate `g`, float `i` of
    /// its row of `gu` `[tokens][2 ff]`, and up `u`, float `ff + i`, into `act[ctaid.y][i]` `[tokens][ff]`. A thread a
    /// float.
    pub extern "ptx-kernel" fn swiglu(gu: *const f32, act: *mut f32, ff: u32, tokens: u32) {
        let (block, size, t, i, e): (u32, u32, u32, u32, u32);
        let (g, u, s, one): (f32, f32, f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(t, ctaid.y);
        setp.ge.u32(past, i, ff);
        if past {
            ret();
        }
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        mul.lo.u32(e, t, ff);
        shl.b32(e, e, 1);
        add.u32(e, e, i);
        mad.wide.u32(at, e, 4, gu);
        ld.global.nc.f32(g, [at]);
        add.u32(e, e, ff);
        mad.wide.u32(at, e, 4, gu);
        ld.global.nc.f32(u, [at]);
        // 1 / (1 + e^-g).
        mul.rn.f32(s, g, -1.0);
        exp(s);
        mov.f32(one, 1.0);
        add.rn.f32(s, s, one);
        div.rn.f32(s, one, s);
        mul.rn.f32(s, g, s);
        mul.rn.f32(s, s, u);
        mad.lo.u32(e, t, ff, i);
        mad.wide.u32(at, e, 4, act);
        st.global.f32([at], s);
    }

    /// The input of the head's recurrence for guess `guess`, `[4][n]`, part `ctaid.y` of it: the state, `state`
    /// `[rank]`, `rank = 2 half`; the row of `w1`, BF16 `[vocab][rank]` as `half` words a row, of the token before,
    /// `picks[guess - 1]`, which a token past `vocab` leaves as it was; the guess's row of the block's states,
    /// `states[guess]` `[.][n]`; and the mix, `mix` `[n]`. A part of `rank` floats is 0 past them, which the
    /// recurrence's weights are too. A thread a float.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn markov_in(
        state: *const f32,
        w1: *const u32,
        picks: *const u32,
        states: *const f32,
        mix: *const f32,
        input: *mut f32,
        guess: u32,
        vocab: u32,
        half: u32,
        n: u32,
    ) {
        let (block, size, t, i, e, part, before, rank, word, bits, w): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        );
        let (x, past, has): (f32, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(part, ctaid.y);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.gt.u32(past, part, 3);
        if past {
            ret();
        }
        mov.f32(x, 0.0);
        shl.b32(rank, half, 1);
        setp.lt.u32(has, i, rank);
        setp.gt.u32(past, part, 0);
        if past {
            bra(token);
        }
        mad.wide.u32(at, i, 4, state);
        if has {
            ld.global.f32(x, [at]);
        }
        bra(put);
        label(token);
        setp.gt.u32(past, part, 1);
        if past {
            bra(row);
        }
        setp.ge.u32(past, i, rank);
        if past {
            bra(put);
        }
        setp.eq.u32(past, guess, 0);
        if past {
            ret();
        }
        sub.u32(e, guess, 1);
        mad.wide.u32(at, e, 4, picks);
        ld.global.u32(before, [at]);
        setp.ge.u32(past, before, vocab);
        if past {
            ret();
        }
        shr.u32(w, i, 1);
        setp.ge.u32(past, w, half);
        if past {
            bra(put);
        }
        mad.lo.u32(e, before, half, w);
        mad.wide.u32(at, e, 4, w1);
        ld.global.nc.u32(word, [at]);
        let (odd, lo, hi): (u32, f32, f32);
        and.b32(odd, i, 1);
        setp.ne.u32(has, odd, 0);
        shl.b32(bits, word, 16);
        mov.b32(lo, bits);
        and.b32(bits, word, 0xffff_0000);
        mov.b32(hi, bits);
        selp.f32(x, hi, lo, has);
        bra(put);
        label(row);
        setp.gt.u32(past, part, 2);
        if past {
            bra(mixed);
        }
        mad.lo.u32(e, guess, n, i);
        mad.wide.u32(at, e, 4, states);
        ld.global.f32(x, [at]);
        bra(put);
        label(mixed);
        mad.wide.u32(at, i, 4, mix);
        ld.global.f32(x, [at]);
        label(put);
        mad.lo.u32(e, part, n, i);
        mad.wide.u32(at, e, 4, input);
        st.global.f32([at], x);
    }

    /// The recurrence of the head, of `raw` `[3 rank]` and its bias `b`: of `j < rank`, the state `state[j]` to `gate
    /// state + (1 - gate) tanh(raw[rank + j] + b)`, `gate` the sigmoid of `raw[j] + b`, and `latent[j]`, `tanh(raw[2
    /// rank + j] + b)`. A thread a channel.
    pub extern "ptx-kernel" fn markov(raw: *const f32, b: *const f32, state: *mut f32, latent: *mut f32, rank: u32) {
        let (block, size, t, j, e): (u32, u32, u32, u32, u32);
        let (x, y, gate, c, s, one): (f32, f32, f32, f32, f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(j, block, size, t);
        setp.ge.u32(past, j, rank);
        if past {
            ret();
        }
        mov.f32(one, 1.0);
        for part in 0..3 {
            mad.lo.u32(e, rank, part as u32, j);
            mad.wide.u32(at, e, 4, raw);
            ld.global.f32(x, [at]);
            mad.wide.u32(at, e, 4, b);
            ld.global.nc.f32(y, [at]);
            add.rn.f32(x, x, y);
            if part == 0 {
                mul.rn.f32(gate, x, -1.0);
                exp(gate);
                add.rn.f32(gate, gate, one);
                div.rn.f32(gate, one, gate);
            }
            if part == 1 {
                tanh(x);
                mov.f32(c, x);
            }
            if part == 2 {
                tanh(x);
                mad.wide.u32(at, j, 4, latent);
                st.global.f32([at], x);
            }
        }
        mad.wide.u32(at, j, 4, state);
        ld.global.f32(s, [at]);
        sub.rn.f32(y, one, gate);
        mul.rn.f32(y, y, c);
        fma.rn.f32(s, gate, s, y);
        st.global.f32([at], s);
    }

    /// The input of the vocabulary's head of guess `guess`: of `i < n`, `states[guess][i] + out[i] + b[i]`, into
    /// `hidden`. A thread a channel.
    pub extern "ptx-kernel" fn hidden(
        states: *const f32,
        out: *const f32,
        b: *const f32,
        hidden: *mut f32,
        guess: u32,
        n: u32,
    ) {
        let (block, size, t, i, e): (u32, u32, u32, u32, u32);
        let (x, y): (f32, f32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mad.lo.u32(e, guess, n, i);
        mad.wide.u32(at, e, 4, states);
        ld.global.f32(x, [at]);
        mad.wide.u32(at, i, 4, out);
        ld.global.f32(y, [at]);
        add.rn.f32(x, x, y);
        mad.wide.u32(at, i, 4, b);
        ld.global.nc.f32(y, [at]);
        add.rn.f32(x, x, y);
        mad.wide.u32(at, i, 4, hidden);
        st.global.f32([at], x);
    }

    /// The logits of `count` tokens of the vocabulary head: of `r < count`, the dot product of row `tokens[r]` of `w`,
    /// `quads` runs of 8 BF16 values a row as words, two values each, the first in the low half, and `x`, `quads` runs
    /// of 8 floats, into `y[r]`; of a token not below `rows`, minus infinity. A warp a token, `ctaid.x ntid.y + tid.y`:
    /// lane `tid.x` sums its runs, the `tid.x`th and every 32nd after, 4 at once, which the lanes add up by shuffles,
    /// and the first lane writes the sum. Blocks of `[32, .]` threads. Where `sure[0]`, how sure the drafter is of the
    /// guesses before, as [`sure`] keeps it, is below `least`, it writes nothing: none of these logits is wanted. Nor
    /// does it write `y[r]` of a token below the rows where `r / 16` is below `tiles` and `keep[r / 16]` is 0, of a
    /// tile that a screen has ruled out, whose logits the screen has written.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn head(
        w: *const u32,
        tokens: *const u32,
        x: *const f32,
        y: *mut f32,
        sure: *const f32,
        least: f32,
        count: u32,
        rows: u32,
        quads: u32,
        keep: *const u32,
        tiles: u32,
    ) {
        let (lane, r, token, q, e, run): (u32, u32, u32, u32, u32, u32);
        let (past, out, stop, left): (pred, pred, pred, pred);
        let has: [pred; 4];
        let sums: [f32; 4];
        let (at, at_x, at_sure): (u64, u64, u64);
        let so_far: f32;
        mov.u32(lane, tid.x);
        mov.u32(r, ctaid.x);
        mov.u32(e, ntid.y);
        mov.u32(q, tid.y);
        mad.lo.u32(r, r, e, q);
        setp.lt.u32(left, lane, 0);
        for j in 0..4 {
            mov.f32(sums[j], 0.0);
        }
        // A warp of logits none wants sums none, nor writes them; nor does a warp past the tokens, or of a token past
        // the rows, sum any.
        setp.ge.u32(out, r, count);
        mov.u32(e, 0);
        mad.wide.u32(at_sure, e, 4, sure);
        ld.global.nc.f32(so_far, [at_sure]);
        setp.lt.f32(stop, so_far, least);
        if stop {
            bra(summed);
        }
        if out {
            bra(summed);
        }
        mad.wide.u32(at, r, 4, tokens);
        ld.global.nc.u32(token, [at]);
        setp.ge.u32(out, token, rows);
        if out {
            bra(summed);
        }
        let (tile, kept): (u32, u32);
        mov.u32(kept, 1);
        shr.u32(tile, r, 4);
        setp.ge.u32(past, tile, tiles);
        if past {
            bra(marked);
        }
        mad.wide.u32(at, tile, 4, keep);
        ld.global.nc.u32(kept, [at]);
        label(marked);
        setp.eq.u32(left, kept, 0);
        if left {
            bra(summed);
        }
        mov.u32(q, lane);
        label(top);
        setp.ge.u32(past, q, quads);
        if past {
            bra(summed);
        }
        let wv: [u32; 16];
        let xv: [f32; 32];
        for j in 0..4 {
            add.u32(e, q, 32 * j as u32);
            setp.lt.u32(has[j], e, quads);
            mad.lo.u32(run, token, quads, e);
            mad.wide.u32(at, run, 16, w);
            mad.wide.u32(at_x, e, 32, x);
            for i in 0..4 {
                mov.u32(wv[4 * j + i], 0);
            }
            for i in 0..8 {
                mov.f32(xv[8 * j + i], 0.0);
            }
            if has[j] {
                ld.global.nc.v4.u32((wv[4 * j], wv[4 * j + 1], wv[4 * j + 2], wv[4 * j + 3]), [at]);
                ld.global.nc.v4.f32((xv[8 * j], xv[8 * j + 1], xv[8 * j + 2], xv[8 * j + 3]), [at_x]);
                ld.global.nc.v4.f32((xv[8 * j + 4], xv[8 * j + 5], xv[8 * j + 6], xv[8 * j + 7]), [at_x + 16]);
            }
        }
        for j in 0..4 {
            for i in 0..4 {
                let (lo, hi): (f32, f32);
                let b: u32;
                shl.b32(b, wv[4 * j + i], 16);
                mov.b32(lo, b);
                and.b32(b, wv[4 * j + i], 0xffff0000);
                mov.b32(hi, b);
                fma.rn.f32(sums[j], lo, xv[8 * j + 2 * i], sums[j]);
                fma.rn.f32(sums[j], hi, xv[8 * j + 2 * i + 1], sums[j]);
            }
        }
        add.u32(q, q, 128);
        bra(top);
        label(summed);
        let (sum, got): (f32, f32);
        add.rn.f32(sum, sums[0], sums[1]);
        add.rn.f32(got, sums[2], sums[3]);
        add.rn.f32(sum, sum, got);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, sum, half, 31, 0xffffffff);
            add.rn.f32(sum, sum, got);
        }
        setp.ge.u32(past, lane, 1);
        if past {
            ret();
        }
        setp.ge.u32(past, r, count);
        if past {
            ret();
        }
        if stop {
            ret();
        }
        if out {
            mov.f32(sum, f32::NEG_INFINITY);
        }
        if left {
            ret();
        }
        mad.wide.u32(at, r, 4, y);
        st.global.f32([at], sum);
    }

    /// How sure the drafter is of guess `at`: of `picks[at]`, the index of the greatest of the `n` logits of `x`, its
    /// probability, `1 / Σ exp(x[i] - x[picks[at]])`, into `sure[at]`; of an index not below `n`, 0. `x` has `quads`
    /// runs of 4, which hold the `n`. A block of whole warps, 1024 threads at most, of which thread `tid.x` sums its
    /// runs, the `tid.x`th and every `ntid.x`th after; then the lanes add theirs up by shuffles, and the first thread
    /// the warps', which it reads from shared memory. Into `so_far[0]` it writes the product of how sure the drafter
    /// is of the guesses up to this one: of guess 1, this one's; of another, what `so_far[0]` holds times this one's.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn sure(
        x: *const f32,
        picks: *const u32,
        sure: *mut f32,
        so_far: *mut f32,
        quads: u32,
        n: u32,
        at: u32,
    ) {
        let sums: shared<[f32; 1024]>;
        let (t, size, q, i, best, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (past, take): (pred, pred);
        let (top, sum, other): (f32, f32, f32);
        let (at_pick, at_top, at_x): (u64, u64, u64);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mad.wide.u32(at_pick, at, 4, picks);
        ld.global.nc.u32(best, [at_pick]);
        mov.f32(top, f32::INFINITY);
        setp.ge.u32(past, best, n);
        if past {
            bra(topped);
        }
        mad.wide.u32(at_top, best, 4, x);
        ld.global.nc.f32(top, [at_top]);
        label(topped);
        mov.f32(sum, 0.0);
        mov.u32(q, t);
        label(summing);
        setp.ge.u32(past, q, quads);
        if past {
            bra(summed);
        }
        let vs: [f32; 4];
        mad.wide.u32(at_x, q, 16, x);
        ld.global.nc.v4.f32((vs[0], vs[1], vs[2], vs[3]), [at_x]);
        for j in 0..4 {
            // Of a float past the `n`, none.
            mad.lo.u32(i, q, 4, j as u32);
            setp.lt.u32(take, i, n);
            sub.rn.f32(vs[j], vs[j], top);
            exp(vs[j]);
            if take {
                add.rn.f32(sum, sum, vs[j]);
            }
        }
        add.u32(q, q, size);
        bra(summing);
        label(summed);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, sum, half, 31, 0xffffffff);
            add.rn.f32(sum, sum, other);
        }
        mov.u32(base, sums);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], sum);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        for warp in 1..32u32 {
            let has: pred;
            setp.lt.u32(has, 32 * warp, size);
            if has {
                ld.shared.f32(other, [base + 128 * warp]);
                add.rn.f32(sum, sum, other);
            }
        }
        // Of an index past the logits, 0.
        let at_sure: u64;
        mov.f32(other, 1.0);
        div.rn.f32(sum, other, sum);
        setp.ge.u32(past, best, n);
        if past {
            mov.f32(sum, 0.0);
        }
        mad.wide.u32(at_sure, at, 4, sure);
        st.global.f32([at_sure], sum);
        let (before, zero): (f32, u32);
        let at_so_far: u64;
        mov.u32(zero, 0);
        mad.wide.u32(at_so_far, zero, 4, so_far);
        mov.f32(before, 1.0);
        setp.ge.u32(past, at, 2);
        if past {
            ld.global.f32(before, [at_so_far]);
        }
        mul.rn.f32(sum, before, sum);
        st.global.f32([at_so_far], sum);
    }

    /// The token of a guess, `picks[at]`, an index of the `count` of `tokens`: the token there, which an index not
    /// below `count` leaves as it is. A thread.
    pub extern "ptx-kernel" fn pick(tokens: *const u32, picks: *mut u32, count: u32, at: u32) {
        let (t, i, token): (u32, u32, u32);
        let past: pred;
        let a: u64;
        mov.u32(t, tid.x);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mov.u32(t, ctaid.x);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(a, at, 4, picks);
        ld.global.u32(i, [a]);
        setp.ge.u32(past, i, count);
        if past {
            ret();
        }
        let b: u64;
        mad.wide.u32(b, i, 4, tokens);
        ld.global.nc.u32(token, [b]);
        st.global.u32([a], token);
    }
}
