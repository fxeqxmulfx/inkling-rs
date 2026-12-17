//! The attention of a decode step, over K and V rows in f16: a kv head's 3 query heads score its keys by chunks of 128,
//! each chunk's softmax partial goes to memory, and a second kernel merges the chunks of each head.
//!
//! The caches hold a position's row before the rows of the positions before it, so that a token's keys are at rows
//! `row..` and distances `0..` from it, both growing, up to the ring's end, where its window wraps, and the rest at
//! rows `0..`. One launch takes tokens each alone, which share the keys of the rows they read.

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

    /// The softmax partials of `tokens` tokens each alone, at positions `pos` on, of the caches `k` and `v` of `cap`
    /// rows, a multiple of 128, of `quads` runs of 8 halves each: of token `ctaid.x`, of chunk `ctaid.z` of 128 rows,
    /// of kv head `ctaid.y` and its 3 query heads, by a block of 8 warps, `[32][8]`. A token at `p` has `min(p + 1,
    /// window)` keys, `window` not over `cap`, at distances `0..` from it, at rows `cap - 1 - p % cap` on, round the
    /// ring's end. Chunk `ctaid.z` is of rows `(base + 128 ctaid.z) % cap..`, which no chunk has past the ring's end.
    /// Head `h`'s score of a key at distance `d` is `scale q[h] . k`, plus `bias[d][h]` where `d` is under `extent`,
    /// less `sink[h]`; a token's `q` is `24 128` floats on in `q`, its bias `24 extent` in `bias`, and its sinks
    /// `sinks` in `sink`. The partial of query head `j` of the kv head goes to `acc_j`, the chunk's `sum exp(s - m) v`,
    /// at row `(rows token + shift + ctaid.z) 8 + ctaid.y`; its most score `m` and sum `l = sum exp(s - m)` of each of
    /// the 3 heads go to the first 6 floats of the same row of `ml`, the 3 `m` first. A chunk of no keys of its token
    /// has `m` -inf and `l` 0, which `reduce` skips.
    ///
    /// Warp `tid.y` has rows `16 tid.y..` of the chunk, and lane `tid.x` dimensions `4 tid.x..` of each, so that a
    /// warp's loads of a row are one run of 256 bytes, all made at once: a warp of any key of the token loads each of
    /// its rows, of a key or not, and a row of none has scores -inf and values 0. A warp that loaded rows past a key's
    /// under a predicate, of chunks by distance, took the time of its loads one after another, as ptxas packed each's
    /// halves at once: of a window of 1024 keys that the ring's end parts, 10.6 us a visit, where these take 8.5, in 9
    /// chunks of the ring's. Shuffles fold the lanes' parts of the scores, each halving what a lane holds, until lanes
    /// `l` and `l ^ 1` have key `l / 2`'s, which they add; the block's most scores, through shared memory, give each
    /// key its 3 weights; each lane sums its 4 dimensions of its warp's keys, and the block adds the 8 warps' sums out
    /// of shared memory. Of 16 keys a warp, a block's 8 warps keep their keys in fewer registers, and one block of a
    /// token's chunk has twice as many warps hiding the loads' latency. The tokens' blocks of a chunk run together, so
    /// that the rows that one reads the others read from L2.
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
        pos: u32,
        cap: u32,
        window: u32,
        extent: u32,
        shift: u32,
        base: u32,
        scale: f32,
        tokens: u32,
        sinks: u32,
        rows: u32,
    ) {
        // Each thread's warp's most scores, then its sums; each key's weights; each warp's sums of the values.
        let most: shared<[f32; 1024], 16>;
        let sums: shared<[f32; 1024], 16>;
        let weights: shared<[f32; 1024], 16>;
        let (accs0, accs1, accs2): (shared<[f32; 1024], 16>, shared<[f32; 1024], 16>, shared<[f32; 1024], 16>);
        let (lane, w, g, c, e, first, kb, row, token, p, mm, room, total, own, out): (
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
            u32,
            u32,
            u32,
            u32,
        );
        let past: pred;
        let at: u64;
        mov.u32(lane, tid.x);
        mov.u32(w, tid.y);
        mov.u32(g, ctaid.y);
        mov.u32(c, ctaid.z);
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        setp.gt.u32(past, window, cap);
        if past {
            ret();
        }
        // The block's row of the partials.
        add.u32(out, shift, c);
        setp.ge.u32(past, out, rows);
        if past {
            ret();
        }
        mad.lo.u32(out, token, rows, out);
        mad.lo.u32(out, out, 8, g);
        let g3: u32;
        mul.lo.u32(g3, g, 3);
        // The token's position `p`, the rows from its own to the ring's end, `room`, its keys, `total`, and those of
        // them in that room, `own`.
        add.u32(p, pos, token);
        rem.u32(mm, p, cap);
        setp.ge.u32(past, mm, cap);
        if past {
            ret();
        }
        add.u32(room, mm, 1);
        add.u32(total, p, 1);
        min.u32(total, total, window);
        setp.gt.u32(past, total, window);
        if past {
            ret();
        }
        min.u32(own, total, room);
        setp.gt.u32(past, own, room);
        if past {
            ret();
        }
        setp.gt.u32(past, own, total);
        if past {
            ret();
        }
        // The lane's 4 dimensions of the 3 heads' queries.
        let qs: [f32; 12];
        for h in 0..3 {
            mad.lo.u32(e, token, 8, g);
            mad.lo.u32(e, e, 3, h as u32);
            mad.lo.u32(e, e, 32, lane);
            mad.wide.u32(at, e, 16, q);
            ld.global.nc.v4.f32((qs[4 * h], qs[4 * h + 1], qs[4 * h + 2], qs[4 * h + 3]), [at]);
        }
        // Of the chunk of rows `(base + 128 ctaid.z) % cap..`: a row `r` holds the key at distance `r - top`, from the
        // token's row `top` on, and `r + room` below it. A chunk of no key of the token has none.
        let (top, d1, d2): (u32, u32, u32);
        let (lower, higher): (pred, pred);
        sub.u32(top, cap, 1);
        sub.u32(top, top, mm);
        setp.ge.u32(past, base, cap);
        if past {
            ret();
        }
        mad.lo.u32(e, c, 128, base);
        rem.u32(first, e, cap);
        setp.ge.u32(past, first, cap);
        if past {
            ret();
        }
        sub.u32(e, total, own);
        setp.lt.u32(past, first, e);
        if past {
            bra(some);
        }
        add.u32(e, top, own);
        setp.ge.u32(past, first, e);
        if past {
            bra(empty);
        }
        add.u32(e, first, 128);
        setp.le.u32(past, e, top);
        if past {
            bra(empty);
        }
        label(some);
        // The warp's 16 rows, `kb..`, all loads at once, K and V, 4 halves each, of a warp whose rows are in the ring;
        // a row of no key of the token has V 0, so that what a row holds outside the window adds nothing, and its
        // scores -inf. Then of the lane's key, `kb + lane / 2`, whether it is one, and the biases of `kb + lane`.
        let (kh, vh): ([f16; 64], [f16; 64]);
        let (valid, near): (pred, pred);
        let bs: [f32; 3];
        for h in 0..3 {
            mov.f32(bs[h], 0.0);
        }
        mad.lo.u32(kb, w, 16, first);
        add.u32(e, kb, 16);
        setp.gt.u32(past, e, cap);
        if past {
            bra(no_rows);
        }
        // A warp of no key of the token loads none.
        sub.u32(e, total, own);
        setp.lt.u32(past, kb, e);
        if past {
            bra(rows_some);
        }
        add.u32(e, top, own);
        setp.ge.u32(past, kb, e);
        if past {
            bra(no_rows);
        }
        add.u32(e, kb, 16);
        setp.le.u32(past, e, top);
        if past {
            bra(no_rows);
        }
        label(rows_some);
        for x in 0..32 {
            // K's in the order that the scores take them, then V's.
            let (y, v_) = (x % 16, x / 16);
            let i = v_ * y + (1 - v_) * ((y % 2) * 8 + (y / 2 % 2) * 4 + (y / 4 % 2) * 2 + y / 8);
            add.u32(row, kb, i as u32);
            mul.lo.u32(e, row, quads);
            mad.lo.u32(e, g, 16, e);
            mad.lo.u32(e, e, 2, lane);
            if x < 16 {
                mad.wide.u32(at, e, 8, k);
                ld.global.nc.v4.b16((kh[4 * i], kh[4 * i + 1], kh[4 * i + 2], kh[4 * i + 3]), [at]);
            } else {
                mad.wide.u32(at, e, 8, v);
                ld.global.nc.v4.b16((vh[4 * i], vh[4 * i + 1], vh[4 * i + 2], vh[4 * i + 3]), [at]);
            }
        }
        // A row `r` holds a key of the token where `top <= r < top + total`, or `r + room < total` below it.
        let (end, fine): (u32, pred);
        add.u32(end, top, total);
        for i in 0..16 {
            add.u32(row, kb, i as u32);
            setp.ge.u32(lower, row, top);
            setp.lt.and.u32(lower, row, end, lower);
            add.u32(d2, row, room);
            setp.lt.u32(higher, d2, total);
            or.pred(fine, lower, higher);
            for j in 0..4 {
                if !fine {
                    mov.b16(vh[4 * i + j], 0);
                }
            }
        }
        let twice: u32;
        mad.lo.u32(twice, kb, 2, lane);
        mul.lo.u32(e, top, 2);
        setp.ge.u32(lower, twice, e);
        mul.lo.u32(e, end, 2);
        setp.lt.and.u32(lower, twice, e, lower);
        mad.lo.u32(d2, room, 2, twice);
        mul.lo.u32(e, total, 2);
        setp.lt.u32(higher, d2, e);
        or.pred(valid, lower, higher);
        bra(found);
        // A warp past the ring's end: no keys, of scores -inf and values 0.
        label(no_rows);
        for i in 0..64 {
            mov.b16(kh[i], 0);
            mov.b16(vh[i], 0);
        }
        setp.ne.u32(valid, 0, 0);
        label(found);
        // The biases of row `kb + lane`, of a warp at the token's row or past it, of distance `row - top`; of one below
        // it, `row + room`, but of its lanes at the row or past it, `row - top` under 32, the bias of the lane that
        // loaded distance `lane`: of a ring of a multiple of 32 rows, lane `row + room` modulo 32.
        let (above, high): (pred, pred);
        let (tmp, src): ([f32; 3], u32);
        for h in 0..3 {
            mov.f32(tmp[h], 0.0);
        }
        add.u32(row, kb, lane);
        setp.ge.u32(above, kb, top);
        if above {
            bra(over);
        }
        add.u32(d2, row, room);
        setp.lt.u32(near, d2, extent);
        for h in 0..3 {
            mad.lo.u32(e, token, extent, d2);
            mad.lo.u32(e, e, 24, g3);
            add.u32(e, e, h as u32);
            mad.wide.u32(at, e, 4, bias);
            if near {
                ld.global.nc.f32(bs[h], [at]);
            }
        }
        setp.lt.u32(near, lane, extent);
        for h in 0..3 {
            mad.lo.u32(e, token, extent, lane);
            mad.lo.u32(e, e, 24, g3);
            add.u32(e, e, h as u32);
            mad.wide.u32(at, e, 4, bias);
            if near {
                ld.global.nc.f32(tmp[h], [at]);
            }
        }
        bra(biased);
        label(over);
        sub.u32(d1, kb, top);
        add.u32(d1, d1, lane);
        setp.lt.u32(near, d1, extent);
        for h in 0..3 {
            mad.lo.u32(e, token, extent, d1);
            mad.lo.u32(e, e, 24, g3);
            add.u32(e, e, h as u32);
            mad.wide.u32(at, e, 4, bias);
            if near {
                ld.global.nc.f32(bs[h], [at]);
            }
        }
        label(biased);
        add.u32(src, row, room);
        setp.ge.u32(high, row, top);
        setp.lt.and.u32(high, kb, top, high);
        for h in 0..3 {
            let got: f32;
            shfl.sync.idx.b32(got, tmp[h], src, 31, 0xffffffff);
            selp.f32(bs[h], got, bs[h], high);
        }
        // Of each lane, the biases of its key, which lane `lane / 2` loaded.
        let pair: u32;
        shr.b32(pair, lane, 1);
        for h in 0..3 {
            shfl.sync.idx.b32(bs[h], bs[h], pair, 31, 0xffffffff);
        }
        // The lanes' parts of each key's scores, folded as they come: key `j` in the order of `i` reversed in its
        // bits, so that lanes `l` and `l ^ 1` end with the parts of key `l / 2` of 16 lanes each, which they add.
        let ups: [pred; 4];
        for b in 0..4 {
            let bit: u32;
            and.b32(bit, lane, 16 >> b);
            setp.ne.u32(ups[b], bit, 0);
        }
        let (t, l0, l1, l2, l3, l4): ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]);
        for i in 0..16 {
            let j = (i % 2) * 8 + (i / 2 % 2) * 4 + (i / 4 % 2) * 2 + i / 8;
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
            if i == 7 {
                for h in 0..3 {
                    mov.f32(l3[h], t[h]);
                }
            }
            if i == 15 {
                for h in 0..3 {
                    let got: f32;
                    fold::<2>(l3[h], t[h], ups[3]);
                    shfl.sync.bfly.b32(got, l3[h], 1, 31, 0xffffffff);
                    add.rn.f32(l4[h], l3[h], got);
                }
            }
        }
        // The lane's key: its scores, scaled, less the sinks, with the relative bias where it is near.
        let s: [f32; 3];
        for h in 0..3 {
            let sk: f32;
            mul.rn.f32(s[h], l4[h], scale);
            mad.lo.u32(e, token, sinks, g3);
            add.u32(e, e, h as u32);
            mad.wide.u32(at, e, 4, sink);
            ld.global.nc.f32(sk, [at]);
            sub.rn.f32(s[h], s[h], sk);
            add.rn.f32(s[h], s[h], bs[h]);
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
        for x in 1..8 {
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
        // The values, weighed: key `i` of the warp's at its lanes' places, `2 i` and `2 i + 1`.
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
        for i in 0..16 {
            let (pw, vf): ([f32; 4], [f32; 4]);
            ld.shared.v4.f32((pw[0], pw[1], pw[2], pw[3]), [ws + 32 * i as u32]);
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
        // Dimension `32 tid.y + tid.x` of the block's sums, of the threads of the first 4 warps.
        setp.ge.u32(past, w, 4);
        if past {
            ret();
        }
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
        for x in 0..8 {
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
        ret();
        // A chunk of no keys of its token: of each head, m -inf and l 0.
        label(empty);
        let (none, gone): (u32, f32);
        mad.lo.u32(none, w, 32, lane);
        setp.ge.u32(past, none, 6);
        if past {
            ret();
        }
        mov.f32(gone, 0.0);
        setp.lt.u32(past, none, 3);
        if past {
            mov.f32(gone, f32::NEG_INFINITY);
        }
        mad.lo.u32(e, out, 128, none);
        mad.wide.u32(at, e, 4, ml);
        st.global.f32([at], gone);
    }

    /// The partials of a chunk, `cm`, `cl`, and `c0` to `c3` of 4 dimensions, merged into `m`, `l`, and `a0` to `a3`: of
    /// `cl` 0, a chunk of no keys, none.
    #[allow(clippy::too_many_arguments)]
    fn merge(m: f32, l: f32, a0: f32, a1: f32, a2: f32, a3: f32, cm: f32, cl: f32, c0: f32, c1: f32, c2: f32, c3: f32) {
        let (best, x, y): (f32, f32, f32);
        let empty: pred;
        setp.eq.f32(empty, cl, 0.0);
        if !empty {
            max.f32(best, m, cm);
            sub.rn.f32(x, m, best);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(x, x);
            sub.rn.f32(y, cm, best);
            mul.rn.f32(y, y, 1.442_695);
            ex2.approx.f32(y, y);
            mul.rn.f32(l, l, x);
            fma.rn.f32(l, cl, y, l);
            mul.rn.f32(a0, a0, x);
            fma.rn.f32(a0, c0, y, a0);
            mul.rn.f32(a1, a1, x);
            fma.rn.f32(a1, c1, y, a1);
            mul.rn.f32(a2, a2, x);
            fma.rn.f32(a2, c2, y, a2);
            mul.rn.f32(a3, a3, x);
            fma.rn.f32(a3, c3, y, a3);
            mov.f32(m, best);
        }
    }

    /// Head `h = 3 g + ctaid.y`, `g = ctaid.x % 8`, of the attention of token `ctaid.z` of tokens each alone: the
    /// partials of its `chunks` merged, the term of score 0 added, and the output times the sigmoid of `gate`'s, into
    /// `out`. The partials of a kv head's query heads are `acc_0`, `acc_1` and `acc_2`, a token's `rows` rows of each
    /// kv head on, as [`partials`] writes them; a token's gates are `gates` floats on in `gate`, and its output `24 128`
    /// in `out`. A block is `[4][16][2]`, the grid `[32][3][tokens]`: a thread has dimensions `d = 16 (ctaid.x / 8) + 64
    /// tid.z + 4 tid.x` and the 3 after, which go to `1024 ctaid.y + 128 (d / 16) + 16 g + d % 16`, `16 ctaid.x + 512
    /// tid.z + 1024 ctaid.y + 4 tid.x`, of the token's `out`, the order of the dimensions that the output's projection
    /// takes, and that `flash` writes. Thread `tid.y` merges group `tid.y` of its dimensions' chunks, `tid.y`, `tid.y +
    /// 16` and on, 4 at a time in turn, and the threads of `tid.y` 0 the 16 groups' through shared memory, each 4 as a
    /// tree, pairs first, in turn, but those past `chunks`, which have none: the merges of a token are of its own
    /// chunks alone, whatever the others' are. Where a thread of a dimension merged each chunk in turn, of 24 blocks,
    /// the 257 chunks of a token 32768 deep took 72 us, and take 8.3; the 9 of a window 2.75, and 1.92; and 8 tokens
    /// 1024 deep 2.69, and 3.62.
    #[maxnreg(64)]
    pub extern "ptx-kernel" fn reduce(
        acc_0: *const f32,
        acc_1: *const f32,
        acc_2: *const f32,
        ml: *const f32,
        gate: *const f32,
        out: *mut f32,
        chunks: u32,
        rows: u32,
        gates: u32,
    ) {
        let part: shared<[f32; 768]>;
        let (t, g, q, j, c, e, s, row, h, token, base, mine): (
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
            u32,
        );
        let past: pred;
        let at: u64;
        mov.u32(g, ctaid.x);
        setp.ge.u32(past, g, 32);
        if past {
            ret();
        }
        shr.u32(q, g, 3);
        and.b32(g, g, 7);
        mov.u32(j, ctaid.y);
        mov.u32(token, ctaid.z);
        setp.gt.u32(past, chunks, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, token, rows);
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, q, 4);
        if past {
            ret();
        }
        let (m, l, x, y): (f32, f32, f32, f32);
        let a: [f32; 4];
        let (w0, w1, w2): (pred, pred, pred);
        setp.eq.u32(w0, j, 0);
        setp.eq.u32(w1, j, 1);
        setp.eq.u32(w2, j, 2);
        mov.f32(m, f32::NEG_INFINITY);
        mov.f32(l, 0.0);
        for i in 0..4 {
            mov.f32(a[i], 0.0);
        }
        // The first of the dimensions' quads `t`, the block's `h`, and the group of chunks `s`.
        mov.u32(h, tid.z);
        setp.ge.u32(past, h, 2);
        if past {
            bra(stored);
        }
        mov.u32(e, tid.x);
        setp.ge.u32(past, e, 4);
        if past {
            bra(stored);
        }
        mad.lo.u32(t, h, 4, q);
        mad.lo.u32(t, t, 4, e);
        mad.lo.u32(h, h, 4, e);
        mov.u32(s, tid.y);
        setp.ge.u32(past, s, 16);
        if past {
            bra(stored);
        }
        mov.u32(c, s);
        // 4 chunks of the group at a time: their loads first, then each merged in turn.
        let (cm, cl, c0, c1, c2, c3): ([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4]);
        label(each);
        setp.ge.u32(past, c, chunks);
        if past {
            bra(merged);
        }
        for u in 0..4 {
            mov.f32(cm[u], f32::NEG_INFINITY);
            mov.f32(cl[u], 0.0);
            mov.f32(c0[u], 0.0);
            mov.f32(c1[u], 0.0);
            mov.f32(c2[u], 0.0);
            mov.f32(c3[u], 0.0);
        }
        for u in 0..4 {
            let cu: u32;
            add.u32(cu, c, 16 * u as u32);
            setp.ge.u32(past, cu, chunks);
            if past {
                bra(loaded);
            }
            add.u32(row, base, cu);
            mad.lo.u32(row, row, 8, g);
            mad.lo.u32(e, row, 128, j);
            mad.wide.u32(at, e, 4, ml);
            ld.global.nc.f32(cm[u], [at]);
            ld.global.nc.f32(cl[u], [at + 12]);
            mad.lo.u32(e, row, 32, t);
            mad.wide.u32(at, e, 16, acc_0);
            if w0 {
                ld.global.nc.v4.f32((c0[u], c1[u], c2[u], c3[u]), [at]);
            }
            mad.wide.u32(at, e, 16, acc_1);
            if w1 {
                ld.global.nc.v4.f32((c0[u], c1[u], c2[u], c3[u]), [at]);
            }
            mad.wide.u32(at, e, 16, acc_2);
            if w2 {
                ld.global.nc.v4.f32((c0[u], c1[u], c2[u], c3[u]), [at]);
            }
        }
        label(loaded);
        // A chunk of no keys has l = 0, and changes nothing; nor does one past the last, of l 0 too.
        for u in 0..4 {
            merge(m, l, a[0], a[1], a[2], a[3], cm[u], cl[u], c0[u], c1[u], c2[u], c3[u]);
        }
        add.u32(c, c, 64);
        bra(each);
        label(merged);
        // The group's m, l and a of the thread's dimensions, `[16][8][6]`.
        mov.u32(mine, part);
        mad.lo.u32(e, s, 8, h);
        mad.lo.u32(mine, e, 24, mine);
        st.shared.f32([mine], m);
        st.shared.f32([mine + 4], l);
        for i in 0..4 {
            st.shared.f32([mine + 8 + 4 * i as u32], a[i]);
        }
        label(stored);
        bar.sync(0);
        // The groups', 4 at a time, by the threads of group 0.
        mov.u32(s, tid.y);
        setp.ge.u32(past, s, 1);
        if past {
            ret();
        }
        mov.u32(h, tid.z);
        setp.ge.u32(past, h, 2);
        if past {
            ret();
        }
        mov.u32(e, tid.x);
        setp.ge.u32(past, e, 4);
        if past {
            ret();
        }
        mad.lo.u32(t, h, 4, q);
        mad.lo.u32(t, t, 4, e);
        mad.lo.u32(h, h, 4, e);
        mov.f32(m, f32::NEG_INFINITY);
        mov.f32(l, 0.0);
        for i in 0..4 {
            mov.f32(a[i], 0.0);
        }
        mov.u32(mine, part);
        mad.lo.u32(mine, h, 24, mine);
        // Group `s` has no chunk where `s` is not below `chunks`: the rounds from there on merge none.
        for round in 0..4 {
            setp.le.u32(past, chunks, (4 * round) as u32);
            if past {
                bra(all_merged);
            }
            for u in 0..4 {
                let k = (4 * round + u) as u32;
                ld.shared.f32(cm[u], [mine + 192 * k]);
                ld.shared.f32(cl[u], [mine + 4 + 192 * k]);
                ld.shared.f32(c0[u], [mine + 8 + 192 * k]);
                ld.shared.f32(c1[u], [mine + 12 + 192 * k]);
                ld.shared.f32(c2[u], [mine + 16 + 192 * k]);
                ld.shared.f32(c3[u], [mine + 20 + 192 * k]);
            }
            merge(cm[0], cl[0], c0[0], c1[0], c2[0], c3[0], cm[1], cl[1], c0[1], c1[1], c2[1], c3[1]);
            merge(cm[2], cl[2], c0[2], c1[2], c2[2], c3[2], cm[3], cl[3], c0[3], c1[3], c2[3], c3[3]);
            merge(cm[0], cl[0], c0[0], c1[0], c2[0], c3[0], cm[2], cl[2], c0[2], c1[2], c2[2], c3[2]);
            merge(m, l, a[0], a[1], a[2], a[3], cm[0], cl[0], c0[0], c1[0], c2[0], c3[0]);
        }
        label(all_merged);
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
        // Each times f, and the gate: times its sigmoid, 1 / (1 + exp(-x)).
        mad.lo.u32(h, g, 3, j);
        mad.lo.u32(e, h, 32, t);
        mul.lo.u32(e, e, 4);
        mad.lo.u32(e, token, gates, e);
        let gt: [f32; 4];
        mad.wide.u32(at, e, 4, gate);
        for i in 0..4 {
            ld.global.nc.f32(gt[i], [at + 4 * i as u32]);
        }
        for i in 0..4 {
            mul.rn.f32(a[i], a[i], f);
            mul.rn.f32(x, gt[i], -1.442_695);
            ex2.approx.f32(x, x);
            add.rn.f32(x, x, 1.0);
            div.rn.f32(a[i], a[i], x);
        }
        // `4 tid.x + 16 ctaid.x` along x, `ctaid.y` along y and `tid.z` along z.
        mov.u32(e, ctaid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(e, e, 4, t);
        mov.u32(t, ctaid.y);
        mad.lo.u32(e, t, 256, e);
        mov.u32(t, tid.z);
        mad.lo.u32(e, t, 128, e);
        mad.lo.u32(e, token, 768, e);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (a[0], a[1], a[2], a[3]));
    }
}
