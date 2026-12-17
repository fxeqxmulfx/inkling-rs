//! A token drawn from the logits of each of a step's tokens, as a sampler of a temperature and a least share draws it,
//! on the GPU, which gives the host the token alone; and of a drafter's guess after a token, whether the draw takes it.
//! Of a step of one token and no guess, the token drawn of the tiles of the vocabulary head that kernite-dense's
//! screen keeps, by the noise of each row.

#[kernite_macros::kernels]
pub mod kernels {
    /// `tanh(v)`, into `v`: `(1 - e) / (1 + e)` of `e = exp(-2 |v|)`, with the sign of `v`, as kernite-dense's
    /// `softcap` works it out, but that a power below the least float is 0, of which the quotient is the same.
    fn tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.ftz.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        div.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// `cap tanh(v / cap)`, into `v`, as kernite-dense's `softcap` works it out.
    fn capped(v: f32, cap: f32) {
        div.rn.f32(v, v, cap);
        tanh(v);
        mul.rn.f32(v, v, cap);
    }

    /// The bits of `i` of a draw, into `h`: `i` times the golden ratio's, mixed with `a`, then with `b`, each by
    /// murmur3's finalizer. Each product is of 64 bits, cut to its low 32: a number of 32 bits, which the compare
    /// before says, times one of 32 bits fits in 64.
    fn hashed(h: u32, a: u32, b: u32, i: u32) {
        let x: u32;
        let wide: u64;
        let big: pred;
        mov.u32(h, i);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_0);
        }
        mul.wide.u32(wide, h, 0x9e37_79b9);
        cvt.u32.u64(h, wide);
        label(times_0);
        xor.b32(h, h, a);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_1);
        }
        mul.wide.u32(wide, h, 0x85eb_ca6b);
        cvt.u32.u64(h, wide);
        label(times_1);
        shr.b32(x, h, 13);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_2);
        }
        mul.wide.u32(wide, h, 0xc2b2_ae35);
        cvt.u32.u64(h, wide);
        label(times_2);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        xor.b32(h, h, b);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_3);
        }
        mul.wide.u32(wide, h, 0x85eb_ca6b);
        cvt.u32.u64(h, wide);
        label(times_3);
        shr.b32(x, h, 13);
        xor.b32(h, h, x);
        setp.gt.u32(big, h, 0xffff_ffff);
        if big {
            bra(times_4);
        }
        mul.wide.u32(wide, h, 0xc2b2_ae35);
        cvt.u32.u64(h, wide);
        label(times_4);
        shr.b32(x, h, 16);
        xor.b32(h, h, x);
    }

    /// `-ln u`, more than 0, of `u = (h / 2^9 + 1/2) / 2^23`, even in `(0, 1)`, into `e`: an exponential of mean 1.
    /// Of `u` past `1 - 2^-6`, `d + d^2 / 2 + d^3 / 3` of `d = 1 - u`, exact, of which `lg2.approx` loses the digits.
    fn exponential(e: f32, h: u32) {
        let k: u32;
        let (u, d, s): (f32, f32, f32);
        let near: pred;
        shr.b32(k, h, 9);
        cvt.rn.f32.u32(u, k);
        add.rn.f32(u, u, 0.5);
        mul.rn.f32(u, u, 1.192_092_9e-7);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, u);
        mul.rn.f32(s, d, 0.333_333_34);
        add.rn.f32(s, s, 0.5);
        fma.rn.f32(s, s, d, 1.0);
        mul.rn.f32(s, s, d);
        lg2.approx.ftz.f32(e, u);
        mul.rn.f32(e, e, -0.693_147_2);
        setp.lt.f32(near, d, 0.015_625);
        selp.f32(e, s, e, near);
    }

    /// Of tile `i` of a draw of `a` and `b`, the greatest of its 16 rows' Gumbel noise, `top`, the row of it, `w`, and
    /// `exp(-top)`, `low`, of one hash: the greatest of 16 is of Gumbel(ln 16), `ln 16 - ln E` of an exponential `E`,
    /// and its row any of the 16 alike. The tiles' hashes are of `i` with its top bit set, apart from the rows'.
    fn tile_top(top: f32, w: u32, low: f32, i: u32, a: u32, b: u32) {
        let (h, j): (u32, u32);
        let e: f32;
        or.b32(j, i, 0x8000_0000);
        hashed(h, a, b, j);
        and.b32(w, h, 15);
        exponential(e, h);
        lg2.approx.ftz.f32(top, e);
        mul.rn.f32(top, top, -0.693_147_2);
        add.rn.f32(top, top, 2.772_588_7);
        mul.rn.f32(low, top, -1.442_695);
        ex2.approx.ftz.f32(low, low);
    }

    /// Row `r`'s Gumbel noise, `j = r % 16` of its tile, of the tile's `top`, `w` and `low` as [`tile_top`] gives them,
    /// into `g`: `top` of row `w`, and of the others `-ln(low + E)` of an exponential `E` of the row's hash, Gumbel(0)
    /// below `top`. So the rows' noise is of Gumbel(0), each apart from the others.
    #[allow(clippy::too_many_arguments)]
    fn row_noise(g: f32, r: u32, j: u32, top: f32, w: u32, low: f32, a: u32, b: u32) {
        let h: u32;
        let e: f32;
        let winner: pred;
        hashed(h, a, b, r);
        exponential(e, h);
        add.rn.f32(e, e, low);
        lg2.approx.ftz.f32(g, e);
        mul.rn.f32(g, g, -0.693_147_2);
        setp.eq.u32(winner, j, w);
        selp.f32(g, top, g, winner);
    }

    /// Which tiles of 16 rows of the vocabulary head may hold the token that [`drawn`] draws after a token of no
    /// guess, of the bounds of their logits before the soft cap that kernite-dense's `screen` gives, `lo` and `hi`
    /// `[tiles]`, and of `p` `[n]`, its sketch's product of each of the `n` rows of the vocabulary: 1 into `keep[i]`
    /// where tile `i` may, 0 where it may not; and `K`, less `δ`, into `bound[0]`.
    ///
    /// [`drawn`] draws the row of the greatest key, `c / T + G` of its logit capped, `c`, at a temperature `T`,
    /// `1 / T = scale ln 2`, and of its Gumbel noise `G`, of the rows whose weight is at least `least`: the row drawn
    /// as [`sample`] draws it. A tile keeps the row of the greatest logit where kernite-dense's `limit` keeps it, `hi`
    /// capped, plus `2^-10`, not less than `L`, the greatest `lo` capped, less `2^-10`; so [`drawn`] has the greatest
    /// logit, and the rows of a weight. Of the tile of the greatest `lo`, each row's logit is not less than `2 p - hi`,
    /// as `hi` is not less than its `p` plus its bound, and the logit of the row whose `lo` it is not less than `lo`:
    /// of each of a weight surely, where its logit's least capped, less `2^-10`, less the greatest `hi` capped, less
    /// `2^-10`, weighs at least `least`, its key is not less than that least over `T` plus its noise, or the least
    /// noise of the tile's rows of the row of `lo`, and `K` is the greatest of those, else -inf. Each other tile keeps
    /// its rows where `(hi capped + 2^-10) / T` plus its greatest noise, as [`tile_top`] draws it, plus
    /// `δ = (cap / T + 32) 2^-16`, more than the keys' rounding, is not less than `K - δ`: of a key less than that, a
    /// row is not drawn. Of a tile whose bound plus 20, more than any noise, is less than that, the noise is not drawn.
    /// A token whose input's norm in `xs`, the third, is not finite has `L` and `K` -inf: each tile may hold the row
    /// drawn. The draw's two numbers are the bits of `draws[1]` and `draws[2]`.
    ///
    /// One block of whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th after; the
    /// warps' greatest meet in shared memory.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn limit_drawn(
        lo: *const f32,
        hi: *const f32,
        p: *const f32,
        xs: *const f32,
        draws: *const u32,
        keep: *mut u32,
        bound: *mut f32,
        tiles: u32,
        n: u32,
        scale: f32,
        least: f32,
        cap: f32,
    ) {
        let greatest: shared<[f32; 1024]>;
        let whose: shared<[u32; 1024]>;
        let highest: shared<[f32; 1024]>;
        let (t, size, i, e, bg, bw, bh, mine, a, b, bt, other_i, w, mark): (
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
        let (past, out, take, tie, fin, sure): (pred, pred, pred, pred, pred, pred);
        let (v, mlo, mhi, other, lim, k, top, low, sl, delta, d): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let at: u64;
        mov.u32(e, ctaid.x);
        setp.ge.u32(past, e, 1);
        if past {
            ret();
        }
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        setp.ge.u32(out, t, 1024);
        mov.u32(bg, greatest);
        mov.u32(bw, whose);
        mov.u32(bh, highest);
        mov.u32(e, 0);
        mad.wide.u32(at, e, 4, draws);
        ld.global.nc.u32(a, [at + 4]);
        ld.global.nc.u32(b, [at + 8]);
        // The greatest `lo`, of the least tile of those equal, and the greatest `hi`: each thread's, then the block's.
        mov.f32(mlo, f32::NEG_INFINITY);
        mov.f32(mhi, f32::NEG_INFINITY);
        mov.u32(bt, 0);
        mov.u32(i, t);
        label(scan);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(scanned);
        }
        mad.wide.u32(at, i, 4, lo);
        ld.global.nc.f32(v, [at]);
        setp.gt.f32(take, v, mlo);
        if take {
            mov.f32(mlo, v);
            mov.u32(bt, i);
        }
        mad.wide.u32(at, i, 4, hi);
        ld.global.nc.f32(v, [at]);
        max.f32(mhi, mhi, v);
        add.u32(i, i, size);
        bra(scan);
        label(scanned);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, mlo, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, bt, half, 31, 0xffffffff);
            setp.gt.f32(take, other, mlo);
            setp.eq.f32(tie, other, mlo);
            setp.lt.and.u32(tie, other_i, bt, tie);
            or.pred(take, take, tie);
            if take {
                mov.f32(mlo, other);
                mov.u32(bt, other_i);
            }
            shfl.sync.bfly.b32(other, mhi, half, 31, 0xffffffff);
            max.f32(mhi, mhi, other);
        }
        if out {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], mlo);
        mad.lo.u32(mine, t, 4, bw);
        st.shared.u32([mine], bt);
        mad.lo.u32(mine, t, 4, bh);
        st.shared.f32([mine], mhi);
        label(stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                ld.shared.u32(other_i, [bw + 128 * warp]);
                setp.gt.f32(take, other, mlo);
                setp.eq.f32(tie, other, mlo);
                setp.lt.and.u32(tie, other_i, bt, tie);
                or.pred(take, take, tie);
                selp.f32(mlo, other, mlo, take);
                selp.b32(bt, other_i, bt, take);
                ld.shared.f32(other, [bh + 128 * warp]);
                max.f32(mhi, mhi, other);
            }
        }
        // `L`, and the norm's check.
        mov.f32(lim, mlo);
        capped(lim, cap);
        sub.rn.f32(lim, lim, 0.000_976_562_5);
        mov.u32(e, 0);
        mad.wide.u32(at, e, 16, xs);
        ld.global.nc.f32(v, [at + 8]);
        testp.finite.f32(fin, v);
        // `K`, of the tile of the greatest `lo`, and `δ`; a logit capped `c` weighs at least `least` surely, where
        // `c` less `chi`, the greatest `hi` capped plus `2^-10`, does.
        mul.rn.f32(sl, scale, 0.693_147_2);
        mul.rn.f32(delta, cap, sl);
        add.rn.f32(delta, delta, 32.0);
        mul.rn.f32(delta, delta, 1.525_878_9e-5);
        let (chi, g, gmin, hb, pr, c, cand): (f32, f32, f32, f32, f32, f32, f32);
        mov.f32(chi, mhi);
        capped(chi, cap);
        add.rn.f32(chi, chi, 0.000_976_562_5);
        // Of the thread whose tiles hold the tile of the greatest `lo`, as it walks them; of the others, -inf.
        mov.f32(k, f32::NEG_INFINITY);
        mov.u32(i, t);
        label(find);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(found);
        }
        setp.ne.u32(past, i, bt);
        if past {
            bra(find_next);
        }
        mad.wide.u32(at, i, 4, hi);
        ld.global.nc.f32(hb, [at]);
        neg.f32(hb, hb);
        tile_top(top, w, low, i, a, b);
        mov.f32(gmin, top);
        for j in 0..16u32 {
            let (r, jr): (u32, u32);
            let (inside, weighs): (pred, pred);
            mad.lo.u32(r, i, 16, j);
            mov.u32(jr, j);
            setp.lt.u32(inside, r, n);
            row_noise(g, r, jr, top, w, low, a, b);
            mov.f32(pr, f32::NEG_INFINITY);
            mad.wide.u32(at, r, 4, p);
            if inside {
                min.f32(gmin, gmin, g);
                ld.global.nc.f32(pr, [at]);
            }
            fma.rn.f32(c, pr, 2.0, hb);
            capped(c, cap);
            sub.rn.f32(c, c, 0.000_976_562_5);
            sub.rn.f32(d, c, chi);
            mul.rn.f32(d, d, scale);
            ex2.approx.ftz.f32(d, d);
            mul.rn.f32(d, d, 0.999);
            setp.ge.and.f32(weighs, d, least, inside);
            fma.rn.f32(cand, c, sl, g);
            sub.rn.f32(cand, cand, delta);
            if weighs {
                max.f32(k, k, cand);
            }
        }
        mov.f32(c, mlo);
        capped(c, cap);
        sub.rn.f32(c, c, 0.000_976_562_5);
        sub.rn.f32(d, c, chi);
        mul.rn.f32(d, d, scale);
        ex2.approx.ftz.f32(d, d);
        mul.rn.f32(d, d, 0.999);
        setp.ge.f32(sure, d, least);
        fma.rn.f32(cand, c, sl, gmin);
        sub.rn.f32(cand, cand, delta);
        if sure {
            max.f32(k, k, cand);
        }
        label(find_next);
        add.u32(i, i, size);
        bra(find);
        label(found);
        // The block's, past the reads of the bounds' above.
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, k, half, 31, 0xffffffff);
            max.f32(k, k, other);
        }
        bar.sync(0);
        if out {
            bra(bound_stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], k);
        label(bound_stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                max.f32(k, k, other);
            }
        }
        if !fin {
            mov.f32(lim, f32::NEG_INFINITY);
            mov.f32(k, f32::NEG_INFINITY);
        }
        // Each of the thread's tiles: 1 where `limit` keeps it, or its bound is not a number, or its keys may reach
        // `K`; its noise drawn only where its bound plus 20 does.
        mov.u32(i, t);
        label(each_tile);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(kept);
        }
        mad.wide.u32(at, i, 4, hi);
        ld.global.nc.f32(v, [at]);
        capped(v, cap);
        add.rn.f32(v, v, 0.000_976_562_5);
        mov.u32(mark, 1);
        setp.ge.f32(take, v, lim);
        if take {
            bra(marked);
        }
        testp.notanumber.f32(take, v);
        if take {
            bra(marked);
        }
        fma.rn.f32(v, v, sl, delta);
        add.rn.f32(d, v, 20.0);
        mov.u32(mark, 0);
        setp.lt.f32(take, d, k);
        if take {
            bra(marked);
        }
        tile_top(top, w, low, i, a, b);
        add.rn.f32(v, v, top);
        setp.ge.f32(take, v, k);
        selp.u32(mark, 1, 0, take);
        label(marked);
        mad.wide.u32(at, i, 4, keep);
        st.global.u32([at], mark);
        add.u32(i, i, size);
        bra(each_tile);
        label(kept);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mov.u32(e, 0);
        mad.wide.u32(at, e, 4, bound);
        st.global.f32([at], k);
    }

    /// Of tile `e` of `tiles` of `y`, where `mark` is not 0, the greatest of `m` and its rows' logits of the first
    /// `n`.
    fn tile_most(m: f32, y: u64, e: u32, mark: u32, tiles: u32, n: u32) {
        let (q, f, r): (u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        let vs: [f32; 16];
        setp.ge.u32(past, e, tiles);
        if past {
            bra(done);
        }
        setp.eq.u32(past, mark, 0);
        if past {
            bra(done);
        }
        mul.lo.u32(q, e, 4);
        for k in 0..4u32 {
            add.u32(f, q, k);
            mad.wide.u32(at, f, 16, y);
            let k = k as usize;
            ld.global.nc.v4.f32((vs[4 * k], vs[4 * k + 1], vs[4 * k + 2], vs[4 * k + 3]), [at]);
        }
        for j in 0..16u32 {
            mad.lo.u32(r, e, 16, j);
            setp.lt.u32(inside, r, n);
            if inside {
                max.f32(m, m, vs[j as usize]);
            }
        }
        label(done);
    }

    /// Of tile `e` of `tiles` of `y`, where `mark` is not 0, of its rows of the first `n` of a weight, as [`drawn`]
    /// weighs them, the greatest key and its row into `bk` and `br`, where it is greater than `bk`, of the lesser
    /// row of two equal, as the rows come in order. Of a row whose key can be no more than its logit capped over `T`
    /// plus the tile's greatest noise, plus `δ`, the key is not worked out where that is less than `K` or `bk`.
    #[allow(clippy::too_many_arguments)]
    fn tile_keys(
        bk: f32,
        br: u32,
        y: u64,
        e: u32,
        mark: u32,
        tiles: u32,
        n: u32,
        cap: f32,
        m: f32,
        scale: f32,
        least: f32,
        sl: f32,
        delta: f32,
        k: f32,
        a: u32,
        b: u32,
    ) {
        let (j, r, w): (u32, u32, u32);
        let (past, take): (pred, pred);
        let (c, d, ub, top, low, g, key): (f32, f32, f32, f32, f32, f32, f32);
        let at: u64;
        setp.ge.u32(past, e, tiles);
        if past {
            bra(done);
        }
        setp.eq.u32(past, mark, 0);
        if past {
            bra(done);
        }
        tile_top(top, w, low, e, a, b);
        mov.u32(j, 0);
        label(each_row);
        setp.ge.u32(past, j, 16);
        if past {
            bra(done);
        }
        mad.lo.u32(r, e, 16, j);
        setp.ge.u32(past, r, n);
        if past {
            bra(done);
        }
        mad.wide.u32(at, r, 4, y);
        ld.global.nc.f32(c, [at]);
        capped(c, cap);
        sub.rn.f32(d, c, m);
        mul.rn.f32(d, d, scale);
        ex2.approx.ftz.f32(d, d);
        setp.ge.f32(take, d, least);
        if !take {
            bra(next_row);
        }
        fma.rn.f32(ub, c, sl, top);
        add.rn.f32(ub, ub, delta);
        max.f32(d, k, bk);
        setp.lt.f32(past, ub, d);
        if past {
            bra(next_row);
        }
        row_noise(g, r, j, top, w, low, a, b);
        fma.rn.f32(key, c, sl, g);
        setp.gt.f32(take, key, bk);
        if take {
            mov.f32(bk, key);
            mov.u32(br, r);
        }
        label(next_row);
        add.u32(j, j, 1);
        bra(each_row);
        label(done);
    }

    /// Of the logits before the soft cap of the rows of the tiles of 16 that `keep` marks 1, as [`limit_drawn`] marks
    /// them, `y` `[16 tiles]`, the first `n` of the vocabulary, the token drawn after a token of no guess, into
    /// `best[0]`: the row of the greatest key `c / T + G`, `c` its logit capped, `cap tanh(y / cap)` as kernite-dense's
    /// `softcap` works it out, `1 / T = scale ln 2`, and `G` its Gumbel noise, as [`row_noise`] draws it of the bits of
    /// `draws[1]` and `draws[2]`, of the rows whose weight, `2^((c - m) scale)` of `m` the greatest logit capped, is at
    /// least `least`, as [`sample`] weighs them: of the keys of the rows of a weight, the greatest is of a row of a
    /// chance its weight over all weights', which [`sample`] draws it of. Of two keys equal, the lesser row. Of rows
    /// none of which has a weight, not finite, `u32::MAX`. The rows of a tile marked 0 are not read; nor is the noise
    /// of a row whose key can be no more than `bound[0]`, as [`limit_drawn`] writes it, nor than one of the thread's
    /// before.
    ///
    /// One block of whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th after, the
    /// marks of 8 loaded at a time; the greatest logit and the greatest key meet in shared memory.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn drawn(
        y: *const f32,
        keep: *const u32,
        draws: *const u32,
        bound: *const f32,
        best: *mut u32,
        tiles: u32,
        n: u32,
        scale: f32,
        least: f32,
        cap: f32,
    ) {
        let greatest: shared<[f32; 1024]>;
        let whose: shared<[u32; 1024]>;
        let (t, size, i, e, bg, bw, mine, a, b, br, other_i): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, out, take, tie): (pred, pred, pred, pred);
        let (m, other, bk, sl, delta, k): (f32, f32, f32, f32, f32, f32);
        let marks: [u32; 8];
        let (at, yp): (u64, u64);
        mov.u32(e, ctaid.x);
        setp.ge.u32(past, e, 1);
        if past {
            ret();
        }
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        setp.ge.u32(out, t, 1024);
        mov.u32(bg, greatest);
        mov.u32(bw, whose);
        mov.u64(yp, y);
        mov.u32(e, 0);
        mad.wide.u32(at, e, 4, draws);
        ld.global.nc.u32(a, [at + 4]);
        ld.global.nc.u32(b, [at + 8]);
        mad.wide.u32(at, e, 4, bound);
        ld.global.nc.f32(k, [at]);
        // The greatest logit of the rows kept: each thread's, then the block's; and capped.
        mov.f32(m, -3.4e38);
        mov.u32(i, t);
        label(scan);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(scanned);
        }
        for r in 0..8u32 {
            let has: pred;
            mad.lo.u32(e, size, r, i);
            setp.lt.u32(has, e, tiles);
            mov.u32(marks[r as usize], 0);
            mad.wide.u32(at, e, 4, keep);
            if has {
                ld.global.nc.u32(marks[r as usize], [at]);
            }
        }
        for r in 0..8u32 {
            mad.lo.u32(e, size, r, i);
            tile_most(m, yp, e, marks[r as usize], tiles, n);
        }
        mad.lo.u32(i, size, 8, i);
        bra(scan);
        label(scanned);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, m, half, 31, 0xffffffff);
            max.f32(m, m, other);
        }
        if out {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], m);
        label(stored);
        bar.sync(0);
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                max.f32(m, m, other);
            }
        }
        bar.sync(0);
        capped(m, cap);
        // The greatest key of the rows of a weight, of the lesser row of two equal: each thread's, then the block's.
        mul.rn.f32(sl, scale, 0.693_147_2);
        mul.rn.f32(delta, cap, sl);
        add.rn.f32(delta, delta, 32.0);
        mul.rn.f32(delta, delta, 1.525_878_9e-5);
        mov.f32(bk, f32::NEG_INFINITY);
        mov.u32(br, 0xffff_ffff);
        mov.u32(i, t);
        label(draw);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(drawn_all);
        }
        for r in 0..8u32 {
            let has: pred;
            mad.lo.u32(e, size, r, i);
            setp.lt.u32(has, e, tiles);
            mov.u32(marks[r as usize], 0);
            mad.wide.u32(at, e, 4, keep);
            if has {
                ld.global.nc.u32(marks[r as usize], [at]);
            }
        }
        for r in 0..8u32 {
            mad.lo.u32(e, size, r, i);
            tile_keys(bk, br, yp, e, marks[r as usize], tiles, n, cap, m, scale, least, sl, delta, k, a, b);
        }
        mad.lo.u32(i, size, 8, i);
        bra(draw);
        label(drawn_all);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, bk, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, br, half, 31, 0xffffffff);
            setp.gt.f32(take, other, bk);
            setp.eq.f32(tie, other, bk);
            setp.lt.and.u32(tie, other_i, br, tie);
            or.pred(take, take, tie);
            if take {
                mov.f32(bk, other);
                mov.u32(br, other_i);
            }
        }
        if out {
            bra(put);
        }
        mad.lo.u32(mine, t, 4, bg);
        st.shared.f32([mine], bk);
        mad.lo.u32(mine, t, 4, bw);
        st.shared.u32([mine], br);
        label(put);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        for warp in 1..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [bg + 128 * warp]);
                ld.shared.u32(other_i, [bw + 128 * warp]);
                setp.gt.f32(take, other, bk);
                setp.eq.f32(tie, other, bk);
                setp.lt.and.u32(tie, other_i, br, tie);
                or.pred(take, take, tie);
                selp.f32(bk, other, bk, take);
                selp.b32(br, other_i, br, take);
            }
        }
        mov.u32(e, 0);
        mad.wide.u32(at, e, 4, best);
        st.global.u32([at], br);
    }

    /// Of the logits of token `ctaid.x`, `quads` runs of 4 floats from the token's `4 quads` on in `y`, the first `n`
    /// its vocabulary's, a token into `best[ctaid.x]`: of a guess `g`, `draws[3 ctaid.x]`, the guess with the chance
    /// the draw gives it, else a token drawn of the others with their chances. Each token `i` has a weight `w_i`,
    /// `2^((y_i - m) scale)`, `m` the greatest logit and `scale` `log2(e)` over the temperature, and none where it is
    /// less than `least`, a sampler's least share of the most likely's, `min_p`; its chance is its weight over all
    /// weights'. A guess past the `n`, `u32::MAX`, is no guess.
    ///
    /// `draws[3 ctaid.x + 1]` and `[3 ctaid.x + 2]` are the bits of two numbers drawn evenly from `[0, 1)`, `a` and
    /// `p`: the guess is taken where `a` times all the weights is less than its weight; else of the other tokens'
    /// weights, of the sum `S`, the token whose weights' run holds `p S`, in the order of the threads below and, of a
    /// thread, of its tokens, which is no order of the logits. So the draw takes the guess with its chance, and
    /// another token with its chance of the draw that leaves the guess out, which speculative sampling takes after a
    /// guess that is not taken; the draw of a step of no guess is the sampler's of the logits. Of logits none of which
    /// has a weight, not finite, `u32::MAX`.
    ///
    /// One block of whole warps, 1024 threads at most: thread `tid.x` has runs `tid.x` and every `ntid.x`th after. The
    /// greatest logit and the weights' sums meet in shared memory: of the warps' runs of the threads' sums, each
    /// thread's starts where those before it end, and the thread whose run holds `p S`, or the last whose run starts
    /// there or before, walks its tokens again to the one that holds it. Of rounding that leaves no token whose weight
    /// holds it, the last of the thread's that has a weight.
    pub extern "ptx-kernel" fn sample(
        y: *const f32,
        draws: *const u32,
        best: *mut u32,
        quads: u32,
        n: u32,
        scale: f32,
        least: f32,
    ) {
        let most: shared<[f32; 1024]>;
        let runs: shared<[f32; 1024]>;
        let starts: shared<[f32; 1024]>;
        let founds: shared<[u32; 1024]>;
        let lasts: shared<[u32; 1024]>;
        let (t, size, token, q, e, i, xe, base, mine, lane, guess, bits, found, last, plus, other_u, next_t): (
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
            u32,
            u32,
        );
        let (m, other, d, w, s, run, before, total, wg, lg, a, p, rr, start, end): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        );
        let (past, take, has_g, has_next, claims, hit, nonzero, taken, none): (
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
            pred,
        );
        let at: u64;
        mov.u32(token, ctaid.x);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        and.b32(lane, t, 31);
        // The guess and the two numbers drawn, which each thread reads.
        mul.lo.u32(e, token, 3);
        mad.wide.u32(at, e, 4, draws);
        ld.global.nc.u32(guess, [at]);
        ld.global.nc.u32(bits, [at + 4]);
        mov.b32(a, bits);
        ld.global.nc.u32(bits, [at + 8]);
        mov.b32(p, bits);
        // The greatest logit, each thread's of its runs, 8 rounds of loads at a time, and then the block's.
        mov.f32(m, -3.4e38);
        mov.u32(q, t);
        label(scanning);
        setp.ge.u32(past, q, quads);
        if past {
            bra(scanned);
        }
        let vs: [f32; 32];
        let has: [pred; 8];
        for r in 0..8 {
            mad.lo.u32(e, size, r as u32, q);
            setp.lt.u32(has[r], e, quads);
            mad.lo.u32(xe, token, quads, e);
            mad.wide.u32(at, xe, 16, y);
            for j in 0..4 {
                mov.f32(vs[4 * r + j], -3.4e38);
            }
            if has[r] {
                ld.global.nc.v4.f32((vs[4 * r], vs[4 * r + 1], vs[4 * r + 2], vs[4 * r + 3]), [at]);
            }
        }
        for r in 0..8 {
            mad.lo.u32(e, size, r as u32, q);
            for j in 0..4 {
                // Of a float past the `n`, none.
                mad.lo.u32(i, e, 4, j as u32);
                setp.lt.and.u32(take, i, n, has[r]);
                if take {
                    max.f32(m, m, vs[4 * r + j]);
                }
            }
        }
        mad.lo.u32(q, size, 8, q);
        bra(scanning);
        label(scanned);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other, m, half, 31, 0xffffffff);
            max.f32(m, m, other);
        }
        mov.u32(base, most);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], m);
        bar.sync(0);
        // Of all the warps', its own's too, so that each thread has the block's.
        for warp in 0..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.f32(other, [base + 128 * warp]);
                max.f32(m, m, other);
            }
        }
        // Each thread's sum of the weights of its tokens but the guess, and the last of them that has a weight, plus
        // one; 0 of none. The powers of 2 flush what is below the least float to 0, `.ftz`, far below the least share:
        // of `ex2.approx.f32`, ptxas 13.5 sets the shared memory's base in a register of the warp's under the compare
        // of its input with -126, so that a warp whose guess's power is less read past `runs`, misaligned.
        mov.f32(s, 0.0);
        mov.u32(last, 0);
        mov.u32(q, t);
        label(summing);
        setp.ge.u32(past, q, quads);
        if past {
            bra(summed);
        }
        for r in 0..8 {
            mad.lo.u32(e, size, r as u32, q);
            setp.lt.u32(has[r], e, quads);
            mad.lo.u32(xe, token, quads, e);
            mad.wide.u32(at, xe, 16, y);
            for j in 0..4 {
                mov.f32(vs[4 * r + j], 0.0);
            }
            if has[r] {
                ld.global.nc.v4.f32((vs[4 * r], vs[4 * r + 1], vs[4 * r + 2], vs[4 * r + 3]), [at]);
            }
        }
        for r in 0..8 {
            mad.lo.u32(e, size, r as u32, q);
            for j in 0..4 {
                mad.lo.u32(i, e, 4, j as u32);
                sub.rn.f32(d, vs[4 * r + j], m);
                mul.rn.f32(d, d, scale);
                ex2.approx.ftz.f32(w, d);
                setp.lt.and.u32(take, i, n, has[r]);
                setp.ne.and.u32(take, i, guess, take);
                setp.ge.and.f32(take, w, least, take);
                if take {
                    add.rn.f32(s, s, w);
                }
                setp.gt.and.f32(nonzero, w, 0.0, take);
                add.u32(plus, i, 1);
                if nonzero {
                    max.u32(last, last, plus);
                }
            }
        }
        mad.lo.u32(q, size, 8, q);
        bra(summing);
        label(summed);
        // The guess's weight, which each thread works out.
        mov.f32(wg, 0.0);
        mov.pred(has_g, 0);
        // A guess past the `n` is `n`, which a compare that does not hold keeps from wrapping where it is added.
        let g: u32;
        min.u32(g, guess, n);
        setp.gt.u32(past, g, n);
        if past {
            bra(weighed);
        }
        setp.lt.u32(has_g, g, n);
        mul.lo.u32(xe, token, quads);
        mad.lo.u32(xe, xe, 4, g);
        mad.wide.u32(at, xe, 4, y);
        if has_g {
            ld.global.nc.f32(lg, [at]);
            sub.rn.f32(d, lg, m);
            mul.rn.f32(d, d, scale);
            ex2.approx.ftz.f32(wg, d);
        }
        label(weighed);
        setp.lt.f32(past, wg, least);
        if past {
            mov.f32(wg, 0.0);
        }
        // Each warp's runs of its threads' sums, and then where each thread's starts, past the warps' before.
        mov.f32(run, s);
        for step in [1u32, 2, 4, 8, 16] {
            shfl.sync.up.b32(other, run, step, 0, 0xffffffff);
            setp.ge.u32(take, lane, step);
            if take {
                add.rn.f32(run, run, other);
            }
        }
        mov.u32(base, runs);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], run);
        bar.sync(0);
        mov.f32(before, 0.0);
        mov.f32(total, 0.0);
        for warp in 0..32u32 {
            let (there, earlier): (pred, pred);
            setp.lt.u32(there, 32 * warp, size);
            setp.lt.u32(earlier, 32 * warp + 31, t);
            if there {
                ld.shared.f32(other, [base + 128 * warp + 124]);
                add.rn.f32(total, total, other);
            }
            if earlier {
                add.rn.f32(before, before, other);
            }
        }
        sub.rn.f32(start, run, s);
        add.rn.f32(start, start, before);
        mov.u32(base, starts);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], start);
        bar.sync(0);
        // The guess taken, of its chance; else the point `p S` of the others' runs, and the thread whose run holds it.
        add.rn.f32(d, total, wg);
        mul.rn.f32(d, a, d);
        setp.lt.and.f32(taken, d, wg, has_g);
        mul.rn.f32(rr, p, total);
        add.u32(next_t, t, 1);
        setp.lt.u32(has_next, next_t, size);
        mov.f32(end, 3.4e38);
        mad.lo.u32(mine, next_t, 4, base);
        if has_next {
            ld.shared.f32(end, [mine]);
        }
        setp.le.f32(claims, start, rr);
        setp.lt.and.f32(claims, rr, end, claims);
        mov.u32(found, 0xffff_ffff);
        if !claims {
            bra(walked);
        }
        sub.rn.f32(rr, rr, start);
        mov.u32(q, t);
        label(walking);
        setp.ge.u32(past, q, quads);
        if past {
            bra(fell);
        }
        mad.lo.u32(xe, token, quads, q);
        mad.wide.u32(at, xe, 16, y);
        ld.global.nc.v4.f32((vs[0], vs[1], vs[2], vs[3]), [at]);
        for j in 0..4 {
            mad.lo.u32(i, q, 4, j as u32);
            sub.rn.f32(d, vs[j], m);
            mul.rn.f32(d, d, scale);
            ex2.approx.ftz.f32(w, d);
            setp.lt.u32(take, i, n);
            setp.ne.and.u32(take, i, guess, take);
            setp.ge.and.f32(take, w, least, take);
            setp.lt.and.f32(hit, rr, w, take);
            setp.eq.and.u32(hit, found, 0xffff_ffff, hit);
            if hit {
                mov.u32(found, i);
            }
            if take {
                sub.rn.f32(rr, rr, w);
            }
        }
        add.u32(q, q, size);
        bra(walking);
        label(fell);
        // Of rounding past the run's end, its last token that has a weight.
        setp.eq.u32(none, found, 0xffff_ffff);
        setp.gt.and.u32(none, last, 0, none);
        if none {
            sub.u32(found, last, 1);
        }
        label(walked);
        // The token the walk found, the least of any two; and the last that has a weight, the greatest.
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other_u, found, half, 31, 0xffffffff);
            min.u32(found, found, other_u);
            shfl.sync.bfly.b32(other_u, last, half, 31, 0xffffffff);
            max.u32(last, last, other_u);
        }
        mov.u32(base, founds);
        mad.lo.u32(mine, t, 4, base);
        st.shared.u32([mine], found);
        let base_l: u32;
        mov.u32(base_l, lasts);
        mad.lo.u32(mine, t, 4, base_l);
        st.shared.u32([mine], last);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        for warp in 1..32u32 {
            let there: pred;
            setp.lt.u32(there, 32 * warp, size);
            if there {
                ld.shared.u32(other_u, [base + 128 * warp]);
                min.u32(found, found, other_u);
                ld.shared.u32(other_u, [base_l + 128 * warp]);
                max.u32(last, last, other_u);
            }
        }
        setp.eq.u32(none, found, 0xffff_ffff);
        setp.gt.and.u32(none, last, 0, none);
        if none {
            sub.u32(found, last, 1);
        }
        if taken {
            mov.u32(found, guess);
        }
        mad.wide.u32(at, token, 4, best);
        st.global.u32([at], found);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// Numbers that are the same on every run, by xorshift, in [0, 1).
    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// The chances of `logits` at a temperature, of the weights at least `least` of the most likely's, in f64.
    fn chances(logits: &[f32], temperature: f64, least: f64) -> Vec<f64> {
        let m = logits.iter().fold(f32::MIN, |m, &l| m.max(l));
        let w: Vec<f64> = logits.iter().map(|&l| (f64::from(l - m) / temperature).exp()).collect();
        let w: Vec<f64> = w.into_iter().map(|w| if w < least { 0.0 } else { w }).collect();
        let sum: f64 = w.iter().sum();
        w.into_iter().map(|w| w / sum).collect()
    }

    /// `sample` of 4000 logits a token, of 2048 tokens a launch and 32 launches, by blocks of 2 warps, each thread 16
    /// runs, the greatest of the first warp's: of a step of no guess, of one of the most likely token, and of one of a
    /// token of a chance near 1%, the tokens as often as their chances say, by a chi-square within 6 standard
    /// deviations of its bins, and none of the floats past the 4000, which are the greatest. It runs where a GPU is.
    #[test]
    fn sample_draws_each_token_with_its_chance_of_a_guess_or_none() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, quads, tokens, launches) = (4000usize, 1024usize, 2048usize, 32);
        // The greatest, token 5, is of thread 1's runs, of the first warp, which each thread weighs its tokens by.
        let logit = |i: usize| if i == 5 { 9.0 } else { 8.0 * (0.37 * i as f32).sin() - 2.0 * (i % 7) as f32 };
        let row: Vec<f32> = (0..4 * quads).map(|i| if i < n { logit(i) } else { 50.0 }).collect();
        let temperature = 0.8;
        let p = chances(&row[..n], temperature, 0.0);
        let most = (0..n).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
        let near = (0..n).min_by(|&a, &b| (p[a] - 0.01).abs().total_cmp(&(p[b] - 0.01).abs())).unwrap();
        let y = cuda.upload(&row.repeat(tokens)).unwrap();
        let guesses = [u32::MAX, most as u32, near as u32];
        let mut counts = vec![vec![0usize; n]; 3];
        let mut uniform = numbers(7);
        let scale = std::f32::consts::LOG2_E / temperature as f32;
        for _ in 0..launches {
            let draws: Vec<u32> =
                (0..tokens).flat_map(|b| [guesses[b % 3], uniform().to_bits(), uniform().to_bits()]).collect();
            let draws = cuda.upload(&draws).unwrap();
            let mut best = cuda.upload(&vec![0u32; tokens]).unwrap();
            let grid = Grid::of([tokens, 1, 1], [64, 1, 1]);
            k.sample(grid, &y, &draws, &mut best, quads, n, scale, 0.0).unwrap();
            for (b, &t) in best.read().unwrap().iter().enumerate() {
                assert!((t as usize) < n, "token {t} of block {b}, past the {n}");
                counts[b % 3][t as usize] += 1;
            }
        }
        // Of the tokens that 5 draws or more are due, each a bin; the others one bin.
        for (g, counts) in counts.iter().enumerate() {
            let all = counts.iter().sum::<usize>() as f64;
            let (mut chi, mut bins, mut rest) = (0.0, 0usize, (0.0, 0.0));
            for (&c, &p) in counts.iter().zip(&p) {
                let due = all * p;
                if due < 5.0 {
                    rest = (rest.0 + c as f64, rest.1 + due);
                    continue;
                }
                chi += (c as f64 - due).powi(2) / due;
                bins += 1;
            }
            chi += (rest.0 - rest.1).powi(2) / rest.1.max(1.0);
            let df = bins as f64;
            assert!(chi <= df + 6.0 * (2.0 * df).sqrt(), "guess {}: chi-square {chi:.0} of {bins} bins", guesses[g]);
        }
    }

    /// Of `y`, the logits of `n` rows of 16-row tiles, the bounds that kernite-dense's `screen` gives of a sketch
    /// within `slack` of them: each row's product `p`, `slack / 2` off its logit at most; and of each tile, the
    /// greatest of its rows' `p - slack` and `p + slack`, `lo` and `hi`, -inf of a tile of none.
    fn bounds(y: &[f32], n: usize, slack: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let p: Vec<f32> = y.iter().enumerate().map(|(i, &v)| v + 0.5 * slack * (1.7 * i as f32).sin()).collect();
        let most = |t: usize, by: f32| (16 * t..(16 * t + 16).min(n)).fold(f32::NEG_INFINITY, |m, i| m.max(p[i] + by));
        let tiles = y.len() / 16;
        ((0..tiles).map(|t| most(t, -slack)).collect(), (0..tiles).map(|t| most(t, slack)).collect(), p)
    }

    /// `limit_drawn` and `drawn` of 3990 rows of 250 tiles, a soft cap of 30, bounds 0.05 off: of 6000 draws at a
    /// temperature of 0.8, and 6000 at 1.0 of a least share of 0.05, the token of the tiles kept the one of all tiles,
    /// as often as its chance says, by a chi-square within 6 standard deviations of its bins, and fewer tiles kept than
    /// all. It runs where a GPU is.
    #[test]
    fn drawn_of_the_tiles_kept_is_of_all_rows_and_of_each_tokens_chance() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, tiles, cap, draws_each) = (3990usize, 250usize, 30.0f32, 6000);
        let logit = |i: usize| if i == 5 { 9.0 } else { 8.0 * (0.37 * i as f32).sin() - 2.0 * (i % 7) as f32 };
        let y: Vec<f32> = (0..16 * tiles).map(|i| if i < n { logit(i) } else { 50.0 }).collect();
        let (lo, hi, sketched) = bounds(&y, n, 0.05);
        let capped: Vec<f32> = y[..n].iter().map(|&v| cap * (v / cap).tanh()).collect();
        let (y, lo, hi) = (cuda.upload(&y).unwrap(), cuda.upload(&lo).unwrap(), cuda.upload(&hi).unwrap());
        let (sketched, mut bound) = (cuda.upload(&sketched).unwrap(), cuda.upload(&[0.0f32]).unwrap());
        let xs = cuda.upload(&[0.0f32, 0.0, 1.0, 0.0]).unwrap();
        let (all, none) = (cuda.upload(&vec![1u32; tiles]).unwrap(), cuda.upload(&[f32::NEG_INFINITY]).unwrap());
        let (mut keep, mut best) = (cuda.upload(&vec![0u32; tiles]).unwrap(), cuda.upload(&[0u32]).unwrap());
        let grid = Grid::of([1, 1, 1], [1024, 1, 1]);
        let mut uniform = numbers(11);
        for (temperature, least) in [(0.8f32, 0.0f32), (1.0, 0.05)] {
            let scale = std::f32::consts::LOG2_E / temperature;
            let p = chances(&capped, f64::from(temperature), f64::from(least));
            let (mut counts, mut kept) = (vec![0usize; n], 0usize);
            for _ in 0..draws_each {
                let draws = cuda.upload(&[u32::MAX, uniform().to_bits(), uniform().to_bits()]).unwrap();
                k.limit_drawn(
                    grid, &lo, &hi, &sketched, &xs, &draws, &mut keep, &mut bound, tiles, n, scale, least, cap,
                )
                .unwrap();
                k.drawn(grid, &y, &keep, &draws, &bound, &mut best, tiles, n, scale, least, cap).unwrap();
                let token = best.read().unwrap()[0];
                kept += keep.read().unwrap().iter().filter(|&&k| k == 1).count();
                k.drawn(grid, &y, &all, &draws, &none, &mut best, tiles, n, scale, least, cap).unwrap();
                assert_eq!(best.read().unwrap()[0], token, "of the tiles kept and of all, at {temperature}");
                assert!((token as usize) < n, "token {token}, past the {n}");
                counts[token as usize] += 1;
            }
            let draws = draws_each as f64;
            let (mut chi, mut bins, mut rest) = (0.0, 0usize, (0.0, 0.0));
            for (&c, &p) in counts.iter().zip(&p) {
                let due = draws * p;
                if due < 5.0 {
                    rest = (rest.0 + c as f64, rest.1 + due);
                    continue;
                }
                chi += (c as f64 - due).powi(2) / due;
                bins += 1;
            }
            chi += (rest.0 - rest.1).powi(2) / rest.1.max(1.0);
            let df = bins as f64;
            assert!(chi <= df + 6.0 * (2.0 * df).sqrt(), "at {temperature}: chi-square {chi:.0} of {bins} bins");
            let kept = kept as f64 / draws;
            eprintln!("at {temperature}, least {least}: {kept:.1} tiles of {tiles} kept a draw");
            assert!(kept < tiles as f64, "at {temperature}: every tile kept");
        }
    }

    /// `limit_drawn` and `drawn` at the ends: of an input whose norm is not finite, every tile kept; of logits that are
    /// not numbers, `u32::MAX`; of one logit far past the others, at a temperature of 0.01 or a least share of 0.5,
    /// that one, and of a least share of 0 at a temperature of 1 not always it. It runs where a GPU is.
    #[test]
    fn drawn_at_the_ends() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, tiles, cap, top) = (12_000usize, 750usize, 30.0f32, 7_777usize);
        let mut row: Vec<f32> = (0..16 * tiles).map(|i| if i < n { (i % 13) as f32 * 0.3 } else { 100.0 }).collect();
        row[top] = 6.0;
        let grid = Grid::of([1, 1, 1], [1024, 1, 1]);
        let (mut keep, mut best) = (cuda.upload(&vec![0u32; tiles]).unwrap(), cuda.upload(&[7u32]).unwrap());
        let mut bound = cuda.upload(&[0.0f32]).unwrap();
        let mut draw = |y: &[f32], norm: f32, temperature: f32, least: f32, seed: f32| -> (u32, usize) {
            let (lo, hi, p) = bounds(y, n, 0.01);
            let (lo, hi, y) = (cuda.upload(&lo).unwrap(), cuda.upload(&hi).unwrap(), cuda.upload(y).unwrap());
            let p = cuda.upload(&p).unwrap();
            let xs = cuda.upload(&[0.0f32, 0.0, norm, 0.0]).unwrap();
            let draws = cuda.upload(&[u32::MAX, seed.to_bits(), (seed / 3.0).to_bits()]).unwrap();
            let scale = std::f32::consts::LOG2_E / temperature;
            k.limit_drawn(grid, &lo, &hi, &p, &xs, &draws, &mut keep, &mut bound, tiles, n, scale, least, cap).unwrap();
            k.drawn(grid, &y, &keep, &draws, &bound, &mut best, tiles, n, scale, least, cap).unwrap();
            (best.read().unwrap()[0], keep.read().unwrap().iter().filter(|&&k| k == 1).count())
        };
        assert_eq!(draw(&row, f32::INFINITY, 1.0, 0.0, 0.25).1, tiles, "of a norm not finite");
        let nan = vec![f32::NAN; 16 * tiles];
        assert_eq!(draw(&nan, 1.0, 1.0, 0.0, 0.25).0, u32::MAX, "of logits that are not numbers");
        let seeds = [0.1f32, 0.3, 0.5, 0.7, 0.9];
        for &seed in &seeds {
            assert_eq!(draw(&row, 1.0, 0.01, 0.0, seed).0, top as u32, "at a temperature of 0.01");
            assert_eq!(draw(&row, 1.0, 1.0, 0.5, seed).0, top as u32, "of a least share of 0.5");
        }
        let others = seeds.iter().filter(|&&s| draw(&row, 1.0, 1.0, 0.0, s).0 != top as u32).count();
        assert!(others > 0, "of a least share of 0 at a temperature of 1, the top alone");
    }

    /// `sample` of a vocabulary of 201000 of 50272 runs, by blocks of 1024 threads: one logit of 30 and the others of
    /// -30, and the floats past the 201000 of 100. Of no guess and `p` 0, token 0's thread's first, token 0; of `p`
    /// near 1, the one of 30. A guess of a chance near 0 is taken of `a` 0, and not of `a` 0.5, nor where its weight is
    /// less than the least, nor at a temperature of 0.01, where its weight is less than the least float, which each
    /// thread of a warp works out alike; a guess past the vocabulary is none, and of logits of no weight the token is
    /// `u32::MAX`. It runs where a GPU is.
    #[test]
    fn sample_at_the_ends_of_the_draws() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (n, quads, top) = (201_000usize, 50_272usize, 123_457usize);
        let mut row: Vec<f32> = (0..4 * quads).map(|i| if i < n { -30.0 } else { 100.0 }).collect();
        row[top] = 30.0;
        let nan = vec![f32::NAN; 4 * quads];
        // guess, a, p, least, temperature, logits, the token
        type Case<'a> = (u32, f32, f32, f32, f32, &'a [f32], u32);
        let cases: [Case; 10] = [
            (u32::MAX, 0.0, 0.0, 0.0, 1.0, &row, 0),
            (u32::MAX, 0.0, 0.999, 0.0, 1.0, &row, top as u32),
            (top as u32, 0.999, 0.0, 0.0, 1.0, &row, top as u32),
            (17, 0.0, 0.999, 0.0, 1.0, &row, 17),
            (17, 0.5, 0.999, 0.0, 1.0, &row, top as u32),
            (17, 0.0, 0.0, 0.5, 1.0, &row, top as u32),
            (17, 0.0, 0.0, 0.0, 0.01, &row, top as u32),
            (u32::MAX, 0.0, 0.0, 0.5, 1.0, &row, top as u32),
            ((n + 5) as u32, 0.0, 0.999, 0.0, 1.0, &row, top as u32),
            (u32::MAX, 0.3, 0.3, 0.0, 1.0, &nan, u32::MAX),
        ];
        for (c, &(guess, a, p, least, temperature, logits, want)) in cases.iter().enumerate() {
            let y = cuda.upload(logits).unwrap();
            let draws = cuda.upload(&[guess, a.to_bits(), p.to_bits()]).unwrap();
            let mut best = cuda.upload(&[7u32]).unwrap();
            let grid = Grid::of([1, 1, 1], [1024, 1, 1]);
            let scale = std::f32::consts::LOG2_E / temperature;
            k.sample(grid, &y, &draws, &mut best, quads, n, scale, least).unwrap();
            assert_eq!(best.read().unwrap(), [want], "case {c}");
        }
    }
}
