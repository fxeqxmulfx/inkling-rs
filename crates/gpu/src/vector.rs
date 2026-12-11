//! The vector math of a step: norms, the residual mixes, and the like. A block of 256 threads has a token's vector, and
//! each thread the channels `tid.x + 256 j` of it, so that it writes only its own; what a block needs of all channels,
//! a sum, it trades through shared memory, each thread's in its own word, between barriers. The tokens of a batch are
//! along `ctaid.z`.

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

    /// `y = x / sqrt(mean(x²) + eps) w` of the `ctaid.z`th vector of `n` floats of `x`, of `tokens`, into `y` at
    /// `stride` floats from the vector before's, `n` at least, by a block of whole warps, 1024 threads at most.
    pub extern "ptx-kernel" fn rms_norm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: u32,
        tokens: u32,
        stride: u32,
        eps: f32,
    ) {
        let sums: shared<[f32; 1024]>;
        let (t, s, i, e, base, out, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (v, ss, f, g): (f32, f32, f32, f32);
        let (at, at_w): (u64, u64);
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(base, ctaid.z);
        setp.ge.u32(past, base, tokens);
        if past {
            ret();
        }
        mul.lo.u32(out, base, stride);
        mul.lo.u32(base, base, n);
        // 4 values at a time, `s` apart, whose loads the thread makes before it takes any.
        mov.f32(ss, 0.0);
        mov.u32(i, t);
        label(squares);
        setp.ge.u32(past, i, n);
        if past {
            bra(summed);
        }
        let vs: [f32; 4];
        for u in 0..4 {
            let (j, has): (u32, pred);
            mad.lo.u32(j, s, u as u32, i);
            setp.lt.u32(has, j, n);
            add.u32(e, base, j);
            mad.wide.u32(at, e, 4, x);
            mov.f32(vs[u], 0.0);
            if has {
                ld.global.nc.f32(vs[u], [at]);
            }
        }
        for u in 0..4 {
            fma.rn.f32(ss, vs[u], vs[u], ss);
        }
        mad.lo.u32(i, s, 4, i);
        bra(squares);
        label(summed);
        warp_sum(ss);
        mov.u32(mine, sums);
        setp.ge.u32(past, t, 1024);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, mine);
        st.shared.f32([mine], ss);
        label(stored);
        bar.sync(0);
        // The first lane's sum of each of the block's warps, 32 at most.
        mov.u32(mine, sums);
        mov.f32(ss, 0.0);
        for k in 0..32 {
            let has: pred;
            setp.lt.u32(has, 32 * k as u32, s);
            if has {
                ld.shared.f32(v, [mine + 128 * k as u32]);
                add.rn.f32(ss, ss, v);
            }
        }
        cvt.rn.f32.u32(f, n);
        div.rn.f32(ss, ss, f);
        add.rn.f32(ss, ss, eps);
        sqrt.rn.f32(ss, ss);
        rcp.rn.f32(f, ss);
        mov.u32(i, t);
        label(scaled);
        setp.ge.u32(past, i, n);
        if past {
            bra(done);
        }
        setp.ge.u32(past, i, stride);
        if past {
            bra(done);
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 4, x);
        mad.wide.u32(at_w, i, 4, w);
        ld.global.nc.f32(v, [at]);
        ld.global.nc.f32(g, [at_w]);
        mul.rn.f32(v, v, f);
        mul.rn.f32(v, v, g);
        add.u32(e, out, i);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
        add.u32(i, i, s);
        bra(scaled);
        label(done);
    }

    /// `out`, the mix of the `S` states of `stack` by query `ctaid.y` of `q`, for token `ctaid.z` of `tokens`: state
    /// `j` of the token is row `j * tokens + ctaid.z` of `stack`, the query's output row `ctaid.y * tokens + ctaid.z`
    /// of `out`, of `quads` runs of 4 floats each. A thread takes runs `tid.x` and every `ntid.x` after, of a block of
    /// whole warps, 512 threads at most, so that a block of 512 reads a row of 2304 floats in two rounds. It keeps the
    /// states' runs of its first two rounds in registers, from the sums to the mix, and reads those of others again.
    #[instances(1, 2, 3, 4, 5, 6)]
    pub extern "ptx-kernel" fn mix<const S: usize>(
        stack: *const f32,
        q: *const f32,
        out: *mut f32,
        quads: u32,
        tokens: u32,
        queries: u32,
    ) {
        let sums: shared<[f32; 6144]>;
        let (t, s, i, e, token, query, row, base, mine): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let v: f32;
        let (at, at_q): (u64, u64);
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(token, ctaid.z);
        mov.u32(query, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        setp.ge.u32(past, query, queries);
        if past {
            ret();
        }
        let (ss, dq, c): ([f32; S], [f32; S], [f32; S]);
        for j in 0..S {
            mov.f32(ss[j], 0.0);
            mov.f32(dq[j], 0.0);
        }
        // The runs of the first two rounds, which the mix takes again: those of runs below `ntid.x`, and below twice it.
        let (twice, cur, first, second): (u32, [f32; 4 * S], [f32; 4 * S], [f32; 4 * S]);
        let (is_first, is_second, again): (pred, pred, pred);
        for k in 0..4 * S {
            mov.f32(cur[k], 0.0);
            mov.f32(first[k], 0.0);
            mov.f32(second[k], 0.0);
        }
        add.u32(twice, s, s);
        mov.u32(i, t);
        label(sums_of);
        setp.ge.u32(past, i, quads);
        if past {
            bra(summed);
        }
        let w: [f32; 4];
        mad.lo.u32(e, query, quads, i);
        mad.wide.u32(at_q, e, 16, q);
        ld.global.nc.v4.f32((w[0], w[1], w[2], w[3]), [at_q]);
        for j in 0..S {
            mad.lo.u32(row, tokens, j as u32, token);
            mad.lo.u32(e, row, quads, i);
            mad.wide.u32(at, e, 16, stack);
            ld.global.nc.v4.f32((cur[4 * j], cur[4 * j + 1], cur[4 * j + 2], cur[4 * j + 3]), [at]);
            for u in 0..4 {
                fma.rn.f32(ss[j], cur[4 * j + u], cur[4 * j + u], ss[j]);
                fma.rn.f32(dq[j], cur[4 * j + u], w[u], dq[j]);
            }
        }
        setp.lt.u32(is_first, i, s);
        setp.lt.u32(is_second, i, twice);
        for k in 0..4 * S {
            if is_first {
                mov.f32(first[k], cur[k]);
            }
            if is_second {
                mov.f32(second[k], cur[k]);
            }
        }
        add.u32(i, i, s);
        bra(sums_of);
        label(summed);
        // Each thread's sums in words of its own, 512 a sum; then the first lane's of each warp, 16 at most.
        mov.u32(base, sums);
        for j in 0..S {
            warp_sum(ss[j]);
            warp_sum(dq[j]);
        }
        setp.ge.u32(past, t, 512);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        for j in 0..S {
            st.shared.f32([mine + 4096 * j], ss[j]);
            st.shared.f32([mine + 4096 * j + 2048], dq[j]);
        }
        label(stored);
        bar.sync(0);
        // Lane `l` of each warp adds up sum `l`, of the 2 S, in order: `x . x` of state `j` at `2 j` and `x . q` at
        // `2 j + 1`; and lane `j` the weight of state `j`, each step as one thread did all: the score `(x . q) rs /
        // sqrt(n)`, `rs` the inverse of the state's rms, then the softmax of the scores, times `rs`. A lane past the
        // sums adds none, and one past the states works out the last's.
        let (lane, l, from, src, n): (u32, u32, u32, u32, u32);
        let (tot, mine_ss, mine_dq, nf, root): (f32, f32, f32, f32, f32);
        let (rs, cj, best, sum, ej): (f32, f32, f32, f32, f32);
        let got: [f32; S];
        and.b32(lane, t, 31);
        mov.f32(tot, 0.0);
        setp.ge.u32(past, lane, 2 * S as u32);
        if past {
            bra(added);
        }
        mad.lo.u32(from, lane, 2048, base);
        for k in 0..16 {
            let has: pred;
            setp.lt.u32(has, 32 * k as u32, s);
            if has {
                ld.shared.f32(v, [from + 128 * k]);
                add.rn.f32(tot, tot, v);
            }
        }
        label(added);
        min.u32(l, lane, S as u32 - 1);
        shl.b32(src, l, 1);
        shfl.sync.idx.b32(mine_ss, tot, src, 31, 0xffffffff);
        add.u32(src, src, 1);
        shfl.sync.idx.b32(mine_dq, tot, src, 31, 0xffffffff);
        shl.b32(n, quads, 2);
        cvt.rn.f32.u32(nf, n);
        sqrt.rn.f32(root, nf);
        div.rn.f32(rs, mine_ss, nf);
        add.rn.f32(rs, rs, 1e-6);
        sqrt.rn.f32(rs, rs);
        rcp.rn.f32(rs, rs);
        mul.rn.f32(cj, mine_dq, rs);
        div.rn.f32(cj, cj, root);
        for j in 0..S {
            shfl.sync.idx.b32(got[j], cj, j as u32, 31, 0xffffffff);
        }
        mov.f32(best, got[0]);
        for j in 1..S {
            max.f32(best, best, got[j]);
        }
        sub.rn.f32(ej, cj, best);
        mul.rn.f32(ej, ej, 1.442_695);
        ex2.approx.f32(ej, ej);
        for j in 0..S {
            shfl.sync.idx.b32(got[j], ej, j as u32, 31, 0xffffffff);
        }
        mov.f32(sum, 0.0);
        for j in 0..S {
            add.rn.f32(sum, sum, got[j]);
        }
        div.rn.f32(cj, ej, sum);
        mul.rn.f32(cj, cj, rs);
        for j in 0..S {
            shfl.sync.idx.b32(c[j], cj, j as u32, 31, 0xffffffff);
        }
        mov.u32(i, t);
        label(mixed);
        setp.ge.u32(past, i, quads);
        if past {
            bra(done);
        }
        setp.lt.u32(is_first, i, s);
        setp.lt.u32(is_second, i, twice);
        setp.ge.u32(again, i, twice);
        for k in 0..4 * S {
            if is_second {
                mov.f32(cur[k], second[k]);
            }
            if is_first {
                mov.f32(cur[k], first[k]);
            }
        }
        let y: [f32; 4];
        for u in 0..4 {
            mov.f32(y[u], 0.0);
        }
        for j in 0..S {
            mad.lo.u32(row, tokens, j as u32, token);
            mad.lo.u32(e, row, quads, i);
            mad.wide.u32(at, e, 16, stack);
            if again {
                ld.global.nc.v4.f32((cur[4 * j], cur[4 * j + 1], cur[4 * j + 2], cur[4 * j + 3]), [at]);
            }
            for u in 0..4 {
                fma.rn.f32(y[u], c[j], cur[4 * j + u], y[u]);
            }
        }
        mad.lo.u32(row, query, tokens, token);
        mad.lo.u32(e, row, quads, i);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (y[0], y[1], y[2], y[3]));
        add.u32(i, i, s);
        bra(mixed);
        label(done);
    }

    /// The words `at_j` of `x` `[n]` that are below `n` set to `to_j`, of the 8 pairs, the last where two name one word,
    /// in the order of the queue's work: so the host writes a few words with no copy, which waits behind the copies
    /// over the bus that run beside the kernels. A thread a word, `ctaid.x ntid.x + tid.x`, which it writes where a
    /// pair names it.
    pub extern "ptx-kernel" fn set_words(
        x: *mut u32,
        n: u32,
        at_0: u32,
        to_0: u32,
        at_1: u32,
        to_1: u32,
        at_2: u32,
        to_2: u32,
        at_3: u32,
        to_3: u32,
        at_4: u32,
        to_4: u32,
        at_5: u32,
        to_5: u32,
        at_6: u32,
        to_6: u32,
        at_7: u32,
        to_7: u32,
    ) {
        let (b, size, t, i, v): (u32, u32, u32, u32, u32);
        let (past, named): (pred, pred);
        let at: u64;
        mov.u32(b, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, b, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mov.u32(v, 0);
        setp.ne.u32(named, 0, 0);
        take(i, at_0, to_0, v, named);
        take(i, at_1, to_1, v, named);
        take(i, at_2, to_2, v, named);
        take(i, at_3, to_3, v, named);
        take(i, at_4, to_4, v, named);
        take(i, at_5, to_5, v, named);
        take(i, at_6, to_6, v, named);
        take(i, at_7, to_7, v, named);
        mad.wide.u32(at, i, 4, x);
        if named {
            st.global.u32([at], v);
        }
    }

    /// Of word `i`, `t` into `v` and `named` set, where `a` names it.
    fn take(i: u32, a: u32, t: u32, v: u32, named: pred) {
        let hit: pred;
        setp.eq.u32(hit, a, i);
        selp.u32(v, t, v, hit);
        or.pred(named, named, hit);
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

    /// The `count` controllers of the loop, each of the `tokens`: `out = cur - tanh(f) cur + tanh(g) msg` of each of
    /// the `n` channels, where `f` and `g` are the channel's rows of the controller's `fg`, BF16 `[2][n][64]`, forget's
    /// then gain's, times the token's 64 floats of `gate` for it, summed in order. `msg` and `out` are
    /// `[count][tokens][n]`, `gate` `[tokens][count][64]`; a token's `cur` is `n` floats on from the one before, a
    /// controller's `cs` on, and its `fg` `fgs` runs of 4 words on. A thread a channel of a token, the token along y
    /// and the controller along z; it makes all its loads before it sums, so that it waits for them at once.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn control(
        cur: *const f32,
        msg: *const f32,
        gate: *const f32,
        fg: *const u32,
        out: *mut f32,
        n: u32,
        tokens: u32,
        count: u32,
        cs: u32,
        fgs: u32,
    ) {
        let (block, size, t, i, e, k, tok, c, row): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(tok, block, size, t);
        mov.u32(c, ctaid.z);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        setp.ge.u32(past, c, count);
        if past {
            ret();
        }
        // All its loads first, so that it waits for them at once: its rows of `fg`, its input and message, and the
        // token's gates, which the two rows share.
        let (at, at_g): (u64, u64);
        let (w, g): ([u32; 64], [f32; 64]);
        for m in 0..2 {
            for q in 0..8 {
                let r = 32 * m + 4 * q;
                mad.lo.u32(e, n, m as u32, i);
                mad.lo.u32(e, e, 8, q as u32);
                mad.lo.u32(e, c, fgs, e);
                mad.wide.u32(at, e, 16, fg);
                ld.global.nc.v4.u32((w[r], w[r + 1], w[r + 2], w[r + 3]), [at]);
            }
        }
        let (x, v, y): (f32, f32, f32);
        mad.lo.u32(row, tok, n, i);
        mad.lo.u32(row, c, cs, row);
        mad.wide.u32(at, row, 4, cur);
        ld.global.nc.f32(x, [at]);
        mad.lo.u32(row, c, tokens, tok);
        mad.lo.u32(row, row, n, i);
        mad.wide.u32(at, row, 4, msg);
        ld.global.nc.f32(v, [at]);
        for q in 0..8 {
            let r = 8 * q;
            mad.lo.u32(k, tok, count, c);
            mad.lo.u32(k, k, 8, q as u32);
            mad.wide.u32(at_g, k, 32, gate);
            ld.global.nc.v4.f32((g[r], g[r + 1], g[r + 2], g[r + 3]), [at_g]);
            ld.global.nc.v4.f32((g[r + 4], g[r + 5], g[r + 6], g[r + 7]), [at_g + 16]);
        }
        let sum: [f32; 2];
        for m in 0..2 {
            mov.f32(sum[m], 0.0);
            for q in 0..8 {
                for j in 0..4 {
                    let (bits, f): (u32, f32);
                    let word = w[32 * m + 4 * q + j];
                    shl.b32(bits, word, 16);
                    mov.b32(f, bits);
                    fma.rn.f32(sum[m], f, g[8 * q + 2 * j], sum[m]);
                    and.b32(bits, word, 0xffff_0000);
                    mov.b32(f, bits);
                    fma.rn.f32(sum[m], f, g[8 * q + 2 * j + 1], sum[m]);
                }
            }
            tanh(sum[m]);
        }
        neg.f32(sum[0], sum[0]);
        fma.rn.f32(y, sum[0], x, x);
        fma.rn.f32(y, sum[1], v, y);
        mad.wide.u32(at, row, 4, out);
        st.global.f32([at], y);
    }

    /// The short convolution of an input `x`, with `h` the 3 inputs before it, oldest first, and the weights `w`:
    /// `(w0 h0 + w1 h1 + w2 h2 + w3 x + x t0 + h2 t1 + h1 t2 + h0 t3 + x) scale`, of the taps `t` (0 where there are
    /// none), into `y`.
    fn conv(y: f32, x: f32, h: [f32; 3], w: [f32; 4], t: [f32; 4], scale: f32) {
        mul.rn.f32(y, w[0], h[0]);
        fma.rn.f32(y, w[1], h[1], y);
        fma.rn.f32(y, w[2], h[2], y);
        fma.rn.f32(y, w[3], x, y);
        fma.rn.f32(y, x, t[0], y);
        fma.rn.f32(y, h[2], t[1], y);
        fma.rn.f32(y, h[1], t[2], y);
        fma.rn.f32(y, h[0], t[3], y);
        add.rn.f32(y, y, x);
        mul.rn.f32(y, y, scale);
    }

    /// The short convolution of `a`, `[n]`, with its ring of the 3 inputs before, oldest first, and its 4 weights, each
    /// `[n][4]`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`, added to `x` where `add` is 1 and written over it where it
    /// is 0. `a` joins the ring. A thread a channel.
    pub extern "ptx-kernel" fn conv_res(
        a: *const f32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        n: u32,
        scale: f32,
        add: u32,
    ) {
        let (block, size, t, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (y, v, old, z): (f32, f32, f32, f32);
        let (h, wt, taps): ([f32; 3], [f32; 4], [f32; 4]);
        let at: u64;
        mad.wide.u32(at, i, 4, a);
        ld.global.nc.f32(v, [at]);
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
        conv(y, v, h, wt, taps, scale);
        st.global.v4.f32([at], (h[1], h[2], v, z));
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(old, [at]);
        let keep: pred;
        setp.ne.u32(keep, add, 0);
        if keep {
            add.rn.f32(y, y, old);
        }
        st.global.f32([at], y);
    }

    /// The attention's inputs of `tokens` tokens each alone, a launch of a grid `[11][24][tokens]` of blocks of 128,
    /// each `ctaid.x` a part of the work for head `ctaid.y`, of token `ctaid.z` where the work is a token's. A token's
    /// rows of `kproj`, `vproj`, `qx` and `rx` are `stride` floats past the one's before, and of `ktaps` and `vtaps`
    /// `kstride` and `vstride`, 0 where the tokens share their taps. Blocks `ctaid.x < 8` the relative bias of each
    /// distance `d` from `128 ctaid.x` below `extent`, at most 1024, and head `h`, `bias[d][h] = r[h] . rproj[.][d]`:
    /// `r` the head's 16 floats of `rx` times `rs`, clipped to the norm `rclip`, times the token's `post`, and `rproj`
    /// the BF16 profiles `[16][extent]`, a token's biases `24 extent` floats past the one's before. Block 8 the head's
    /// 128 floats of `qx` times `qs`, clipped to the norm `clip`, times `post`, into the token's of `q`,
    /// `[tokens][24][128]`. Block 9 of token 0 the K of kv head `ctaid.y < 8` of each token in turn, a thread a channel
    /// of its 128: the short convolution of `kproj` `[1024]` with its ring `kring` and weights `kw`, `[1024][4]`, and
    /// the head's 4 taps `ktaps` `[8][4]`, times `cscale`, clipped to the norm `clip`, into the row of `kcache`
    /// `[rows][1024]` of the token's position as f16: token 0's `row`, and down, round from `rows - 1` past row 0. The
    /// token's input joins the ring, which `khist` is given as well, `[tokens][slots][1024][4]` of rings, or the last
    /// token's alone where `slots` is 0. Block 10 its V so, over its rms with `eps`.
    pub extern "ptx-kernel" fn prep(
        kproj: *const f32,
        ktaps: *const f32,
        kw: *const f32,
        kring: *mut f32,
        khist: *mut f32,
        kcache: *mut u16,
        vproj: *const f32,
        vtaps: *const f32,
        vw: *const f32,
        vring: *mut f32,
        vhist: *mut f32,
        vcache: *mut u16,
        qx: *const f32,
        qs: *const f32,
        rx: *const f32,
        rs: *const f32,
        post: *const f32,
        q: *mut f32,
        rproj: *const u16,
        bias: *mut f32,
        tokens: u32,
        stride: u32,
        kstride: u32,
        vstride: u32,
        slots: u32,
        row: u32,
        rows: u32,
        extent: u32,
        cscale: f32,
        clip: f32,
        rclip: f32,
        eps: f32,
    ) {
        let sums: shared<[f32; 128]>;
        let (bx, by, bz, t, base, i, e, k, mine): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (role, inside): (pred, pred);
        let at: u64;
        mov.u32(bx, ctaid.x);
        mov.u32(by, ctaid.y);
        mov.u32(bz, ctaid.z);
        mov.u32(t, tid.x);
        mov.u32(base, sums);
        setp.lt.u32(inside, t, 128);
        setp.ge.u32(role, by, 24);
        if role {
            ret();
        }
        setp.ge.u32(role, bz, tokens);
        if role {
            ret();
        }
        // The relative bias of distance `d` and head `by`, of the head's relative state clipped, which each thread
        // works out for itself, its norm summed in the order of `clip_r`'s lanes.
        setp.ge.u32(role, bx, 8);
        if role {
            bra(queries);
        }
        {
            let (d, bits, own): (u32, u32, u32);
            let past: pred;
            mad.lo.u32(d, bx, 128, t);
            setp.ge.u32(past, d, extent);
            if past {
                ret();
            }
            let (rv, sq, sv, f, p, sum, pv): ([f32; 16], [f32; 16], f32, f32, f32, f32, f32);
            let pr: u16;
            for j in 0..16 {
                mad.lo.u32(e, by, 16, j as u32);
                mad.lo.u32(own, bz, stride, e);
                mad.wide.u32(at, own, 4, rx);
                ld.global.nc.f32(rv[j], [at]);
                mad.wide.u32(at, e, 4, rs);
                ld.global.nc.f32(sv, [at]);
                mul.rn.f32(rv[j], rv[j], sv);
                mul.rn.f32(sq[j], rv[j], rv[j]);
            }
            for half in [8usize, 4, 2, 1] {
                for j in 0..half {
                    add.rn.f32(sq[j], sq[j], sq[j + half]);
                }
            }
            sqrt.rn.f32(f, sq[0]);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, rclip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mad.wide.u32(at, bz, 4, post);
            ld.global.nc.f32(p, [at]);
            mul.rn.f32(f, f, p);
            mov.f32(sum, 0.0);
            for j in 0..16 {
                mov.u32(k, j as u32);
                mad.lo.u32(e, k, extent, d);
                mad.wide.u32(at, e, 2, rproj);
                ld.global.nc.u16(pr, [at]);
                cvt.u32.u16(bits, pr);
                shl.b32(bits, bits, 16);
                mov.b32(pv, bits);
                mul.rn.f32(sv, rv[j], f);
                fma.rn.f32(sum, sv, pv, sum);
            }
            mad.lo.u32(e, d, 24, by);
            mul.lo.u32(own, extent, 24);
            mad.lo.u32(e, bz, own, e);
            mad.wide.u32(at, e, 4, bias);
            st.global.f32([at], sum);
            ret();
        }
        // The queries of head `by`, clipped.
        label(queries);
        setp.gt.u32(role, bx, 8);
        if role {
            bra(keys);
        }
        {
            let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
            mad.lo.u32(i, by, 128, t);
            mov.f32(v, 0.0);
            mov.f32(sc, 0.0);
            mad.lo.u32(e, bz, stride, i);
            mad.wide.u32(at, e, 4, qx);
            if inside {
                ld.global.nc.f32(v, [at]);
            }
            mad.wide.u32(at, i, 4, qs);
            if inside {
                ld.global.nc.f32(sc, [at]);
            }
            mul.rn.f32(v, v, sc);
            mul.rn.f32(sq, v, v);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for j in 0..4 {
                ld.shared.f32(w, [base + 128 * j]);
                add.rn.f32(sq, sq, w);
            }
            sqrt.rn.f32(f, sq);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, clip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mad.wide.u32(at, bz, 4, post);
            ld.global.nc.f32(p, [at]);
            mul.rn.f32(f, f, p);
            mul.rn.f32(v, v, f);
            mad.lo.u32(e, bz, 3072, i);
            mad.wide.u32(at, e, 4, q);
            if inside {
                st.global.f32([at], v);
            }
            ret();
        }
        // K and V, of each token in turn, by the blocks of token 0.
        label(keys);
        setp.gt.u32(role, bx, 10);
        if role {
            ret();
        }
        setp.ge.u32(role, by, 8);
        if role {
            ret();
        }
        setp.ge.u32(role, bz, 1);
        if role {
            ret();
        }
        setp.gt.u32(role, bx, 9);
        if role {
            bra(values);
        }
        // The K of kv head `by`.
        {
            let (y, x, sq, v, f, z): (f32, f32, f32, f32, f32, f32);
            let (tp, h, wt): ([f32; 4], [f32; 3], [f32; 4]);
            let (j, r): (u32, u32);
            let past: pred;
            mad.lo.u32(i, by, 128, t);
            for n in 0..4 {
                mov.f32(wt[n], 0.0);
            }
            for n in 0..3 {
                mov.f32(h[n], 0.0);
            }
            mov.f32(z, 0.0);
            mad.wide.u32(at, i, 16, kw);
            if inside {
                ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
            }
            mad.wide.u32(at, i, 16, kring);
            if inside {
                ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
            }
            mov.u32(j, 0);
            label(key_tokens);
            setp.ge.u32(past, j, tokens);
            if past {
                bra(keys_done);
            }
            for n in 0..4 {
                mad.lo.u32(e, by, 4, n as u32);
                mad.lo.u32(e, j, kstride, e);
                mad.wide.u32(at, e, 4, ktaps);
                ld.global.nc.f32(tp[n], [at]);
            }
            mov.f32(x, 0.0);
            mad.lo.u32(e, j, stride, i);
            mad.wide.u32(at, e, 4, kproj);
            if inside {
                ld.global.nc.f32(x, [at]);
            }
            conv(y, x, h, wt, tp, cscale);
            mul.rn.f32(sq, y, y);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for n in 0..4 {
                ld.shared.f32(v, [base + 128 * n]);
                add.rn.f32(sq, sq, v);
            }
            // clip / (|k| + 1e-6), at most 1.
            sqrt.rn.f32(f, sq);
            add.rn.f32(f, f, 1e-6);
            div.rn.f32(f, clip, f);
            min.f32(f, f, 1.0);
            max.f32(f, f, 0.0);
            mul.rn.f32(y, y, f);
            let half: f16;
            cvt.rn.f16.f32(half, y);
            // The row of the token's position: the rows go down from token 0's, and past row 0 on from the last.
            setp.gt.u32(past, j, row);
            if past {
                bra(key_wrapped);
            }
            sub.u32(r, row, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, kcache);
            if inside {
                st.global.b16([at], half);
            }
            bra(key_stored);
            label(key_wrapped);
            add.u32(r, row, rows);
            sub.u32(r, r, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, kcache);
            if inside {
                st.global.b16([at], half);
            }
            label(key_stored);
            mov.f32(h[0], h[1]);
            mov.f32(h[1], h[2]);
            mov.f32(h[2], x);
            mul.lo.u32(e, j, slots);
            mul.lo.u32(e, e, 4096);
            mad.lo.u32(e, i, 4, e);
            mad.wide.u32(at, e, 4, khist);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            // Each thread's sum of the round is read before the next round's.
            bar.sync(0);
            add.u32(j, j, 1);
            bra(key_tokens);
            label(keys_done);
            mad.wide.u32(at, i, 16, kring);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            ret();
        }
        // The V of kv head `by`.
        label(values);
        {
            let (y, x, sq, v, f, z): (f32, f32, f32, f32, f32, f32);
            let (tp, h, wt): ([f32; 4], [f32; 3], [f32; 4]);
            let (j, r): (u32, u32);
            let past: pred;
            mad.lo.u32(i, by, 128, t);
            for n in 0..4 {
                mov.f32(wt[n], 0.0);
            }
            for n in 0..3 {
                mov.f32(h[n], 0.0);
            }
            mov.f32(z, 0.0);
            mad.wide.u32(at, i, 16, vw);
            if inside {
                ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
            }
            mad.wide.u32(at, i, 16, vring);
            if inside {
                ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
            }
            mov.u32(j, 0);
            label(value_tokens);
            setp.ge.u32(past, j, tokens);
            if past {
                bra(values_done);
            }
            for n in 0..4 {
                mad.lo.u32(e, by, 4, n as u32);
                mad.lo.u32(e, j, vstride, e);
                mad.wide.u32(at, e, 4, vtaps);
                ld.global.nc.f32(tp[n], [at]);
            }
            mov.f32(x, 0.0);
            mad.lo.u32(e, j, stride, i);
            mad.wide.u32(at, e, 4, vproj);
            if inside {
                ld.global.nc.f32(x, [at]);
            }
            conv(y, x, h, wt, tp, cscale);
            mul.rn.f32(sq, y, y);
            warp_sum(sq);
            mad.lo.u32(mine, t, 4, base);
            if inside {
                st.shared.f32([mine], sq);
            }
            bar.sync(0);
            mov.f32(sq, 0.0);
            for n in 0..4 {
                ld.shared.f32(v, [base + 128 * n]);
                add.rn.f32(sq, sq, v);
            }
            // 1 / sqrt(mean(v²) + eps).
            mul.rn.f32(f, sq, 0.007_812_5);
            add.rn.f32(f, f, eps);
            sqrt.rn.f32(f, f);
            rcp.rn.f32(f, f);
            mul.rn.f32(y, y, f);
            let half: f16;
            cvt.rn.f16.f32(half, y);
            // The row of the token's position: the rows go down from token 0's, and past row 0 on from the last.
            setp.gt.u32(past, j, row);
            if past {
                bra(value_wrapped);
            }
            sub.u32(r, row, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, vcache);
            if inside {
                st.global.b16([at], half);
            }
            bra(value_stored);
            label(value_wrapped);
            add.u32(r, row, rows);
            sub.u32(r, r, j);
            mad.lo.u32(e, r, 1024, i);
            mad.wide.u32(at, e, 2, vcache);
            if inside {
                st.global.b16([at], half);
            }
            label(value_stored);
            mov.f32(h[0], h[1]);
            mov.f32(h[1], h[2]);
            mov.f32(h[2], x);
            mul.lo.u32(e, j, slots);
            mul.lo.u32(e, e, 4096);
            mad.lo.u32(e, i, 4, e);
            mad.wide.u32(at, e, 4, vhist);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
            bar.sync(0);
            add.u32(j, j, 1);
            bra(value_tokens);
            label(values_done);
            mad.wide.u32(at, i, 16, vring);
            if inside {
                st.global.v4.f32([at], (h[0], h[1], h[2], z));
            }
        }
    }

    /// The 3 inputs of a ring, `[n][4]`, oldest first, into rows 0 to 2 of `a`, of `stride` floats each, which
    /// [`kv_batch`] reads before its tokens' rows. A thread a channel, the row along y.
    pub extern "ptx-kernel" fn unring(ring: *const f32, a: *mut f32, n: u32, stride: u32) {
        let (block, size, t, i, j, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(j, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        let v: f32;
        mad.lo.u32(e, i, 4, j);
        mad.wide.u32(at, e, 4, ring);
        ld.global.nc.f32(v, [at]);
        mad.lo.u32(e, j, stride, i);
        mad.wide.u32(at, e, 4, a);
        st.global.f32([at], v);
    }

    /// The ring of a batch's short convolution after its `tokens`, `[n][4]`: its last 3 inputs, of `a`
    /// `[tokens][stride]`, those before the batch's of `ring` itself, oldest first. A thread a channel.
    pub extern "ptx-kernel" fn ring(a: *const f32, ring: *mut f32, n: u32, stride: u32, tokens: u32) {
        let (block, size, t, i, e): (u32, u32, u32, u32, u32);
        let (past, first, second): (pred, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        // The ring before the batch, and the address of row `tokens` of `a`, from which its last inputs are rows back.
        let (h, r): ([f32; 3], [f32; 4]);
        let (row, back, from): (u64, u64, u64);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((r[0], r[1], r[2], r[3]), [at]);
        mad.lo.u32(e, tokens, stride, i);
        mad.wide.u32(row, e, 4, a);
        // Input `tokens - 3 + j` of the batch, or entry `tokens + j` of the ring before it.
        for j in 0..3 {
            add.u32(e, tokens, j as u32);
            setp.ge.u32(past, e, 3);
            if past {
                bra(input);
            }
            setp.eq.u32(first, e, 0);
            setp.eq.u32(second, e, 1);
            selp.f32(h[j], r[1], r[2], second);
            selp.f32(h[j], r[0], h[j], first);
            bra(read);
            label(input);
            mul.wide.u32(back, stride, (12 - 4 * j) as u32);
            sub.u64(from, row, back);
            ld.global.nc.f32(h[j], [from]);
            label(read);
        }
        mad.wide.u32(at, i, 16, ring);
        st.global.v4.f32([at], (h[0], h[1], h[2], 0.0));
    }

    /// The short convolutions of a batch of `tokens`: of each channel `i < n` of token `t`, `(w0 h0 + w1 h1 + w2 h2 +
    /// w3 a + a) scale`, its input `a` row `t` of `a` `[tokens][stride]` and `h` the 3 inputs before it, those before
    /// the batch's of its `ring` `[n][4]`, oldest first; added to `x` `[tokens][n]` where `add` is 1 and written over
    /// it where it is 0. Of `KEEP = 1`, the ring after each token too, into the token's row of `hist`
    /// `[tokens][quads][4]`, as `ring` gives the last's; of `KEEP = 0`, `hist` is not reached. A thread a channel of a
    /// token, the token along y.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn conv_batch<const KEEP: usize>(
        a: *const f32,
        ring: *const f32,
        w: *const f32,
        x: *mut f32,
        hist: *mut f32,
        n: u32,
        stride: u32,
        tokens: u32,
        quads: u32,
        scale: f32,
        add: u32,
    ) {
        let (block, size, t, i, tok, e): (u32, u32, u32, u32, u32, u32);
        let (past, first, second): (pred, pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(t, tid.y);
        mad.lo.u32(tok, block, size, t);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        setp.ge.u32(past, i, stride);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        let (y, v, old): (f32, f32, f32);
        let (h, r, wt, taps): ([f32; 3], [f32; 4], [f32; 4], [f32; 4]);
        let (row, back, from): (u64, u64, u64);
        // The ring before the batch, and the token's input, from which those before it are rows back.
        mad.wide.u32(at, i, 16, ring);
        ld.global.nc.v4.f32((r[0], r[1], r[2], r[3]), [at]);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(row, e, 4, a);
        ld.global.nc.f32(v, [row]);
        // Input `tok - 3 + j` of the batch, or entry `tok + j` of the ring before it.
        for j in 0..3 {
            add.u32(e, tok, j as u32);
            setp.ge.u32(past, e, 3);
            if past {
                bra(input);
            }
            setp.eq.u32(first, e, 0);
            setp.eq.u32(second, e, 1);
            selp.f32(h[j], r[1], r[2], second);
            selp.f32(h[j], r[0], h[j], first);
            bra(read);
            label(input);
            mul.wide.u32(back, stride, (12 - 4 * j) as u32);
            sub.u64(from, row, back);
            ld.global.nc.f32(h[j], [from]);
            label(read);
        }
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        conv(y, v, h, wt, taps, scale);
        mad.lo.u32(e, tok, n, i);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(old, [at]);
        let keep: pred;
        setp.ne.u32(keep, add, 0);
        if keep {
            add.rn.f32(y, y, old);
        }
        st.global.f32([at], y);
        if KEEP == 1 {
            setp.ge.u32(past, i, quads);
            if past {
                ret();
            }
            mad.lo.u32(e, tok, quads, i);
            mad.wide.u32(at, e, 16, hist);
            st.global.v4.f32([at], (h[1], h[2], v, 0.0));
        }
    }

    /// The K or V of `count` tokens of a batch, of kv head `ctaid.x` of 8, as [`prep`] has a token's: the token
    /// whose row of `cache` is `low + ctaid.y` is the batch's `first + count - 1 - ctaid.y`, the rows going down as the
    /// tokens go on. Token `t`'s input is row `t + 3` of `proj`, rows of `stride` floats, and the 3 before it rows `t`
    /// to `t + 2`; its taps are at `t * tstride` of `taps`. A block of 128, a thread a channel of the head.
    pub extern "ptx-kernel" fn kv_batch(
        proj: *const f32,
        taps: *const f32,
        w: *const f32,
        cache: *mut u16,
        stride: u32,
        tstride: u32,
        low: u32,
        first: u32,
        count: u32,
        scale: f32,
        clip: f32,
        eps: f32,
        values: u32,
    ) {
        let sums: shared<[f32; 128]>;
        let (t, g, i, e, r, tok, base, mine, end): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, held): (pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(g, ctaid.x);
        mov.u32(r, ctaid.y);
        setp.ge.u32(past, g, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, r, count);
        if past {
            ret();
        }
        add.u32(tok, first, count);
        sub.u32(tok, tok, 1);
        sub.u32(tok, tok, r);
        mad.lo.u32(i, g, 128, t);
        let (y, x, sq, v, kf, vf): (f32, f32, f32, f32, f32, f32);
        // The tokens' taps end before `(first + count) tstride + 32`, and their rows before `first + count + 3`.
        let tp: [f32; 4];
        add.u32(end, first, count);
        mad.lo.u32(end, end, tstride, 32);
        for j in 0..4 {
            mov.f32(tp[j], 0.0);
            mad.lo.u32(e, g, 4, j as u32);
            mad.lo.u32(e, tok, tstride, e);
            setp.lt.u32(held, e, end);
            mad.wide.u32(at, e, 4, taps);
            if held {
                ld.global.nc.f32(tp[j], [at]);
            }
        }
        add.u32(end, first, count);
        add.u32(end, end, 3);
        mul.lo.u32(end, end, stride);
        // The threads past the head's 128 channels have none: 0.
        let inside: pred;
        let (h, wt): ([f32; 3], [f32; 4]);
        setp.lt.u32(inside, t, 128);
        mov.f32(x, 0.0);
        for j in 0..4 {
            mov.f32(wt[j], 0.0);
        }
        for j in 0..3 {
            mov.f32(h[j], 0.0);
        }
        add.u32(e, tok, 3);
        mad.lo.u32(e, e, stride, i);
        setp.lt.u32(held, e, end);
        mad.wide.u32(at, e, 4, proj);
        if held {
            ld.global.nc.f32(x, [at]);
        }
        for j in 0..3 {
            add.u32(e, tok, j as u32);
            mad.lo.u32(e, e, stride, i);
            setp.lt.u32(held, e, end);
            mad.wide.u32(at, e, 4, proj);
            if held {
                ld.global.nc.f32(h[j], [at]);
            }
        }
        setp.ge.u32(past, t, 128);
        if past {
            mov.f32(x, 0.0);
            for j in 0..3 {
                mov.f32(h[j], 0.0);
            }
        }
        mad.wide.u32(at, i, 16, w);
        if inside {
            ld.global.nc.v4.f32((wt[0], wt[1], wt[2], wt[3]), [at]);
        }
        conv(y, x, h, wt, tp, scale);
        mul.rn.f32(sq, y, y);
        warp_sum(sq);
        mov.u32(base, sums);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        st.shared.f32([mine], sq);
        label(stored);
        bar.sync(0);
        mov.f32(sq, 0.0);
        for k in 0..4 {
            ld.shared.f32(v, [base + 128 * k]);
            add.rn.f32(sq, sq, v);
        }
        // K: clip / (|k| + 1e-6), at most 1; V: 1 / sqrt(mean(v²) + eps).
        sqrt.rn.f32(kf, sq);
        add.rn.f32(kf, kf, 1e-6);
        div.rn.f32(kf, clip, kf);
        min.f32(kf, kf, 1.0);
        max.f32(kf, kf, 0.0);
        mul.rn.f32(vf, sq, 0.007_812_5);
        add.rn.f32(vf, vf, eps);
        sqrt.rn.f32(vf, vf);
        rcp.rn.f32(vf, vf);
        let norm: pred;
        setp.ne.u32(norm, values, 0);
        selp.f32(kf, vf, kf, norm);
        mul.rn.f32(y, y, kf);
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        let half: f16;
        cvt.rn.f16.f32(half, y);
        add.u32(e, low, r);
        mad.lo.u32(e, e, 1024, i);
        mad.wide.u32(at, e, 2, cache);
        st.global.b16([at], half);
    }

    /// Rows of 128 floats of `x` times the same of `s`, each clipped to the norm `thr`, times its token's `post`, into
    /// `y`: the queries of the heads. Token `ctaid.y` of `tokens` has `rows` rows, at `stride` floats from the token
    /// before's in `x`, and after it in `y`. A block of 128 has a row, `ctaid.x`.
    pub extern "ptx-kernel" fn clip_q(
        x: *const f32,
        s: *const f32,
        post: *const f32,
        y: *mut f32,
        rows: u32,
        tokens: u32,
        stride: u32,
        thr: f32,
    ) {
        let sums: shared<[f32; 128]>;
        let (t, r, i, e, tok, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(r, ctaid.x);
        mov.u32(tok, ctaid.y);
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        mad.lo.u32(i, r, 128, t);
        let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
        let inside: pred;
        setp.lt.u32(inside, t, 128);
        mov.f32(v, 0.0);
        mov.f32(sc, 0.0);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(at, e, 4, x);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        mad.wide.u32(at, i, 4, s);
        if inside {
            ld.global.nc.f32(sc, [at]);
        }
        mul.rn.f32(v, v, sc);
        mul.rn.f32(sq, v, v);
        warp_sum(sq);
        mov.u32(base, sums);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        st.shared.f32([mine], sq);
        label(stored);
        bar.sync(0);
        mov.f32(sq, 0.0);
        for k in 0..4 {
            ld.shared.f32(w, [base + 128 * k]);
            add.rn.f32(sq, sq, w);
        }
        sqrt.rn.f32(f, sq);
        add.rn.f32(f, f, 1e-6);
        div.rn.f32(f, thr, f);
        min.f32(f, f, 1.0);
        max.f32(f, f, 0.0);
        mad.wide.u32(at, tok, 4, post);
        ld.global.nc.f32(p, [at]);
        mul.rn.f32(f, f, p);
        mul.rn.f32(v, v, f);
        setp.ge.u32(past, t, 128);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, rows, r);
        mad.lo.u32(e, e, 128, t);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// Rows of 16 floats of `x` times the same of `s`, each clipped to the norm `thr`, times its token's `post`, into
    /// `y`: the relative states of the heads, `n` floats a token. Token `ctaid.y` of `tokens` has its floats at
    /// `stride` from the token before's in `x`, and after it in `y`. A thread has a float, and 16 lanes of a warp a
    /// row.
    pub extern "ptx-kernel" fn clip_r(
        x: *const f32,
        s: *const f32,
        post: *const f32,
        y: *mut f32,
        n: u32,
        tokens: u32,
        stride: u32,
        thr: f32,
    ) {
        let (block, size, t, i, e, tok): (u32, u32, u32, u32, u32, u32);
        let at: u64;
        let past: pred;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        mov.u32(tok, ctaid.y);
        setp.ge.u32(past, tok, tokens);
        if past {
            ret();
        }
        let (v, sc, sq, f, w, p): (f32, f32, f32, f32, f32, f32);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        mov.f32(v, 0.0);
        mov.f32(sc, 0.0);
        mad.lo.u32(e, tok, stride, i);
        mad.wide.u32(at, e, 4, x);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        mad.wide.u32(at, i, 4, s);
        if inside {
            ld.global.nc.f32(sc, [at]);
        }
        mul.rn.f32(v, v, sc);
        mul.rn.f32(sq, v, v);
        for half in [8u32, 4, 2, 1] {
            shfl.sync.bfly.b32(w, sq, half, 31, 0xffffffff);
            add.rn.f32(sq, sq, w);
        }
        sqrt.rn.f32(f, sq);
        add.rn.f32(f, f, 1e-6);
        div.rn.f32(f, thr, f);
        min.f32(f, f, 1.0);
        max.f32(f, f, 0.0);
        mad.wide.u32(at, tok, 4, post);
        ld.global.nc.f32(p, [at]);
        mul.rn.f32(f, f, p);
        mul.rn.f32(v, v, f);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mad.lo.u32(e, tok, n, i);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
    }

    /// The logits `x` of `n`, each softcapped in place: `cap tanh(x / cap)`. A thread a logit.
    pub extern "ptx-kernel" fn softcap(x: *mut f32, n: u32, cap: f32) {
        let (block, size, t, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let v: f32;
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(v, [at]);
        div.rn.f32(v, v, cap);
        tanh(v);
        mul.rn.f32(v, v, cap);
        st.global.f32([at], v);
    }

    /// Of the `n` floats of `x`, the index of the greatest by `f32::total_cmp`, the last of those equal, into `best`:
    /// the logits' most likely token, as `argmax` of the sampler gives it. `x` has `quads` runs of 4, which hold the
    /// `n`; of each block along x, its token's, `ctaid.x quads` runs on, into `best[ctaid.x]`. A block of whole warps, 1024 threads at most, of which thread `tid.x` keeps the greatest of its runs, the
    /// `tid.x`th and every `ntid.x`th after, 8 runs at once; then the lanes keep the greater of each two, and each
    /// thread the greatest of the warps', which it reads from shared memory, and the first thread writes its index.
    ///
    /// A float's key is its bits as an `i32`, the bits below the sign flipped where it is set, so that the keys are in
    /// the order of `total_cmp`; each thread compares its keys and indices, the greater key or, of two equal keys, the
    /// greater index.
    pub extern "ptx-kernel" fn argmax(x: *const f32, quads: u32, n: u32, best: *mut u32) {
        let keys: shared<[u32; 1024]>;
        let indices: shared<[u32; 1024]>;
        let (t, size, q, e, i, k, s, key, index, token, xe): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, take, tie): (pred, pred, pred);
        let at: u64;
        mov.u32(token, ctaid.x);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(key, 0x8000_0000);
        mov.u32(index, 0);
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
            mad.wide.u32(at, xe, 16, x);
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
                // Of a float past the `n`, none.
                mad.lo.u32(i, e, 4, j as u32);
                setp.lt.and.u32(take, i, n, has[r]);
                mov.b32(k, vs[4 * r + j]);
                shr.s32(s, k, 31);
                shr.u32(s, s, 1);
                xor.b32(k, k, s);
                setp.ge.and.s32(take, k, key, take);
                selp.b32(key, k, key, take);
                selp.b32(index, i, index, take);
            }
        }
        mad.lo.u32(q, size, 8, q);
        bra(scanning);
        label(scanned);
        // The greater of each two lanes', and then of the warps', which each thread reads.
        let (base_k, base_i, mine, other_k, other_i): (u32, u32, u32, u32, u32);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other_k, key, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, index, half, 31, 0xffffffff);
            setp.gt.s32(take, other_k, key);
            setp.eq.s32(tie, other_k, key);
            setp.gt.and.u32(tie, other_i, index, tie);
            or.pred(take, take, tie);
            selp.b32(key, other_k, key, take);
            selp.b32(index, other_i, index, take);
        }
        mov.u32(base_k, keys);
        mov.u32(base_i, indices);
        mad.lo.u32(mine, t, 4, base_k);
        st.shared.u32([mine], key);
        mad.lo.u32(mine, t, 4, base_i);
        st.shared.u32([mine], index);
        bar.sync(0);
        for warp in 1..32u32 {
            let has: pred;
            setp.lt.u32(has, 32 * warp, size);
            mov.u32(other_k, 0x8000_0000);
            mov.u32(other_i, 0);
            if has {
                ld.shared.u32(other_k, [base_k + 128 * warp]);
                ld.shared.u32(other_i, [base_i + 128 * warp]);
            }
            setp.gt.and.s32(take, other_k, key, has);
            setp.eq.and.s32(tie, other_k, key, has);
            setp.gt.and.u32(tie, other_i, index, tie);
            or.pred(take, take, tie);
            selp.b32(key, other_k, key, take);
            selp.b32(index, other_i, index, take);
        }
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 4, best);
        st.global.u32([at], index);
    }

    /// The greatest of `v` of the warp's lanes, into `v` of each.
    fn warp_max(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            max.f32(v, v, w);
        }
    }

    /// `cap tanh(v / cap)`, into `v`, as [`softcap`] works it out, bit for bit.
    fn capped(v: f32, cap: f32) {
        div.rn.f32(v, v, cap);
        tanh(v);
        mul.rn.f32(v, v, cap);
    }

    /// Which tiles of 16 rows of the vocabulary head may hold the most likely token of any of `tokens` tokens, 8 at
    /// most, of the bounds of their logits before the soft cap that [`screen`](crate::dense) gives, `lo` and `hi`
    /// `[tokens][tiles]`: 1 into `keep[i]` where tile `i` may, 0 where it may not. Of each token, `L` is the soft cap
    /// of the greatest of its `lo`, less `2^-10`, more than twice how far the cap's sums are from `cap tanh(v / cap)`,
    /// less than `1e-5` of a cap of 30 where its test sweeps; a row of a tile whose `hi` capped, plus `2^-10`, is less
    /// than `L` has a logit capped less than that of the row whose `lo` gives `L`, and so is not the most likely. A
    /// token whose input's norm in `xs` `[tokens][4]`, the third, is not finite has `L` -inf: each tile may hold its
    /// most likely.
    ///
    /// One block of whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th after; the
    /// warps' greatest meet in shared memory.
    pub extern "ptx-kernel" fn limit(
        lo: *const f32,
        hi: *const f32,
        xs: *const f32,
        keep: *mut u32,
        tiles: u32,
        tokens: u32,
        cap: f32,
    ) {
        let red: shared<[f32; 1024]>;
        let (t, size, i, e, base, mine, step, at_t): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, fin, out): (pred, pred, pred);
        let (v, most, norm): (f32, f32, f32);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(base, red);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(out, t, 1024);
        mov.u32(step, nctaid.x);
        mul.lo.u32(step, step, size);
        mov.u32(e, ctaid.x);
        mad.lo.u32(at_t, e, size, t);
        // Of a grid of more blocks, each block's `L` of its own tiles' greatest, which keeps more tiles.
        let limits: [f32; 8];
        for k in 0..8 {
            mov.f32(limits[k], f32::NEG_INFINITY);
        }
        for k in 0..8 {
            setp.ge.u32(past, k as u32, tokens);
            if past {
                bra(limited);
            }
            mov.f32(most, f32::NEG_INFINITY);
            mov.u32(i, at_t);
            label(each_lo);
            setp.ge.u32(past, i, tiles);
            if past {
                bra(lo_read);
            }
            mad.lo.u32(e, tiles, k as u32, i);
            mad.wide.u32(at, e, 4, lo);
            ld.global.nc.f32(v, [at]);
            max.f32(most, most, v);
            add.u32(i, i, step);
            bra(each_lo);
            label(lo_read);
            warp_max(most);
            if out {
                bra(stored);
            }
            st.shared.f32([mine], most);
            label(stored);
            bar.sync(0);
            mov.f32(most, f32::NEG_INFINITY);
            for w in 0..32 {
                let some: pred;
                setp.lt.u32(some, 32 * w as u32, size);
                if some {
                    ld.shared.f32(v, [base + 128 * w as u32]);
                    max.f32(most, most, v);
                }
            }
            bar.sync(0);
            capped(most, cap);
            sub.rn.f32(most, most, 0.000_976_562_5);
            mov.u32(e, k as u32);
            mad.wide.u32(at, e, 16, xs);
            ld.global.nc.f32(norm, [at + 8]);
            testp.finite.f32(fin, norm);
            if !fin {
                mov.f32(most, f32::NEG_INFINITY);
            }
            mov.f32(limits[k], most);
        }
        label(limited);
        // Each of the thread's tiles: 1 where a token's bound capped is not less than its `L`.
        mov.u32(i, at_t);
        label(each_tile);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(kept);
        }
        let (mark, below): (u32, pred);
        mov.u32(mark, 0);
        for k in 0..8 {
            setp.ge.u32(past, k as u32, tokens);
            if past {
                bra(marked);
            }
            mad.lo.u32(e, tiles, k as u32, i);
            mad.wide.u32(at, e, 4, hi);
            ld.global.nc.f32(v, [at]);
            capped(v, cap);
            add.rn.f32(v, v, 0.000_976_562_5);
            setp.lt.f32(below, v, limits[k]);
            if !below {
                mov.u32(mark, 1);
            }
        }
        label(marked);
        mad.wide.u32(at, i, 4, keep);
        st.global.u32([at], mark);
        add.u32(i, i, step);
        bra(each_tile);
        label(kept);
    }

    /// Of the logits of each token, the index of the greatest soft capped by `total_cmp`, the last of those equal, as
    /// [`argmax`] gives it of the logits that [`softcap`] capped, of the rows of the tiles of 16 that `keep` marks 1,
    /// which [`limit`] marks so that they hold the token's: of the `n` logits of token `ctaid.x` before the soft cap,
    /// `quads` runs of 4 floats on in `y`, into `best[ctaid.x]`. The rows of a tile marked 0 are not read. A block of
    /// whole warps, 1024 threads at most: thread `tid.x` has tiles `tid.x` and every `ntid.x`th after, and the greatest
    /// meet as in [`argmax`].
    pub extern "ptx-kernel" fn best(
        y: *const f32,
        keep: *const u32,
        best: *mut u32,
        tiles: u32,
        quads: u32,
        n: u32,
        cap: f32,
    ) {
        let keys: shared<[u32; 1024]>;
        let indices: shared<[u32; 1024]>;
        let (t, size, i, e, k, s, key, index, token, mark, row): (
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
        let (past, take, tie): (pred, pred, pred);
        let at: u64;
        mov.u32(token, ctaid.x);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(key, 0x8000_0000);
        mov.u32(index, 0);
        mov.u32(i, t);
        label(scanning);
        setp.ge.u32(past, i, tiles);
        if past {
            bra(scanned);
        }
        mad.wide.u32(at, i, 4, keep);
        ld.global.nc.u32(mark, [at]);
        setp.eq.u32(past, mark, 0);
        if past {
            bra(next);
        }
        let vs: [f32; 16];
        mul.lo.u32(row, i, 16);
        mad.lo.u32(e, i, 4, 0);
        mad.lo.u32(e, token, quads, e);
        mad.wide.u32(at, e, 16, y);
        for r in 0..4 {
            ld.global.nc.v4.f32((vs[4 * r], vs[4 * r + 1], vs[4 * r + 2], vs[4 * r + 3]), [at + 16 * r as u32]);
        }
        for j in 0..16 {
            // Of a row past the `n`, none.
            add.u32(e, row, j as u32);
            setp.lt.u32(take, e, n);
            capped(vs[j], cap);
            mov.b32(k, vs[j]);
            shr.s32(s, k, 31);
            shr.u32(s, s, 1);
            xor.b32(k, k, s);
            setp.ge.and.s32(take, k, key, take);
            selp.b32(key, k, key, take);
            selp.b32(index, e, index, take);
        }
        label(next);
        add.u32(i, i, size);
        bra(scanning);
        label(scanned);
        // The greater of each two lanes', and then of the warps', which each thread reads.
        let (base_k, base_i, mine, other_k, other_i): (u32, u32, u32, u32, u32);
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(other_k, key, half, 31, 0xffffffff);
            shfl.sync.bfly.b32(other_i, index, half, 31, 0xffffffff);
            setp.gt.s32(take, other_k, key);
            setp.eq.s32(tie, other_k, key);
            setp.gt.and.u32(tie, other_i, index, tie);
            or.pred(take, take, tie);
            selp.b32(key, other_k, key, take);
            selp.b32(index, other_i, index, take);
        }
        mov.u32(base_k, keys);
        mov.u32(base_i, indices);
        mad.lo.u32(mine, t, 4, base_k);
        st.shared.u32([mine], key);
        mad.lo.u32(mine, t, 4, base_i);
        st.shared.u32([mine], index);
        bar.sync(0);
        for warp in 1..32u32 {
            let has: pred;
            setp.lt.u32(has, 32 * warp, size);
            mov.u32(other_k, 0x8000_0000);
            mov.u32(other_i, 0);
            if has {
                ld.shared.u32(other_k, [base_k + 128 * warp]);
                ld.shared.u32(other_i, [base_i + 128 * warp]);
            }
            setp.gt.and.s32(take, other_k, key, has);
            setp.eq.and.s32(tie, other_k, key, has);
            setp.gt.and.u32(tie, other_i, index, tie);
            or.pred(take, take, tie);
            selp.b32(key, other_k, key, take);
            selp.b32(index, other_i, index, take);
        }
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 4, best);
        st.global.u32([at], index);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// The index that `argmax` gives is that of the greatest of the floats by `total_cmp`, the last of those equal, as
    /// `max_by` gives it: of floats spread, tied, of zeros of both signs, infinities and NaNs, past which are NaNs that
    /// it does not read as floats; of counts that are not whole runs of 4, and of fewer than its threads. It runs where
    /// a GPU is.
    #[test]
    fn argmax_gives_the_last_greatest() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 7u64;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        for n in [1, 3, 5, 1000, 4099, 200_058] {
            let spread: Vec<f32> = (0..n).map(|_| (u() - 0.5) * 10.0).collect();
            let ties: Vec<f32> = (0..n).map(|_| (u() * 4.0).floor()).collect();
            let mut odd = spread.clone();
            for (i, v) in odd.iter_mut().enumerate().step_by(7) {
                *v = [f32::INFINITY, f32::NAN, -0.0, f32::NEG_INFINITY, -f32::NAN][i % 5];
            }
            for x in [spread, ties, odd, vec![-0.0; n], vec![f32::NEG_INFINITY; n]] {
                let quads = n.div_ceil(4);
                let mut runs = x.clone();
                runs.resize(4 * quads, f32::NAN);
                let mut best = cuda.alloc::<u32>(1).unwrap();
                let block = Grid { blocks: [1, 1, 1], threads: [1024, 1, 1], shared: 0 };
                k.argmax(block, &cuda.upload(&runs).unwrap(), quads as u32, n as u32, &mut best).unwrap();
                let want = (0..n).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
                assert_eq!(best.read().unwrap()[0] as usize, want, "of {n} floats");
            }
        }
    }

    /// The soft cap that `softcap` works out is within `1e-5` of `cap tanh(v / cap)` of a cap of 30, of floats from 0
    /// to past where `tanh` is 1 in f32, of both signs: less than half the `2^-10` by which `limit` lowers its limit
    /// and raises each tile's bound, so that no tile it drops holds a token's most likely. It runs where a GPU is.
    #[test]
    fn the_soft_cap_is_near_cap_tanh() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let cap = 30.0f32;
        let ends: Vec<f32> = (0..1 << 20).map(|i| i as f32 * 4e-4).collect();
        let x: Vec<f32> = ends.iter().flat_map(|&v| [v, -v, f32::from_bits(v.to_bits() + 1)]).collect();
        let mut y = cuda.upload(&x).unwrap();
        let blocks = [x.len().div_ceil(256) as u32, 1, 1];
        k.softcap(Grid { blocks, threads: [256, 1, 1], shared: 0 }, &mut y, x.len() as u32, cap).unwrap();
        let far = |(v, got): (&f32, &f32)| (f64::from(*got) - 30.0 * (f64::from(*v) / 30.0).tanh()).abs();
        let worst = x.iter().zip(&y.read().unwrap()).map(far).fold(0.0, f64::max);
        assert!(worst < 1e-5, "the soft cap is {worst} from cap tanh(v / cap)");
    }

    /// `set_words` of 8 words, two of them past the memory, by blocks of 32 threads: the 6 inside are what it was
    /// given, and the others are as they were. It runs where a GPU is.
    #[test]
    fn set_words_sets_the_words_inside_the_memory() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let before: Vec<u32> = (0..128).map(|i| 1000 + i).collect();
        let mut x = cuda.upload(&before).unwrap();
        let pairs = [(5u32, 7u32), (127, u32::MAX), (128, 1), (0, 3), (u32::MAX, 2), (64, 0), (6, 9), (100, 11)];
        let p: Vec<u32> = pairs.iter().flat_map(|&(a, t)| [a, t]).collect();
        let grid = Grid { blocks: [4, 1, 1], threads: [32, 1, 1], shared: 0 };
        k.set_words(
            grid, &mut x, 128, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13],
            p[14], p[15],
        )
        .unwrap();
        let mut want = before;
        for &(a, t) in pairs.iter().filter(|&&(a, _)| a < 128) {
            want[a as usize] = t;
        }
        assert_eq!(x.read().unwrap(), want);
    }

    /// `prep` of 11 tokens, whose rows of the caches go down past row 0, gives what it gives of each token alone in
    /// turn, each after the one before has its ring: the caches, the rings after each token and after the last, the
    /// queries and the relative biases, bit for bit. It runs where a GPU is.
    #[test]
    fn prep_of_tokens_gives_each_tokens_alone() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (tokens, stride, rows, row, extent) = (11usize, 3072usize, 32usize, 5usize, 64usize);
        let mut seed = 7u64;
        let mut floats = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
                })
                .collect()
        };
        let (kproj, vproj) = (floats(tokens * stride, 4.0), floats(tokens * stride, 4.0));
        let (ktaps, vtaps) = (floats(tokens * 32, 1.0), floats(tokens * 32, 1.0));
        let (kw, vw, kring, vring) = (floats(4096, 1.0), floats(4096, 1.0), floats(4096, 2.0), floats(4096, 2.0));
        let (qx, rx) = (floats(tokens * stride, 4.0), floats(tokens * stride, 4.0));
        let (qs, rs, post) = (floats(3072, 2.0), floats(384, 2.0), floats(tokens, 2.0));
        let rproj: Vec<u16> = floats(16 * extent, 1.0).iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        let up = |x: &Vec<f32>| cuda.upload(x).unwrap();
        let (kp, vp, kt, vt, kwb, vwb) = (up(&kproj), up(&vproj), up(&ktaps), up(&vtaps), up(&kw), up(&vw));
        let (qxb, rxb, qsb, rsb, pb, rpb) =
            (up(&qx), up(&rx), up(&qs), up(&rs), up(&post), cuda.upload(&rproj).unwrap());
        let (cscale, clip, rclip, eps) = (0.5f32, 3.0f32, 2.0f32, 1e-6f32);
        // Each run: its rings, its rings after each token, caches, queries and biases.
        let mut runs = vec![];
        for alone in [false, true] {
            let (mut kr, mut vr) = (up(&kring), up(&vring));
            let (mut kh, mut vh) = (up(&vec![0.0; tokens * 4096]), up(&vec![0.0; tokens * 4096]));
            let (mut kc, mut vc) =
                (cuda.upload(&vec![0u16; rows * 1024]).unwrap(), cuda.upload(&vec![0u16; rows * 1024]).unwrap());
            let mut q = up(&vec![0.0; tokens * 24 * 128]);
            let mut bias = up(&vec![0.0; tokens * 24 * extent]);
            let launches: Vec<(usize, usize)> = match alone {
                false => vec![(0, tokens)],
                true => (0..tokens).map(|j| (j, 1)).collect(),
            };
            for (first, count) in launches {
                let g = Grid { blocks: [11, 24, count as u32], threads: [128, 1, 1], shared: 0 };
                fn f(b: &kernite_cuda::Buffer<f32>, at: usize) -> kernite_cuda::Part<&kernite_cuda::Buffer<f32>> {
                    b.part(at..).unwrap()
                }
                let at = ((row + rows - first) % rows) as u32;
                k.prep(
                    g,
                    &f(&kp, first * stride),
                    &f(&kt, first * 32),
                    &kwb,
                    &mut kr,
                    &mut kh.part_mut(first * 4096..).unwrap(),
                    &mut kc,
                    &f(&vp, first * stride),
                    &f(&vt, first * 32),
                    &vwb,
                    &mut vr,
                    &mut vh.part_mut(first * 4096..).unwrap(),
                    &mut vc,
                    &f(&qxb, first * stride),
                    &qsb,
                    &f(&rxb, first * stride),
                    &rsb,
                    &f(&pb, first),
                    &mut q.part_mut(first * 24 * 128..).unwrap(),
                    &rpb,
                    &mut bias.part_mut(first * 24 * extent..).unwrap(),
                    count as u32,
                    stride as u32,
                    32,
                    32,
                    1,
                    at,
                    rows as u32,
                    extent as u32,
                    cscale,
                    clip,
                    rclip,
                    eps,
                )
                .unwrap();
            }
            let bits =
                |b: &kernite_cuda::Buffer<f32>| b.read().unwrap().iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            let halves = |b: &kernite_cuda::Buffer<u16>| b.read().unwrap();
            runs.push((
                [bits(&kr), bits(&vr), bits(&kh), bits(&vh), bits(&q), bits(&bias)],
                [halves(&kc), halves(&vc)],
            ));
        }
        assert_eq!(runs[0].0, runs[1].0);
        assert_eq!(runs[0].1, runs[1].1);
        // Each token has a row of its own: none of the rows is all 0.
        for cache in &runs[0].1 {
            let written = cache.chunks(1024).filter(|r| r.iter().any(|&h| h != 0)).count();
            assert_eq!(written, tokens);
        }
    }
}
