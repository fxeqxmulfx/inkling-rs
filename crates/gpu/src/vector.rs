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

    /// `out`, the mix of the `S` states of `stack` by query `ctaid.y` of `q`, for token `ctaid.z` of `tokens`: state
    /// `j` of the token is row `j * tokens + ctaid.z` of `stack`, the query's output row `ctaid.y * tokens + ctaid.z`
    /// of `out`, of `quads` runs of 4 floats each; and with `INV`, the inverse of that row's rms, `1 / sqrt(mean(out²)
    /// + eps)`, at the same row of `inv`, for [`gates`], which a token's mixes, of no use to it, took 0.4% of its
    /// decoding to write. A thread takes runs `tid.x` and every `ntid.x` after, of a block of whole warps, 576 threads
    /// at most, so that a block of 576 reads a row of 2304 floats in one round. It keeps the states' runs of its first
    /// round in registers, from the sums to the mix, and reads those of others again: of a prompt of 8192 tokens, where
    /// blocks of 512 kept those of two rounds, the mixes took 62 ms, and take 54, as `mix::<4, 1>` keeps 56 registers,
    /// not 72, and two blocks fit an SM.
    #[instances((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1))]
    pub extern "ptx-kernel" fn mix<const S: usize, const INV: usize>(
        stack: *const f32,
        q: *const f32,
        out: *mut f32,
        inv: *mut f32,
        quads: u32,
        tokens: u32,
        queries: u32,
        eps: f32,
    ) {
        let sums: shared<[f32; 6912]>;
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
        // The runs of the first round, which the mix takes again: those of runs below `ntid.x`.
        let (cur, first): ([f32; 4 * S], [f32; 4 * S]);
        let (is_first, again): (pred, pred);
        for k in 0..4 * S {
            mov.f32(cur[k], 0.0);
            mov.f32(first[k], 0.0);
        }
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
        for k in 0..4 * S {
            if is_first {
                mov.f32(first[k], cur[k]);
            }
        }
        add.u32(i, i, s);
        bra(sums_of);
        label(summed);
        // Each thread's sums in words of its own, 576 a sum; then the first lane's of each warp, 18 at most.
        mov.u32(base, sums);
        for j in 0..S {
            warp_sum(ss[j]);
            warp_sum(dq[j]);
        }
        setp.ge.u32(past, t, 576);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        for j in 0..S {
            st.shared.f32([mine + 4608 * j], ss[j]);
            st.shared.f32([mine + 4608 * j + 2304], dq[j]);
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
        mad.lo.u32(from, lane, 2304, base);
        for k in 0..18 {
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
        let yy: f32;
        mov.f32(yy, 0.0);
        mov.u32(i, t);
        label(mixed);
        setp.ge.u32(past, i, quads);
        if past {
            bra(done);
        }
        setp.lt.u32(is_first, i, s);
        setp.ge.u32(again, i, s);
        for k in 0..4 * S {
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
        if INV == 1 {
            for u in 0..4 {
                fma.rn.f32(yy, y[u], y[u], yy);
            }
        }
        add.u32(i, i, s);
        bra(mixed);
        label(done);
        // The row's squares: each thread's warp's sum in a word of its own, once all have read the sums; the first
        // warp's lanes add up those of the 18 warps, a lane each, and the first writes their inverse. What the loop
        // does not take is worked out again after it, so that only the squares live through it with what it takes:
        // `mix::<S, 1>` keeps the registers of `mix::<S>`, or one more, where a form that kept them through it, of
        // blocks of 512 that kept two rounds' runs, kept 61 for 56 of 3 states and 90 for 80 of 5.
        if INV == 0 {
            ret();
        }
        warp_sum(yy);
        mov.u32(t, tid.x);
        mov.u32(base, sums);
        bar.sync(0);
        setp.ge.u32(past, t, 576);
        if past {
            bra(squares_stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], yy);
        label(squares_stored);
        bar.sync(0);
        setp.ge.u32(past, t, 32);
        if past {
            ret();
        }
        let has: pred;
        mov.f32(yy, 0.0);
        shl.b32(e, t, 5);
        setp.lt.u32(has, e, s);
        mad.lo.u32(mine, t, 128, base);
        if has {
            ld.shared.f32(yy, [mine]);
        }
        warp_sum(yy);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        shl.b32(n, quads, 2);
        cvt.rn.f32.u32(nf, n);
        div.rn.f32(yy, yy, nf);
        add.rn.f32(yy, yy, eps);
        sqrt.rn.f32(yy, yy);
        rcp.rn.f32(yy, yy);
        mad.lo.u32(row, query, tokens, token);
        mad.wide.u32(at, row, 4, inv);
        st.global.f32([at], yy);
    }

    /// Of [`gates`], the products of `runs` runs of each row of `w`, those `col` on, and of each token's of `x`, each
    /// value times its token's `scale`, onto `acc`: lane `c` of warp `z` takes run `q + cz` of each round `q`, every
    /// `4 nz`th, as [`gates`] lays them out.
    #[allow(clippy::too_many_arguments)]
    fn half(
        w: u64,
        x: u64,
        starts: [u32; 8],
        xstarts: [u32; 4],
        scale: [f32; 4],
        col: u32,
        runs: u32,
        total: u32,
        total_x: u32,
        cz: u32,
        nz: u32,
        acc: [f32; 64],
        a: [bf16x2; 32],
        b: [bf16x2; 16],
        v: [f32; 32],
    ) {
        let (q, u, e, run): (u32, u32, u32, u32);
        let (past, inside, kin): (pred, pred, pred);
        let at: u64;
        mov.u32(q, 0);
        label(top);
        setp.ge.u32(past, q, runs);
        if past {
            bra(done);
        }
        for i in 0..8 {
            add.u32(u, starts[i], col);
            add.u32(u, u, q);
            setp.lt.u32(inside, u, total);
            mad.wide.u32(at, u, 16, w);
            if inside {
                ld.global.nc.v4.b32((a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]), [at]);
            }
        }
        // Each value times its token's inverse.
        for n in 0..4 {
            mad.lo.u32(u, q, 2, xstarts[n]);
            for p in 0..2 {
                let o = 8 * n + 4 * p;
                add.u32(e, u, p as u32);
                setp.lt.u32(inside, e, total_x);
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[o], v[o + 1], v[o + 2], v[o + 3]), [at]);
                }
            }
            for i in 0..8 {
                mul.rn.f32(v[8 * n + i], v[8 * n + i], scale[n]);
            }
            for i in 0..4 {
                cvt.rn.bf16x2.f32(b[4 * n + i], v[8 * n + 2 * i + 1], v[8 * n + 2 * i]);
            }
        }
        // Past the row's last run, where its runs are no multiple of 4, the lane's run is of the next row or token, or
        // none: its terms are 0.
        add.u32(run, q, cz);
        setp.lt.u32(kin, run, runs);
        if !kin {
            for i in 0..32 {
                cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            }
            for i in 0..16 {
                cvt.rn.bf16x2.f32(b[i], 0.0, 0.0);
            }
        }
        // Rows g and g + 8 of tile m are `a[8 m]` and `a[8 m + 4]`; of each, the first two words for the first `mma`.
        for k2 in 0..2 {
            for n in 0..4 {
                for m in 0..4 {
                    let k = 16 * n + 4 * m;
                    let (r0, r1) = (8 * m + 2 * k2, 8 * m + 4 + 2 * k2);
                    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                        (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        (a[r0], a[r1], a[r0 + 1], a[r1 + 1]),
                        (b[4 * n + 2 * k2], b[4 * n + 2 * k2 + 1]),
                        (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                    );
                }
            }
        }
        mad.lo.u32(q, nz, 4, q);
        bra(top);
        label(done);
    }

    /// `y[t][r]`, row `r` of `w` times token `t`'s two inputs, each normed, `x[t] rs[t]` and `x2[t] rs2[t]`, for `r <
    /// rows = 4 quads` and `t < tokens`, as kernite-dense's `gemm` multiplies one input: of a batch's controller, its
    /// gates. `w` is BF16 `[rows][2 runs]` runs of 8, as words of two values, those of `x` and then those of `x2`, as
    /// `gemv` of two halves takes them; `x` and `x2` f32 `[tokens][runs]` runs of 8, and `rs` and `rs2` `[tokens]` the
    /// inverses of their rms, which [`mix`] and [`rms`] write. `mma` takes each value times its token's inverse,
    /// rounded to the nearest BF16, as of the input normed, and sums in f32. A block is `gemm`'s, of `W` warps along z,
    /// and so is the order of its sums. Of 2048 tokens, where two `rms_norm`s wrote the inputs normed, side by side,
    /// in 28 and 47 us, for `gemm` to read in 52, it takes 56 of 8 warps, 72 of 4; and `control_batch` after it, of
    /// the inputs in L2 then, took 54 us where it took 77.
    #[instances(8)]
    pub extern "ptx-kernel" fn gates<const W: usize>(
        w: *const u32,
        x: *const f32,
        x2: *const f32,
        rs: *const f32,
        rs2: *const f32,
        y: *mut f32,
        quads: u32,
        runs: u32,
        tokens: u32,
    ) {
        let (c, g, e, row, t, total, rows, nbx, nby): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (tile, past, inside, z, nz): (u32, pred, pred, u32, u32);
        let at: u64;
        shl.b32(rows, quads, 2);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        if W > 1 {
            mov.u32(z, tid.z);
            mov.u32(nz, ntid.z);
        } else {
            mov.u32(z, 0);
            mov.u32(nz, 1);
        }
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        // Each round takes 4 runs of 8 values of each row and token, of which lane `c` loads run c at once: of a row of
        // w 16 bytes, of a token of x or x2 two of 4 floats. The `mma`s of the round take its words as words c and c +
        // 4 of a run of 8, the first two and then the last two: as both terms take each word of a lane alike, each
        // product is of one value of the row and the same of the token. Where the rows' and tokens' runs start, and
        // the tokens' inverses, are worked out once. A row is `all` runs, those of x, then those of x2.
        let (xruns, total_x, cr, all): (u32, u32, u32, u32);
        let starts: [u32; 8];
        let xstarts: [u32; 4];
        let (scale, scale2): ([f32; 4], [f32; 4]);
        shl.b32(xruns, runs, 1);
        shl.b32(all, runs, 1);
        mul.lo.u32(total, rows, all);
        mul.lo.u32(total_x, tokens, xruns);
        // Warp z's first run is 4 z of every 4 nz.
        let cz: u32;
        mad.lo.u32(cz, z, 4, c);
        shl.b32(cr, cz, 1);
        for m in 0..4 {
            mov.u32(tile, ctaid.x);
            mad.lo.u32(tile, nbx, m as u32, tile);
            for h in 0..2 {
                mad.lo.u32(row, tile, 16, g);
                add.u32(row, row, 8 * h as u32);
                mad.lo.u32(starts[2 * m + h], row, all, cz);
            }
        }
        for n in 0..4 {
            mov.u32(tile, ctaid.y);
            mad.lo.u32(tile, nby, n as u32, tile);
            mad.lo.u32(t, tile, 8, g);
            mad.lo.u32(xstarts[n], t, xruns, cr);
            mov.f32(scale[n], 0.0);
            mov.f32(scale2[n], 0.0);
            setp.lt.u32(inside, t, tokens);
            mad.wide.u32(at, t, 4, rs);
            if inside {
                ld.global.nc.f32(scale[n], [at]);
            }
            mad.wide.u32(at, t, 4, rs2);
            if inside {
                ld.global.nc.f32(scale2[n], [at]);
            }
        }
        let a: [bf16x2; 32];
        let b: [bf16x2; 16];
        let v: [f32; 32];
        for i in 0..32 {
            cvt.rn.bf16x2.f32(a[i], 0.0, 0.0);
            mov.f32(v[i], 0.0);
        }
        for i in 0..16 {
            cvt.rn.bf16x2.f32(b[i], 0.0, 0.0);
        }
        let none: u32;
        mov.u32(none, 0);
        half(w, x, starts, xstarts, scale, none, runs, total, total_x, cz, nz, acc, a, b, v);
        half(w, x2, starts, xstarts, scale2, runs, runs, total, total_x, cz, nz, acc, a, b, v);
        // Of more warps, each lane's sums 4 at a time to shared memory, `[W warps][32 lanes][4]`, and the first warp's
        // lane adds the others' to its own, in order.
        if W > 1 {
            let sums: shared<[f32; 128 * W], 16>;
            let (base, lane, slot, more, lim): (u32, u32, u32, u32, u32);
            let (first, has): (pred, pred);
            let got: [f32; 4];
            mov.u32(base, sums);
            mad.lo.u32(lane, g, 64, base);
            mad.lo.u32(lane, c, 16, lane);
            mad.lo.u32(slot, z, 512, lane);
            // The warps whose sums the lane adds: none but of the first.
            setp.eq.u32(first, z, 0);
            selp.u32(lim, nz, 0, first);
            for h in 0..16 {
                let k = 4 * h;
                st.shared.v4.f32([slot], (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]));
                bar.sync(0);
                for w in 1..W {
                    mov.u32(more, w as u32);
                    setp.lt.u32(has, more, lim);
                    if has {
                        ld.shared.v4.f32((got[0], got[1], got[2], got[3]), [lane + 512 * w as u32]);
                    }
                    for i in 0..4 {
                        if has {
                            add.rn.f32(acc[k + i], acc[k + i], got[i]);
                        }
                    }
                }
                bar.sync(0);
            }
        }
        // Lane `c + 4 g` has rows g and g + 8 of a tile, `acc[2 h + p]`, of tokens 2c + p. It takes rows 4c + i of
        // token g, of lane `g / 2 + 4 ((4c + i) % 8)`, its `acc[2 h + g % 2]` with h = 1 where c >= 2.
        let out: [f32; 64];
        let (src, odd): (u32, u32);
        let (upper, odd_p): (pred, pred);
        let parts: [f32; 4];
        let (lo, hi): (f32, f32);
        setp.ge.u32(upper, c, 2);
        and.b32(odd, g, 1);
        setp.ne.u32(odd_p, odd, 0);
        for i in 0..4 {
            shl.b32(src, c, 2);
            add.u32(src, src, i as u32);
            and.b32(src, src, 7);
            shl.b32(src, src, 2);
            shr.u32(e, g, 1);
            add.u32(src, src, e);
            for k in 0..16 {
                for r in 0..4 {
                    shfl.sync.idx.b32(parts[r], acc[4 * k + r], src, 31, 0xffffffff);
                }
                selp.f32(lo, parts[1], parts[0], odd_p);
                selp.f32(hi, parts[3], parts[2], odd_p);
                selp.f32(out[4 * k + i], hi, lo, upper);
            }
        }
        // The tiles of each token, a grid's width apart: each round writes the first, and moves the others down.
        let (col, first, wx, wy, nr, mr): (u32, u32, u32, u32, u32, u32);
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        if W > 1 {
            setp.ge.u32(past, z, 1);
            if past {
                bra(stored);
            }
        }
        label(each_token);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, 4);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 16, y);
        st.global.v4.f32([at], (out[0], out[1], out[2], out[3]));
        for i in 0..12 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..48 {
            mov.f32(out[i], out[i + 16]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_token);
        label(stored);
    }

    /// The inverse of the rms of each of `tokens` rows of `x`, `1 / sqrt(mean(x²) + eps)` of its `quads` runs of 4
    /// floats, into `rs` `[tokens]`, as [`mix`] writes those of its rows: of a row of a batch's controller that no mix
    /// wrote, for [`gates`]. A block of whole warps, 256 threads at most, a row, `ctaid.z`, whose thread `tid.x` adds
    /// up the squares of runs `tid.x` and every `ntid.x` after.
    pub extern "ptx-kernel" fn rms(x: *const f32, rs: *mut f32, quads: u32, tokens: u32, eps: f32) {
        let sums: shared<[f32; 256]>;
        let (t, s, i, e, token, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (ss, f, got): (f32, f32, f32);
        let v: [f32; 4];
        let at: u64;
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(token, ctaid.z);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        mov.f32(ss, 0.0);
        mov.u32(i, t);
        label(squaring);
        setp.ge.u32(past, i, quads);
        if past {
            bra(squared);
        }
        mad.lo.u32(e, token, quads, i);
        mad.wide.u32(at, e, 16, x);
        ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
        for u in 0..4 {
            fma.rn.f32(ss, v[u], v[u], ss);
        }
        add.u32(i, i, s);
        bra(squaring);
        label(squared);
        // Each thread's warp's sum in a word of its own; the first thread adds up the first lane's of each warp.
        warp_sum(ss);
        mov.u32(base, sums);
        setp.ge.u32(past, t, 256);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], ss);
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, t, 1);
        if past {
            ret();
        }
        mov.f32(ss, 0.0);
        for k in 0..8 {
            let has: pred;
            setp.lt.u32(has, 32 * k as u32, s);
            if has {
                ld.shared.f32(got, [base + 128 * k as u32]);
                add.rn.f32(ss, ss, got);
            }
        }
        shl.b32(e, quads, 2);
        cvt.rn.f32.u32(f, e);
        div.rn.f32(ss, ss, f);
        add.rn.f32(ss, ss, eps);
        sqrt.rn.f32(ss, ss);
        rcp.rn.f32(ss, ss);
        mad.wide.u32(at, token, 4, rs);
        st.global.f32([at], ss);
    }

    /// The `n0`, `n1` and `n2` words of `x0`, `x1` and `x2` into `y0`, `y1` and `y2`, a thread a word, `ctaid.x ntid.x
    /// + tid.x` of the three runs one after another: a copy that the SMs make, of memory that the host wrote, say,
    /// which waits behind no copy over the bus that runs beside the kernels. Of a prompt's MXFP8 layers, a copy of a
    /// batch's items waited for the copies of the experts begun before the routing, 1.5 ms. A read over the bus beside
    /// those copies takes some 30 us, which the three runs wait for once: of steps of 2048 tokens of a prompt, a
    /// batch's items, their tokens and the pairs' rows took 81 us in three launches, and 50 in one.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn copy_words(
        x0: *const u32,
        y0: *mut u32,
        n0: u32,
        x1: *const u32,
        y1: *mut u32,
        n1: u32,
        x2: *const u32,
        y2: *mut u32,
        n2: u32,
    ) {
        let (b, size, t, i, v): (u32, u32, u32, u32, u32);
        let past: pred;
        let (at, to): (u64, u64);
        mov.u32(b, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, b, size, t);
        setp.ge.u32(past, i, n0);
        if past {
            bra(second);
        }
        mad.wide.u32(at, i, 4, x0);
        mad.wide.u32(to, i, 4, y0);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
        ret();
        label(second);
        sub.u32(i, i, n0);
        setp.ge.u32(past, i, n1);
        if past {
            bra(third);
        }
        mad.wide.u32(at, i, 4, x1);
        mad.wide.u32(to, i, 4, y1);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
        ret();
        label(third);
        sub.u32(i, i, n1);
        setp.ge.u32(past, i, n2);
        if past {
            ret();
        }
        mad.wide.u32(at, i, 4, x2);
        mad.wide.u32(to, i, 4, y2);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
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

    /// A controller of a batch's `tokens`: `out = cur - tanh(f) cur + tanh(g) msg` of each of the `n = 4 quads`
    /// channels, as [`control`] makes it, where `f` and `g` are the channel's rows of `fg`, BF16 `[2][n][64]`, forget's
    /// then gain's, times the token's 64 `gates`, as BF16, on the tensor cores. `cur`, `msg` and `out` are
    /// `[tokens][n]`, `gates` `[tokens][64]`. A block is a warp, `[4][8]`, lane `q + 4 g` of `tid.x = q` and `tid.y =
    /// g`, whose 16 tokens, `16 ctaid.y` on, are the rows of `mma`'s tiles, and whose 8 tiles of 8 channels each, the
    /// columns, are tiles `ctaid.x` and each a grid's width of them after: of each, `mma`'s products of forget's and of
    /// gain's rows, then the controller of each of its lane's pairs of a token and 2 channels. The products take the 64
    /// gates in an order of their own, alike of the gates and of the rows: of lane `q + 4 g`, gates `16 q` to `16 q +
    /// 15` in turn, 4 of each of the 4 runs of 16, so that it reads 16 of a token's gates and 8 words of a row at once.
    /// Of 2048 tokens, where `gemm` made the sums of a controller's rows, `[tokens][2][n]`, in 39 us, and this kernel
    /// read them, in 83 us, it takes 72 us: the tiles' controllers in turn keep 88 registers, where all after the
    /// products kept 98, and 20 warps of an SM, where 16 took 95 us.
    #[allow(clippy::too_many_arguments)]
    pub extern "ptx-kernel" fn control_batch(
        cur: *const f32,
        msg: *const f32,
        gates: *const f32,
        fg: *const u32,
        out: *mut f32,
        quads: u32,
        tokens: u32,
    ) {
        let (g, q, ch, e, end, tile, size, n, pairs, bx, nbx): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let at: u64;
        let past: pred;
        shl.b32(pairs, quads, 1);
        shl.b32(n, quads, 2);
        mov.u32(q, tid.x);
        mov.u32(g, tid.y);
        mov.u32(bx, ctaid.x);
        mov.u32(nbx, nctaid.x);
        // Tokens `16 ctaid.y + g` and 8 after, of a block of [4][8]: rows g and g + 8, and whether each is of the
        // batch.
        let (rows, inside): ([u32; 2], [pred; 2]);
        mov.u32(rows[0], ctaid.y);
        mov.u32(size, ntid.y);
        mul.lo.u32(rows[0], rows[0], size);
        shl.b32(rows[0], rows[0], 1);
        add.u32(rows[0], rows[0], g);
        add.u32(rows[1], rows[0], size);
        for w in 0..2 {
            setp.lt.u32(inside[w], rows[w], tokens);
        }
        // The gates, the first operands: of run `ks`, `a[4 ks + w]` of row g + 8w, gates `16 q + 4 ks` and one after,
        // and `a[4 ks + 2 + w]` the two after them; none of a token past the batch.
        let a: [bf16x2; 16];
        for w in 0..2 {
            let v: [f32; 16];
            for i in 0..16 {
                mov.f32(v[i], 0.0);
            }
            for s in 0..4 {
                mad.lo.u32(e, rows[w], 16, s as u32);
                mad.lo.u32(e, q, 4, e);
                mad.wide.u32(at, e, 16, gates);
                if inside[w] {
                    ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                }
            }
            for ks in 0..4 {
                cvt.rn.bf16x2.f32(a[4 * ks + w], v[4 * ks + 1], v[4 * ks]);
                cvt.rn.bf16x2.f32(a[4 * ks + 2 + w], v[4 * ks + 3], v[4 * ks + 2]);
            }
        }
        // Of each tile in turn, its products, then the controller of each of the lane's pairs of a token and 2
        // channels, `ys[16 w + 2 nt + j]` of row g + 8w, tile nt and its channel `2q + j`, of each row in turn, then
        // each tile, as the stores take them. A tile's loads are under guards, not past a jump, so that those of the
        // tiles after it start before its products: of the rows of `fg`, none past the channels, and of `cur` and
        // `msg`, none past the batch's `tokens * pairs` pairs.
        let (ys, total, col, first, wx): ([f32; 32], u32, u32, u32, u32);
        mul.lo.u32(total, tokens, pairs);
        mad.lo.u32(first, bx, 4, q);
        shl.b32(wx, nbx, 2);
        for nt in 0..8 {
            // The second operands, column g of forget's and gain's rows of the tile's channels, the lane's 8 words of
            // each, of run `ks` words `2 ks` and `2 ks + 1`.
            let whole: pred;
            mad.lo.u32(tile, nbx, nt as u32, bx);
            mad.lo.u32(end, tile, 8, 8);
            setp.le.u32(whole, end, n);
            mad.lo.u32(ch, tile, 8, g);
            let (fw, gw): ([u32; 8], [u32; 8]);
            for i in 0..8 {
                mov.u32(fw[i], 0);
                mov.u32(gw[i], 0);
            }
            for s in 0..2 {
                let (af, ag): (u64, u64);
                mad.lo.u32(e, ch, 8, s as u32);
                mad.lo.u32(e, q, 2, e);
                mad.wide.u32(af, e, 16, fg);
                add.u32(e, ch, n);
                mad.lo.u32(e, e, 8, s as u32);
                mad.lo.u32(e, q, 2, e);
                mad.wide.u32(ag, e, 16, fg);
                if whole {
                    ld.global.nc.v4.u32((fw[4 * s], fw[4 * s + 1], fw[4 * s + 2], fw[4 * s + 3]), [af]);
                    ld.global.nc.v4.u32((gw[4 * s], gw[4 * s + 1], gw[4 * s + 2], gw[4 * s + 3]), [ag]);
                }
            }
            // The inputs and messages of the lane's pairs, `x[2 w + j]` and `v[..]`.
            let (x, v): ([f32; 4], [f32; 4]);
            for i in 0..4 {
                mov.f32(x[i], 0.0);
                mov.f32(v[i], 0.0);
            }
            mad.lo.u32(col, wx, nt as u32, first);
            for w in 0..2 {
                let (ac, am): (u64, u64);
                let held: pred;
                mad.lo.u32(e, rows[w], pairs, col);
                setp.lt.u32(held, e, total);
                mad.wide.u32(ac, e, 8, cur);
                mad.wide.u32(am, e, 8, msg);
                if held {
                    ld.global.nc.v2.f32((x[2 * w], x[2 * w + 1]), [ac]);
                    ld.global.nc.v2.f32((v[2 * w], v[2 * w + 1]), [am]);
                }
            }
            // `f[2 w + j]` and `gn[..]` of row g + 8w and channel `2q + j`.
            let (f, gn): ([f32; 4], [f32; 4]);
            for i in 0..4 {
                mov.f32(f[i], 0.0);
                mov.f32(gn[i], 0.0);
            }
            for ks in 0..4 {
                let (bf, bg): ([bf16x2; 2], [bf16x2; 2]);
                for h in 0..2 {
                    mov.b32(bf[h], fw[2 * ks + h]);
                    mov.b32(bg[h], gw[2 * ks + h]);
                }
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (f[0], f[1], f[2], f[3]),
                    (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                    (bf[0], bf[1]),
                    (f[0], f[1], f[2], f[3]),
                );
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (gn[0], gn[1], gn[2], gn[3]),
                    (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                    (bg[0], bg[1]),
                    (gn[0], gn[1], gn[2], gn[3]),
                );
            }
            for i in 0..4 {
                let y: f32;
                tanh(f[i]);
                tanh(gn[i]);
                neg.f32(f[i], f[i]);
                fma.rn.f32(y, f[i], x[i], x[i]);
                fma.rn.f32(ys[16 * (i / 2) + 2 * nt + i % 2], gn[i], v[i], y);
            }
        }
        // The two rows, a block's height of tokens apart, and the 8 tiles of each row, a grid's width of pairs of
        // channels apart: pair `4 ctaid.x + q` of a token's and each `4 nctaid.x` after it.
        let (nr, mr, tok): (u32, u32, u32);
        setp.ge.u32(past, q, 4);
        if past {
            bra(stored);
        }
        mov.u32(tok, rows[0]);
        mov.u32(nr, 0);
        label(each_row);
        setp.ge.u32(past, nr, 2);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, tok, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_tile);
        setp.ge.u32(past, mr, 8);
        if past {
            bra(tiles_stored);
        }
        setp.ge.u32(past, col, pairs);
        if past {
            bra(tiles_stored);
        }
        mad.lo.u32(e, tok, pairs, col);
        mad.wide.u32(at, e, 8, out);
        st.global.v2.f32([at], (ys[0], ys[1]));
        for i in 0..14 {
            mov.f32(ys[i], ys[i + 2]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_tile);
        label(tiles_stored);
        for i in 0..16 {
            mov.f32(ys[i], ys[i + 16]);
        }
        add.u32(tok, tok, size);
        add.u32(nr, nr, 1);
        bra(each_row);
        label(stored);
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
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// `copy_words` of runs of 1000, 0 and 37 words of page-locked memory, by blocks of 128 threads: each buffer's
    /// first words are its run's, and the rest as they were. It runs where a GPU is.
    #[test]
    fn copy_words_copies_the_words() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let runs = [1000usize, 0, 37];
        let mut from = runs.map(|n| cuda.pinned::<u32>(n.max(1)).unwrap());
        for (r, x) in from.iter_mut().enumerate() {
            x.host_mut().unwrap().iter_mut().enumerate().for_each(|(i, w)| *w = 7 * i as u32 + 1 + 10000 * r as u32);
        }
        let [mut y0, mut y1, mut y2] = runs.map(|n| cuda.upload(&vec![5u32; n + 100]).unwrap());
        let [n0, n1, n2] = runs.map(|n| n as u32);
        let g = Grid::of([9, 1, 1], [128, 1, 1]);
        k.copy_words(g, &from[0], &mut y0, n0, &from[1], &mut y1, n1, &from[2], &mut y2, n2).unwrap();
        for (r, y) in [y0, y1, y2].iter().enumerate() {
            let want: Vec<u32> =
                (0..runs[r] + 100).map(|i| if i < runs[r] { 7 * i as u32 + 1 + 10000 * r as u32 } else { 5 }).collect();
            assert_eq!(y.read().unwrap(), want, "run {r}");
        }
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
        let grid = Grid::of([4, 1, 1], [32, 1, 1]);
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

    /// `control_batch` of 70 tokens of 136 channels, a block's 64 tokens and 6 of the next, and 2 blocks' 64 channels
    /// and 8 of a third, of gates and rows of `fg` whose sums are from -6 to 6: `cur - tanh(f) cur + tanh(g) msg` of
    /// each within 2e-5 of the greater of its terms, of f64's of the BF16 gates and rows. It runs where a GPU is.
    #[test]
    fn control_batch_makes_each_channel_of_its_gates() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (tokens, n) = (70usize, 136usize);
        let value = |i: usize, a: f32| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * a;
        let bf16 = |v: f32| f32::from_bits(v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000);
        let cur: Vec<f32> = (0..tokens * n).map(|i| value(i, 3.0)).collect();
        let msg: Vec<f32> = (0..tokens * n).map(|i| value(i + 13, 2.0)).collect();
        let gates: Vec<f32> = (0..tokens * 64).map(|i| value(i + 29, 0.75)).collect();
        let rows: Vec<f32> = (0..2 * n * 64).map(|i| bf16(value(i + 31, 0.25))).collect();
        let words: Vec<u32> =
            rows.as_chunks::<2>().0.iter().map(|[l, h]| (l.to_bits() >> 16) | (h.to_bits() & 0xffff_0000)).collect();
        let (cb, mb) = (cuda.upload(&cur).unwrap(), cuda.upload(&msg).unwrap());
        let (gb, fb) = (cuda.upload(&gates).unwrap(), cuda.upload(&words).unwrap());
        let mut out = cuda.upload(&vec![f32::NAN; tokens * n]).unwrap();
        let grid = Grid::of([n.div_ceil(64), tokens.div_ceil(16), 1], [4, 8, 1]);
        k.control_batch(grid, &cb, &mb, &gb, &fb, &mut out, (n / 4) as u32, tokens as u32).unwrap();
        let out = out.read().unwrap();
        for t in 0..tokens {
            let sum = |r: usize| -> f64 {
                (0..64).map(|j| f64::from(rows[r * 64 + j]) * f64::from(bf16(gates[t * 64 + j]))).sum()
            };
            for i in 0..n {
                let (x, v) = (f64::from(cur[t * n + i]), f64::from(msg[t * n + i]));
                let (f, g) = (sum(i).tanh(), sum(n + i).tanh());
                let want = x - f * x + g * v;
                let got = f64::from(out[t * n + i]);
                assert!(
                    (got - want).abs() <= 2e-5 * x.abs().max(v.abs()).max(1.0),
                    "token {t}, channel {i}: {got} {want}"
                );
            }
        }
    }

    /// `rms` of 70 tokens of two inputs of 136 channels, then `gates` of 64 rows of their 2 halves of 17 runs, no
    /// multiple of 4, and of tokens past a block's: the inverses within 1e-6 of f64's of their rms, and each gate
    /// within 1e-5 of the greater of the f64 sum of its terms' magnitudes and 1, each term a BF16 value of the row
    /// times its token's value times the inverse, rounded to the nearest BF16. It runs where a GPU is.
    #[test]
    fn gates_multiply_each_input_normed() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let (tokens, n, eps) = (70usize, 136usize, 1e-6f32);
        let value = |i: usize, a: f32| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * a;
        let bf16 = |v: f32| f32::from_bits(v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000);
        let x: Vec<f32> = (0..tokens * n).map(|i| value(i, 3.0)).collect();
        let x2: Vec<f32> = (0..tokens * n).map(|i| value(i + 13, 2.0)).collect();
        let rows: Vec<f32> = (0..64 * 2 * n).map(|i| bf16(value(i + 31, 0.25))).collect();
        let words: Vec<u32> =
            rows.as_chunks::<2>().0.iter().map(|[l, h]| (l.to_bits() >> 16) | (h.to_bits() & 0xffff_0000)).collect();
        let (xb, x2b, wb) = (cuda.upload(&x).unwrap(), cuda.upload(&x2).unwrap(), cuda.upload(&words).unwrap());
        let mut inv = [0, 1].map(|_| cuda.upload(&vec![f32::NAN; tokens]).unwrap());
        let grid = Grid::of([1, 1, tokens], [256, 1, 1]);
        for (input, inv) in [&xb, &x2b].into_iter().zip(&mut inv) {
            k.rms(grid, input, inv, (n / 4) as u32, tokens as u32, eps).unwrap();
        }
        let [rs, rs2] = [&inv[0], &inv[1]].map(|b| b.read().unwrap());
        for (input, got) in [(&x, &rs), (&x2, &rs2)] {
            for t in 0..tokens {
                let row = &input[t * n..(t + 1) * n];
                let mean = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
                let want = 1.0 / (mean + f64::from(eps)).sqrt();
                assert!((f64::from(got[t]) - want).abs() <= 1e-6 * want, "token {t}: {} {want}", got[t]);
            }
        }
        let mut y = cuda.upload(&vec![f32::NAN; tokens * 64]).unwrap();
        let grid = Grid::of([1, tokens.div_ceil(32), 1], [4, 8, 8]);
        k.gates::<8>(grid, &wb, &xb, &x2b, &inv[0], &inv[1], &mut y, 16, (n / 8) as u32, tokens as u32).unwrap();
        let y = y.read().unwrap();
        for t in 0..tokens {
            for r in 0..64 {
                let terms = (0..2 * n).map(|j| {
                    let v = if j < n { bf16(x[t * n + j] * rs[t]) } else { bf16(x2[t * n + j - n] * rs2[t]) };
                    f64::from(rows[r * 2 * n + j]) * f64::from(v)
                });
                let (want, most) = terms.fold((0.0, 0.0), |(s, m), v: f64| (s + v, m + v.abs()));
                let got = f64::from(y[t * 64 + r]);
                assert!((got - want).abs() <= 1e-5 * f64::max(most, 1.0), "token {t}, row {r}: {got} {want}");
            }
        }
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
                let g = Grid::of([11, 24, count], [128, 1, 1]);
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
