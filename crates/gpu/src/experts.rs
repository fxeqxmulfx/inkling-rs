//! The routed experts of a step. The router picks each token's 8 experts; the GPU works out those that its cache holds,
//! where a layer's `table` `[128]` gives each expert's slot, or a number not below the slots' where it has none, and
//! the CPU the others, which the last kernel adds in.
//!
//! A slot holds an expert's matrix as the checkpoint has it, its codes in one bank and its scales in another, each
//! `[slots][rows][.]`. NVFP4: a run of 16 bytes has 32 codes of E2M1, element `2j` in the low nibble of byte `j`, and
//! its two E4M3 scales, of 16 codes each, are a `u16` of the scales' bank; the expert's factor is `amax / denominator`.
//! MXFP8: a run of 16 bytes has 16 codes of E4M3, and two runs share a UE8M0 scale, `2^(s - 127)`, a byte of the
//! scales' bank.
//!
//! A warp works out 32 rows of an expert, `ctaid.y` of the token's 8: 4 lanes share each row's runs, and each lane has
//! 4 rows, so that the 32 floats of the input that a run needs serve 4. The sums of a row are traded among its lanes
//! until lane `l` has row `l` of the warp's, which it writes.

#[kernite_macros::kernels]
pub mod kernels {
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

    /// `1 / (1 + exp(-x))`, into `y`.
    fn sigmoid(y: f32, x: f32) {
        mul.rn.f32(y, x, -1.442_695);
        ex2.approx.f32(y, y);
        add.rn.f32(y, y, 1.0);
        rcp.rn.f32(y, y);
    }

    /// The 8 experts of token `ctaid.x` of `tokens`, by a block of 128, a thread an expert: those of the largest
    /// sigmoid of their logit plus their bias, a tie going to the lower index, in that order, into `ids` `[tokens][8]`;
    /// and their sigmoids over the 8's sum, times `scale`, into `wts`.
    pub extern "ptx-kernel" fn route(
        logits: *const f32,
        bias: *const f32,
        ids: *mut u32,
        wts: *mut f32,
        tokens: u32,
        scale: f32,
    ) {
        // Keys at 0, sigmoids at 512, ranks at 1024, indexes at 1536, the 8's sigmoids at 2048.
        let words: shared<[u32; 520]>;
        let (t, token, e, j, rank, id, base, mine): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (l, b, sig, key, other, s, sum): (f32, f32, f32, f32, f32, f32, f32);
        let (past, inside, more, tie): (pred, pred, pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        setp.lt.u32(inside, t, 128);
        mov.f32(l, 0.0);
        mov.f32(b, f32::NEG_INFINITY);
        mad.lo.u32(e, token, 128, t);
        mad.wide.u32(at, e, 4, logits);
        if inside {
            ld.global.nc.f32(l, [at]);
        }
        mad.wide.u32(at, t, 4, bias);
        if inside {
            ld.global.nc.f32(b, [at]);
        }
        sigmoid(sig, l);
        add.rn.f32(key, sig, b);
        mov.u32(base, words);
        mad.lo.u32(mine, t, 4, base);
        setp.ge.u32(past, t, 128);
        if past {
            bra(keyed);
        }
        st.shared.f32([mine], key);
        st.shared.f32([mine + 512], sig);
        st.shared.u32([mine + 1536], t);
        label(keyed);
        bar.sync(0);
        // The rank of the thread's expert: how many come before it.
        mov.u32(rank, 0);
        mov.u32(j, 0);
        label(ranking);
        setp.ge.u32(past, j, 128);
        if past {
            bra(ranked);
        }
        mad.lo.u32(e, j, 4, base);
        ld.shared.f32(other, [e]);
        setp.gt.f32(more, other, key);
        setp.lt.u32(tie, j, t);
        setp.eq.and.f32(tie, other, key, tie);
        or.pred(more, more, tie);
        if more {
            add.u32(rank, rank, 1);
        }
        add.u32(j, j, 1);
        bra(ranking);
        label(ranked);
        bar.sync(0);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        st.shared.u32([mine + 1024], rank);
        label(stored);
        bar.sync(0);
        // The expert of the thread's rank.
        mov.u32(id, 0);
        mov.f32(s, 0.0);
        mov.u32(j, 0);
        label(finding);
        setp.ge.u32(past, j, 128);
        if past {
            bra(found);
        }
        mad.lo.u32(e, j, 4, base);
        ld.shared.u32(rank, [e + 1024]);
        setp.eq.u32(more, rank, t);
        if more {
            ld.shared.u32(id, [e + 1536]);
        }
        if more {
            ld.shared.f32(s, [e + 512]);
        }
        add.u32(j, j, 1);
        bra(finding);
        label(found);
        bar.sync(0);
        setp.ge.u32(past, t, 8);
        if past {
            bra(chosen);
        }
        st.shared.f32([mine + 2048], s);
        label(chosen);
        bar.sync(0);
        mov.f32(sum, 0.0);
        for k in 0..8 {
            ld.shared.f32(other, [base + 2048 + 4 * k]);
            add.rn.f32(sum, sum, other);
        }
        add.rn.f32(sum, sum, 1e-20);
        div.rn.f32(s, s, sum);
        mul.rn.f32(s, s, scale);
        setp.ge.u32(past, t, 8);
        if past {
            ret();
        }
        mad.lo.u32(e, token, 8, t);
        mad.wide.u32(at, e, 4, ids);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts);
        st.global.f32([at], s);
    }

    /// `part + a c0 + b c1`, into `part`, of the E2M1 codes `c0` and `c1` at bits 12..9 of the halves of `sh`, each
    /// code's value times 2^-14. A nibble `s e1 e0 m` at bits 12..9 of a half is the half of its value times 2^-14, but
    /// for the sign, which `a + 7 s` moves to bit 15. Every GPU has this: what a decode step's product of an expert
    /// waits for is memory.
    fn fp4x2(part: f32, sh: u32, a: f32, b: f32) {
        let (m, sg, hv): (u32, u32, u32);
        let (h0, h1): (f16, f16);
        let (f0, f1): (f32, f32);
        and.b32(m, sh, 0x1E00_1E00);
        and.b32(sg, sh, 0x1000_1000);
        mad.lo.u32(hv, sg, 7, m);
        mov.b32((h0, h1), hv);
        cvt.f32.f16(f0, h0);
        cvt.f32.f16(f1, h1);
        fma.rn.f32(part, f0, a, part);
        fma.rn.f32(part, f1, b, part);
    }

    /// The two E4M3 scales of a `u16`, the low byte's into `s0`: its bits 6..0 moved to 26..20 of an f32 are its value
    /// times 2^-120, as the scales are not below 0.
    fn e4m3x2(s0: f32, s1: f32, sc: u16) {
        let (w, e0, e1): (u32, u32, u32);
        cvt.u32.u16(w, sc);
        shl.b32(e0, w, 20);
        and.b32(e0, e0, 0x07F0_0000);
        shl.b32(e1, w, 12);
        and.b32(e1, e1, 0x07F0_0000);
        mov.b32(s0, e0);
        mov.b32(s1, e1);
        mul.rn.f32(s0, s0, 1.329_228e36);
        mul.rn.f32(s1, s1, 1.329_228e36);
    }

    /// The products of the token's experts that the cache holds, in NVFP4: expert `ids[ctaid.y]`, of the 8, where
    /// `table` gives it a slot below `slots`, times its input, the `quads` runs of 32 floats at run `k * xstride` of
    /// `x`; with `UP` its gate and up rows, interleaved, into the SITU of each pair, else its rows: into row `k` of `y`
    /// `[8][.]`. `factors` `[128]` are the layer's experts' factors. A block is `[4][8][warps]` and the grid `[1][1][8
    /// blocks]`: block `ctaid.z` is block `ctaid.z - k blocks` of expert `k`'s, and a warp has 32 rows, which the 4
    /// threads along x share. Row `k` of `y` is the `outs` of the expert's `blocks` blocks: `rows` where `UP` is 0,
    /// `rows / 2` where it is 1.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn nvfp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        ids: *const u32,
        table: *const u32,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        quads: u32,
        slots: u32,
        xstride: u32,
        blocks: u32,
        outs: u32,
        beta: f32,
        lb: f32,
    ) {
        let (sub, grp, warp, size, base, k, b, id, slot, ok, q, e, row, xe): (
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
        let f: f32;
        let past: pred;
        let at: u64;
        mov.u32(sub, tid.x);
        mov.u32(grp, tid.y);
        mov.u32(warp, ctaid.z);
        mov.u32(size, ntid.z);
        mov.u32(e, tid.z);
        mad.lo.u32(warp, warp, size, e);
        // The expert k of the block, and the block b of its.
        mov.u32(b, ctaid.z);
        mov.u32(k, 0);
        label(splitting);
        setp.lt.u32(past, b, blocks);
        if past {
            bra(split);
        }
        setp.ge.u32(past, k, 8);
        if past {
            bra(split);
        }
        sub.u32(b, b, blocks);
        add.u32(k, k, 1);
        bra(splitting);
        label(split);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        mad.lo.u32(base, b, size, e);
        shl.b32(base, base, 5);
        let acc: [f32; 4];
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.u32(ok, 0);
        mov.f32(f, 0.0);
        // The warp's rows, the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        add.u32(e, base, 31);
        setp.ge.u32(past, e, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, grp, 8);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, k, 4, ids);
        ld.global.nc.u32(id, [at]);
        setp.ge.u32(past, id, 128);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, id, 4, table);
        ld.global.nc.u32(slot, [at]);
        setp.ge.u32(past, slot, slots);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, id, 4, factors);
        ld.global.nc.f32(f, [at]);
        mov.u32(ok, 1);
        mov.u32(q, sub);
        label(each_run);
        setp.ge.u32(past, q, quads);
        if past {
            bra(summed);
        }
        let xv: [f32; 32];
        mad.lo.u32(xe, k, xstride, q);
        for j in 0..8 {
            mad.lo.u32(e, xe, 8, j as u32);
            mad.wide.u32(at, e, 16, x);
            ld.global.nc.v4.f32((xv[4 * j], xv[4 * j + 1], xv[4 * j + 2], xv[4 * j + 3]), [at]);
        }
        for r in 0..4 {
            let w: [u32; 4];
            let sc: u16;
            let (s0, s1): (f32, f32);
            let part: [f32; 2];
            mad.lo.u32(row, grp, 4, base);
            add.u32(row, row, r as u32);
            mad.lo.u32(e, slot, rows, row);
            mad.lo.u32(e, e, quads, q);
            mad.wide.u32(at, e, 16, codes);
            ld.global.nc.v4.u32((w[0], w[1], w[2], w[3]), [at]);
            mad.wide.u32(at, e, 2, scales);
            ld.global.nc.u16(sc, [at]);
            mov.f32(part[0], 0.0);
            mov.f32(part[1], 0.0);
            // Word j has elements 8j..8j + 8: nibble k of its low half is element 8j + k, of its high half 8j + 4 + k.
            for j in 0..4 {
                for n in 0..4 {
                    let sh: u32;
                    if n == 3 {
                        shr.u32(sh, w[j], 3);
                    } else {
                        shl.b32(sh, w[j], 9 - 4 * n);
                    }
                    fp4x2(part[j / 2], sh, xv[8 * j + n], xv[8 * j + 4 + n]);
                }
            }
            e4m3x2(s0, s1, sc);
            fma.rn.f32(acc[r], part[0], s0, acc[r]);
            fma.rn.f32(acc[r], part[1], s1, acc[r]);
        }
        add.u32(q, q, 4);
        bra(each_run);
        label(summed);
        // The codes' values are times 2^-14.
        mul.rn.f32(f, f, 16384.0);
        let (mine, keep, give, got): (pred, f32, f32, f32);
        let (bit, out): (u32, u32);
        if UP == 1 {
            // Rows 4 grp .. 4 grp + 4 are the gate and up rows of pairs 2 grp and 2 grp + 1: lane sub keeps the pair
            // sub & 1, summed over the lanes sub and sub ^ 1, then sub ^ 2's sums of it.
            let pair: [f32; 2];
            and.b32(bit, sub, 1);
            setp.ne.u32(mine, bit, 0);
            for p in 0..2 {
                selp.f32(keep, acc[2 + p], acc[p], mine);
                selp.f32(give, acc[p], acc[2 + p], mine);
                shfl.sync.bfly.b32(got, give, 1, 31, 0xffffffff);
                add.rn.f32(pair[p], keep, got);
            }
            for p in 0..2 {
                shfl.sync.bfly.b32(got, pair[p], 2, 31, 0xffffffff);
                add.rn.f32(pair[p], pair[p], got);
                mul.rn.f32(pair[p], pair[p], f);
            }
            // SITU: beta tanh(g / beta) sigmoid(g) lb tanh(u / lb).
            let (g, s, u): (f32, f32, f32);
            div.rn.f32(g, pair[0], beta);
            tanh(g);
            mul.rn.f32(g, g, beta);
            sigmoid(s, pair[0]);
            mul.rn.f32(g, g, s);
            div.rn.f32(u, pair[1], lb);
            tanh(u);
            mul.rn.f32(u, u, lb);
            mul.rn.f32(g, g, u);
            setp.ge.u32(past, sub, 2);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            // Pair 2 grp + sub of the warp's 16.
            setp.ge.u32(past, grp, 8);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 16, sub);
            mad.lo.u32(out, grp, 2, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], g);
        } else {
            // Lane sub keeps rows sub & 2 and the next, summed over the lanes sub and sub ^ 2, then row sub of them.
            let two: [f32; 2];
            let v: f32;
            and.b32(bit, sub, 2);
            setp.ne.u32(mine, bit, 0);
            for p in 0..2 {
                selp.f32(keep, acc[2 + p], acc[p], mine);
                selp.f32(give, acc[p], acc[2 + p], mine);
                shfl.sync.bfly.b32(got, give, 2, 31, 0xffffffff);
                add.rn.f32(two[p], keep, got);
            }
            and.b32(bit, sub, 1);
            setp.ne.u32(mine, bit, 0);
            selp.f32(keep, two[1], two[0], mine);
            selp.f32(give, two[0], two[1], mine);
            shfl.sync.bfly.b32(got, give, 1, 31, 0xffffffff);
            add.rn.f32(v, keep, got);
            mul.rn.f32(v, v, f);
            setp.ge.u32(past, sub, 4);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 8);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 32, sub);
            mad.lo.u32(out, grp, 4, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], v);
        }
    }

    /// `part + a c0 + b c1`, into `part`, of the E4M3 codes `c0` and `c1` in the high bytes of the halves of `u`, each
    /// code's value times 2^-8: a byte `b` as the half `(b & 0x80) << 8 | (b & 0x7F) << 7` is its value times 2^-8, its
    /// subnormals too.
    fn fp8x2(part: f32, u: u32, a: f32, b: f32) {
        let (m, sg, hv): (u32, u32, u32);
        let (h0, h1): (f16, f16);
        let (f0, f1): (f32, f32);
        shr.u32(m, u, 1);
        and.b32(m, m, 0x3F80_3F80);
        and.b32(sg, u, 0x8000_8000);
        or.b32(hv, m, sg);
        mov.b32((h0, h1), hv);
        cvt.f32.f16(f0, h0);
        cvt.f32.f16(f1, h1);
        fma.rn.f32(part, f0, a, part);
        fma.rn.f32(part, f1, b, part);
    }

    /// The products of the token's experts that the cache holds, in MXFP8, as [`nvfp4`] has them: expert `ids[k]`,
    /// where `table` gives it a slot below `slots`, times its input, the `runs` runs of 32 floats at run `k * xstride`
    /// of `x`, each the run of 32 codes of a scale's; with `UP` its gate and up rows, interleaved, into the SITU of
    /// each pair, else its rows: into row `k` of `y` `[8][.]`. `factors` `[128]` are the layer's experts' factors. A
    /// block is `[4][8][warps]` and the grid `[1][1][8 blocks]`: block `ctaid.z` is block `ctaid.z - k blocks` of
    /// expert `k`'s, and a warp has 32 rows, which the 4 threads along x share. Row `k` of `y` is the `outs` of the
    /// expert's `blocks` blocks: `rows` where `UP` is 0, `rows / 2` where it is 1.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn mxfp8<const UP: usize>(
        codes: *const u32,
        scales: *const u8,
        ids: *const u32,
        table: *const u32,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        runs: u32,
        slots: u32,
        xstride: u32,
        blocks: u32,
        outs: u32,
        beta: f32,
        lb: f32,
    ) {
        let (sub, grp, warp, size, base, k, b, id, slot, ok, q, e, row, xe): (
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
        let f: f32;
        let past: pred;
        let at: u64;
        mov.u32(sub, tid.x);
        mov.u32(grp, tid.y);
        mov.u32(warp, ctaid.z);
        mov.u32(size, ntid.z);
        mov.u32(e, tid.z);
        mad.lo.u32(warp, warp, size, e);
        // The expert k of the block, and the block b of its.
        mov.u32(b, ctaid.z);
        mov.u32(k, 0);
        label(splitting);
        setp.lt.u32(past, b, blocks);
        if past {
            bra(split);
        }
        setp.ge.u32(past, k, 8);
        if past {
            bra(split);
        }
        sub.u32(b, b, blocks);
        add.u32(k, k, 1);
        bra(splitting);
        label(split);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        mad.lo.u32(base, b, size, e);
        shl.b32(base, base, 5);
        let acc: [f32; 4];
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.u32(ok, 0);
        mov.f32(f, 0.0);
        // The warp's rows, the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        add.u32(e, base, 31);
        setp.ge.u32(past, e, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, grp, 8);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, k, 4, ids);
        ld.global.nc.u32(id, [at]);
        setp.ge.u32(past, id, 128);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, id, 4, table);
        ld.global.nc.u32(slot, [at]);
        setp.ge.u32(past, slot, slots);
        if past {
            bra(summed);
        }
        mov.f32(f, 1.0);
        mov.u32(ok, 1);
        mov.u32(q, sub);
        label(each_run);
        setp.ge.u32(past, q, runs);
        if past {
            bra(summed);
        }
        let xv: [f32; 32];
        mad.lo.u32(xe, k, xstride, q);
        for j in 0..8 {
            mad.lo.u32(e, xe, 8, j as u32);
            mad.wide.u32(at, e, 16, x);
            ld.global.nc.v4.f32((xv[4 * j], xv[4 * j + 1], xv[4 * j + 2], xv[4 * j + 3]), [at]);
        }
        for r in 0..4 {
            let w: [u32; 8];
            let sc: u8;
            let (bits, zero): (u32, u32);
            let (sf, part): (f32, f32);
            mov.u32(zero, 0);
            mad.lo.u32(row, grp, 4, base);
            add.u32(row, row, r as u32);
            mad.lo.u32(e, slot, rows, row);
            mad.lo.u32(e, e, runs, q);
            mad.wide.u32(at, e, 1, scales);
            ld.global.nc.u8(sc, [at]);
            shl.b32(e, e, 1);
            mad.wide.u32(at, e, 16, codes);
            ld.global.nc.v4.u32((w[0], w[1], w[2], w[3]), [at]);
            ld.global.nc.v4.u32((w[4], w[5], w[6], w[7]), [at + 16]);
            mov.f32(part, 0.0);
            // Word j has elements 4j..4j + 4, a byte each.
            for j in 0..8 {
                for h in 0..2 {
                    let u: u32;
                    if h == 0 {
                        prmt.b32(u, w[j], zero, 0x1404);
                    } else {
                        prmt.b32(u, w[j], zero, 0x3424);
                    }
                    fp8x2(part, u, xv[4 * j + 2 * h], xv[4 * j + 2 * h + 1]);
                }
            }
            // UE8M0: 2^(s - 127), the bits of an f32 of exponent s.
            cvt.u32.u8(bits, sc);
            shl.b32(bits, bits, 23);
            mov.b32(sf, bits);
            fma.rn.f32(acc[r], part, sf, acc[r]);
        }
        add.u32(q, q, 4);
        bra(each_run);
        label(summed);
        // The codes' values are times 2^-8.
        mul.rn.f32(f, f, 256.0);
        let (mine, keep, give, got): (pred, f32, f32, f32);
        let (bit, out): (u32, u32);
        if UP == 1 {
            // Rows 4 grp .. 4 grp + 4 are the gate and up rows of pairs 2 grp and 2 grp + 1: lane sub keeps the pair
            // sub & 1, summed over the lanes sub and sub ^ 1, then sub ^ 2's sums of it.
            let pair: [f32; 2];
            and.b32(bit, sub, 1);
            setp.ne.u32(mine, bit, 0);
            for p in 0..2 {
                selp.f32(keep, acc[2 + p], acc[p], mine);
                selp.f32(give, acc[p], acc[2 + p], mine);
                shfl.sync.bfly.b32(got, give, 1, 31, 0xffffffff);
                add.rn.f32(pair[p], keep, got);
            }
            for p in 0..2 {
                shfl.sync.bfly.b32(got, pair[p], 2, 31, 0xffffffff);
                add.rn.f32(pair[p], pair[p], got);
                mul.rn.f32(pair[p], pair[p], f);
            }
            // SITU: beta tanh(g / beta) sigmoid(g) lb tanh(u / lb).
            let (g, s, u): (f32, f32, f32);
            div.rn.f32(g, pair[0], beta);
            tanh(g);
            mul.rn.f32(g, g, beta);
            sigmoid(s, pair[0]);
            mul.rn.f32(g, g, s);
            div.rn.f32(u, pair[1], lb);
            tanh(u);
            mul.rn.f32(u, u, lb);
            mul.rn.f32(g, g, u);
            setp.ge.u32(past, sub, 2);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            // Pair 2 grp + sub of the warp's 16.
            setp.ge.u32(past, grp, 8);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 16, sub);
            mad.lo.u32(out, grp, 2, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], g);
        } else {
            // Lane sub keeps rows sub & 2 and the next, summed over the lanes sub and sub ^ 2, then row sub of them.
            let two: [f32; 2];
            let v: f32;
            and.b32(bit, sub, 2);
            setp.ne.u32(mine, bit, 0);
            for p in 0..2 {
                selp.f32(keep, acc[2 + p], acc[p], mine);
                selp.f32(give, acc[p], acc[2 + p], mine);
                shfl.sync.bfly.b32(got, give, 2, 31, 0xffffffff);
                add.rn.f32(two[p], keep, got);
            }
            and.b32(bit, sub, 1);
            setp.ne.u32(mine, bit, 0);
            selp.f32(keep, two[1], two[0], mine);
            selp.f32(give, two[0], two[1], mine);
            shfl.sync.bfly.b32(got, give, 1, 31, 0xffffffff);
            add.rn.f32(v, keep, got);
            mul.rn.f32(v, v, f);
            setp.ge.u32(past, sub, 4);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 8);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 32, sub);
            mad.lo.u32(out, grp, 4, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], v);
        }
    }

    /// The end of the experts of a token: the sum of the `PARTS` rows of `cpu` `[PARTS][n]`, the parts of the experts'
    /// outputs that the CPU's NUMA nodes worked out, each times its weight, plus row `k` of `y` `[8][n]` times `wts[k]`
    /// for each `k` whose expert `ids[k]` `table` gives a slot below `slots`; then its short convolution with its ring
    /// and weights, each `[n][4]`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`, added to `x`. The output joins the ring.
    /// A thread a channel.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_res<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        ids: *const u32,
        table: *const u32,
        cpu: *const f32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        n: u32,
        slots: u32,
        scale: f32,
    ) {
        let (block, size, t, i, e, id, slot, k): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (a, v, wt, c, old, z): (f32, f32, f32, f32, f32, f32);
        let (named, held): (pred, pred);
        let at: u64;
        mov.f32(a, 0.0);
        for j in 0..8 {
            mov.u32(k, j as u32);
            mad.wide.u32(at, k, 4, ids);
            ld.global.nc.u32(id, [at]);
            setp.lt.u32(named, id, 128);
            mov.u32(slot, 0xffff_ffff);
            mad.wide.u32(at, id, 4, table);
            if named {
                ld.global.nc.u32(slot, [at]);
            }
            setp.lt.u32(held, slot, slots);
            mov.f32(v, 0.0);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.f32(v, [at]);
            }
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            fma.rn.f32(a, wt, v, a);
        }
        for p in 0..PARTS {
            mov.u32(k, p as u32);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.f32(c, [at]);
            add.rn.f32(a, a, c);
        }
        let (h, wq): ([f32; 3], [f32; 4]);
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wq[0], wq[1], wq[2], wq[3]), [at]);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
        // (w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale
        mul.rn.f32(v, wq[0], h[0]);
        fma.rn.f32(v, wq[1], h[1], v);
        fma.rn.f32(v, wq[2], h[2], v);
        fma.rn.f32(v, wq[3], a, v);
        add.rn.f32(v, v, a);
        mul.rn.f32(v, v, scale);
        st.global.v4.f32([at], (h[1], h[2], a, z));
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(old, [at]);
        add.rn.f32(old, old, v);
        st.global.f32([at], old);
    }
}
