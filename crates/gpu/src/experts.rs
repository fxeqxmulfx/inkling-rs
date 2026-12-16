//! The routed experts of a step. The router picks each token's 8 experts; the GPU works out those that its cache holds,
//! where a layer's `table` `[128]` gives each expert's slot, or a number not below the slots' where it has none, and
//! the CPU the others, which the last kernel adds in.
//!
//! A slot holds an expert's matrix, its codes in one bank and its scales in another. NVFP4: a run of 16 bytes has 32
//! codes of E2M1, element `2j` in the low nibble of byte `j`, and its two E4M3 scales, of 16 codes each, are a `u16` of
//! the scales' bank; the expert's factor is `amax / denominator`. The slot holds the step of 64 values of 8 rows
//! together, [`nvfp4_run`], and gate and up rows as [`nvfp4_row`] says, so that a tensor core's tile of 16 rows has 8
//! pairs' gates and ups, and its step is 4 whole lines of memory, as [`tile_nvfp4`] lays out the checkpoint's. MXFP8:
//! as the checkpoint has it, `[slots][rows][.]`, a run of 16 bytes 16 codes of E4M3, and two runs share a UE8M0 scale,
//! `2^(s - 127)`, a byte of the scales' bank.
//!
//! A step's warp works out 8 rows of one of the token's experts, whose bytes are all it reads of memory once the 32
//! floats of the input a run needs are in L1: each kernel says how its lanes share the rows and runs, and trade the
//! sums of a row until one lane has it, which it writes.

#[kernite_macros::kernels(consts = crate::has)]
pub mod kernels {
    /// The sum of `v` over the 32 lanes of the warp, into each lane's `v`.
    fn warp_sum(v: f32) {
        let w: f32;
        for half in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(w, v, half, 31, 0xffffffff);
            add.rn.f32(v, v, w);
        }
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

    /// `1 / (1 + exp(-x))`, into `y`.
    fn sigmoid(y: f32, x: f32) {
        mul.rn.f32(y, x, -1.442_695);
        ex2.approx.f32(y, y);
        add.rn.f32(y, y, 1.0);
        rcp.rn.f32(y, y);
    }

    /// Of round `q`, runs `8 q` to `8 q + 7` of `quads`, a multiple of 8, of token `token`'s input `x` and its weights
    /// `g`, into `xn` and `gn`; and of each, the 4 that go at it of `x_w`, the `k`-th of run `q % runs` of 32, into
    /// `xw` and `gw`, with `into` 1 where there are such; of a round past the runs, or where `none`, none.
    #[allow(clippy::too_many_arguments)]
    fn fetch(
        x: u64,
        g: u64,
        token: u32,
        quads: u32,
        runs: u32,
        q: u32,
        none: pred,
        xn: [f32; 32],
        gn: [f32; 32],
        xw: [f32; 32],
        gw: [f32; 32],
        into: [u32; 8],
    ) {
        let (first, k, from, run, e): (u32, u32, u32, u32, u32);
        let past: pred;
        let (at, at_g): (u64, u64);
        for r in 0..8 {
            mov.u32(into[r], 0);
            for u in 0..4 {
                mov.f32(xn[4 * r + u], 0.0);
                mov.f32(gn[4 * r + u], 1.0);
                mov.f32(xw[4 * r + u], 0.0);
                mov.f32(gw[4 * r + u], 1.0);
            }
        }
        if none {
            bra(fetched);
        }
        setp.ge.u32(past, q, quads);
        if past {
            bra(fetched);
        }
        mad.lo.u32(first, q, 8, 8);
        setp.gt.u32(past, first, quads);
        if past {
            bra(fetched);
        }
        for r in 0..8 {
            let (to, wider, fits): (pred, pred, pred);
            mad.lo.u32(run, q, 8, r as u32);
            mad.lo.u32(e, token, quads, run);
            mad.wide.u32(at, e, 16, x);
            mad.wide.u32(at_g, run, 16, g);
            ld.global.nc.v4.f32((xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]), [at]);
            ld.global.nc.v4.f32((gn[4 * r], gn[4 * r + 1], gn[4 * r + 2], gn[4 * r + 3]), [at_g]);
            div.u32(k, run, runs);
            rem.u32(from, run, runs);
            setp.lt.u32(to, k, 8);
            setp.lt.u32(wider, from, quads);
            if !to {
                bra(sourced);
            }
            if !wider {
                bra(sourced);
            }
            mad.lo.u32(from, from, 8, k);
            setp.lt.u32(fits, from, quads);
            if !fits {
                bra(sourced);
            }
            mov.u32(into[r], 1);
            mad.wide.u32(at_g, from, 16, g);
            ld.global.nc.v4.f32((gw[4 * r], gw[4 * r + 1], gw[4 * r + 2], gw[4 * r + 3]), [at_g]);
            mad.lo.u32(from, token, quads, from);
            mad.wide.u32(at, from, 16, x);
            ld.global.nc.v4.f32((xw[4 * r], xw[4 * r + 1], xw[4 * r + 2], xw[4 * r + 3]), [at]);
            label(sourced);
        }
        label(fetched);
    }

    /// The 8 experts of token `ctaid.y` of `tokens`, by a block of 128, a thread an expert: those of the largest
    /// sigmoid of their logit plus their bias, a tie going to the lower index, in that order, into `ids` `[tokens][8]`;
    /// their sigmoids over the 8's sum, times `scale`, into `wts`; and their slots of `held` `[128]`, `u32::MAX` of one
    /// that has none, into `places`. The first two into `ids_h` and `wts_h` too; and where `lays` is not 0, the
    /// token's input to the experts, `x / sqrt(mean(x²) + eps) g` of its `quads` runs of 4 floats of `x`, a multiple
    /// of 8, into `x_n`; into `x_h` too, memory that the host reads, where one of the 8 has no slot, for the experts
    /// that the CPUs have; and into `x_w` again, its runs of 4 in the order that [`nvfp4`]'s gate and up read: the
    /// first 4 of each run of 32 in turn, then the second 4 of each, and on to the eighth. Of a batch, whose input the
    /// caller norms and [`to_host`] sends to the host as BF16, it reads none of `x` and writes none of those: of 2048
    /// tokens, it took 88 us where it copied the input normed already into `x_n` and `x_w`.
    ///
    /// A thread loads its expert's logit, bias and slot and its first round of runs before anything else, so that it
    /// waits for them all at once. It counts the keys before its own, and then finds the expert of its rank, 4 words of
    /// shared memory a load, in code with no loop, so that its loads do not wait for each other; the first 8 lanes
    /// trade the 8's sigmoids.
    pub extern "ptx-kernel" fn route(
        logits: *const f32,
        bias: *const f32,
        held: *const u32,
        x: *const f32,
        g: *const f32,
        ids: *mut u32,
        wts: *mut f32,
        places: *mut u32,
        x_n: *mut f32,
        x_h: *mut f32,
        x_w: *mut f32,
        ids_h: *mut u32,
        wts_h: *mut f32,
        tokens: u32,
        quads: u32,
        scale: f32,
        eps: f32,
        lays: u32,
    ) {
        // Keys at 0, sigmoids at 512, ranks at 1024, slots at 1536; and each thread's sum of squares.
        let words: shared<[u32; 512], 16>;
        let squares: shared<[f32; 128]>;
        let (t, token, e, rank, id, base, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (l, b, sig, key, s, sum, got): (f32, f32, f32, f32, f32, f32, f32);
        let (past, inside, more, tie): (pred, pred, pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(token, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        // What the thread loads, first, so that it waits for all at once: its expert's logit, bias and slot, and its
        // first round of runs of the input, below.
        let slot: u32;
        setp.lt.u32(inside, t, 128);
        mov.f32(l, 0.0);
        mov.f32(b, f32::NEG_INFINITY);
        mov.u32(slot, 0);
        mad.lo.u32(e, token, 128, t);
        mad.wide.u32(at, e, 4, logits);
        if inside {
            ld.global.nc.f32(l, [at]);
        }
        mad.wide.u32(at, t, 4, bias);
        if inside {
            ld.global.nc.f32(b, [at]);
        }
        mad.wide.u32(at, t, 4, held);
        if inside {
            ld.global.nc.u32(slot, [at]);
        }
        let (xn, gn, xw, gw): ([f32; 32], [f32; 32], [f32; 32], [f32; 32]);
        let (into, runs, q): ([u32; 8], u32, u32);
        // Of a batch, none of the input: not its first round, its squares or its copies.
        let none: pred;
        setp.eq.u32(none, lays, 0);
        shr.b32(runs, quads, 3);
        mov.u32(q, t);
        fetch(x, g, token, quads, runs, q, none, xn, gn, xw, gw, into);
        // The token's input normed, its squares summed 4 values at a time, `ntid.x` apart, as kernite-dense's
        // `rms_norm` sums them, 16 a round, whose loads the thread makes before it takes any; then runs of 4 floats, 8
        // a round, `8 q` to `8 q + 7` of each thread's `q`, `tid.x` and every `ntid.x` after, of `quads` a multiple of
        // 8.
        let (size, n, i): (u32, u32, u32);
        let run: [f32; 16];
        let (ss, f, v): (f32, f32, f32);
        mov.u32(size, ntid.x);
        shl.b32(n, quads, 2);
        mov.f32(ss, 0.0);
        mov.u32(i, t);
        if none {
            bra(squared);
        }
        label(squaring);
        setp.ge.u32(past, i, n);
        if past {
            bra(squared);
        }
        for u in 0..16 {
            let (j, has): (u32, pred);
            mad.lo.u32(j, size, u as u32, i);
            setp.lt.u32(has, j, n);
            mad.lo.u32(e, token, n, j);
            mad.wide.u32(at, e, 4, x);
            mov.f32(run[u], 0.0);
            if has {
                ld.global.nc.f32(run[u], [at]);
            }
        }
        for u in 0..16 {
            fma.rn.f32(ss, run[u], run[u], ss);
        }
        mad.lo.u32(i, size, 16, i);
        bra(squaring);
        label(squared);
        warp_sum(ss);
        mov.u32(base, squares);
        setp.ge.u32(past, t, 128);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], ss);
        label(stored);
        bar.sync(0);
        mov.f32(ss, 0.0);
        for w in 0..4 {
            ld.shared.f32(v, [base + 128 * w]);
            add.rn.f32(ss, ss, v);
        }
        cvt.rn.f32.u32(f, n);
        div.rn.f32(ss, ss, f);
        add.rn.f32(ss, ss, eps);
        sqrt.rn.f32(ss, ss);
        rcp.rn.f32(f, ss);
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
        label(keyed);
        bar.sync(0);
        // The rank of the thread's expert: how many come before it, greater, or equal and of a lower index.
        let ranks: [u32; 4];
        for u in 0..4 {
            mov.u32(ranks[u], 0);
        }
        for j in 0..32 {
            let other: [f32; 4];
            ld.shared.v4.f32((other[0], other[1], other[2], other[3]), [base + 16 * j as u32]);
            for u in 0..4 {
                setp.gt.f32(more, other[u], key);
                setp.gt.u32(tie, t, (4 * j + u) as u32);
                setp.eq.and.f32(tie, other[u], key, tie);
                or.pred(more, more, tie);
                if more {
                    add.u32(ranks[u], ranks[u], 1);
                }
            }
        }
        add.u32(rank, ranks[0], ranks[1]);
        add.u32(rank, rank, ranks[2]);
        add.u32(rank, rank, ranks[3]);
        // And whether the thread's expert is one of the 8 and has no slot of `held`.
        let (flag, mask, fb): (u32, u32, u32);
        let away: pred;
        let flags: shared<[u32; 128], 16>;
        mov.u32(fb, flags);
        setp.ge.u32(past, t, 128);
        if past {
            bra(ranked);
        }
        st.shared.u32([mine + 1024], rank);
        st.shared.u32([mine + 1536], slot);
        setp.eq.u32(away, slot, 0xFFFF_FFFF);
        setp.lt.and.u32(away, rank, 8, away);
        selp.u32(flag, 1, 0, away);
        mad.lo.u32(e, t, 4, fb);
        st.shared.u32([e], flag);
        label(ranked);
        bar.sync(0);
        // The expert of the thread's rank, its sigmoid and its slot.
        let place: u32;
        mov.u32(id, 0);
        mov.f32(s, 0.0);
        mov.u32(place, 0xFFFF_FFFF);
        for j in 0..32 {
            let (ranked, sigs, slots): ([u32; 4], [f32; 4], [u32; 4]);
            ld.shared.v4.u32((ranked[0], ranked[1], ranked[2], ranked[3]), [base + 1024 + 16 * j as u32]);
            ld.shared.v4.f32((sigs[0], sigs[1], sigs[2], sigs[3]), [base + 512 + 16 * j as u32]);
            ld.shared.v4.u32((slots[0], slots[1], slots[2], slots[3]), [base + 1536 + 16 * j as u32]);
            for u in 0..4 {
                setp.eq.u32(more, ranked[u], t);
                selp.u32(id, (4 * j + u) as u32, id, more);
                selp.f32(s, sigs[u], s, more);
                selp.u32(place, slots[u], place, more);
            }
        }
        // The 8's sum, which lanes 0 to 7 have, each its rank's.
        mov.f32(sum, s);
        for apart in [1u32, 2, 4] {
            shfl.sync.bfly.b32(got, sum, apart, 31, 0xffffffff);
            add.rn.f32(sum, sum, got);
        }
        add.rn.f32(sum, sum, 1e-20);
        div.rn.f32(s, s, sum);
        mul.rn.f32(s, s, scale);
        // Lanes 0 to 7 write the experts; the host has the input where one of them has no slot.
        setp.ge.u32(past, t, 8);
        if past {
            bra(told);
        }
        mad.lo.u32(e, token, 8, t);
        mad.wide.u32(at, e, 4, ids);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts);
        st.global.f32([at], s);
        mad.wide.u32(at, e, 4, places);
        st.global.u32([at], place);
        mad.wide.u32(at, e, 4, ids_h);
        st.global.u32([at], id);
        mad.wide.u32(at, e, 4, wts_h);
        st.global.f32([at], s);
        label(told);
        mov.u32(mask, 0);
        for j in 0..32 {
            let fl: [u32; 4];
            ld.shared.v4.u32((fl[0], fl[1], fl[2], fl[3]), [fb + 16 * j as u32]);
            for u in 0..4 {
                or.b32(mask, mask, fl[u]);
            }
        }
        setp.ne.u32(away, mask, 0);
        if none {
            bra(copied);
        }
        // Each round's runs as the thread fetched them: normed, into `x_n`, `x_h` and `x_w`; and the next round's.
        label(copying);
        let first: u32;
        setp.ge.u32(past, q, quads);
        if past {
            bra(copied);
        }
        mad.lo.u32(first, q, 8, 8);
        setp.gt.u32(past, first, quads);
        if past {
            bra(copied);
        }
        for r in 0..8 {
            let (at_n, at_h, at_w): (u64, u64, u64);
            let (run, placed): (u32, pred);
            for u in 0..4 {
                mul.rn.f32(xn[4 * r + u], xn[4 * r + u], f);
                mul.rn.f32(xn[4 * r + u], xn[4 * r + u], gn[4 * r + u]);
                mul.rn.f32(xw[4 * r + u], xw[4 * r + u], f);
                mul.rn.f32(xw[4 * r + u], xw[4 * r + u], gw[4 * r + u]);
            }
            mad.lo.u32(run, q, 8, r as u32);
            mad.lo.u32(e, token, quads, run);
            mad.wide.u32(at_n, e, 16, x_n);
            mad.wide.u32(at_h, e, 16, x_h);
            mad.wide.u32(at_w, e, 16, x_w);
            setp.ne.u32(placed, into[r], 0);
            st.global.v4.f32([at_n], (xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]));
            if away {
                st.global.v4.f32([at_h], (xn[4 * r], xn[4 * r + 1], xn[4 * r + 2], xn[4 * r + 3]));
            }
            if placed {
                st.global.v4.f32([at_w], (xw[4 * r], xw[4 * r + 1], xw[4 * r + 2], xw[4 * r + 3]));
            }
        }
        add.u32(q, q, size);
        fetch(x, g, token, quads, runs, q, none, xn, gn, xw, gw, into);
        bra(copying);
        label(copied);
    }

    /// Of token `ctaid.x` of `tokens`, one of whose 8 pairs `places` `[tokens][8]` gives no place, `u32::MAX`: its
    /// input `x_n` `[tokens][octs]`, runs of 8 floats, as BF16 into `x_b` `[tokens][octs][4]`, two a word, the first in
    /// the low half, memory that the host reads, for the experts that the CPUs have. The bus took 592 us of a step of
    /// 2048 tokens to move them as floats, which the nodes waited for. Each warp stores 32 runs one after another, 512
    /// bytes, which the bus moves at its speed: where [`route`] stores them, each thread 8 runs in turn, a warp's store
    /// is of 16 bytes 128 apart, at under half.
    pub extern "ptx-kernel" fn to_host(places: *const u32, x_n: *const f32, x_b: *mut u32, tokens: u32, octs: u32) {
        let (t, st, token, base, i, e, most): (u32, u32, u32, u32, u32, u32, u32);
        let p: [u32; 8];
        let v: [f32; 8];
        let h: [bf16x2; 4];
        let w: [u32; 4];
        let (at, at_h): (u64, u64);
        let (past, held): (pred, pred);
        mov.u32(t, tid.x);
        mov.u32(st, ntid.x);
        mov.u32(token, ctaid.x);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        mad.wide.u32(at, token, 32, places);
        ld.global.nc.v4.u32((p[0], p[1], p[2], p[3]), [at]);
        mad.lo.u32(e, token, 8, 4);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.v4.u32((p[4], p[5], p[6], p[7]), [at]);
        mov.u32(most, p[0]);
        for j in 1..8 {
            max.u32(most, most, p[j]);
        }
        setp.ne.u32(held, most, 0xFFFF_FFFF);
        if held {
            ret();
        }
        mul.lo.u32(base, token, octs);
        mov.u32(i, t);
        label(runs);
        setp.ge.u32(past, i, octs);
        if past {
            ret();
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 32, x_n);
        mad.wide.u32(at_h, e, 16, x_b);
        ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
        ld.global.nc.v4.f32((v[4], v[5], v[6], v[7]), [at + 16]);
        for j in 0..4 {
            cvt.rn.bf16x2.f32(h[j], v[2 * j + 1], v[2 * j]);
            mov.b32(w[j], h[j]);
        }
        st.global.v4.u32([at_h], (w[0], w[1], w[2], w[3]));
        add.u32(i, i, st);
        bra(runs);
    }

    /// `part + a c0 + b c1`, into `part`, of the E2M1 codes `c0` and `c1` at bits 12..9 of the halves of `sh`, each
    /// code's value times 2^-14. A nibble `s e1 e0 m` at bits 12..9 of a half is the half of its value times 2^-14, but
    /// for the sign, which `a + 7 s` moves to bit 15: for a GPU that has no [`FP4_CVT`].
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

    /// `part` plus the 8 NVFP4 codes of `w` times `xv`, element k at nibble k: where the GPU has [`FP4_CVT`], two codes
    /// at once to two halves, each its value; else by [`fp4x2`], each its value times 2^-14.
    fn word(part: f32, w: u32, xv: [f32; 8]) {
        if FP4_CVT {
            let bs: [b8; 4];
            mov.b32((bs[0], bs[1], bs[2], bs[3]), w);
            for n in 0..4 {
                let h2: f16x2;
                let (h0, h1): (f16, f16);
                let (f0, f1): (f32, f32);
                cvt.rn.f16x2.e2m1x2(h2, bs[n]);
                mov.b32((h0, h1), h2);
                cvt.f32.f16(f0, h0);
                cvt.f32.f16(f1, h1);
                fma.rn.f32(part, f0, xv[2 * n], part);
                fma.rn.f32(part, f1, xv[2 * n + 1], part);
            }
        } else {
            for n in 0..4 {
                let sh: u32;
                if n == 3 {
                    shr.u32(sh, w, 3);
                } else {
                    shl.b32(sh, w, 9 - 4 * n);
                }
                fp4x2(part, sh, xv[n], xv[4 + n]);
            }
        }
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

    /// The products of the token's experts that the cache holds, in NVFP4: expert `ids[k]`, of the 8, where its slot,
    /// `places[k]` as [`route`] writes it, is below `slots`, times its input, the `2 steps` runs of 32 floats at run
    /// `k * xstride` of `x`; with `UP` its gate and up rows, as [`super::nvfp4_row`] has them, into the SITU of each
    /// pair, else its rows: into row `k` of `y` `[8][.]`. With `UP` the input is in the order of [`route`]'s `x_w`, so
    /// that the 8 lanes that read 4 floats each of 8 runs at once read 128 bytes in a row.
    /// `factors` `[128]` are the layer's experts' factors. A block is `[8][4][warps]` and the grid `[tokens][8][blocks]`:
    /// block `(t, k, b)` is block `b` of token `t`'s expert `k`, so that the tokens' blocks of a block of rows run
    /// together, and of an expert that two tokens have, the second reads the rows from L2. A warp has 8 rows. Row `k`
    /// of `y` is the `outs` of the expert's `blocks` blocks: `rows` where `UP` is 0, `rows / 2` where it is 1. Token
    /// `t` has its 8 experts and their slots 8 on in `ids` and `places`, its input `tx` runs of 4 floats on in `x` with
    /// `UP` and of 32 else, and its `y` `8 outs` floats on, each as one token's. A thread loads its expert's slot and
    /// index at once, and the codes once it has the slot, beside the expert's factor.
    ///
    /// A thread loads the codes and scales of 3 runs before it uses any, and only the bytes of its own rows: the codes
    /// past L1, which keeps the input and the scales, a sector of which serves 2 to 4 loads of the warp's. With `UP`,
    /// thread `(x, y)` has the gate and up rows of the warp's pair `y`, and runs `x` and every 8th after, so that a row
    /// of 72 runs is 9 a lane, the input of a run serves 2 rows, and the warp reads 4 steps of 4 rows at once, 4 lines
    /// of the bank's, [`super::nvfp4_run`]. Else thread `(x, y)` has row `x` and runs `y` and every 4th after, so that
    /// a row of 36 runs is 9 a lane, and the warp reads 2 steps of its 8 rows at once, 512 bytes in a row.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn nvfp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        ids: *const u32,
        places: *const u32,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        steps: u32,
        slots: u32,
        xstride: u32,
        blocks: u32,
        outs: u32,
        beta: f32,
        lb: f32,
        tx: u32,
    ) {
        let (sub, grp, warp, size, base, k, b, id, slot, ok, quads, e, xe, row_at): (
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
        let (half, st, run, lo): (u32, u32, u32, u32);
        let f: f32;
        let past: pred;
        let at: u64;
        mov.u32(sub, tid.x);
        mov.u32(grp, tid.y);
        shl.b32(quads, steps, 1);
        let token: u32;
        mov.u32(token, ctaid.x);
        // The expert k of the block, and the block b of its.
        mov.u32(k, ctaid.y);
        mov.u32(b, ctaid.z);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, b, blocks);
        if past {
            ret();
        }
        mov.u32(size, ntid.z);
        mov.u32(e, tid.z);
        mad.lo.u32(warp, k, blocks, b);
        mad.lo.u32(warp, warp, size, e);
        mad.lo.u32(base, b, size, e);
        shl.b32(base, base, 3);
        let acc: [f32; 2];
        mov.f32(acc[0], 0.0);
        mov.f32(acc[1], 0.0);
        mov.u32(ok, 0);
        mov.f32(f, 0.0);
        // The warp's rows, the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        add.u32(e, base, 7);
        setp.ge.u32(past, e, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, sub, 8);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, grp, 4);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, token, 8, k);
        mad.wide.u32(at, e, 4, places);
        ld.global.nc.u32(slot, [at]);
        mad.wide.u32(at, e, 4, ids);
        ld.global.nc.u32(id, [at]);
        setp.ge.u32(past, slot, slots);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, id, 128);
        if past {
            bra(summed);
        }
        mad.wide.u32(at, id, 4, factors);
        ld.global.nc.f32(f, [at]);
        mov.u32(ok, 1);
        mul.lo.u32(row_at, slot, rows);
        // The bank holds a step of 8 rows together, [`nvfp4_run`]: row r's run `2 s + h` of 8 rows is unit `16 s + 2 r
        // + h` past the first row's times `quads`. A step past the row's end loads nothing and adds nothing.
        if UP == 1 {
            // Warp G's pairs `4 G + y` have the gate rows `16 (G / 2) + 4 (G % 2) + y` and the up rows 8 past them,
            // [`nvfp4_row`]; lane x's runs `x + 8 u` are of its steps `x / 2 + 4 u`, of half `x % 2`.
            let (g2, gh): (u32, u32);
            shr.u32(g2, base, 4);
            shr.u32(gh, base, 3);
            and.b32(gh, gh, 1);
            and.b32(half, sub, 1);
            shr.u32(st, sub, 1);
            setp.gt.u32(past, gh, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, half, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, st, 3);
            if past {
                bra(summed);
            }
            setp.ge.u32(past, g2, rows);
            if past {
                bra(summed);
            }
            mad.lo.u32(e, g2, 16, 15);
            setp.ge.u32(past, e, rows);
            if past {
                bra(summed);
            }
            mad.lo.u32(row_at, g2, 16, row_at);
            mad.lo.u32(lo, gh, 4, grp);
            mad.lo.u32(lo, lo, 2, half);
            label(pair_runs);
            setp.ge.u32(past, st, steps);
            if past {
                bra(summed);
            }
            let w: [u32; 24];
            let sc: [u16; 6];
            let has: [pred; 3];
            for u in 0..3 {
                add.u32(e, st, 4 * u as u32);
                setp.lt.u32(has[u], e, steps);
                for r in 0..2 {
                    let i: u32;
                    let at_s: u64;
                    add.u32(i, row_at, 8 * r as u32);
                    mul.lo.u32(i, i, quads);
                    mad.lo.u32(i, e, 16, i);
                    add.u32(i, i, lo);
                    mad.wide.u32(at, i, 16, codes);
                    mad.wide.u32(at_s, i, 2, scales);
                    let v = 8 * u + 4 * r;
                    for n in 0..4 {
                        mov.u32(w[v + n], 0);
                    }
                    mov.u16(sc[2 * u + r], 0);
                    if has[u] {
                        ld.global.nc.L1__no_allocate.v4.u32((w[v], w[v + 1], w[v + 2], w[v + 3]), [at]);
                        ld.global.nc.u16(sc[2 * u + r], [at_s]);
                    }
                }
            }
            mad.lo.u32(run, st, 2, half);
            mad.lo.u32(xe, k, xstride, run);
            mad.lo.u32(xe, token, tx, xe);
            for u in 0..3 {
                let part: [f32; 4];
                for p in 0..4 {
                    mov.f32(part[p], 0.0);
                }
                for j in 0..4 {
                    let xv: [f32; 8];
                    let at_2: u64;
                    for h in 0..8 {
                        mov.f32(xv[h], 0.0);
                    }
                    add.u32(e, xe, 8 * u as u32);
                    mad.lo.u32(e, quads, 2 * j as u32, e);
                    mad.wide.u32(at, e, 16, x);
                    add.u32(e, e, quads);
                    mad.wide.u32(at_2, e, 16, x);
                    if has[u] {
                        ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at]);
                        ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at_2]);
                    }
                    for r in 0..2 {
                        word(part[2 * r + j / 2], w[8 * u + 4 * r + j], xv);
                    }
                }
                for r in 0..2 {
                    let (s0, s1): (f32, f32);
                    e4m3x2(s0, s1, sc[2 * u + r]);
                    fma.rn.f32(acc[r], part[2 * r], s0, acc[r]);
                    fma.rn.f32(acc[r], part[2 * r + 1], s1, acc[r]);
                }
            }
            add.u32(st, st, 12);
            bra(pair_runs);
        } else {
            // Lane `(x, y)`'s row x of the warp's 8, its runs `y + 4 u` of its steps `y / 2 + 2 u`, of half `y % 2`.
            add.u32(row_at, row_at, base);
            and.b32(half, grp, 1);
            shr.u32(st, grp, 1);
            setp.gt.u32(past, half, 1);
            if past {
                bra(summed);
            }
            setp.gt.u32(past, st, 1);
            if past {
                bra(summed);
            }
            mad.lo.u32(lo, sub, 2, half);
            label(row_runs);
            setp.ge.u32(past, st, steps);
            if past {
                bra(summed);
            }
            let w: [u32; 12];
            let sc: [u16; 3];
            let has: [pred; 3];
            for u in 0..3 {
                let (i, at_s): (u32, u64);
                add.u32(e, st, 2 * u as u32);
                setp.lt.u32(has[u], e, steps);
                mul.lo.u32(i, row_at, quads);
                mad.lo.u32(i, e, 16, i);
                add.u32(i, i, lo);
                mad.wide.u32(at, i, 16, codes);
                mad.wide.u32(at_s, i, 2, scales);
                for n in 0..4 {
                    mov.u32(w[4 * u + n], 0);
                }
                mov.u16(sc[u], 0);
                if has[u] {
                    ld.global.nc.L1__no_allocate.v4.u32((w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]), [at]);
                    ld.global.nc.u16(sc[u], [at_s]);
                }
            }
            mad.lo.u32(run, st, 2, half);
            mad.lo.u32(xe, k, xstride, run);
            mad.lo.u32(xe, token, tx, xe);
            for u in 0..3 {
                let part: [f32; 2];
                let (s0, s1): (f32, f32);
                mov.f32(part[0], 0.0);
                mov.f32(part[1], 0.0);
                for j in 0..4 {
                    let xv: [f32; 8];
                    for h in 0..8 {
                        mov.f32(xv[h], 0.0);
                    }
                    add.u32(e, xe, 4 * u as u32);
                    mad.lo.u32(e, e, 8, 2 * j as u32);
                    mad.wide.u32(at, e, 16, x);
                    if has[u] {
                        ld.global.nc.v4.f32((xv[0], xv[1], xv[2], xv[3]), [at]);
                        ld.global.nc.v4.f32((xv[4], xv[5], xv[6], xv[7]), [at + 16]);
                    }
                    word(part[j / 2], w[4 * u + j], xv);
                }
                e4m3x2(s0, s1, sc[u]);
                fma.rn.f32(acc[0], part[0], s0, acc[0]);
                fma.rn.f32(acc[0], part[1], s1, acc[0]);
            }
            add.u32(st, st, 6);
            bra(row_runs);
        }
        label(summed);
        if !FP4_CVT {
            // The codes' values were times 2^-14.
            mul.rn.f32(f, f, 16384.0);
        }
        let (got, out): (f32, u32);
        if UP == 1 {
            // The 8 lanes of a pair add up its sums; the first of them writes its SITU, beta tanh(g / beta)
            // sigmoid(g) lb tanh(u / lb).
            for r in 0..2 {
                for apart in [1u32, 2, 4] {
                    shfl.sync.bfly.b32(got, acc[r], apart, 31, 0xffffffff);
                    add.rn.f32(acc[r], acc[r], got);
                }
                mul.rn.f32(acc[r], acc[r], f);
            }
            let (g, s, u): (f32, f32, f32);
            div.rn.f32(g, acc[0], beta);
            tanh(g);
            mul.rn.f32(g, g, beta);
            sigmoid(s, acc[0]);
            mul.rn.f32(g, g, s);
            div.rn.f32(u, acc[1], lb);
            tanh(u);
            mul.rn.f32(u, u, lb);
            mul.rn.f32(g, g, u);
            setp.ge.u32(past, sub, 1);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 4);
            if past {
                ret();
            }
            // Pair `y` of the warp's 4; `x` is 0.
            mad.lo.u32(out, sub, 4, grp);
            mad.lo.u32(out, warp, 4, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], g);
        } else {
            // The 4 lanes of a row, 8 apart, add up its sums; the first of them writes it.
            for apart in [8u32, 16] {
                shfl.sync.bfly.b32(got, acc[0], apart, 31, 0xffffffff);
                add.rn.f32(acc[0], acc[0], got);
            }
            mul.rn.f32(acc[0], acc[0], f);
            setp.ge.u32(past, sub, 8);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 1);
            if past {
                ret();
            }
            // Row `x` of the warp's 8; `y` is 0.
            mad.lo.u32(out, grp, 8, sub);
            mad.lo.u32(out, warp, 8, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], acc[0]);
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

    /// The products of the token's experts that the cache holds, in MXFP8, as [`nvfp4`] has them: the expert of slot
    /// `places[k]`, of the 8, where it is below `slots`, times its input, the `runs` runs of 32 floats at run
    /// `k * xstride` of `x`, each the run of 32 codes of a scale's; with `UP` its gate and up rows, interleaved, into
    /// the SITU of each pair, else its rows: into row `k` of `y` `[8][.]`. A block is `[16][2][warps]` and the grid
    /// `[tokens][8][blocks]`: block `(t, k, b)` is block `b` of token `t`'s expert `k`, and a warp has 8 rows, which
    /// the 16 threads along x share. Row `k` of `y` is the `outs` of the expert's `blocks` blocks: `rows` where `UP` is
    /// 0, `rows / 2` where it is 1. Token `t` has its 8 experts' slots 8 on in `places`, its input `tx` runs of 32
    /// floats on in `x`, and its `y` `8 outs` floats on, each as one token's.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn mxfp8<const UP: usize>(
        codes: *const u32,
        scales: *const u8,
        places: *const u32,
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
        tx: u32,
    ) {
        let (sub, grp, warp, size, base, k, b, slot, ok, q, e, row, xe): (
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
        let token: u32;
        mov.u32(token, ctaid.x);
        // The expert k of the block, and the block b of its.
        mov.u32(k, ctaid.y);
        mov.u32(b, ctaid.z);
        setp.ge.u32(past, k, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, b, blocks);
        if past {
            ret();
        }
        mov.u32(size, ntid.z);
        mov.u32(e, tid.z);
        mad.lo.u32(warp, k, blocks, b);
        mad.lo.u32(warp, warp, size, e);
        mad.lo.u32(base, b, size, e);
        shl.b32(base, base, 3);
        let acc: [f32; 4];
        for r in 0..4 {
            mov.f32(acc[r], 0.0);
        }
        mov.u32(ok, 0);
        mov.f32(f, 0.0);
        // The warp's rows, the expert's slot: where any is not there, the thread sums nothing, and writes nothing.
        add.u32(e, base, 7);
        setp.ge.u32(past, e, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, grp, 2);
        if past {
            bra(summed);
        }
        mad.lo.u32(e, token, 8, k);
        mad.wide.u32(at, e, 4, places);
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
        mad.lo.u32(xe, token, tx, xe);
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
        add.u32(q, q, 16);
        bra(each_run);
        label(summed);
        // The codes' values are times 2^-8.
        mul.rn.f32(f, f, 256.0);
        let (mine, keep, give, got): (pred, f32, f32, f32);
        let (bit, out): (u32, u32);
        if UP == 1 {
            // Rows 4 grp .. 4 grp + 4 are the gate and up rows of pairs 2 grp and 2 grp + 1: lane sub keeps the pair
            // sub & 1, summed over the lanes sub and sub ^ 1, then the sums of it of sub ^ 2, 4 and 8.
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
                for apart in [2u32, 4, 8] {
                    shfl.sync.bfly.b32(got, pair[p], apart, 31, 0xffffffff);
                    add.rn.f32(pair[p], pair[p], got);
                }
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
            // Pair 2 grp + sub of the warp's 4.
            setp.ge.u32(past, grp, 2);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 4, sub);
            mad.lo.u32(out, grp, 2, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], g);
        } else {
            // Lane sub keeps rows sub & 2 and the next, summed over the lanes sub and sub ^ 2, then row sub of them,
            // and adds those of sub ^ 4 and 8.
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
            for apart in [4u32, 8] {
                shfl.sync.bfly.b32(got, v, apart, 31, 0xffffffff);
                add.rn.f32(v, v, got);
            }
            mul.rn.f32(v, v, f);
            setp.ge.u32(past, sub, 4);
            if past {
                ret();
            }
            setp.eq.u32(past, ok, 0);
            if past {
                ret();
            }
            setp.ge.u32(past, grp, 2);
            if past {
                ret();
            }
            mad.lo.u32(out, warp, 8, sub);
            mad.lo.u32(out, grp, 4, out);
            mul.lo.u32(e, outs, 8);
            setp.ge.u32(past, out, e);
            if past {
                ret();
            }
            mad.lo.u32(out, token, e, out);
            mad.wide.u32(at, out, 4, y);
            st.global.f32([at], v);
        }
    }

    /// The end of the experts of a token: the sum of the `PARTS` rows of `cpu` `[PARTS][n]`, the parts of the experts'
    /// outputs that the CPU's NUMA nodes worked out, each times its weight, plus row `k` of `y` `[8][n]` times `wts[k]`
    /// for each `k` whose expert's slot, `places[k]` as [`route`] writes it, is below `slots`; then its short
    /// convolution with its ring and weights, each `[n][4]`, `(w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale`, added to `x`.
    /// The output joins the ring. A thread a channel. Where the GPU has each of the 8 experts, the nodes worked out
    /// none, and their parts, which are in the host's memory, are 0: the kernel does not wait for them.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_res<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        places: *const u32,
        cpu: *const f32,
        w: *const f32,
        ring: *mut f32,
        x: *mut f32,
        n: u32,
        slots: u32,
        scale: f32,
    ) {
        let (block, size, t, i, e, slot, k): (u32, u32, u32, u32, u32, u32, u32);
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
        let (held, absent, missed): (pred, pred, pred);
        let at: u64;
        mov.f32(a, 0.0);
        setp.ne.u32(missed, 0, 0);
        for j in 0..8 {
            mov.u32(k, j as u32);
            mad.wide.u32(at, k, 4, places);
            ld.global.nc.u32(slot, [at]);
            setp.lt.u32(held, slot, slots);
            setp.ge.u32(absent, slot, slots);
            or.pred(missed, missed, absent);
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
            mov.f32(c, 0.0);
            if missed {
                ld.global.nc.f32(c, [at]);
            }
            add.rn.f32(a, a, c);
        }
        let (h, wq): ([f32; 3], [f32; 4]);
        mad.wide.u32(at, i, 16, w);
        ld.global.nc.v4.f32((wq[0], wq[1], wq[2], wq[3]), [at]);
        mad.wide.u32(at, i, 16, ring);
        ld.global.v4.f32((h[0], h[1], h[2], z), [at]);
        // (w0 h0 + w1 h1 + w2 h2 + w3 a + a) scale, as `conv_batch` sums it, with its taps of 0: a token's is the same
        // bit for bit, of a step of it alone or of tokens each alone.
        let taps: [f32; 4];
        for j in 0..4 {
            mov.f32(taps[j], 0.0);
        }
        mul.rn.f32(v, wq[0], h[0]);
        fma.rn.f32(v, wq[1], h[1], v);
        fma.rn.f32(v, wq[2], h[2], v);
        fma.rn.f32(v, wq[3], a, v);
        fma.rn.f32(v, a, taps[0], v);
        fma.rn.f32(v, h[2], taps[1], v);
        fma.rn.f32(v, h[1], taps[2], v);
        fma.rn.f32(v, h[0], taps[3], v);
        add.rn.f32(v, v, a);
        mul.rn.f32(v, v, scale);
        st.global.v4.f32([at], (h[1], h[2], a, z));
        mad.wide.u32(at, i, 4, x);
        ld.global.f32(old, [at]);
        add.rn.f32(old, old, v);
        st.global.f32([at], old);
    }

    /// The experts' outputs of `tokens` tokens each alone, before their short convolution, as [`moe_res`] sums a
    /// token's: of token `ctaid.y` and channel `i`, row `k` of its `y` `[tokens][8][n]` times its `wts[k]` for each `k`
    /// whose expert `ids[k]` `table` gives a slot below `slots`, and the `PARTS` rows `cpu[p][t]`, `[PARTS][tokens][n]`,
    /// where one of the 8 has none; into row `t` of `a`. `ids` and `wts` are `[tokens][8]`. A thread a channel, the
    /// token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_rows<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        ids: *const u32,
        table: *const u32,
        cpu: *const f32,
        a: *mut f32,
        n: u32,
        slots: u32,
        tokens: u32,
    ) {
        let (block, size, t, i, e, id, slot, k, token): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mov.u32(token, ctaid.y);
        setp.ge.u32(past, token, tokens);
        if past {
            ret();
        }
        let (a_, v, wt, c): (f32, f32, f32, f32);
        let (named, held, absent, missed): (pred, pred, pred, pred);
        let at: u64;
        mov.f32(a_, 0.0);
        setp.ne.u32(missed, 0, 0);
        for j in 0..8 {
            mad.lo.u32(k, token, 8, j as u32);
            mad.wide.u32(at, k, 4, ids);
            ld.global.nc.u32(id, [at]);
            setp.lt.u32(named, id, 128);
            mov.u32(slot, 0xffff_ffff);
            mad.wide.u32(at, id, 4, table);
            if named {
                ld.global.nc.u32(slot, [at]);
            }
            setp.lt.u32(held, slot, slots);
            setp.ge.and.u32(absent, slot, slots, named);
            or.pred(missed, missed, absent);
            mov.f32(v, 0.0);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, y);
            if held {
                ld.global.nc.f32(v, [at]);
            }
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            fma.rn.f32(a_, wt, v, a_);
        }
        for p in 0..PARTS {
            mad.lo.u32(k, tokens, p as u32, token);
            mad.lo.u32(e, k, n, i);
            mad.wide.u32(at, e, 4, cpu);
            mov.f32(c, 0.0);
            if missed {
                ld.global.nc.f32(c, [at]);
            }
            add.rn.f32(a_, a_, c);
        }
        mad.lo.u32(e, token, n, i);
        mad.wide.u32(at, e, 4, a);
        st.global.f32([at], a_);
    }

    /// The experts' outputs of a batch, before their short convolution: of token `ctaid.y` and channels `2 i` and `2 i
    /// + 1`, the sums of `wts[t][k]` times row `pos[t][k]` of `y` `[rows][half]`, of BF16 two a word, as the products
    /// write them, for each `k` whose pair the GPU worked out, its row below `rows`, and of the `PARTS` rows
    /// `cpu[p][t]`, `[PARTS][tokens][2 half]`, which the NUMA nodes worked out, each times its weight, read where a
    /// pair's row is not below `rows`; into row `t` of `a`. `wts` and `pos` are `[tokens][8]`, `a` `[tokens][2 half]`.
    /// A thread a word of a row, `i`, the token along y.
    #[instances(1, 2, 4, 8)]
    pub extern "ptx-kernel" fn moe_sum<const PARTS: usize>(
        y: *const f32,
        wts: *const f32,
        pos: *const u32,
        cpu: *const f32,
        a: *mut f32,
        half: u32,
        tokens: u32,
        rows: u32,
    ) {
        let (block, size, t, i, e, row, k, total, n, c2): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(t, tid.x);
        mad.lo.u32(i, block, size, t);
        shl.b32(n, half, 1);
        setp.ge.u32(past, i, half);
        if past {
            ret();
        }
        mov.u32(t, ctaid.y);
        setp.ge.u32(past, t, tokens);
        if past {
            ret();
        }
        let (s0, s1, v0, v1, wt, c0, c1): (f32, f32, f32, f32, f32, f32, f32);
        let nodes: pred;
        mov.f32(s0, 0.0);
        mov.f32(s1, 0.0);
        setp.ne.u32(nodes, 0, 0);
        mul.lo.u32(total, rows, half);
        for j in 0..8 {
            let (w, lo, hi): (u32, u32, u32);
            mad.lo.u32(k, t, 8, j as u32);
            mad.wide.u32(at, k, 4, wts);
            ld.global.nc.f32(wt, [at]);
            mad.wide.u32(at, k, 4, pos);
            ld.global.nc.u32(row, [at]);
            mov.u32(w, 0);
            setp.ge.u32(past, row, rows);
            or.pred(nodes, nodes, past);
            if past {
                bra(summed);
            }
            mad.lo.u32(e, row, half, i);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, y);
            if inside {
                ld.global.nc.u32(w, [at]);
            }
            label(summed);
            shl.b32(lo, w, 16);
            and.b32(hi, w, 0xFFFF_0000);
            mov.b32(v0, lo);
            mov.b32(v1, hi);
            fma.rn.f32(s0, wt, v0, s0);
            fma.rn.f32(s1, wt, v1, s1);
        }
        shl.b32(c2, i, 1);
        if !nodes {
            bra(added);
        }
        for p in 0..PARTS {
            mad.lo.u32(k, tokens, p as u32, t);
            mad.lo.u32(e, k, n, c2);
            mad.wide.u32(at, e, 4, cpu);
            ld.global.nc.v2.f32((c0, c1), [at]);
            add.rn.f32(s0, s0, c0);
            add.rn.f32(s1, s1, c1);
        }
        label(added);
        mad.lo.u32(e, t, n, c2);
        mad.wide.u32(at, e, 4, a);
        st.global.v2.f32([at], (s0, s1));
    }

    /// The f16 pair of the E2M1 codes of byte `B` of `w`, the low nibble's in the low half, times `sc`'s: a code `s e1
    /// e0 m` at bits 12..9 of a half is the half of its value times 2^-14, but for the sign, which `+ 7 s` moves to bit
    /// 15.
    fn e2m1_f16x2<const B: u32>(h: f16x2, w: u32, sc: f16x2) {
        let (lo, hi, u, s): (u32, u32, u32, u32);
        if B == 0 {
            shl.b32(lo, w, 9);
            shl.b32(hi, w, 21);
        } else if B == 1 {
            shl.b32(lo, w, 1);
            shl.b32(hi, w, 13);
        } else if B == 2 {
            shr.u32(lo, w, 7);
            shl.b32(hi, w, 5);
        } else {
            shr.u32(lo, w, 15);
            shr.u32(hi, w, 3);
        }
        and.b32(hi, hi, 0x1E00_0000);
        // (lo & 0x1E00) | hi.
        lop3.b32(u, lo, hi, 0x0000_1E00, 0xEC);
        and.b32(s, u, 0x1000_1000);
        mad.lo.u32(u, s, 7, u);
        mov.b32(h, u);
        mul.rn.f16x2(h, h, sc);
    }

    /// The SITU of a gate and an up, `beta tanh(g / beta) sigmoid(g) lb tanh(u / lb)`, into `g`, of `rb = 1 / beta`
    /// and `rl = 1 / lb`: each quotient a product, and those of `tanh` and `sigmoid` by `rcp.approx`, of an error of
    /// an ulp. With `div.rn` and `rcp.rn`, a block of `group_fp4::<1>`'s spent 29% of its time after its products, and
    /// 2048 tokens' pairs 1438 µs in place of 1258.
    fn situ(g: f32, u: f32, beta: f32, rb: f32, lb: f32, rl: f32) {
        let (t, s, e): (f32, f32, f32);
        mul.rn.f32(t, g, rb);
        fast_tanh(t);
        mul.rn.f32(t, t, beta);
        mul.rn.f32(s, g, -1.442_695);
        ex2.approx.f32(s, s);
        add.rn.f32(s, s, 1.0);
        rcp.approx.f32(e, s);
        mul.rn.f32(t, t, e);
        mul.rn.f32(s, u, rl);
        fast_tanh(s);
        mul.rn.f32(s, s, lb);
        mul.rn.f32(g, t, s);
    }

    /// `tanh(v)`, into `v`, as [`tanh`] works it out but for its quotient, by `rcp.approx`.
    fn fast_tanh(v: f32) {
        let (a, e, d): (f32, f32, f32);
        abs.f32(a, v);
        mul.rn.f32(a, a, -2.885_39);
        ex2.approx.f32(e, a);
        mov.f32(d, 1.0);
        sub.rn.f32(d, d, e);
        add.rn.f32(e, e, 1.0);
        rcp.approx.f32(e, e);
        mul.rn.f32(d, d, e);
        copysign.f32(v, v, d);
    }

    /// The f16 pair of the E4M3 codes of bytes `B` and `B + 1` of `w`, the first's in the low half: a code's bits 6..0
    /// at bits 13..7 of a half are its value times 2^-8, its subnormals too, and its sign goes to bit 15.
    fn e4m3_f16x2<const B: u32>(h: f16x2, w: u32) {
        let (v, m, s): (u32, u32, u32);
        if B == 0 {
            prmt.b32(v, w, 0, 0x4140);
        } else {
            prmt.b32(v, w, 0, 0x4342);
        }
        shl.b32(m, v, 7);
        and.b32(m, m, 0x3F80_3F80);
        shl.b32(s, v, 8);
        // m | (s & 0x80008000).
        lop3.b32(m, m, s, 0x8000_8000, 0xF8);
        mov.b32(h, m);
    }

    /// Four values of a pair's row of the products, `v0` to `v3`, as two words of halves, the first value in the low
    /// half of `w[0]`: with `UP`, the SITU, which is under `beta lb` in magnitude, as f16; else the down's sums, which
    /// no such bound keeps from what f16 holds, as BF16.
    fn pack<const UP: usize>(w: [b32; 2], v0: f32, v1: f32, v2: f32, v3: f32) {
        if UP == 1 {
            let (lo, hi): (f16x2, f16x2);
            cvt.rn.f16x2.f32(lo, v1, v0);
            cvt.rn.f16x2.f32(hi, v3, v2);
            mov.b32(w[0], lo);
            mov.b32(w[1], hi);
        } else {
            let (lo, hi): (bf16x2, bf16x2);
            cvt.rn.bf16x2.f32(lo, v1, v0);
            cvt.rn.bf16x2.f32(hi, v3, v2);
            mov.b32(w[0], lo);
            mov.b32(w[1], hi);
        }
    }

    /// The sums of a block of `group_nvfp4`'s or `group_mxfp8`'s, `acc`, traded into `out` as kernite-dense's `gemm`
    /// trades its: with `UP`, first the SITU of each gate and up, rows g and g + 8 of tile `2 j + h`, into `acc[8 n + 4
    /// j + 2 h + p]`, of pair 2c + p of tile n; then each lane takes 4 values of pair g of each tile, `out[4 v + i]`,
    /// of lane `g / 2 + 4 ((4c + i) % 8)`.
    fn trade<const UP: usize>(acc: [f32; 64], out: [f32; 64], beta: f32, lb: f32) {
        let (c, g, src, odd, e): (u32, u32, u32, u32, u32);
        let (upper, odd_p): (pred, pred);
        let parts: [f32; 4];
        let (lo, hi): (f32, f32);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        let tiles = 16 - 8 * UP;
        if UP == 1 {
            let (rb, rl): (f32, f32);
            rcp.rn.f32(rb, beta);
            rcp.rn.f32(rl, lb);
            for n in 0..4 {
                for j in 0..2 {
                    for h in 0..2 {
                        for p in 0..2 {
                            let k = 16 * n + 8 * j + 4 * h + p;
                            situ(acc[k], acc[k + 2], beta, rb, lb, rl);
                            mov.f32(acc[8 * n + 4 * j + 2 * h + p], acc[k]);
                        }
                    }
                }
            }
        }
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
            for t in 0..tiles {
                for r in 0..4 {
                    shfl.sync.idx.b32(parts[r], acc[4 * t + r], src, 31, 0xffffffff);
                }
                selp.f32(lo, parts[1], parts[0], odd_p);
                selp.f32(hi, parts[3], parts[2], odd_p);
                selp.f32(out[4 * t + i], hi, lo, upper);
            }
        }
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in NVFP4, on the tensor cores in
    /// f16: with `UP` each pair's gate and up rows, as [`super::nvfp4_row`] has them, times its token's row of `x`
    /// `[tokens][64 steps]`, into the SITU of each, else its expert's rows times its row of `x` `[tokens][64 steps]`,
    /// the SITU that `UP` wrote, f16 two a word; into the pair's row of `y`, `quads` runs of 4 values, two words a run,
    /// as [`pack`] packs them. The matrix has `8 quads` rows with `UP`, `4 quads` else, of `64 steps` values, which
    /// the bank holds a step of 8 rows of together, [`super::nvfp4_run`]. f16 and BF16 of the pairs' rows, against
    /// f32, gave a prompt of 8192 tokens 141 MB more of the cache of experts at 2048 a step, and its steps 3.9% of
    /// their time.
    ///
    /// A block is a warp, `[4][8]`, as kernite-dense's `gemm`'s, of an item of 32 pairs of one expert: item `ctaid.y`
    /// has slot `items[2 ctaid.y]` and expert `items[2 ctaid.y + 1]`, and the pairs of rows `8 (ctaid.y + n nctaid.y) +
    /// i` of `y`, `n < 4` and `i < 8`, the rows of `x` without `UP`, whose tokens `toks` has with it; a slot not below
    /// `slots` and a token not below `tokens` sum 0. Of the matrix, a block has 4 tiles of 16 rows, `ctaid.x + m
    /// nctaid.x`; with `UP`, tile `2 j + h` is rows `16 (2 (ctaid.x + j nctaid.x) + h)` on, the gate rows of 8 pairs
    /// then their up rows, so that a lane has the gate and the up of its pairs. The products take each run of 32
    /// values of a row in an order of their own, lane `tid.x`'s being values `8 tid.x` to `8 tid.x + 7`, a word of
    /// codes under one scale. A scale, two to a `u16`, is the f16 of its value times 2^6, which times a code's value
    /// times 2^-14 is exact; the sums are times the expert's factor of `factors` `[128]` and 2^8 after. The lanes then
    /// trade the sums, as kernite-dense's `gemm`'s, until each has 4 of a pair's, which it writes.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn group_nvfp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        x: *const f32,
        y: *mut f32,
        quads: u32,
        steps: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, gq, tile, row): (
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
        let (tw, ts, tx, pairs, groups, st, two14): (u32, u32, u32, u32, u32, u32, f16x2);
        let (past, inside, upper): (pred, pred, pred);
        let at: u64;
        let f: f32;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        shl.b32(groups, steps, 1);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        setp.ge.u32(upper, c, 2);
        mov.b32(two14, 0x7400_7400);
        // The item's slot and expert, and the expert's factor, times 2^8.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        mul.rn.f32(f, f, 256.0);
        label(factored);
        // The words, the scales and the pairs' runs of `x`, of all the slots and tokens.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(ts, ts, groups);
        shl.b32(tw, ts, 2);
        mul.lo.u32(tx, tokens, groups);
        shl.b32(tx, tx, 3);
        shl.b32(pairs, nby, 5);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(st, 0);
        label(top);
        setp.ge.u32(past, st, steps);
        if past {
            bra(done);
        }
        for q in 0..2 {
            // Of tile m's rows g and g + 8, the lane's word of run `2 st + q` and its scale: of the run `gq` of the
            // bank's, which holds a step of 8 rows together, [`super::nvfp4_run`].
            let word: [u32; 8];
            let sbits: [u16; 8];
            for i in 0..8 {
                mov.u32(word[i], 0);
                mov.u16(sbits[i], 0);
            }
            setp.ge.u32(past, slot, slots);
            if past {
                bra(weights_read);
            }
            for m in 0..4 {
                for h in 0..2 {
                    mov.u32(tile, ctaid.x);
                    if UP == 1 {
                        mad.lo.u32(tile, nbx, (m / 2) as u32, tile);
                        shl.b32(row, tile, 5);
                        add.u32(row, row, (16 * (m % 2) + 8 * h) as u32);
                    } else {
                        mad.lo.u32(tile, nbx, m as u32, tile);
                        shl.b32(row, tile, 4);
                        add.u32(row, row, (8 * h) as u32);
                    }
                    mad.lo.u32(row, slot, rows, row);
                    mul.lo.u32(gq, row, groups);
                    mad.lo.u32(gq, st, 16, gq);
                    mad.lo.u32(gq, g, 2, gq);
                    add.u32(gq, gq, q as u32);
                    shl.b32(e, gq, 2);
                    add.u32(e, e, c);
                    setp.lt.u32(inside, e, tw);
                    mad.wide.u32(at, e, 4, codes);
                    if inside {
                        ld.global.nc.u32(word[2 * m + h], [at]);
                    }
                    setp.lt.u32(inside, gq, ts);
                    mad.wide.u32(at, gq, 2, scales);
                    if inside {
                        ld.global.nc.u16(sbits[2 * m + h], [at]);
                    }
                }
            }
            label(weights_read);
            // The lane's scale of each row, the high byte's where it has values 16 on: the f16 of its value times 2^6.
            let sc: [f16x2; 8];
            for i in 0..8 {
                let (w, lo, hi): (u32, u32, u32);
                cvt.u32.u16(w, sbits[i]);
                and.b32(lo, w, 0x7F);
                shr.u32(hi, w, 8);
                and.b32(hi, hi, 0x7F);
                selp.u32(w, hi, lo, upper);
                shl.b32(w, w, 7);
                shl.b32(lo, w, 16);
                or.b32(w, w, lo);
                mov.b32(sc[i], w);
                mul.rn.f16x2(sc[i], sc[i], two14);
            }
            // Of tile n's pair g, the lane's values of the run, `b[4 n + 2 s + j]` of step s.
            let b: [f16x2; 16];
            for n in 0..4 {
                let pr: u32;
                mov.u32(tile, ctaid.y);
                mad.lo.u32(tile, nby, n as u32, tile);
                mad.lo.u32(pr, tile, 8, g);
                let v: [f32; 8];
                for i in 0..8 {
                    mov.f32(v[i], 0.0);
                }
                if UP == 1 {
                    let tok: u32;
                    setp.ge.u32(past, pr, pairs);
                    if past {
                        bra(read);
                    }
                    mad.wide.u32(at, pr, 4, toks);
                    ld.global.nc.u32(tok, [at]);
                    setp.ge.u32(past, tok, tokens);
                    if past {
                        bra(read);
                    }
                    mov.u32(row, tok);
                } else {
                    mov.u32(row, pr);
                }
                for s in 0..2 {
                    mul.lo.u32(e, row, groups);
                    mad.lo.u32(e, st, 2, e);
                    add.u32(e, e, q as u32);
                    shl.b32(e, e, 3);
                    mad.lo.u32(e, c, 2, e);
                    add.u32(e, e, s as u32);
                    setp.lt.u32(inside, e, tx);
                    if UP == 1 {
                        mad.wide.u32(at, e, 16, x);
                        if inside {
                            ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                        }
                    } else {
                        mov.b32(b[4 * n + 2 * s], 0);
                        mov.b32(b[4 * n + 2 * s + 1], 0);
                        mad.wide.u32(at, e, 8, x);
                        if inside {
                            ld.global.nc.v2.b32((b[4 * n + 2 * s], b[4 * n + 2 * s + 1]), [at]);
                        }
                    }
                }
                label(read);
                if UP == 1 {
                    for s in 0..2 {
                        cvt.rn.f16x2.f32(b[4 * n + 2 * s], v[4 * s + 1], v[4 * s]);
                        cvt.rn.f16x2.f32(b[4 * n + 2 * s + 1], v[4 * s + 3], v[4 * s + 2]);
                    }
                }
            }
            for s in 0..2 {
                for m in 0..4 {
                    let a: [f16x2; 4];
                    if s == 0 {
                        e2m1_f16x2::<0>(a[0], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<0>(a[1], word[2 * m + 1], sc[2 * m + 1]);
                        e2m1_f16x2::<1>(a[2], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<1>(a[3], word[2 * m + 1], sc[2 * m + 1]);
                    } else {
                        e2m1_f16x2::<2>(a[0], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<2>(a[1], word[2 * m + 1], sc[2 * m + 1]);
                        e2m1_f16x2::<3>(a[2], word[2 * m], sc[2 * m]);
                        e2m1_f16x2::<3>(a[3], word[2 * m + 1], sc[2 * m + 1]);
                    }
                    for n in 0..4 {
                        let k = 16 * n + 4 * m;
                        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                            (a[0], a[1], a[2], a[3]),
                            (b[4 * n + 2 * s], b[4 * n + 2 * s + 1]),
                            (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                        );
                    }
                }
            }
        }
        add.u32(st, st, 1);
        bra(top);
        label(done);
        for i in 0..64 {
            mul.rn.f32(acc[i], acc[i], f);
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in MXFP8, on the tensor cores in
    /// f16: with `UP` each pair's gate and up rows, interleaved, times its token's row of `x` `[tokens][32 groups]`,
    /// into the SITU of each, else its expert's rows times its row of `x` `[tokens][32 groups]`, the SITU that `UP`
    /// wrote, f16 two a word; into the pair's row of `y`, `quads` runs of 4 values, two words a run, as [`pack`] packs
    /// them. The matrix has `8 quads` rows with `UP`, `4 quads` else, of `32 groups` values.
    ///
    /// A block is a warp, `[4][8]`, as kernite-dense's `gemm`'s, of an item of 32 pairs of one expert: item `ctaid.y`
    /// has slot `items[2 ctaid.y]` and expert `items[2 ctaid.y + 1]`, and the pairs of rows `8 (ctaid.y + n nctaid.y) +
    /// i` of `y`, `n < 4` and `i < 8`, the rows of `x` without `UP`, whose tokens `toks` has with it; a slot not below
    /// `slots` and a token not below `tokens` sum 0. Of the matrix, a block has 4 tiles of 16 rows, `ctaid.x + m
    /// nctaid.x`; with `UP`, tile `2 j + h` has the gate rows of the 8 intermediates from `16 (ctaid.x + j nctaid.x) +
    /// 8 h`, then their up rows, so that a lane has the gate and the up of its pairs. The products take each run of 32
    /// values of a row in an order of their own, lane `tid.x`'s being values `8 tid.x` to `8 tid.x + 7`, two words of
    /// codes. The codes are f16 of their values times 2^-8, exactly, and the scale of each run of a row, UE8M0, times
    /// 2^8, is each tile's sums' factor after its two steps; the sums are times the expert's factor of `factors`
    /// `[128]` after. The lanes then trade the sums, as kernite-dense's `gemm`'s, until each has 4 of a pair's, which
    /// it writes.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn group_mxfp8<const UP: usize>(
        codes: *const u32,
        scales: *const u8,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        x: *const f32,
        y: *mut f32,
        quads: u32,
        groups: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, gq, tile, row): (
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
        let (tw, ts, tx, pairs): (u32, u32, u32, u32);
        let (past, inside, upper): (pred, pred, pred);
        let at: u64;
        let f: f32;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        // The item's slot and expert, and the expert's factor.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        label(factored);
        // The words, the scales and the pairs' runs of `x`, of all the slots and tokens.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(ts, ts, groups);
        shl.b32(tw, ts, 2);
        // Of the words, pairs of them.
        mul.lo.u32(tx, tokens, groups);
        shl.b32(tx, tx, 3);
        shl.b32(pairs, nby, 5);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(gq, 0);
        label(top);
        setp.ge.u32(past, gq, groups);
        if past {
            bra(done);
        }
        // Of tile m's rows g and g + 8, the lane's two words of run gq and its scale.
        let word: [u32; 16];
        let sbits: [u16; 8];
        for i in 0..16 {
            mov.u32(word[i], 0);
        }
        for i in 0..8 {
            mov.u16(sbits[i], 0);
        }
        setp.ge.u32(past, slot, slots);
        if past {
            bra(weights_read);
        }
        for m in 0..4 {
            for h in 0..2 {
                mov.u32(tile, ctaid.x);
                if UP == 1 {
                    mad.lo.u32(tile, nbx, (m / 2) as u32, tile);
                    shl.b32(row, tile, 5);
                    mad.lo.u32(row, g, 2, row);
                    add.u32(row, row, (16 * (m % 2) + h) as u32);
                } else {
                    mad.lo.u32(tile, nbx, m as u32, tile);
                    mad.lo.u32(row, tile, 16, g);
                    add.u32(row, row, (8 * h) as u32);
                }
                mad.lo.u32(row, slot, rows, row);
                mad.lo.u32(e, row, groups, gq);
                shl.b32(e, e, 2);
                add.u32(e, e, c);
                setp.lt.u32(inside, e, tw);
                mad.wide.u32(at, e, 8, codes);
                if inside {
                    ld.global.nc.v2.u32((word[4 * m + 2 * h], word[4 * m + 2 * h + 1]), [at]);
                }
                mad.lo.u32(e, row, groups, gq);
                setp.lt.u32(inside, e, ts);
                mad.wide.u32(at, e, 1, scales);
                if inside {
                    ld.global.nc.u8(sbits[2 * m + h], [at]);
                }
            }
        }
        label(weights_read);
        // Each row's factor of its sums, its scale times 2^8: `2^(s + 8 - 127)`.
        let sf: [f32; 8];
        for i in 0..8 {
            let w: u32;
            cvt.u32.u16(w, sbits[i]);
            add.u32(w, w, 8);
            shl.b32(w, w, 23);
            mov.b32(sf[i], w);
        }
        // Of tile n's pair g, the lane's values of the run, `b[4 n + 2 s + j]` of step s.
        let b: [f16x2; 16];
        for n in 0..4 {
            let pr: u32;
            mov.u32(tile, ctaid.y);
            mad.lo.u32(tile, nby, n as u32, tile);
            mad.lo.u32(pr, tile, 8, g);
            let v: [f32; 8];
            for i in 0..8 {
                mov.f32(v[i], 0.0);
            }
            if UP == 1 {
                let tok: u32;
                setp.ge.u32(past, pr, pairs);
                if past {
                    bra(read);
                }
                mad.wide.u32(at, pr, 4, toks);
                ld.global.nc.u32(tok, [at]);
                setp.ge.u32(past, tok, tokens);
                if past {
                    bra(read);
                }
                mov.u32(row, tok);
            } else {
                mov.u32(row, pr);
            }
            for s in 0..2 {
                mad.lo.u32(e, row, groups, gq);
                shl.b32(e, e, 3);
                mad.lo.u32(e, c, 2, e);
                add.u32(e, e, s as u32);
                setp.lt.u32(inside, e, tx);
                if UP == 1 {
                    mad.wide.u32(at, e, 16, x);
                    if inside {
                        ld.global.nc.v4.f32((v[4 * s], v[4 * s + 1], v[4 * s + 2], v[4 * s + 3]), [at]);
                    }
                } else {
                    mov.b32(b[4 * n + 2 * s], 0);
                    mov.b32(b[4 * n + 2 * s + 1], 0);
                    mad.wide.u32(at, e, 8, x);
                    if inside {
                        ld.global.nc.v2.b32((b[4 * n + 2 * s], b[4 * n + 2 * s + 1]), [at]);
                    }
                }
            }
            label(read);
            if UP == 1 {
                for s in 0..2 {
                    cvt.rn.f16x2.f32(b[4 * n + 2 * s], v[4 * s + 1], v[4 * s]);
                    cvt.rn.f16x2.f32(b[4 * n + 2 * s + 1], v[4 * s + 3], v[4 * s + 2]);
                }
            }
        }
        for m in 0..4 {
            let part: [f32; 16];
            for i in 0..16 {
                mov.f32(part[i], 0.0);
            }
            for s in 0..2 {
                let a: [f16x2; 4];
                e4m3_f16x2::<0>(a[0], word[4 * m + s]);
                e4m3_f16x2::<0>(a[1], word[4 * m + 2 + s]);
                e4m3_f16x2::<2>(a[2], word[4 * m + s]);
                e4m3_f16x2::<2>(a[3], word[4 * m + 2 + s]);
                for n in 0..4 {
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (part[4 * n], part[4 * n + 1], part[4 * n + 2], part[4 * n + 3]),
                        (a[0], a[1], a[2], a[3]),
                        (b[4 * n + 2 * s], b[4 * n + 2 * s + 1]),
                        (part[4 * n], part[4 * n + 1], part[4 * n + 2], part[4 * n + 3]),
                    );
                }
            }
            for n in 0..4 {
                for r in 0..4 {
                    let k = 16 * n + 4 * m + r;
                    fma.rn.f32(acc[k], part[4 * n + r], sf[2 * m + r / 2], acc[k]);
                }
            }
        }
        add.u32(gq, gq, 1);
        bra(top);
        label(done);
        for i in 0..64 {
            mul.rn.f32(acc[i], acc[i], f);
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, e, nbx);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The row that a node's layout has row `y` of an expert's matrix in: with `UP`, of gate and up, row `2 i + u` of
    /// the node's pair `i`, the gate's or the up's, as the layout of ik-cpu has the pairs, `128 (i >> 6) + 16 (i & 7) +
    /// ((i >> 3) & 7) + 8 u`; else row `y`. Its bits are fields of `y`'s, so that no sum of them wraps.
    fn laid_row<const UP: usize>(row: u32, y: u32) {
        if UP == 1 {
            let (i, t): (u32, u32);
            shr.u32(i, y, 1);
            mov.u32(row, 0);
            bfi.b32(row, y, row, 3, 1);
            bfi.b32(row, i, row, 4, 3);
            shr.u32(t, i, 3);
            bfi.b32(row, t, row, 0, 3);
            shr.u32(t, i, 6);
            bfi.b32(row, t, row, 7, 25);
        } else {
            mov.u32(row, y);
        }
    }

    /// The two f16 of word `w`, the low half's first, into `lo` and `hi`.
    fn halves(w: b32, lo: f32, hi: f32) {
        let hs: f16x2;
        let (h0, h1): (f16, f16);
        mov.b32(hs, w);
        mov.b32((h0, h1), hs);
        cvt.f32.f16(lo, h0);
        cvt.f32.f16(hi, h1);
    }

    /// Of each row of `x` `[rows][64 steps]`, of f32, or with `HALF` of f16 two a word, as the gate and up's products
    /// write the SITU, [`pack`], its two terms of NVFP4, which [`group_fp4`] multiplies: the row's scale `g`, its
    /// largest magnitude over 6 times 448, into `gs`; of each 16 values, an E4M3 scale, their largest magnitude over 6
    /// g, and their E2M1 codes, each value over the scale times g, each rounded to the nearest and held to the largest;
    /// then the same of what those leave of the values, under the same g. Of each run of 64 values, `codes` has 16
    /// words, `[4][2][2]`: of lane `l` of a product, of each term, values `8 l` to `8 l + 7`, then those 32 on, value
    /// `i` of a word in its nibble `i`; and `scales` 2, the 4 scales of each term, the first in the low byte.
    ///
    /// A warp a row, `tid.y + ntid.y ctaid.y`, of a grid of one block along x, and a lane a run, `tid.x` and every
    /// `ntid.x` after: the lanes find the row's largest magnitude first, then read the row again. A warp past the rows
    /// reads and writes nothing.
    #[cfg(feature = "blackwell")]
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn quantize<const HALF: usize>(
        x: *const f32,
        codes: *mut u32,
        scales: *mut u32,
        gs: *mut f32,
        steps: u32,
        rows: u32,
    ) {
        let (row, j, e, stride, units, words, pairs, row_lane): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside, some): (pred, pred, pred);
        let at: u64;
        let (amax, got, g, ig, a): (f32, f32, f32, f32, f32);
        mov.u32(row, ctaid.y);
        mov.u32(e, ntid.y);
        mov.u32(j, tid.y);
        mad.lo.u32(row, row, e, j);
        mov.u32(stride, ntid.x);
        mov.u32(e, nctaid.x);
        mul.lo.u32(stride, stride, e);
        mov.u32(j, ctaid.x);
        mov.u32(e, ntid.x);
        mov.u32(words, tid.x);
        mad.lo.u32(j, j, e, words);
        mul.lo.u32(pairs, rows, steps);
        shl.b32(units, pairs, 4);
        shl.b32(words, pairs, 2);
        // The row's largest magnitude.
        mov.f32(amax, 0.0);
        label(scan);
        setp.ge.u32(past, j, steps);
        if past {
            bra(scanned);
        }
        for u in 0..16 {
            let v: [f32; 4];
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 4);
            add.u32(e, e, u as u32);
            setp.lt.u32(inside, e, units);
            for i in 0..4 {
                mov.f32(v[i], 0.0);
            }
            if HALF == 0 {
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
                }
            } else {
                let (w0, w1): (b32, b32);
                mov.b32(w0, 0);
                mov.b32(w1, 0);
                mad.wide.u32(at, e, 8, x);
                if inside {
                    ld.global.nc.v2.b32((w0, w1), [at]);
                }
                halves(w0, v[0], v[1]);
                halves(w1, v[2], v[3]);
            }
            for i in 0..4 {
                abs.f32(a, v[i]);
                max.f32(amax, amax, a);
            }
        }
        add.u32(j, j, stride);
        bra(scan);
        label(scanned);
        for apart in [16u32, 8, 4, 2, 1] {
            shfl.sync.bfly.b32(got, amax, apart, 31, 0xffffffff);
            max.f32(amax, amax, got);
        }
        mul.rn.f32(g, amax, 1.0 / 2688.0);
        rcp.rn.f32(ig, g);
        setp.gt.f32(some, g, 0.0);
        if !some {
            mov.f32(ig, 0.0);
        }
        mov.u32(e, tid.x);
        setp.gt.u32(past, e, 0);
        if past {
            bra(kept);
        }
        mov.u32(e, ctaid.x);
        setp.gt.u32(past, e, 0);
        if past {
            bra(kept);
        }
        setp.lt.u32(inside, row, rows);
        mad.wide.u32(at, row, 4, gs);
        if inside {
            st.global.f32([at], g);
        }
        label(kept);
        // Each run: the scales and codes of each 16 values, and again of what they leave.
        mov.u32(j, ctaid.x);
        mov.u32(e, ntid.x);
        mov.u32(row_lane, tid.x);
        mad.lo.u32(j, j, e, row_lane);
        label(each);
        setp.ge.u32(past, j, steps);
        if past {
            bra(done);
        }
        let v: [f32; 64];
        for u in 0..16 {
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 4);
            add.u32(e, e, u as u32);
            setp.lt.u32(inside, e, units);
            for i in 0..4 {
                mov.f32(v[4 * u + i], 0.0);
            }
            if HALF == 0 {
                mad.wide.u32(at, e, 16, x);
                if inside {
                    ld.global.nc.v4.f32((v[4 * u], v[4 * u + 1], v[4 * u + 2], v[4 * u + 3]), [at]);
                }
            } else {
                let (w0, w1): (b32, b32);
                mov.b32(w0, 0);
                mov.b32(w1, 0);
                mad.wide.u32(at, e, 8, x);
                if inside {
                    ld.global.nc.v2.b32((w0, w1), [at]);
                }
                halves(w0, v[4 * u], v[4 * u + 1]);
                halves(w1, v[4 * u + 2], v[4 * u + 3]);
            }
        }
        // `w[2 (4 t + q) + i]`: of term t, values 8 i on of the 16 of `q`; `sw[t]` the term's 4 scales.
        let w: [u32; 16];
        let sw: [u32; 2];
        for t in 0..2 {
            let (bm, sd, sdg, inv): ([f32; 4], [f32; 4], [f32; 4], [f32; 4]);
            let sc: [b16; 2];
            for q in 0..4 {
                mov.f32(bm[q], 0.0);
                for i in 0..16 {
                    abs.f32(a, v[16 * q + i]);
                    max.f32(bm[q], bm[q], a);
                }
                mul.rn.f32(bm[q], bm[q], ig);
                mul.rn.f32(bm[q], bm[q], 1.0 / 6.0);
            }
            for p in 0..2 {
                let hs: f16x2;
                let (h0, h1): (f16, f16);
                cvt.rn.satfinite.e4m3x2.f32(sc[p], bm[2 * p + 1], bm[2 * p]);
                cvt.rn.f16x2.e4m3x2(hs, sc[p]);
                mov.b32((h0, h1), hs);
                cvt.f32.f16(sd[2 * p], h0);
                cvt.f32.f16(sd[2 * p + 1], h1);
            }
            mov.b32(sw[t], (sc[0], sc[1]));
            for q in 0..4 {
                mul.rn.f32(sdg[q], sd[q], g);
                rcp.rn.f32(inv[q], sdg[q]);
                setp.gt.f32(some, sdg[q], 0.0);
                if !some {
                    mov.f32(inv[q], 0.0);
                }
                // The codes, and of the first term what they leave of the values.
                for i in 0..2 {
                    let cs: [b8; 4];
                    for b in 0..4 {
                        let (lo, hi): (f32, f32);
                        let k = 16 * q + 8 * i + 2 * b;
                        mul.rn.f32(lo, v[k], inv[q]);
                        mul.rn.f32(hi, v[k + 1], inv[q]);
                        cvt.rn.satfinite.e2m1x2.f32(cs[b], hi, lo);
                        if t == 0 {
                            let (f0, f1): (f32, f32);
                            let hc: f16x2;
                            let (h0, h1): (f16, f16);
                            cvt.rn.f16x2.e2m1x2(hc, cs[b]);
                            mov.b32((h0, h1), hc);
                            cvt.f32.f16(f0, h0);
                            cvt.f32.f16(f1, h1);
                            mul.rn.f32(f0, f0, sdg[q]);
                            mul.rn.f32(f1, f1, sdg[q]);
                            sub.rn.f32(v[k], v[k], f0);
                            sub.rn.f32(v[k + 1], v[k + 1], f1);
                        }
                    }
                    mov.b32(w[2 * (4 * t + q) + i], (cs[0], cs[1], cs[2], cs[3]));
                }
            }
        }
        // Lane l's words of the run: values 8 l on, then 32 on, of each term; the 16 of q = 2 r + l / 2, half l % 2.
        for l in 0..4 {
            mad.lo.u32(e, row, steps, j);
            shl.b32(e, e, 2);
            add.u32(e, e, l as u32);
            setp.lt.u32(inside, e, words);
            mad.wide.u32(at, e, 16, codes);
            let (q0, q1) = (l / 2, 2 + l / 2);
            if inside {
                st.global.v4.u32(
                    [at],
                    (w[2 * q0 + l % 2], w[2 * q1 + l % 2], w[2 * (4 + q0) + l % 2], w[2 * (4 + q1) + l % 2]),
                );
            }
        }
        mad.lo.u32(e, row, steps, j);
        setp.lt.u32(inside, e, pairs);
        mad.wide.u32(at, e, 8, scales);
        if inside {
            st.global.v2.u32([at], (sw[0], sw[1]));
        }
        add.u32(j, j, stride);
        bra(each);
        label(done);
    }

    /// The products of a batch's pairs of a token and an expert that the cache holds, in NVFP4, on the tensor cores in
    /// FP4, of `sm_120`'s family: as [`group_nvfp4`]'s, of its items, tiles, lanes and order of a run, but of the two
    /// terms of NVFP4 of `x` that [`quantize`] writes, `xc`, `xs` and `xg`, of `64 steps` values a row: the rows of the
    /// tokens with `UP`, of the pairs else. A block is 4 of `group_nvfp4`'s, `[4][8][4]`, warp `tid.z` of `ctaid.x
    /// ntid.z + tid.z` of `nctaid.x ntid.z` along the rows, of one item, whose `x` they share. A product, `mma`'s
    /// `m16n8k64` with a UE4M3 scale of each 16 values, takes runs `2 s` and `2 s + 1` of a row at once, the scales of
    /// the matrix's from the lanes of even `tid.x` for row `g` of a tile and of odd for row `g + 8`, and the x's from
    /// each lane for its pair `g`; each product is of both terms, on the matrix's codes. The sums are times the
    /// expert's factor of `factors` `[128]` and that of the pair's row of `xg` after, then traded and written as
    /// `group_nvfp4`'s. The block copies each step's codes, scales and x to shared memory, `cp.async`, a step before
    /// it multiplies them: as the bank lays out a step of 8 rows, [`super::nvfp4_run`], a warp's copy of a step's
    /// codes or scales is whole lines of memory. Two stages, 24 KB, leave room for three blocks an SM, as its 168
    /// registers do: with four, 47 KB, two blocks of a full visit's 4446 took 1037 us, three 948.
    #[cfg(feature = "blackwell")]
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn group_fp4<const UP: usize>(
        codes: *const u32,
        scales: *const u16,
        factors: *const f32,
        items: *const u32,
        toks: *const u32,
        xc: *const u32,
        xs: *const u32,
        xg: *const f32,
        y: *mut f32,
        quads: u32,
        steps: u32,
        slots: u32,
        tokens: u32,
        beta: f32,
        lb: f32,
    ) {
        let (c, g, e, total, rows, nbx, nby, slot, expert, s, tile, row, groups): (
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
        let (tw, ts, tx, txs, pairs, xrows): (u32, u32, u32, u32, u32, u32);
        let (past, inside, odd): (pred, pred, pred);
        let at: u64;
        let f: f32;
        let z: u16;
        mov.u16(z, 0);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        and.b32(e, c, 1);
        setp.ne.u32(odd, e, 0);
        if UP == 1 {
            shl.b32(rows, quads, 3);
        } else {
            shl.b32(rows, quads, 2);
        }
        shl.b32(groups, steps, 1);
        // The item's slot and expert, and the expert's factor; a slot past the bank's sums 0.
        shl.b32(total, nby, 1);
        mov.u32(e, ctaid.y);
        shl.b32(e, e, 1);
        add.u32(row, e, 1);
        setp.ge.u32(past, row, total);
        if past {
            ret();
        }
        mad.wide.u32(at, e, 4, items);
        ld.global.nc.u32(slot, [at]);
        ld.global.nc.u32(expert, [at + 4]);
        mov.f32(f, 0.0);
        setp.ge.u32(past, expert, 128);
        if past {
            bra(factored);
        }
        mad.wide.u32(at, expert, 4, factors);
        ld.global.nc.f32(f, [at]);
        label(factored);
        // The runs of 16 bytes and the words of scales of all the slots, and the 16 bytes of codes and 8 of scales of
        // `x`.
        mul.lo.u32(ts, slots, rows);
        mul.lo.u32(tw, ts, groups);
        mul.lo.u32(ts, ts, steps);
        shl.b32(pairs, nby, 5);
        if UP == 1 {
            mov.u32(xrows, tokens);
        } else {
            mov.u32(xrows, pairs);
        }
        mul.lo.u32(txs, xrows, steps);
        shl.b32(tx, txs, 2);
        // The block's warps, warp `w = tid.z`, and lane `L = c + 4 g` of each: warp tile `X = ctaid.x ntid.z + w` of
        // `NX = nctaid.x ntid.z` along the rows. A slot past the bank's, and a pair of no token, read past the memory
        // they would read, as zeros.
        let (w, lane, xn, nx, base, sc): (u32, u32, u32, u32, u32, u32);
        let zr: b32;
        mov.b32(zr, 0);
        mov.u32(w, tid.z);
        mad.lo.u32(lane, g, 4, c);
        mov.u32(e, ntid.z);
        mov.u32(xn, ctaid.x);
        mad.lo.u32(xn, xn, e, w);
        mul.lo.u32(nx, nbx, e);
        let sq: u32;
        min.u32(sq, slot, slots);
        // Lane `(c, g)` copies a step's run `2 s + q` of row `g + 8 h` of each of the warp's tiles, `h = c % 2` and `q
        // = c / 2`, the row g of matrix c that `ldmatrix` takes: as the bank lays out a step of 8 rows in 256 bytes,
        // [`nvfp4_run`], a warp's copy of a tile is 4 whole lines of memory; and its words `32 j + L` of the warp's 64
        // of scales, of tile `2 j + q`, `q = L / 16`, of row `sg + 8 sh`, `sg = L % 16 / 2` and `sh = L % 2`, the
        // warp's 8 sectors. Row `gg + 8 h` of tile m is `rm[m] + gg + 8 h`, `rm[m] = 32 (X + NX m / 2) + 16 (m % 2)`
        // with `UP` and else `16 (X + NX m)`; the rows of scales are `rs[j] + sg + 8 sh` past `16 q`, `rs[j] = 32 (X +
        // NX j)`, with `UP`, and else past `16 NX q`, `rs[j] = 16 (X + 2 NX j)`. kernite knows no bound of a lane's
        // bits, which compares give where they are used.
        let (kh, kq, cq, sg, sh, nx16): (u32, u32, u32, u32, u32, u32);
        and.b32(kh, c, 1);
        shr.u32(kq, c, 1);
        shr.u32(cq, lane, 4);
        and.b32(sg, lane, 15);
        shr.u32(sg, sg, 1);
        and.b32(sh, lane, 1);
        shl.b32(nx16, nx, 4);
        let (rm, rs): ([u32; 4], [u32; 2]);
        for m in 0..4 {
            if UP == 1 {
                mad.lo.u32(tile, nx, (m / 2) as u32, xn);
                shl.b32(rm[m], tile, 5);
                add.u32(rm[m], rm[m], (16 * (m % 2)) as u32);
            } else {
                mad.lo.u32(tile, nx, m as u32, xn);
                shl.b32(rm[m], tile, 4);
            }
        }
        for j in 0..2 {
            if UP == 1 {
                mad.lo.u32(tile, nx, j as u32, xn);
                shl.b32(rs[j], tile, 5);
            } else {
                mad.lo.u32(tile, nx, (2 * j) as u32, xn);
                shl.b32(rs[j], tile, 4);
            }
        }
        // Thread (c, g, w) copies a step's 16 bytes `c` of pair g of tile w, `8 (ctaid.y + w nctaid.y) + g`, of its
        // row of `x`, `xq`, `xrows` where it has none, which reads past `x`, as zeros; and with `c < 2`, term c's
        // scales. With `UP`, the thread loads the pair's row of `toks` once, and each step's compare keeps it inside.
        let (pr, xr, xq, tx2, sr, dc, ds): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(tile, ctaid.y);
        mad.lo.u32(tile, nby, w, tile);
        mad.lo.u32(pr, tile, 8, g);
        shl.b32(tx2, txs, 1);
        // Two stages of a step's operands in shared memory: the warps' codes, `[4][4][32]` runs of 16 bytes, of tile
        // m and warp w at `2048 m + 512 w`, lane L's at 16 L, as `ldmatrix` takes them; their scales, `[2][4][32]`
        // words, words `32 j + L` of warp w at `512 j + 128 w + 4 L`, rows `g` and `g + 8` of a tile together; of `x`,
        // `[4][8][4]` runs of 16 bytes, of tile n, pair g, lane c, and its scales, `[4][8][2]` words 16 bytes a pair
        // apart, as a block of `[4][8]` keeps its threads apart. Each tile's place is past the others', for kernite to
        // keep the threads apart. A step is copied a step ahead, `cp.async`, as the step before is multiplied.
        let wc0: shared<[u32; 2048], 16>;
        let wc1: shared<[u32; 2048], 16>;
        let ws0: shared<[u32; 256], 16>;
        let ws1: shared<[u32; 256], 16>;
        let xc0: shared<[u32; 512], 16>;
        let xc1: shared<[u32; 512], 16>;
        let xs0: shared<[u32; 128], 16>;
        let xs1: shared<[u32; 128], 16>;
        let (woff, wcopy, soff, sread, xoff, xread, xsoff, xsread): (u32, u32, u32, u32, u32, u32, u32, u32);
        mul.lo.u32(woff, lane, 16);
        mad.lo.u32(woff, w, 512, woff);
        mul.lo.u32(wcopy, g, 16);
        mad.lo.u32(wcopy, c, 128, wcopy);
        mad.lo.u32(wcopy, w, 512, wcopy);
        mul.lo.u32(soff, lane, 4);
        mad.lo.u32(soff, w, 128, soff);
        mul.lo.u32(sread, g, 8);
        mad.lo.u32(sread, w, 128, sread);
        mul.lo.u32(xoff, lane, 16);
        mad.lo.u32(xoff, w, 512, xoff);
        mul.lo.u32(xread, lane, 16);
        mul.lo.u32(xsoff, c, 4);
        mad.lo.u32(xsoff, g, 16, xsoff);
        mad.lo.u32(xsoff, w, 128, xsoff);
        mul.lo.u32(xsread, g, 16);
        // Each thread's places of each stage are zeros first, which no copy changes of a row past its memory, as such a
        // row is past it at each step.
        setp.ge.u32(past, c, 4);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, w, 4);
        if past {
            bra(zeroed);
        }
        for j4 in 0..2 {
            if j4 == 0 {
                mov.u32(base, wc0);
            }
            if j4 == 1 {
                mov.u32(base, wc1);
            }
            add.u32(base, base, wcopy);
            for m in 0..4 {
                st.shared.v4.b32([base + (2048 * m) as u32], (zr, zr, zr, zr));
            }
            if j4 == 0 {
                mov.u32(base, ws0);
            }
            if j4 == 1 {
                mov.u32(base, ws1);
            }
            add.u32(base, base, soff);
            for j in 0..2 {
                st.shared.b32([base + (512 * j) as u32], zr);
            }
            if j4 == 0 {
                mov.u32(base, xc0);
            }
            if j4 == 1 {
                mov.u32(base, xc1);
            }
            add.u32(base, base, xoff);
            st.shared.v4.b32([base], (zr, zr, zr, zr));
        }
        setp.ge.u32(past, c, 2);
        if past {
            bra(zeroed);
        }
        for j4 in 0..2 {
            if j4 == 0 {
                mov.u32(base, xs0);
            }
            if j4 == 1 {
                mov.u32(base, xs1);
            }
            add.u32(base, base, xsoff);
            st.shared.b32([base], zr);
        }
        label(zeroed);
        // With `UP`, the row of `x` of the thread's pair, loaded once, `xrows` past the pairs, which copies nothing.
        if UP == 1 {
            mov.u32(xr, xrows);
            setp.ge.u32(past, pr, pairs);
            if past {
                bra(tokened);
            }
            mad.wide.u32(at, pr, 4, toks);
            ld.global.nc.u32(xr, [at]);
            label(tokened);
            min.u32(xq, xr, xrows);
        }
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        // A step's operands: of tile m, `wa[4 m..4 m + 4]` the lane's words of runs `2 s` and `2 s + 1` of rows g and
        // g + 8, and `sa[m]` the 4 scales of the two runs of the row that the lane gives them of; of tile n, `xb[4 n +
        // 2 t + q]` the lane's word of term t of the 32 values `32 q` on of the row of `x` of pair g, and `sb[2 n + t]`
        // the term's 4 scales. Zeros first, as a way past the products of a step reads them unloaded.
        let (wa, xb): ([b32; 16], [b32; 16]);
        let (sa, s0, s1): ([u32; 4], u32, u32);
        let sb: [u32; 8];
        for i in 0..16 {
            mov.b32(wa[i], 0);
            mov.b32(xb[i], 0);
        }
        for i in 0..8 {
            mov.u32(sb[i], 0);
        }
        for i in 0..4 {
            mov.u32(sa[i], 0);
        }
        // Round `s` of 2 steps: in its step k, each thread waits for its copies of step `s + k - 1` and the block
        // for all of them, at the barrier, past which each is done with stage k, of step `s + k - 2`, which it copies
        // step `s + k` into, as it multiplies step `s + k - 1`, of stage `(k + 1) % 2`, where it is one. Round 0
        // copies step 0 alone. The rounds end at the top alone, where the copies in flight are those of the stage
        // the round after reads first.
        let steps1: u32;
        add.u32(steps1, steps, 1);
        mov.u32(s, 0);
        label(top);
        setp.ge.u32(past, s, steps1);
        if past {
            bra(done);
        }
        for k in 0..2 {
            let kk = (k + 1) % 2;
            cp.r#async.wait_group(0);
            bar.sync(0);
            add.u32(sc, s, k as u32);
            // In halves h, of tiles 2 h and 2 h + 1: the fragments of step `s + k - 1`, where it is one; the copies of
            // step `s + k` of the two tiles' codes, and with h = 0 the scales and with h = 1 x's; then the products,
            // so that the tensor cores work while the warp copies.
            for h in 0..2 {
                setp.ge.u32(past, sc, steps1);
                if past {
                    bra(fragments);
                }
                setp.lt.u32(past, sc, 1);
                if past {
                    bra(fragments);
                }
                if h == 0 {
                    if kk == 0 {
                        mov.u32(base, xc0);
                    }
                    if kk == 1 {
                        mov.u32(base, xc1);
                    }
                    add.u32(base, base, xread);
                    for n in 0..4 {
                        ld.shared
                            .v4
                            .b32((xb[4 * n], xb[4 * n + 1], xb[4 * n + 2], xb[4 * n + 3]), [base + (512 * n) as u32]);
                    }
                    if kk == 0 {
                        mov.u32(base, xs0);
                    }
                    if kk == 1 {
                        mov.u32(base, xs1);
                    }
                    add.u32(base, base, xsread);
                    for n in 0..4 {
                        ld.shared.v2.u32((sb[2 * n], sb[2 * n + 1]), [base + (128 * n) as u32]);
                    }
                }
                for m in 2 * h..2 * h + 2 {
                    if kk == 0 {
                        mov.u32(base, wc0);
                    }
                    if kk == 1 {
                        mov.u32(base, wc1);
                    }
                    add.u32(base, base, woff);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .shared
                        .b16((wa[4 * m], wa[4 * m + 1], wa[4 * m + 2], wa[4 * m + 3]), [base + (2048 * m) as u32]);
                    if kk == 0 {
                        mov.u32(base, ws0);
                    }
                    if kk == 1 {
                        mov.u32(base, ws1);
                    }
                    add.u32(base, base, sread);
                    ld.shared.v2.u32((s0, s1), [base + (512 * (m / 2) + 64 * (m % 2)) as u32]);
                    selp.b32(sa[m], s1, s0, odd);
                    and.b32(sa[m], sa[m], 0x7F7F_7F7F);
                }
                label(fragments);
                setp.ge.u32(past, c, 4);
                if past {
                    bra(copied);
                }
                setp.ge.u32(past, g, 8);
                if past {
                    bra(copied);
                }
                setp.ge.u32(past, w, 4);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, sq, slots);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, kh, 1);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, kq, 1);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, cq, 1);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, sg, 7);
                if past {
                    bra(copied);
                }
                setp.gt.u32(past, sh, 1);
                if past {
                    bra(copied);
                }
                mul.lo.u32(sr, sq, rows);
                mad.lo.u32(dc, kh, 8, sr);
                mad.lo.u32(ds, sh, 8, sr);
                if UP == 1 {
                    mad.lo.u32(ds, cq, 16, ds);
                } else {
                    mad.lo.u32(ds, cq, nx16, ds);
                }
                if k == 0 {
                    mov.u32(base, wc0);
                }
                if k == 1 {
                    mov.u32(base, wc1);
                }
                add.u32(base, base, wcopy);
                for m in 2 * h..2 * h + 2 {
                    add.u32(e, dc, rm[m]);
                    mul.lo.u32(e, e, groups);
                    mad.lo.u32(e, sc, 16, e);
                    mad.lo.u32(e, g, 2, e);
                    add.u32(e, e, kq);
                    setp.lt.u32(inside, e, tw);
                    mad.wide.u32(at, e, 16, codes);
                    if inside {
                        cp.r#async.ca.shared.global([base + (2048 * m) as u32], [at], 16);
                    }
                }
                if h == 0 {
                    if k == 0 {
                        mov.u32(base, ws0);
                    }
                    if k == 1 {
                        mov.u32(base, ws1);
                    }
                    add.u32(base, base, soff);
                    for j in 0..2 {
                        add.u32(e, ds, rs[j]);
                        mul.lo.u32(e, e, steps);
                        mad.lo.u32(e, sc, 8, e);
                        add.u32(e, e, sg);
                        setp.lt.u32(inside, e, ts);
                        mad.wide.u32(at, e, 4, scales);
                        if inside {
                            cp.r#async.ca.shared.global([base + (512 * j) as u32], [at], 4);
                        }
                    }
                } else {
                    if UP == 1 {
                        setp.gt.u32(past, xq, xrows);
                        if past {
                            bra(copied);
                        }
                    } else {
                        mov.u32(xq, pr);
                    }
                    if k == 0 {
                        mov.u32(base, xc0);
                    }
                    if k == 1 {
                        mov.u32(base, xc1);
                    }
                    add.u32(base, base, xoff);
                    mad.lo.u32(e, xq, steps, sc);
                    mad.lo.u32(e, e, 4, c);
                    setp.lt.u32(inside, e, tx);
                    mad.wide.u32(at, e, 16, xc);
                    if inside {
                        cp.r#async.ca.shared.global([base], [at], 16);
                    }
                    setp.ge.u32(past, c, 2);
                    if past {
                        bra(copied);
                    }
                    if k == 0 {
                        mov.u32(base, xs0);
                    }
                    if k == 1 {
                        mov.u32(base, xs1);
                    }
                    add.u32(base, base, xsoff);
                    mad.lo.u32(e, xq, steps, sc);
                    mad.lo.u32(e, e, 2, c);
                    setp.lt.u32(inside, e, tx2);
                    mad.wide.u32(at, e, 4, xs);
                    if inside {
                        cp.r#async.ca.shared.global([base], [at], 4);
                    }
                }
                label(copied);
                setp.ge.u32(past, sc, steps1);
                if past {
                    bra(computed);
                }
                setp.lt.u32(past, sc, 1);
                if past {
                    bra(computed);
                }
                for m in 2 * h..2 * h + 2 {
                    for n in 0..4 {
                        for t in 0..2 {
                            let (j, b) = (16 * n + 4 * m, 4 * n + 2 * t);
                            mma.sync
                                .aligned
                                .m16n8k64
                                .row
                                .col
                                .kind__mxf4nvf4
                                .block_scale
                                .scale_vec__4X
                                .f32
                                .e2m1
                                .e2m1
                                .f32
                                .ue4m3(
                                    (acc[j], acc[j + 1], acc[j + 2], acc[j + 3]),
                                    (wa[4 * m], wa[4 * m + 1], wa[4 * m + 2], wa[4 * m + 3]),
                                    (xb[b], xb[b + 1]),
                                    (acc[j], acc[j + 1], acc[j + 2], acc[j + 3]),
                                    sa[m],
                                    (z, z),
                                    sb[2 * n + t],
                                    (z, z),
                                );
                        }
                    }
                }
                label(computed);
            }
            cp.r#async.commit_group();
        }
        add.u32(s, s, 2);
        bra(top);
        label(done);
        cp.r#async.wait_all();
        // Each sum times the factor and its pair's g: of tile n, pairs 2c and 2c + 1.
        let gp: [f32; 8];
        for n in 0..4 {
            for q in 0..2 {
                let (pr, r): (u32, u32);
                mov.f32(gp[2 * n + q], 0.0);
                mov.u32(tile, ctaid.y);
                mad.lo.u32(tile, nby, n as u32, tile);
                shl.b32(pr, tile, 3);
                mad.lo.u32(pr, c, 2, pr);
                add.u32(pr, pr, q as u32);
                setp.ge.u32(past, pr, pairs);
                if past {
                    bra(scaled);
                }
                if UP == 1 {
                    mad.wide.u32(at, pr, 4, toks);
                    ld.global.nc.u32(r, [at]);
                } else {
                    mov.u32(r, pr);
                }
                setp.lt.u32(inside, r, xrows);
                mad.wide.u32(at, r, 4, xg);
                if inside {
                    ld.global.nc.f32(gp[2 * n + q], [at]);
                }
                label(scaled);
                mul.rn.f32(gp[2 * n + q], gp[2 * n + q], f);
            }
            for m in 0..4 {
                let k = 16 * n + 4 * m;
                for i in 0..4 {
                    mul.rn.f32(acc[k + i], acc[k + i], gp[2 * n + i % 2]);
                }
            }
        }
        let out: [f32; 64];
        trade::<UP>(acc, out, beta, lb);
        // The pairs' runs, a grid's height of pairs apart, and of each a grid's width of quads apart: each round writes
        // the first, and moves the others down.
        let (col, first, wx, wy, nr, mr, t): (u32, u32, u32, u32, u32, u32, u32);
        let runs = 4 - 2 * UP;
        mov.u32(first, ctaid.x);
        mov.u32(e, ntid.z);
        mad.lo.u32(first, first, e, w);
        mul.lo.u32(wx, nbx, e);
        mov.u32(e, ntid.x);
        mad.lo.u32(first, first, e, c);
        mul.lo.u32(wx, wx, e);
        mov.u32(t, ctaid.y);
        mov.u32(e, ntid.y);
        mad.lo.u32(t, t, e, g);
        mul.lo.u32(wy, e, nby);
        mov.u32(nr, 0);
        label(each_pair);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, t, pairs);
        if past {
            bra(stored);
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, runs as u32);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        let halves: [b32; 2];
        pack::<UP>(halves, out[0], out[1], out[2], out[3]);
        mad.lo.u32(e, t, quads, col);
        mad.wide.u32(at, e, 8, y);
        st.global.v2.b32([at], (halves[0], halves[1]));
        for i in 0..4 * runs - 4 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..12 * runs {
            mov.f32(out[i], out[i + 4 * runs]);
        }
        add.u32(t, t, wy);
        add.u32(nr, nr, 1);
        bra(each_pair);
        label(stored);
    }

    /// The E4M3 scale whose code ik-cpu's NVFP4 layout keeps, `c`, a byte, into `c`: `c - 16` from 24 on, the normal
    /// scales, and `(8 + (c & 7)) >> (3 - (c >> 3))` below, the subnormal ones, of which code 0 is `2^-9` (`1`): the
    /// layout gives a scale of 0 code 0 too, and makes its codes 0, which a scale of 1 keeps 0. Bits alone, but for
    /// `c + 240`, the low byte of `c - 16`, which `c`'s byte keeps from wrapping.
    fn e4m3_of_code(c: u32) {
        let (m, k, s): (u32, u32, u32);
        let normal: pred;
        and.b32(m, c, 7);
        or.b32(m, m, 8);
        shr.u32(k, c, 3);
        xor.b32(k, k, 3);
        shr.b32(m, m, k);
        add.u32(s, c, 240);
        and.b32(s, s, 255);
        setp.ge.u32(normal, c, 24);
        selp.u32(c, s, m, normal);
    }

    /// An expert's rows of a node, in ik-cpu's NVFP4 layout, as the bank has them: of `laid` `[experts][rows][count
    /// 36]`, `each` bytes an expert, of `experts`, a group of 64 values in 36 bytes, the group `ctaid.x ntid.x + tid.x`
    /// of the node's row `8 ctaid.y + tid.y` of the bank's, of expert `ctaid.z`, to slot `ctaid.z` of `slot` groups, of
    /// rows of `per` groups, which holds a step of 8 rows together, [`super::nvfp4_run`], group `g` of the tile's row
    /// `r` of the node's tile t at `base + 8 (t per + g) + r`: with `UP`, gate and up, the node's pairs' rows, as
    /// [`super::nvfp4_row`] has them, `base` the first pair's first group, `per` times its row; else down, the node's
    /// columns of each row, `base` 8 times their first group. The node's rows are whole tiles of 16, and a block
    /// `[32][8]`. A group is 8 words of `codes`, value `2 b` of a word's byte `b` in its low nibble, and 2 of `scales`,
    /// each two E4M3, the first in the low byte.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn unlay_nvfp4<const UP: usize>(
        laid: *const u8,
        codes: *mut u32,
        scales: *mut u16,
        per: u32,
        count: u32,
        rows: u32,
        slot: u32,
        base: u32,
        each: u32,
        experts: u32,
    ) {
        let (g, t, r, y, z, size, row, e): (u32, u32, u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(g, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(g, g, size, e);
        mov.u32(t, ctaid.y);
        mov.u32(r, tid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, r, 8);
        if past {
            ret();
        }
        mad.lo.u32(y, t, 8, r);
        setp.ge.u32(past, z, experts);
        if past {
            ret();
        }
        setp.ge.u32(past, g, per);
        if past {
            ret();
        }
        setp.ge.u32(past, g, count);
        if past {
            ret();
        }
        setp.ge.u32(past, y, rows);
        if past {
            ret();
        }
        // The group's place in the slot.
        let f: u32;
        mad.lo.u32(f, t, per, g);
        mad.lo.u32(f, f, 8, base);
        add.u32(f, f, r);
        setp.ge.u32(past, f, slot);
        if past {
            ret();
        }
        // The checkpoint's row of the bank's: with `UP`, `16 (y / 16) + 2 (y % 8) + y % 16 / 8`.
        if UP == 1 {
            let (h, c): (u32, u32);
            and.b32(h, t, 1);
            shr.u32(c, t, 1);
            setp.gt.u32(past, h, 1);
            if past {
                ret();
            }
            setp.ge.u32(past, c, rows);
            if past {
                ret();
            }
            shl.b32(c, c, 4);
            mad.lo.u32(c, r, 2, c);
            add.u32(c, c, h);
            laid_row::<UP>(row, c);
        } else {
            laid_row::<UP>(row, y);
        }
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        // The group's 36 bytes: byte `pos(j, v)` has value `8 j + v` in its low nibble and `8 j + v + 4` in its high.
        mad.lo.u32(e, row, count, g);
        mul.lo.u32(e, e, 36);
        mad.lo.u32(e, z, each, e);
        mad.wide.u32(at, e, 1, laid);
        let b: [u8; 36];
        for k in 0..36 {
            ld.global.nc.u8(b[k], [at + k as i32]);
        }
        let w: [u32; 8];
        for j in 0..8 {
            let q: [u32; 4];
            for v in 0..4 {
                cvt.u32.u8(q[v], b[2 * j + 8 * (j / 4) + [0, 1, 8, 9][v]]);
            }
            let (x, lo, hi): (u32, u32, u32);
            prmt.b32(x, q[0], q[1], 0x1140);
            prmt.b32(lo, q[2], q[3], 0x1140);
            prmt.b32(x, x, lo, 0x5410);
            and.b32(lo, x, 0x0F0F_0F0F);
            shr.u32(hi, x, 4);
            and.b32(hi, hi, 0x0F0F_0F0F);
            shr.u32(x, lo, 4);
            or.b32(lo, lo, x);
            shr.u32(x, hi, 4);
            or.b32(hi, hi, x);
            prmt.b32(w[j], lo, hi, 0x6420);
        }
        let c: [u32; 4];
        for k in 0..4 {
            cvt.u32.u8(c[k], b[32 + k]);
            setp.gt.u32(past, c[k], 255);
            if past {
                ret();
            }
            e4m3_of_code(c[k]);
        }
        let sc: [u16; 2];
        for k in 0..2 {
            let p: u32;
            prmt.b32(p, c[2 * k], c[2 * k + 1], 0x1140);
            cvt.u16.u32(sc[k], p);
        }
        mad.lo.u32(e, z, slot, f);
        mad.wide.u32(at, e, 32, codes);
        st.global.v4.u32([at], (w[0], w[1], w[2], w[3]));
        st.global.v4.u32([at + 16], (w[4], w[5], w[6], w[7]));
        mad.wide.u32(at, e, 4, scales);
        st.global.v2.u16([at], (sc[0], sc[1]));
    }

    /// An expert's rows of a node, in ik-cpu's MXFP8 layout, as the bank has them, as [`unlay_nvfp4`] does: a group of
    /// 64 values is 66 bytes of `laid`, its codes `8 j + v` at `8 v + j` and its two scales after them, and 16 words of
    /// `codes`, code `4 b + i` of word `b` its byte `i`, and 2 bytes of `scales`.
    #[instances(0, 1)]
    pub extern "ptx-kernel" fn unlay_mxfp8<const UP: usize>(
        laid: *const u8,
        codes: *mut u32,
        scales: *mut u8,
        per: u32,
        count: u32,
        rows: u32,
        slot: u32,
        base: u32,
        each: u32,
        experts: u32,
    ) {
        let (g, y, z, size, row, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        mov.u32(g, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(e, tid.x);
        mad.lo.u32(g, g, size, e);
        mov.u32(y, ctaid.y);
        mov.u32(z, ctaid.z);
        setp.ge.u32(past, z, experts);
        if past {
            ret();
        }
        setp.ge.u32(past, g, per);
        if past {
            ret();
        }
        setp.ge.u32(past, g, count);
        if past {
            ret();
        }
        setp.ge.u32(past, y, rows);
        if past {
            ret();
        }
        // The group's place in the slot, before `base`.
        let f: u32;
        mad.lo.u32(f, y, per, g);
        setp.ge.u32(past, f, slot);
        if past {
            ret();
        }
        laid_row::<UP>(row, y);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mad.lo.u32(e, row, count, g);
        mul.lo.u32(e, e, 66);
        mad.lo.u32(e, z, each, e);
        mad.wide.u32(at, e, 1, laid);
        let b: [u8; 66];
        for k in 0..66 {
            ld.global.nc.u8(b[k], [at + k as i32]);
        }
        let w: [u32; 16];
        for word in 0..16 {
            let q: [u32; 4];
            for i in 0..4 {
                cvt.u32.u8(q[i], b[8 * (4 * (word % 2) + i) + word / 2]);
            }
            let lo: u32;
            prmt.b32(w[word], q[0], q[1], 0x1140);
            prmt.b32(lo, q[2], q[3], 0x1140);
            prmt.b32(w[word], w[word], lo, 0x5410);
        }
        mad.lo.u32(e, z, slot, f);
        add.u32(e, e, base);
        mad.wide.u32(at, e, 64, codes);
        for u in 0..4 {
            st.global.v4.u32([at + 16 * u as i32], (w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]));
        }
        mad.wide.u32(at, e, 2, scales);
        st.global.v2.u8([at], (b[64], b[65]));
    }
}

/// The run of 16 bytes, or the `u16` of scales, of an NVFP4 bank's matrix of runs of `steps` steps of 2 runs, at which
/// the bank holds run `u` of its row `b`: the rows' runs of a step are together, in tiles of 8 rows, `[rows / 8][steps]
/// [8][2]`, so that a step of 8 rows is 256 bytes in a row, whole lines of the GPU's memory.
pub fn nvfp4_run(steps: usize, b: usize, u: usize) -> usize {
    ((b / 8 * steps + u / 2) * 8 + b % 8) * 2 + u % 2
}

/// The bank's row of an NVFP4 matrix's row `c` as the checkpoint has it: with `up`, of each 16 rows, 8 pairs' gate and
/// up rows in turn, the gate rows first, then the up rows, so that a tile of 16 rows of the tensor cores' is the gate
/// and up rows of 8 pairs, its rows `i` and `i + 8` a pair's; else the row itself.
pub fn nvfp4_row(up: bool, c: usize) -> usize {
    match up {
        true => c / 16 * 16 + c % 2 * 8 + c % 16 / 2,
        false => c,
    }
}

/// Lays out an NVFP4 matrix of rows of `k` values, its `codes` `[rows][k / 2]` and `scales` `[rows][k / 16]` as the
/// checkpoint has them, as the bank holds it: row `c` as [`nvfp4_row`] says, of `up`, and its runs as [`nvfp4_run`]
/// says. Fails where `k` is not a multiple of 64, the rows of 16 with `up` and 8 without, or the lengths disagree.
pub fn tile_nvfp4(up: bool, k: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<(), &'static str> {
    let (runs, steps) = (k / 32, k / 64);
    let rows = codes.len().checked_div(k / 2).unwrap_or(0);
    let unit = if up { 16 } else { 8 };
    if !k.is_multiple_of(64)
        || !rows.is_multiple_of(unit)
        || codes.len() != rows * k / 2
        || scales.len() != rows * k / 16
    {
        return Err("an NVFP4 matrix of rows of no whole steps, or of no whole tiles of rows");
    }
    for (data, size) in [(codes, 16), (scales, 2)] {
        let from = data.to_vec();
        for (i, run) in from.chunks_exact(size).enumerate() {
            let (c, u) = (i / runs, i % runs);
            let at = nvfp4_run(steps, nvfp4_row(up, c), u) * size;
            data.get_mut(at..at + size).ok_or("a run past the matrix")?.copy_from_slice(run);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ik_cpu::{Experts, Format, Source};
    use kernite_cuda::{Cuda, Grid};
    #[cfg(feature = "blackwell")]
    use kernite_cuda::{bf16, f16};

    use super::kernels::Kernels;

    /// E2M1's value of the code of the low 4 bits of `c`.
    #[cfg(feature = "blackwell")]
    fn e2m1(c: u32) -> f64 {
        let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 == 0 { m } else { -m }
    }

    /// A bank's codes and scales of `slots` slots of NVFP4 matrices of rows of `k` values, `codes` and `scales` as the
    /// checkpoint has them, as the bank holds them, [`super::tile_nvfp4`] of `up`.
    #[cfg(feature = "blackwell")]
    fn tiled(up: bool, k: usize, slots: usize, codes: &[u32], scales: &[u16]) -> (Vec<u32>, Vec<u16>) {
        let mut c: Vec<u8> = codes.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut s: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (cs, ss) = (c.len() / slots, s.len() / slots);
        for (c, s) in c.chunks_exact_mut(cs).zip(s.chunks_exact_mut(ss)) {
            super::tile_nvfp4(up, k, c, s).unwrap();
        }
        let words = c.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
        (words, s.as_chunks::<2>().0.iter().map(|&h| u16::from_le_bytes(h)).collect())
    }

    /// UE4M3's value of the low 7 bits of `b`.
    #[cfg(feature = "blackwell")]
    fn ue4m3(b: u32) -> f64 {
        let (e, m) = ((b >> 3) & 15, f64::from(b & 7));
        match e {
            0 => m / 8.0 * 2f64.powi(-6),
            _ => (1.0 + m / 8.0) * 2f64.powi(e as i32 - 7),
        }
    }

    /// `quantize`'s two terms of NVFP4 of rows of floats of many magnitudes, one of zeros, f32 of the tokens and f16
    /// of the pairs, and `group_fp4`'s products of them and of matrices in slots of a bank, in items of 32 pairs, some
    /// pairs of no token and an item of a slot past the bank's: the terms give each value back to within 1/16 of the
    /// largest of its 16, and the products are an f64's of the matrices and the values the terms give back, to the
    /// f32 that the tensor cores sum in and the f16, with `UP`, of the SITU of each gate and up, or else the BF16 that
    /// they are written in. It runs where a GPU is.
    #[cfg(feature = "blackwell")]
    #[test]
    fn group_fp4_multiplies_the_values_the_two_terms_of_each_row_give_back() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 11u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (beta, lb) = (1.5f32, 2.0f32);
        for up in [false, true] {
            // Values a row of the matrix and of `x`, and of a pair's output.
            let (len, out) = if up { (256usize, 128usize) } else { (128, 256) };
            let rows = if up { 2 * out } else { out };
            let (steps, groups, quads) = (len / 64, len / 32, out / 4);
            let (slots, count, tokens) = (2usize, 3usize, 40usize);
            let pairs = 32 * count;
            let codes: Vec<u32> = (0..slots * rows * groups * 4).map(|_| next() as u32).collect();
            let scale = |r: u64| 0x28 + (r % 24) as u16;
            let scales: Vec<u16> =
                (0..slots * rows * groups).map(|_| next()).map(|r| scale(r) | scale(r >> 8) << 8).collect();
            let factors: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 / 8.0).collect();
            let items = [1u32, 3, 0, 7, 5, 9];
            let toks: Vec<u32> =
                (0..pairs).map(|p| if p % 11 == 10 { u32::MAX } else { (next() % 40) as u32 }).collect();
            let xrows = if up { tokens } else { pairs };
            let x: Vec<f32> = (0..xrows * len)
                .map(|i| {
                    let (r, u) = (i / len, (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
                    let block = 2f32.powi((i / 16 % 5) as i32 - 2);
                    let v = if r == 3 { 0.0 } else { u * block * 2f32.powi((r % 9) as i32 - 4) };
                    if up { v } else { f16::from_f32(v).to_f32() }
                })
                .collect();
            // The pairs' rows as the gate and up's products write them, f16 two a word.
            let half = |v: f32| u32::from(f16::from_f32(v).to_bits());
            let words: Vec<f32> =
                x.as_chunks::<2>().0.iter().map(|&[a, b]| f32::from_bits(half(a) | half(b) << 16)).collect();
            let xg = cuda.upload(if up { &x } else { &words }).unwrap();
            let (mut xc, mut xs) =
                (cuda.alloc::<u32>(xrows * steps * 16).unwrap(), cuda.alloc::<u32>(xrows * steps * 2).unwrap());
            let mut gs = cuda.alloc::<f32>(xrows).unwrap();
            let g = Grid::of([1, xrows.div_ceil(4), 1], [32, 4, 1]);
            match up {
                true => k.quantize::<0>(g, &xg, &mut xc, &mut xs, &mut gs, steps as u32, xrows as u32),
                false => k.quantize::<1>(g, &xg, &mut xc, &mut xs, &mut gs, steps as u32, xrows as u32),
            }
            .unwrap();
            let (tc, ts) = tiled(up, len, slots, &codes, &scales);
            let (cb, sb, fb) = (cuda.upload(&tc).unwrap(), cuda.upload(&ts).unwrap(), cuda.upload(&factors).unwrap());
            let (ib, tb) = (cuda.upload(&items).unwrap(), cuda.upload(&toks).unwrap());
            let mut y = cuda.alloc::<f32>(pairs * out / 2).unwrap();
            let g = Grid::of([rows / 256, count, 1], [4, 8, 4]);
            let p = [quads, steps, slots, if up { tokens } else { pairs }].map(|x| x as u32);
            match up {
                true => k.group_fp4::<1>(
                    g, &cb, &sb, &fb, &ib, &tb, &xc, &xs, &gs, &mut y, p[0], p[1], p[2], p[3], beta, lb,
                ),
                false => k.group_fp4::<0>(
                    g, &cb, &sb, &fb, &ib, &tb, &xc, &xs, &gs, &mut y, p[0], p[1], p[2], p[3], beta, lb,
                ),
            }
            .unwrap();
            let (xc, xs, gs, y) = (xc.read().unwrap(), xs.read().unwrap(), gs.read().unwrap(), y.read().unwrap());
            // Value i of row r as the terms give it back: of run j, value w, lane l's word of the 32 values 32 q on.
            let back = |r: usize, i: usize| -> f64 {
                let (j, w) = (i / 64, i % 64);
                let (q, l) = (w / 32, w % 32 / 8);
                let terms = (0..2).map(|t| {
                    let code = xc[(r * steps + j) * 16 + 4 * l + 2 * t + q] >> (4 * (w % 8));
                    e2m1(code) * ue4m3(xs[(r * steps + j) * 2 + t] >> (8 * (w / 16)))
                });
                terms.sum::<f64>() * f64::from(gs[r])
            };
            for r in 0..xrows {
                for b in 0..len / 16 {
                    let most = (0..16).map(|i| f64::from(x[r * len + 16 * b + i]).abs()).fold(0.0, f64::max);
                    for i in 16 * b..16 * b + 16 {
                        let off = (back(r, i) - f64::from(x[r * len + i])).abs();
                        assert!(
                            off <= most / 16.0,
                            "up {up}, row {r}, value {i}: {} for {}",
                            back(r, i),
                            x[r * len + i]
                        );
                    }
                }
            }
            let weight = |slot: usize, row: usize, i: usize| -> f64 {
                let at = (slot * rows + row) * groups + i / 32;
                let code = codes[at * 4 + i % 32 / 8] >> (4 * (i % 8));
                e2m1(code) * ue4m3(u32::from(scales[at]) >> (8 * (i % 32 / 16)))
            };
            let situ = |g: f64, u: f64| {
                let (beta, lb) = (f64::from(beta), f64::from(lb));
                beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lb * (u / lb).tanh()
            };
            for item in 0..count {
                let (slot, expert) = (items[2 * item] as usize, items[2 * item + 1] as usize);
                for pr in (0..4).flat_map(|n| (0..8).map(move |i| 8 * (item + n * count) + i)) {
                    let xr = if up { toks[pr] as usize } else { pr };
                    // Of row `row`, the sum, and the sum of magnitudes.
                    let dot = |row: usize| -> (f64, f64) {
                        if slot >= slots || xr >= xrows {
                            return (0.0, 0.0);
                        }
                        let f = f64::from(factors[expert]);
                        let terms = (0..len).map(|i| weight(slot, row, i) * back(xr, i) * f);
                        terms.fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()))
                    };
                    for o in 0..out {
                        let (want, most) = match up {
                            true => {
                                let ((g, mg), (u, mu)) = (dot(2 * o), dot(2 * o + 1));
                                (situ(g, u), 1e-4 * (1.0 + mg + mu))
                            }
                            false => {
                                let (d, m) = dot(o);
                                (d, 1e-5 * m)
                            }
                        };
                        let (word, at) = (y[(pr * out + o) / 2].to_bits(), (pr * out + o) % 2);
                        let bits = (word >> (16 * at)) as u16;
                        let (got, ulp) = match up {
                            true => (f16::from_bits(bits).to_f32(), 2f64.powi(-11)),
                            false => (bf16::from_bits(bits).to_f32(), 2f64.powi(-8)),
                        };
                        let (got, most) = (f64::from(got), most + ulp * want.abs() + 2f64.powi(-24));
                        assert!((got - want).abs() <= most, "up {up}, pair {pr}, output {o}: {got} for {want}");
                    }
                }
            }
        }
    }
    /// Each node's experts, as ik-cpu lays them out, of two nodes of 128 pairs each and rows of 128 values, `unlay`
    /// back to the slots of a bank: they are the checkpoint's codes and scales, of each expert in its slot, the node's
    /// rows and columns where its pairs are, in tiles of 8 rows of NVFP4's, [`super::tile_nvfp4`]. An NVFP4 scale keeps
    /// its magnitude, 1 where it was 0, as the layout keeps the codes of a block of scale 0 as 0, which the bank then
    /// has. It runs where a GPU is.
    #[test]
    fn unlay_gives_back_the_checkpoint_s_experts_from_each_node_s_layout() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 5u64;
        let mut byte = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        };
        let (experts, n, pairs) = (3usize, 128usize, 256usize);
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let ([qw, sw], [qd, sd]) = (format.row(n), format.row(pairs));
            let mut fill = |len: usize| -> Vec<u8> { (0..len).map(|_| byte()).collect() };
            let (gc, mut gs) = (fill(experts * 2 * pairs * qw), fill(experts * 2 * pairs * sw));
            let (dc, mut ds) = (fill(experts * n * qd), fill(experts * n * sd));
            // Some scales of 0, whose blocks the layout makes 0.
            gs.iter_mut().step_by(7).for_each(|s| *s &= 0x80);
            ds.iter_mut().step_by(5).for_each(|s| *s = 0);
            let factors = vec![1.0; experts];
            let source = Source {
                format,
                n,
                pairs,
                gate_up: [&gc, &gs],
                down: [&dc, &ds],
                factors: [&factors, &factors],
                beta: 1.0,
                lb: 1.0,
            };
            let per = [n / 64, pairs / 64];
            let rows = [2 * pairs, n];
            // The bank's codes and scales of each matrix, as words and as the kernel's scales.
            let mut codes = [qw, qd].map(|q| cuda.alloc::<u32>(experts * 2 * pairs.max(n) * q / 4).unwrap());
            let mut sc16 = [sw, sd].map(|s| cuda.alloc::<u16>(experts * 2 * pairs.max(n) * s / 2).unwrap());
            let mut sc8 = [sw, sd].map(|s| cuda.alloc::<u8>(experts * 2 * pairs.max(n) * s).unwrap());
            for node in 0..2 {
                let at = node * 128..(node + 1) * 128;
                let laid = Experts::new(&source, at.clone(), |len| Ok::<_, ()>(vec![0u8; len])).unwrap();
                for m in 0..2 {
                    let bytes = cuda.upload(laid.laid(m)).unwrap();
                    let (w, up) = (at.len(), m == 0);
                    let (count, node_rows) = if up { (per[0], 2 * w) } else { (w / 64, n) };
                    // The NVFP4 bank's tiles of 8 rows, a block's, and its columns' first group 8 times.
                    let (tile, cols) = if format == Format::Nvfp4 { (8, 8) } else { (1, 1) };
                    let base = if up { 2 * at.start * per[0] } else { cols * at.start / 64 };
                    let slot = rows[m] * per[m];
                    let each = laid.laid(m).len() / experts;
                    let blocks = [count.div_ceil(32), node_rows / tile, experts].map(|b| b as u32);
                    let g = Grid { blocks, threads: [32, tile as u32, 1], shared: 0 };
                    let p = [per[m], count, node_rows, slot, base, each, experts].map(|x| x as u32);
                    let e = &k;
                    match (format, up) {
                        (Format::Nvfp4, true) => e.unlay_nvfp4::<1>(
                            g,
                            &bytes,
                            &mut codes[m],
                            &mut sc16[m],
                            p[0],
                            p[1],
                            p[2],
                            p[3],
                            p[4],
                            p[5],
                            p[6],
                        ),
                        (Format::Nvfp4, false) => e.unlay_nvfp4::<0>(
                            g,
                            &bytes,
                            &mut codes[m],
                            &mut sc16[m],
                            p[0],
                            p[1],
                            p[2],
                            p[3],
                            p[4],
                            p[5],
                            p[6],
                        ),
                        (Format::Mxfp8, true) => e.unlay_mxfp8::<1>(
                            g,
                            &bytes,
                            &mut codes[m],
                            &mut sc8[m],
                            p[0],
                            p[1],
                            p[2],
                            p[3],
                            p[4],
                            p[5],
                            p[6],
                        ),
                        (Format::Mxfp8, false) => e.unlay_mxfp8::<0>(
                            g,
                            &bytes,
                            &mut codes[m],
                            &mut sc8[m],
                            p[0],
                            p[1],
                            p[2],
                            p[3],
                            p[4],
                            p[5],
                            p[6],
                        ),
                    }
                    .unwrap();
                }
            }
            for (m, (c, s)) in [(&gc, &gs), (&dc, &ds)].into_iter().enumerate() {
                let (c, s) = (c.clone(), s.clone());
                let mut want_codes = c.clone();
                let want_scales: Vec<u8> = match format {
                    // A block of 16 values a scale: the layout's code of a scale of 0 is that of 2^-9, and its codes 0.
                    Format::Nvfp4 => {
                        for (b, &s) in s.iter().enumerate() {
                            if s & 0x7f == 0 {
                                want_codes[8 * b..8 * b + 8].fill(0);
                            }
                        }
                        s.iter().map(|&s| if s & 0x7f == 0 { 1 } else { s & 0x7f }).collect()
                    }
                    Format::Mxfp8 => s,
                };
                let mut want_scales = want_scales;
                if format == Format::Nvfp4 {
                    let (k, cs, ss) = ([n, pairs][m], want_codes.len() / experts, want_scales.len() / experts);
                    for (c, s) in want_codes.chunks_exact_mut(cs).zip(want_scales.chunks_exact_mut(ss)) {
                        super::tile_nvfp4(m == 0, k, c, s).unwrap();
                    }
                }
                let words: Vec<u32> = want_codes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
                assert_eq!(codes[m].read().unwrap()[..words.len()], words, "{format:?} codes of matrix {m}");
                let got: Vec<u8> = match format {
                    Format::Nvfp4 => sc16[m].read().unwrap().iter().flat_map(|h| h.to_le_bytes()).collect(),
                    Format::Mxfp8 => sc8[m].read().unwrap(),
                };
                assert_eq!(got[..want_scales.len()], want_scales, "{format:?} scales of matrix {m}");
            }
        }
    }

    /// `route` of 3 tokens, each with 2 of its 8 experts in no slot but the second's, of inputs of 256, 2304 and 4608
    /// values, the last of two rounds of a block's runs: the 8 of the greatest keys in order, their weights and slots,
    /// and the host's copies the same; where it lays the input out, the input normed to within 2e-6 of an f64's,
    /// `x_w` its runs of 4 in their order, and `x_h` it, where one of the 8 has no slot, bit for bit, and `to_host`
    /// after it the BF16 nearest each value of those into `x_b`; where it does not, none of them. It runs where a GPU
    /// is.
    #[test]
    fn route_picks_the_8_and_lays_the_input_out_for_the_experts() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernels are not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 7u64;
        let mut unit = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let (tokens, scale, eps) = (3usize, 2.5f32, 1e-6f32);
        for n in [256usize, 2304, 4608] {
            for lays in [1u32, 0] {
                let (quads, runs) = (n / 4, n / 32);
                let logits: Vec<f32> = (0..tokens * 128).map(|_| 4.0 * unit()).collect();
                let bias: Vec<f32> = (0..128).map(|_| 0.1 * unit()).collect();
                let x: Vec<f32> = (0..tokens * n).map(|_| 3.0 * unit()).collect();
                let g: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * unit()).collect();
                let sigmoid = |v: f32| 1.0 / (1.0 + (-f64::from(v)).exp());
                let keys = |t: usize| -> Vec<usize> {
                    let mut e: Vec<usize> = (0..128).collect();
                    let key = |i: usize| sigmoid(logits[t * 128 + i]) + f64::from(bias[i]);
                    e.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
                    e.truncate(8);
                    e
                };
                let chosen: Vec<Vec<usize>> = (0..tokens).map(keys).collect();
                // The second token's 8 all have slots; the others have two of theirs in none.
                let mut held: Vec<u32> = (0..128).collect();
                for t in [0, 2] {
                    for &e in &chosen[t][3..5] {
                        held[e] = u32::MAX;
                    }
                }
                for &e in &chosen[1] {
                    held[e] = e as u32;
                }
                let (lb, bb, hb) =
                    (cuda.upload(&logits).unwrap(), cuda.upload(&bias).unwrap(), cuda.upload(&held).unwrap());
                let (xb, gb) = (cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
                let mut ids = cuda.alloc::<u32>(tokens * 8).unwrap();
                let mut wts = cuda.alloc::<f32>(tokens * 8).unwrap();
                let mut places = cuda.alloc::<u32>(tokens * 8).unwrap();
                let (mut ids_h, mut wts_h) =
                    (cuda.alloc::<u32>(tokens * 8).unwrap(), cuda.alloc::<f32>(tokens * 8).unwrap());
                let none = vec![f32::NAN; tokens * n];
                let mut x_n = cuda.upload(&none).unwrap();
                let (mut x_h, mut x_w) = (cuda.upload(&none).unwrap(), cuda.upload(&none).unwrap());
                let grid = Grid::of([1, tokens, 1], [128, 1, 1]);
                let (t32, q32) = (tokens as u32, quads as u32);
                k.route(
                    grid,
                    &lb,
                    &bb,
                    &hb,
                    &xb,
                    &gb,
                    &mut ids,
                    &mut wts,
                    &mut places,
                    &mut x_n,
                    &mut x_h,
                    &mut x_w,
                    &mut ids_h,
                    &mut wts_h,
                    t32,
                    q32,
                    scale,
                    eps,
                    lays,
                )
                .unwrap();
                let mut x_b = cuda.upload(&vec![u32::MAX; tokens * n / 2]).unwrap();
                if lays == 1 {
                    let grid = Grid::of([tokens, 1, 1], [128, 1, 1]);
                    k.to_host(grid, &places, &x_n, &mut x_b, t32, q32 / 2).unwrap();
                }
                let (ids, wts) = (ids.read().unwrap(), wts.read().unwrap());
                let slots: Vec<u32> = ids.iter().map(|&e| held[e as usize]).collect();
                assert_eq!(places.read().unwrap(), slots, "{n} values, lays {lays}");
                let (x_n, x_h, x_w) = (x_n.read().unwrap(), x_h.read().unwrap(), x_w.read().unwrap());
                let x_b = x_b.read().unwrap();
                assert_eq!(ids_h.read().unwrap(), ids, "{n} values, lays {lays}");
                assert_eq!(wts_h.read().unwrap(), wts, "{n} values, lays {lays}");
                for t in 0..tokens {
                    let of = &ids[t * 8..t * 8 + 8];
                    assert_eq!(of.iter().map(|&e| e as usize).collect::<Vec<_>>(), chosen[t], "token {t} of {n}");
                    let total: f64 = chosen[t].iter().map(|&e| sigmoid(logits[t * 128 + e])).sum();
                    for (j, &e) in chosen[t].iter().enumerate() {
                        let want = sigmoid(logits[t * 128 + e]) / total * f64::from(scale);
                        assert!((f64::from(wts[t * 8 + j]) - want).abs() < 1e-5 * want, "token {t}, expert {j}");
                    }
                    if lays == 0 {
                        let written = [&x_n, &x_h, &x_w].map(|v| v.iter().any(|v| !v.is_nan()));
                        assert_eq!(written, [false; 3], "token {t} of {n}: x_n, x_h, x_w");
                        assert!(x_b.iter().all(|&b| b == u32::MAX), "token {t} of {n}: x_b");
                        continue;
                    }
                    let row = &x[t * n..(t + 1) * n];
                    let rms = (row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64
                        + f64::from(eps))
                    .sqrt();
                    let most = row.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs())) * 1.5 / rms;
                    for i in 0..n {
                        let want = f64::from(row[i]) / rms * f64::from(g[i]);
                        let got = f64::from(x_n[t * n + i]);
                        assert!((got - want).abs() <= 2e-6 * most.max(1.0), "token {t}, value {i}: {got} {want}");
                    }
                    for q in 0..quads {
                        let from = (q % runs) * 8 + q / runs;
                        let (w, v) = (&x_w[(t * quads + q) * 4..][..4], &x_n[(t * quads + from) * 4..][..4]);
                        assert_eq!(
                            w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "token {t}, run {q}"
                        );
                    }
                    let away = t != 1;
                    for i in 0..n {
                        let (h, v) = (x_h[t * n + i], x_n[t * n + i]);
                        match away {
                            true => assert_eq!(h.to_bits(), v.to_bits(), "token {t}, value {i}"),
                            false => assert!(h.is_nan(), "token {t}, value {i}: {h}"),
                        }
                        // The BF16 nearest the value, a tie to the even, of a token away; none of the others.
                        let (b, bits) = (x_b[(t * n + i) / 2] >> (16 * (i % 2)) & 0xffff, v.to_bits());
                        let want = match away {
                            true => (bits + 0x7fff + (bits >> 16 & 1)) >> 16,
                            false => 0xffff,
                        };
                        assert_eq!(b, want, "token {t}, value {i}: x_b");
                    }
                }
            }
        }
    }
}
