//! The vision tower's kernels, of all the rows of a picture at once, a row of `n` floats each: the class's and the
//! patches' rows with their positions, layer norms, q, k and v of the rows as f16 with q and k turned, the attention of
//! each row over all, on the tensor cores, and the sums onto the rows. A block of a row's kernel has row `ctaid.x`, and
//! each thread its values `tid.x + ntid.x j`. The products are kernite-dense's `gemm`.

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

    /// GELU of the error function: `v / 2 (1 + erf(v / sqrt 2))`, the error function of Numerical Recipes' fit of its
    /// complement, as `ik_model::vision::erf` has it.
    fn gelu(v: f32) {
        let (z, t, p, e, half): (f32, f32, f32, f32, f32);
        let neg: pred;
        mul.rn.f32(z, v, 0.707_106_77);
        setp.lt.f32(neg, z, 0.0);
        abs.f32(z, z);
        fma.rn.f32(t, z, 0.5, 1.0);
        rcp.rn.f32(t, t);
        mov.f32(p, 0.170_872_77);
        for c in [-0.822_152_23f32, 1.488_515_9, -1.135_204, 0.278_868_07, -0.186_288_06, 0.096_784_18, 0.374_091_96] {
            fma.rn.f32(p, p, t, c);
        }
        fma.rn.f32(p, p, t, 1.000_023_7);
        fma.rn.f32(p, p, t, -1.265_512_2);
        mul.rn.f32(e, z, z);
        sub.rn.f32(p, p, e);
        mul.rn.f32(p, p, 1.442_695);
        ex2.approx.f32(e, p);
        mul.rn.f32(e, e, t);
        // erf(|z|) = 1 - erfc, and erf(-z) = -erf(z): 1 + erf(z) = 2 - erfc or erfc.
        mov.f32(p, 2.0);
        sub.rn.f32(p, p, e);
        if neg {
            mov.f32(p, e);
        }
        mul.rn.f32(half, v, 0.5);
        mul.rn.f32(v, half, p);
    }

    /// The rows of a picture's tower before its layer norm, `x` `[rows][n]`: row 0 the class's, `class`, and each other
    /// a patch's product, which `x` has, plus its position's: of the learned positions `pos` `[places][n]`, the sum of
    /// the four rows of the row's `taps` `[rows][4]` times its `weights` `[rows][4]`, the bilinear resample of the grid
    /// at the patch's place, which the host works out.
    pub extern "ptx-kernel" fn positions(
        x: *mut f32,
        pos: *const f32,
        class: *const f32,
        taps: *const u32,
        weights: *const f32,
        n: u32,
        rows: u32,
        places: u32,
    ) {
        let (t, s, row, base, i, e, total): (u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        let v: f32;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, row, n);
        setp.ne.u32(past, row, 0);
        if past {
            bra(patch);
        }
        mov.u32(i, t);
        label(class_values);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        mad.wide.u32(at, i, 4, class);
        ld.global.nc.f32(v, [at]);
        add.u32(e, base, i);
        mad.wide.u32(at, e, 4, x);
        st.global.f32([at], v);
        add.u32(i, i, s);
        bra(class_values);
        label(patch);
        let tap: [u32; 4];
        let weight: [f32; 4];
        mad.wide.u32(at, row, 16, taps);
        ld.global.nc.v4.u32((tap[0], tap[1], tap[2], tap[3]), [at]);
        mad.wide.u32(at, row, 16, weights);
        ld.global.nc.v4.f32((weight[0], weight[1], weight[2], weight[3]), [at]);
        for j in 0..4 {
            setp.ge.u32(past, tap[j], places);
            if past {
                ret();
            }
        }
        mul.lo.u32(total, places, n);
        mov.u32(i, t);
        label(values);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let sum: f32;
        add.u32(e, base, i);
        mad.wide.u32(at, e, 4, x);
        ld.global.f32(sum, [at]);
        for j in 0..4 {
            let (w, place): (f32, u32);
            mad.lo.u32(place, tap[j], n, i);
            setp.lt.u32(inside, place, total);
            mov.f32(w, 0.0);
            let at_p: u64;
            mad.wide.u32(at_p, place, 4, pos);
            if inside {
                ld.global.nc.f32(w, [at_p]);
            }
            fma.rn.f32(sum, w, weight[j], sum);
        }
        st.global.f32([at], sum);
        add.u32(i, i, s);
        bra(values);
    }

    /// `y = (x - mean) / sqrt(var + eps) w + b` of row `ctaid.x` of `rows` of `n` floats of `x`, into `y`, by a block
    /// of whole warps, 1024 threads at most and a quarter of `n` at least: each thread has 4 values, `ntid.x` apart.
    pub extern "ptx-kernel" fn layer_norm(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: u32,
        rows: u32,
        eps: f32,
    ) {
        let sums: shared<[f32; 2048]>;
        let (t, s, row, base, e, j, mine): (u32, u32, u32, u32, u32, u32, u32);
        let (sum, v, f, mean, r): (f32, f32, f32, f32, f32);
        let at: u64;
        let (past, has): (pred, pred);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, row, n);
        cvt.rn.f32.u32(f, n);
        let vs: [f32; 4];
        mov.f32(sum, 0.0);
        for u in 0..4 {
            mad.lo.u32(j, s, u as u32, t);
            setp.lt.u32(has, j, n);
            add.u32(e, base, j);
            mad.wide.u32(at, e, 4, x);
            mov.f32(vs[u], 0.0);
            if has {
                ld.global.nc.f32(vs[u], [at]);
            }
            add.rn.f32(sum, sum, vs[u]);
        }
        // The mean, then the mean square of the differences from it, each summed over the block: each thread's sum in
        // a word of its own, and the first lane's of each warp, 32 at most, added.
        for pass in 0..2 {
            if pass == 1 {
                mov.f32(sum, 0.0);
                for u in 0..4 {
                    mad.lo.u32(j, s, u as u32, t);
                    setp.lt.u32(has, j, n);
                    sub.rn.f32(v, vs[u], mean);
                    if has {
                        fma.rn.f32(sum, v, v, sum);
                    }
                }
            }
            warp_sum(sum);
            mov.u32(mine, sums);
            setp.ge.u32(past, t, 1024);
            if pass == 0 {
                if past {
                    bra(stored_mean);
                }
                mad.lo.u32(mine, t, 4, mine);
                st.shared.f32([mine], sum);
                label(stored_mean);
            } else {
                if past {
                    bra(stored_var);
                }
                mad.lo.u32(mine, t, 4, mine);
                st.shared.f32([mine + 4096], sum);
                label(stored_var);
            }
            bar.sync(0);
            mov.u32(mine, sums);
            mov.f32(sum, 0.0);
            for k in 0..32 {
                let hk: pred;
                setp.lt.u32(hk, 32 * k as u32, s);
                if hk {
                    ld.shared.f32(v, [mine + (4096 * pass + 128 * k) as u32]);
                    add.rn.f32(sum, sum, v);
                }
            }
            if pass == 0 {
                div.rn.f32(mean, sum, f);
            }
        }
        div.rn.f32(r, sum, f);
        add.rn.f32(r, r, eps);
        sqrt.rn.f32(r, r);
        rcp.rn.f32(r, r);
        mov.u32(j, t);
        label(writes);
        setp.ge.u32(past, j, n);
        if past {
            ret();
        }
        let (wv, bv): (f32, f32);
        add.u32(e, base, j);
        mad.wide.u32(at, e, 4, x);
        ld.global.nc.f32(v, [at]);
        sub.rn.f32(v, v, mean);
        mul.rn.f32(v, v, r);
        mad.wide.u32(at, j, 4, w);
        ld.global.nc.f32(wv, [at]);
        mad.wide.u32(at, j, 4, b);
        ld.global.nc.f32(bv, [at]);
        fma.rn.f32(v, v, wv, bv);
        mad.wide.u32(at, e, 4, y);
        st.global.f32([at], v);
        add.u32(j, j, s);
        bra(writes);
    }

    /// q, k and v of row `ctaid.x` of `rows`, of its products `y` `[rows][3 n]` plus their biases `b` `[3 n]`, `n` of
    /// `2 pairs` floats: q and k of heads of 64, each pair `2 j` and `2 j + 1` of a head turned by the cosine and sine
    /// of the row's `cs` `[rows][32]` of pair `j`, which the host works out. q and k go to `q` and `k` `[rows][n]`,
    /// f16, and v to `vt` `[n][2 keys]`, f16, value `d` of the row at `vt[d][first + row]`: the rows are of a run of
    /// the picture's from row `first`.
    pub extern "ptx-kernel" fn turned(
        y: *const f32,
        b: *const f32,
        cs: *const f32,
        q: *mut u16,
        k: *mut u16,
        vt: *mut u16,
        pairs: u32,
        rows: u32,
        keys: u32,
        first: u32,
    ) {
        let (t, s, row, n, i, e, total, col): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        shl.b32(n, pairs, 1);
        // A row of `vt` holds `2 keys` values, one of each row.
        let keys2: u32;
        shl.b32(keys2, keys, 1);
        add.u32(col, first, row);
        setp.ge.u32(past, col, keys2);
        if past {
            ret();
        }
        mul.lo.u32(total, rows, 32);
        mov.u32(i, t);
        label(each_pair);
        setp.ge.u32(past, i, pairs);
        if past {
            bra(values);
        }
        // The pair's cosine and sine.
        let (jj, c, sn): (u32, f32, f32);
        rem.u32(jj, i, 32);
        setp.ge.u32(past, jj, 32);
        if past {
            ret();
        }
        mad.lo.u32(e, row, 32, jj);
        setp.lt.u32(inside, e, total);
        mov.f32(c, 1.0);
        mov.f32(sn, 0.0);
        mad.wide.u32(at, e, 8, cs);
        if inside {
            ld.global.nc.v2.f32((c, sn), [at]);
        }
        for part in 0..2 {
            let (lo, hi, blo, bhi, tlo, thi): (f32, f32, f32, f32, f32, f32);
            let (h0, h1): (f16, f16);
            let (col, el): (u32, u32);
            mad.lo.u32(col, n, part as u32, i);
            add.u32(col, col, i);
            mul.lo.u32(e, row, 3);
            mad.lo.u32(e, e, n, col);
            mad.wide.u32(at, e, 4, y);
            ld.global.nc.v2.f32((lo, hi), [at]);
            mad.wide.u32(at, col, 4, b);
            ld.global.nc.v2.f32((blo, bhi), [at]);
            add.rn.f32(lo, lo, blo);
            add.rn.f32(hi, hi, bhi);
            mul.rn.f32(tlo, lo, c);
            mul.rn.f32(thi, hi, sn);
            sub.rn.f32(tlo, tlo, thi);
            mul.rn.f32(thi, hi, c);
            fma.rn.f32(thi, lo, sn, thi);
            cvt.rn.f16.f32(h0, tlo);
            cvt.rn.f16.f32(h1, thi);
            mad.lo.u32(el, row, pairs, i);
            if part == 0 {
                mad.wide.u32(at, el, 4, q);
            } else {
                mad.wide.u32(at, el, 4, k);
            }
            st.global.v2.b16([at], (h0, h1));
        }
        add.u32(i, i, s);
        bra(each_pair);
        // The row's values of v, each at its place in its row of `vt`.
        label(values);
        mov.u32(i, t);
        label(each_value);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (v, bv): (f32, f32);
        let h: f16;
        mul.lo.u32(e, row, 3);
        add.u32(e, e, 2);
        mad.lo.u32(e, e, n, i);
        mad.wide.u32(at, e, 4, y);
        ld.global.nc.f32(v, [at]);
        shl.b32(e, n, 1);
        add.u32(e, e, i);
        mad.wide.u32(at, e, 4, b);
        ld.global.nc.f32(bv, [at]);
        add.rn.f32(v, v, bv);
        cvt.rn.f16.f32(h, v);
        mad.lo.u32(e, i, keys2, col);
        mad.wide.u32(at, e, 2, vt);
        st.global.b16([at], h);
        add.u32(i, i, s);
        bra(each_value);
    }

    /// The attention of each of `rows` rows over all, of head `ctaid.x` of 64 values, by the softmax of each key's
    /// score as it comes, of tiles of 16 queries by 16 keys: `q` and `k` `[rows][2 pairs]`, f16, and `vt` `[2 pairs][2
    /// keys]`, f16, as `turned` writes them, `2 keys` a multiple of 16 at least `rows` and its values past them 0. A
    /// block is a warp, `[4][8]`, lane `tid.x + 4 tid.y`, whose queries are rows `8 ctaid.y + tid.y` and `8 nctaid.y`
    /// after, as `mma`'s rows: the scores are `Q K^T` of each 16 keys, times `scale`, and the output `P V`, of 8 tiles
    /// of 8 values, into `out` `[rows][8][heads][8]`, f32: value `8 j + r` of head `h` at `8 heads j + 8 h + r`, so
    /// that each thread writes values of its own, a grid apart, as kernite proves; the product after it takes its
    /// columns so.
    pub extern "ptx-kernel" fn attend(
        q: *const u16,
        k: *const u16,
        vt: *const u16,
        out: *mut f32,
        pairs: u32,
        rows: u32,
        keys: u32,
        scale: f32,
    ) {
        let (c, g, h, y, ny, e, total, heads, kb, key, n): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(h, ctaid.x);
        mov.u32(y, ctaid.y);
        mov.u32(ny, nctaid.y);
        mul.lo.u32(heads, h, 32);
        setp.ge.u32(past, heads, pairs);
        if past {
            ret();
        }
        shl.b32(n, pairs, 1);
        let qt: [u32; 2];
        shl.b32(qt[0], y, 3);
        add.u32(qt[0], qt[0], g);
        shl.b32(qt[1], ny, 3);
        add.u32(qt[1], qt[1], qt[0]);
        // The queries, as the first operands of the scores' products: of 4 runs of 16 values, rows g and g + 8, values
        // 2c and 2c + 1, and 8 after.
        let a: [f16x2; 16];
        mul.lo.u32(total, rows, pairs);
        for ks in 0..4 {
            for half in 0..2 {
                for w in 0..2 {
                    let pair: [b16; 2];
                    mov.b16(pair[0], 0);
                    mov.b16(pair[1], 0);
                    mad.lo.u32(e, qt[w], pairs, c);
                    mad.lo.u32(e, h, 32, e);
                    add.u32(e, e, (8 * ks + 4 * half) as u32);
                    setp.lt.u32(inside, e, total);
                    mad.wide.u32(at, e, 4, q);
                    if inside {
                        ld.global.nc.v2.b16((pair[0], pair[1]), [at]);
                    }
                    mov.b32(a[4 * ks + 2 * half + w], (pair[0], pair[1]));
                }
            }
        }
        // The softmax of each row: its most score, times log2 e, and the lane's part of its sum; and the output's
        // tiles, `o[4 j + 2 w + p]` of row g + 8w and value `8 j + 2c + p`.
        let (m, l): ([f32; 2], [f32; 2]);
        let o: [f32; 32];
        for w in 0..2 {
            mov.f32(m[w], -1.0e30);
            mov.f32(l[w], 0.0);
        }
        for i in 0..32 {
            mov.f32(o[i], 0.0);
        }
        let (fscale, frows): (f32, f32);
        mul.rn.f32(fscale, scale, 1.442_695);
        cvt.rn.f32.u32(frows, rows);
        let (vtotal, kw): (u32, u32);
        mul.lo.u32(vtotal, n, keys);
        mov.u32(kb, 0);
        // The word of the block's first keys in each row of `vt`, `kb / 2`, the same in each lane.
        mov.u32(kw, 0);
        label(each_block);
        setp.ge.u32(past, kb, rows);
        if past {
            bra(blocks_done);
        }
        setp.ge.u32(past, kw, keys);
        if past {
            bra(blocks_done);
        }
        // The scores of the 16 keys from `kb`: `s[4 nt + 2 w + p]` of row g + 8w and key `kb + 8 nt + 2c + p`.
        let s: [f32; 8];
        for i in 0..8 {
            mov.f32(s[i], 0.0);
        }
        for nt in 0..2 {
            add.u32(key, kb, (8 * nt) as u32);
            add.u32(key, key, g);
            for ks in 0..4 {
                let bk: [f16x2; 2];
                for half in 0..2 {
                    let pair: [b16; 2];
                    mov.b16(pair[0], 0);
                    mov.b16(pair[1], 0);
                    mad.lo.u32(e, key, pairs, c);
                    mad.lo.u32(e, h, 32, e);
                    add.u32(e, e, (8 * ks + 4 * half) as u32);
                    setp.lt.u32(inside, e, total);
                    mad.wide.u32(at, e, 4, k);
                    if inside {
                        ld.global.nc.v2.b16((pair[0], pair[1]), [at]);
                    }
                    mov.b32(bk[half], (pair[0], pair[1]));
                }
                mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                    (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                    (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                    (bk[0], bk[1]),
                    (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                );
            }
        }
        // Each score scaled, or -inf of a key past the rows.
        for nt in 0..2 {
            for p in 0..2 {
                let (ki, kf): (u32, f32);
                let keep: pred;
                add.u32(ki, kb, (8 * nt + p) as u32);
                mad.lo.u32(ki, c, 2, ki);
                cvt.rn.f32.u32(kf, ki);
                setp.lt.f32(keep, kf, frows);
                for w in 0..2 {
                    let x = 4 * nt + 2 * w + p;
                    mul.rn.f32(s[x], s[x], fscale);
                    selp.f32(s[x], s[x], f32::NEG_INFINITY, keep);
                }
            }
        }
        // The rows' most scores, the factors of what they had, and the exps.
        for w in 0..2 {
            let (t, most, alpha): (f32, f32, f32);
            max.f32(most, s[2 * w], s[2 * w + 1]);
            max.f32(most, most, s[4 + 2 * w]);
            max.f32(most, most, s[4 + 2 * w + 1]);
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, most, half, 31, 0xffffffff);
                max.f32(most, most, t);
            }
            max.f32(most, most, m[w]);
            sub.rn.f32(t, m[w], most);
            ex2.approx.f32(alpha, t);
            mov.f32(m[w], most);
            mul.rn.f32(l[w], l[w], alpha);
            for nt in 0..2 {
                for p in 0..2 {
                    let x = 4 * nt + 2 * w + p;
                    sub.rn.f32(t, s[x], most);
                    ex2.approx.f32(s[x], t);
                    add.rn.f32(l[w], l[w], s[x]);
                }
            }
            for j in 0..8 {
                for p in 0..2 {
                    mul.rn.f32(o[4 * j + 2 * w + p], o[4 * j + 2 * w + p], alpha);
                }
            }
        }
        // P, as the first operands of the output's products: rows g and g + 8, keys 2c and 2c + 1, and 8 after.
        let pa: [f16x2; 4];
        for nt in 0..2 {
            for w in 0..2 {
                cvt.rn.f16x2.f32(pa[2 * nt + w], s[4 * nt + 2 * w + 1], s[4 * nt + 2 * w]);
            }
        }
        // V, as the second: of each 8 values, value g of keys 2c and 2c + 1, and 8 after, a word of `vt` each.
        let kc: u32;
        add.u32(kc, kw, c);
        for j in 0..8 {
            let vb: [f16x2; 2];
            for half in 0..2 {
                let pair: [b16; 2];
                let dim: u32;
                mov.b16(pair[0], 0);
                mov.b16(pair[1], 0);
                mad.lo.u32(dim, h, 64, g);
                add.u32(dim, dim, (8 * j) as u32);
                mad.lo.u32(e, dim, keys, kc);
                add.u32(e, e, (4 * half) as u32);
                setp.lt.u32(inside, e, vtotal);
                mad.wide.u32(at, e, 4, vt);
                if inside {
                    ld.global.nc.v2.b16((pair[0], pair[1]), [at]);
                }
                mov.b32(vb[half], (pair[0], pair[1]));
            }
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                (o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]),
                (pa[0], pa[1], pa[2], pa[3]),
                (vb[0], vb[1]),
                (o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]),
            );
        }
        add.u32(kb, kb, 16);
        add.u32(kw, kw, 8);
        bra(each_block);
        label(blocks_done);
        // Each row's sum, and its outputs over it, `ov[16 w + 2 j + p]` of row `qt[w]` and value `8 j + 2 c + p`.
        let ov: [f32; 32];
        for w in 0..2 {
            let t: f32;
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[w], half, 31, 0xffffffff);
                add.rn.f32(l[w], l[w], t);
            }
            rcp.rn.f32(l[w], l[w]);
            for j in 0..8 {
                for p in 0..2 {
                    mul.rn.f32(ov[16 * w + 2 * j + p], o[4 * j + 2 * w + p], l[w]);
                }
            }
        }
        // Row `ctaid.y ntid.y + tid.y`, a grid of rows on, and pair `ctaid.x ntid.x + tid.x`, a grid of pairs on, as
        // `qt` and `4 (heads j + h) + c` are of a block of `[4][8]`.
        let (col, first, wx, wy, nr, mr, tok, size): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(size, ntid.x);
        mad.lo.u32(first, h, size, c);
        mov.u32(e, nctaid.x);
        mul.lo.u32(wx, size, e);
        mov.u32(size, ntid.y);
        mad.lo.u32(tok, y, size, g);
        mul.lo.u32(wy, size, ny);
        mov.u32(nr, 0);
        label(each_row);
        setp.ge.u32(past, nr, 2);
        if past {
            ret();
        }
        setp.ge.u32(past, tok, rows);
        if past {
            ret();
        }
        mov.u32(col, first);
        mov.u32(mr, 0);
        label(each_pair);
        setp.ge.u32(past, mr, 8);
        if past {
            bra(pairs_stored);
        }
        setp.ge.u32(past, col, pairs);
        if past {
            bra(pairs_stored);
        }
        mad.lo.u32(e, tok, pairs, col);
        mad.wide.u32(at, e, 8, out);
        st.global.v2.f32([at], (ov[0], ov[1]));
        for i in 0..14 {
            mov.f32(ov[i], ov[i + 2]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_pair);
        label(pairs_stored);
        for i in 0..16 {
            mov.f32(ov[i], ov[i + 16]);
        }
        add.u32(tok, tok, wy);
        add.u32(nr, nr, 1);
        bra(each_row);
    }

    /// `x += s (y + b)` of row `ctaid.x` of `rows` of `n` floats of `x` and `y`, of `n` of `b` and `s`: the output of
    /// an attention or MLP, plus its bias, times its layer scale, onto the rows.
    pub extern "ptx-kernel" fn scaled_add(x: *mut f32, y: *const f32, b: *const f32, s: *const f32, n: u32, rows: u32) {
        let (t, st, row, base, i, e): (u32, u32, u32, u32, u32, u32);
        let (xv, yv, bv, sv): (f32, f32, f32, f32);
        let (at, at_y, at_b, at_s): (u64, u64, u64, u64);
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(st, ntid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, row, n);
        mov.u32(i, t);
        label(values);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 4, x);
        mad.wide.u32(at_y, e, 4, y);
        mad.wide.u32(at_b, i, 4, b);
        mad.wide.u32(at_s, i, 4, s);
        ld.global.f32(xv, [at]);
        ld.global.nc.f32(yv, [at_y]);
        ld.global.nc.f32(bv, [at_b]);
        ld.global.nc.f32(sv, [at_s]);
        add.rn.f32(yv, yv, bv);
        fma.rn.f32(xv, sv, yv, xv);
        st.global.f32([at], xv);
        add.u32(i, i, st);
        bra(values);
    }

    /// `y = gelu(y + b)` of row `ctaid.x` of `rows` of `n` floats of `y`, of `n` of `b`.
    pub extern "ptx-kernel" fn gelu_add(y: *mut f32, b: *const f32, n: u32, rows: u32) {
        let (t, s, row, base, i, e): (u32, u32, u32, u32, u32, u32);
        let (v, bv): (f32, f32);
        let (at, at_b): (u64, u64);
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(row, ctaid.x);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, row, n);
        mov.u32(i, t);
        label(values);
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 4, y);
        mad.wide.u32(at_b, i, 4, b);
        ld.global.f32(v, [at]);
        ld.global.nc.f32(bv, [at_b]);
        add.rn.f32(v, v, bv);
        gelu(v);
        st.global.f32([at], v);
        add.u32(i, i, s);
        bra(values);
    }

    /// Row `first + ctaid.x` of `rows` of `quads` runs of 4 floats of `x` into `y`, a run a thread, `tid.x` and every
    /// `ntid.x` after: of a token whose id is a picture's, whose row stands in for the embedding normed, as it is; and
    /// of a step's embeddings, which the GPU reads over the bus. A block of 576 reads a row of 2304 floats in one round,
    /// where one of 256 threads that read a float each read it in 9.
    pub extern "ptx-kernel" fn raw_rows(x: *const f32, y: *mut f32, quads: u32, first: u32, rows: u32) {
        let (t, s, row, base, i, e): (u32, u32, u32, u32, u32, u32);
        let v: [f32; 4];
        let at: u64;
        let past: pred;
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        mov.u32(row, ctaid.x);
        add.u32(row, row, first);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mul.lo.u32(base, row, quads);
        mov.u32(i, t);
        label(values);
        setp.ge.u32(past, i, quads);
        if past {
            ret();
        }
        add.u32(e, base, i);
        mad.wide.u32(at, e, 16, x);
        ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
        mad.wide.u32(at, e, 16, y);
        st.global.v4.f32([at], (v[0], v[1], v[2], v[3]));
        add.u32(i, i, s);
        bra(values);
    }
}
