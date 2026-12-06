//! A prompt's tokens at once, on the tensor cores: the dense products, `mma` of BF16 with f32 sums, and the attention,
//! of f16, which Ampere and `sm_120` both have.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[t][r]`, row `r` of `w` times `x[t]`, for `r < rows = 4 quads` and `t < tokens`: `w` BF16 `[rows][2 words]`
    /// as words of two values, `x` f32 `[tokens][2 words]`, `rows` a multiple of 16 and `words` of 8.
    ///
    /// A block is a warp, `[4][8]`, so that lane `tid.x + 4 tid.y` has the parts of the tiles that `mma` gives it. It
    /// has 4 tiles of 16 rows, `ctaid.x + m nctaid.x`, of 4 tiles of 8 tokens, `ctaid.y + n nctaid.y`: each run of 16
    /// values of a row, it loads each tile's part once, for 16 products. Then the lanes trade the tiles' parts by
    /// shuffles until each has 4 rows of a token of each, quad `ctaid.x * ntid.x + tid.x` of token `ctaid.y * ntid.y +
    /// tid.y` of the first, and the others a grid's width on, which it writes.
    pub extern "ptx-kernel" fn gemm(w: *const u32, x: *const f32, y: *mut f32, quads: u32, words: u32, tokens: u32) {
        let (c, g, q, e, row, t, total, rows, nbx, nby): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (tile, past, inside): (u32, pred, pred);
        let at: u64;
        shl.b32(rows, quads, 2);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(nbx, nctaid.x);
        mov.u32(nby, nctaid.y);
        let acc: [f32; 64];
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        mov.u32(q, 0);
        label(top);
        setp.ge.u32(past, q, words);
        if past {
            bra(done);
        }
        let a: [bf16x2; 16];
        let b: [bf16x2; 8];
        // Of tile m's rows g and g + 8, and their values 2c and 2c + 1 and 8 after, of the 16 at word q.
        mul.lo.u32(total, rows, words);
        for m in 0..4 {
            mov.u32(tile, ctaid.x);
            mad.lo.u32(tile, nbx, m as u32, tile);
            for h in 0..2 {
                mad.lo.u32(row, tile, 16, g);
                add.u32(row, row, 8 * h as u32);
                for s in 0..2 {
                    cvt.rn.bf16x2.f32(a[4 * m + 2 * s + h], 0.0, 0.0);
                    add.u32(e, q, c);
                    add.u32(e, e, 4 * s as u32);
                    mad.lo.u32(e, row, words, e);
                    setp.lt.u32(inside, e, total);
                    mad.wide.u32(at, e, 4, w);
                    if inside {
                        ld.global.nc.b32(a[4 * m + 2 * s + h], [at]);
                    }
                }
            }
        }
        // Of tile n's token g.
        mul.lo.u32(total, tokens, words);
        for n in 0..4 {
            mov.u32(tile, ctaid.y);
            mad.lo.u32(tile, nby, n as u32, tile);
            mad.lo.u32(t, tile, 8, g);
            for s in 0..2 {
                let (lo, hi): (f32, f32);
                mov.f32(lo, 0.0);
                mov.f32(hi, 0.0);
                add.u32(e, q, c);
                add.u32(e, e, 4 * s as u32);
                mad.lo.u32(e, t, words, e);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 8, x);
                if inside {
                    ld.global.nc.v2.f32((lo, hi), [at]);
                }
                cvt.rn.bf16x2.f32(b[2 * n + s], hi, lo);
            }
        }
        for n in 0..4 {
            for m in 0..4 {
                let k = 16 * n + 4 * m;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                    (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                    (a[4 * m], a[4 * m + 1], a[4 * m + 2], a[4 * m + 3]),
                    (b[2 * n], b[2 * n + 1]),
                    (acc[k], acc[k + 1], acc[k + 2], acc[k + 3]),
                );
            }
        }
        add.u32(q, q, 8);
        bra(top);
        label(done);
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

    /// The attention of a batch of `tokens` at positions `pos` on, of query head `3 ctaid.x + j` of kv head `ctaid.x`, by
    /// the softmax of each key's score as it comes, of tiles of 16 queries by 16 keys. A block is a warp, `[4][8]`, lane
    /// `tid.x + 4 tid.y`, whose 16 queries are tokens `8 ctaid.y + i` and `8 (ctaid.y + nctaid.y) + i`, `i < 8`, as the
    /// rows of `mma`'s tiles have them: the scores are `Q K^T` of each 16 keys, and the output `V^T P^T`, of 8 tiles of
    /// 16 dimensions, so that P is the second's operand as the first leaves it.
    ///
    /// `q` `[tokens][24][128]` are the queries, `r` `[tokens][24][16]` their relative states, and `qp` `[tokens][4
    /// qstride]` has the sinks at `sinks` and the gates at `4 gates` of each token's floats. The caches `k` and `v`
    /// `[cap][8][128]` are f16, the row of position `p` `cap - 1 - p % cap`, which hold the batch's keys and those
    /// before. A block reads the keys back from that of its last token, `P = pos + 8 (ctaid.y + nctaid.y) + 7`, to its
    /// first token's window or to position 0, `cap` at most, from P's row to the cache's end and then from its start: the
    /// cache holds them, `window + 8 nctaid.y + 7` or `P + 1`. `window` is a sliding window's, or `cap` for one of all
    /// positions. A key at distance `d` from a query, 0 to `window - 1`, scores `scale q . k - sink`, plus `r . proj[pad
    /// + d]`, `proj` the BF16 profiles `[pad + extent][16]` as words, the first `pad` rows 0, `16 nctaid.y` at least,
    /// and 0 past them; the others none, as the keys of the positions after the batch's that a block reads. A term of
    /// score 0 joins each softmax, and the output, times the sigmoid of its gate, goes to `out` `[tokens][3072]`,
    /// dimension `16 m + i` of the head at `1024 j + 128 m + 16 ctaid.x + i`, as `reduce` writes it. Rows past the keys
    /// written may be read, so the caches are zeros before.
    pub extern "ptx-kernel" fn flash(
        q: *const f32,
        r: *const f32,
        qp: *const f32,
        k: *const u16,
        v: *const u16,
        proj: *const u32,
        out: *mut f32,
        tokens: u32,
        pos: u32,
        cap: u32,
        window: u32,
        extent: u32,
        pad: u32,
        qstride: u32,
        sinks: u32,
        gates: u32,
        j: u32,
        scale: f32,
    ) {
        let (c, g, h, kvh, y, ny, e, total, tmax): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(kvh, ctaid.x);
        mov.u32(y, ctaid.y);
        mov.u32(ny, nctaid.y);
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 3);
        if past {
            ret();
        }
        mad.lo.u32(h, kvh, 3, j);
        // The queries of rows g and g + 8, `qt[0]` and `qt[1]`, and how far each is before the block's last token.
        let qt: [u32; 2];
        let off: [f32; 2];
        shl.b32(qt[0], y, 3);
        add.u32(qt[0], qt[0], g);
        add.u32(qt[1], y, ny);
        shl.b32(qt[1], qt[1], 3);
        add.u32(qt[1], qt[1], g);
        add.u32(tmax, y, ny);
        shl.b32(tmax, tmax, 3);
        add.u32(tmax, tmax, 7);
        setp.gt.u32(past, tmax, pad);
        if past {
            ret();
        }
        // A key's row of `proj` is its distance from the block's last token, plus the query's token, plus `pk`.
        let pk: u32;
        sub.u32(pk, pad, tmax);
        for w in 0..2 {
            let d: s32;
            sub.s32(d, tmax, qt[w]);
            cvt.rn.f32.s32(off[w], d);
        }
        // The queries, as the first operands of the scores' products: of 8 runs of 16 dimensions, rows g and g + 8,
        // dimensions 2c and 2c + 1, and 8 after.
        let a: [f16x2; 32];
        mul.lo.u32(total, tokens, 1536);
        for s in 0..8 {
            for w in 0..2 {
                for half in 0..2 {
                    let (lo, hi): (f32, f32);
                    mov.f32(lo, 0.0);
                    mov.f32(hi, 0.0);
                    mad.lo.u32(e, qt[w], 24, h);
                    mul.lo.u32(e, e, 64);
                    add.u32(e, e, c);
                    add.u32(e, e, (8 * s + 4 * half) as u32);
                    setp.lt.u32(inside, e, total);
                    mad.wide.u32(at, e, 8, q);
                    if inside {
                        ld.global.nc.v2.f32((lo, hi), [at]);
                    }
                    cvt.rn.f16x2.f32(a[4 * s + 2 * half + w], hi, lo);
                }
            }
        }
        // The relative states and the sinks of the two queries.
        let rel: [f32; 32];
        let sink: [f32; 2];
        mul.lo.u32(total, tokens, 96);
        for w in 0..2 {
            for j in 0..4 {
                for i in 0..4 {
                    mov.f32(rel[16 * w + 4 * j + i], 0.0);
                }
                mad.lo.u32(e, qt[w], 24, h);
                mad.lo.u32(e, e, 4, j as u32);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 16, r);
                if inside {
                    ld.global.nc.v4.f32(
                        (
                            rel[16 * w + 4 * j],
                            rel[16 * w + 4 * j + 1],
                            rel[16 * w + 4 * j + 2],
                            rel[16 * w + 4 * j + 3],
                        ),
                        [at],
                    );
                }
            }
        }
        mul.lo.u32(total, tokens, qstride);
        shl.b32(total, total, 2);
        for w in 0..2 {
            mov.f32(sink[w], 0.0);
            shl.b32(e, qstride, 2);
            mul.lo.u32(e, e, qt[w]);
            add.u32(e, e, sinks);
            add.u32(e, e, h);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 4, qp);
            if inside {
                ld.global.nc.f32(sink[w], [at]);
            }
        }
        // The softmax of each row: its most score and the lane's part of its sum; and the output's tiles, `o[8 m + 4
        // n + i]` of dimensions `16 m + g` and `+ 8` and queries `2c` and `2c + 1` of rows `8 n` on.
        let (m, l): ([f32; 2], [f32; 2]);
        let o: [f32; 64];
        for w in 0..2 {
            mov.f32(m[w], -1.0e30);
            mov.f32(l[w], 0.0);
        }
        for i in 0..64 {
            mov.f32(o[i], 0.0);
        }
        // P's row, `t - 1 - P` for the least multiple `t` of `cap` past P: key `i` back from P is at row `row0 + i`, less
        // `cap` past the cache's end. The keys go back to the first query's window, `pos + 8 ctaid.y + 1 - window`, or
        // to position 0, `cap` at most: `ft` of them, as a float.
        let (row0, newest, kb, key, ce, cv, lap, wide, known): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        let (ft, fo, fw): (f32, f32, f32);
        add.u32(newest, pos, tmax);
        mov.u32(lap, cap);
        label(lapping);
        setp.gt.u32(past, lap, newest);
        if past {
            bra(lapped);
        }
        add.u32(lap, lap, cap);
        bra(lapping);
        label(lapped);
        setp.le.u32(past, lap, newest);
        if past {
            ret();
        }
        add.u32(e, newest, cap);
        setp.gt.u32(past, lap, e);
        if past {
            ret();
        }
        sub.u32(row0, lap, newest);
        sub.u32(row0, row0, 1);
        shl.b32(e, y, 3);
        add.u32(e, e, pos);
        cvt.rn.f32.u32(fo, e);
        add.rn.f32(fo, fo, 1.0);
        cvt.rn.f32.u32(fw, window);
        sub.rn.f32(fo, fo, fw);
        max.f32(fo, fo, 0.0);
        cvt.rn.f32.u32(ft, newest);
        sub.rn.f32(ft, ft, fo);
        add.rn.f32(ft, ft, 1.0);
        cvt.rn.f32.u32(fw, cap);
        min.f32(ft, ft, fw);
        mul.lo.u32(ce, cap, 512);
        shl.b32(cv, ce, 1);
        // The keys of the first query's window, `8 nctaid.y + 7 + window`, and of the positions to P's.
        shl.b32(wide, ny, 3);
        add.u32(wide, wide, 7);
        add.u32(wide, wide, window);
        add.u32(known, newest, 1);
        // Two runs of rows: from P's to the cache's end, `ca` of them, keys 0 on; then from its start to P's, keys `ca`
        // on. A run's keys past it are -inf.
        let (ca, fca): (u32, f32);
        sub.u32(ca, cap, row0);
        cvt.rn.f32.u32(fca, ca);
        for run in 0..2 {
            let (rows, first, fend): (u32, u32, f32);
            if run == 0 {
                mov.u32(rows, ca);
                min.f32(fend, ft, fca);
            } else {
                mov.u32(rows, row0);
                mov.f32(fend, ft);
            }
            mov.u32(kb, 0);
            label(each_block);
            setp.ge.u32(past, kb, rows);
            if past {
                bra(run_done);
            }
            if run == 0 {
                mov.u32(first, kb);
            } else {
                add.u32(first, kb, ca);
            }
            setp.ge.u32(past, first, wide);
            if past {
                bra(run_done);
            }
            setp.ge.u32(past, first, known);
            if past {
                bra(run_done);
            }
            // The scores of the 16 keys from `kb`: `s[4 nt + 2 w + p]` of row g + 8w and key `kb + 8 nt + 2c + p`.
            let s: [f32; 8];
            for i in 0..8 {
                mov.f32(s[i], 0.0);
            }
            for nt in 0..2 {
                let (row, col): (u32, u32);
                add.u32(key, kb, (8 * nt) as u32);
                add.u32(key, key, g);
                if run == 0 {
                    add.u32(row, row0, key);
                } else {
                    mov.u32(row, key);
                }
                for ks in 0..8 {
                    let b: [f16x2; 2];
                    let pair: [b16; 2];
                    for half in 0..2 {
                        cvt.rn.f16x2.f32(b[half], 0.0, 0.0);
                        mad.lo.u32(col, kvh, 64, c);
                        add.u32(col, col, (8 * ks + 4 * half) as u32);
                        mad.lo.u32(e, row, 512, col);
                        setp.lt.u32(inside, e, ce);
                        mad.wide.u32(at, e, 4, k);
                        if inside {
                            ld.global.nc.v2.b16((pair[0], pair[1]), [at]);
                            mov.b32(b[half], (pair[0], pair[1]));
                        }
                    }
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                        (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                        (b[0], b[1]),
                        (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                    );
                }
            }
            // Each score scaled, less the sink, plus the bias, or -inf where the key is past the run, after the query, or
            // out of its window.
            for nt in 0..2 {
                for p in 0..2 {
                    let (ki, kd, d): (u32, f32, f32);
                    add.u32(ki, first, (8 * nt + p) as u32);
                    mad.lo.u32(ki, c, 2, ki);
                    cvt.rn.f32.u32(kd, ki);
                    for w in 0..2 {
                        let x = 4 * nt + 2 * w + p;
                        let (keep, near): (pred, pred);
                        let (di, bias): (s32, f32);
                        mul.rn.f32(s[x], s[x], scale);
                        sub.rn.f32(s[x], s[x], sink[w]);
                        sub.rn.f32(d, kd, off[w]);
                        cvt.rzi.s32.f32(di, d);
                        // The bias of distance d, row `ki + qt + pk` of `proj`.
                        mov.f32(bias, 0.0);
                        let pw: [u32; 8];
                        for i in 0..8 {
                            mov.u32(pw[i], 0);
                        }
                        mul.lo.u32(total, pad, 8);
                        mad.lo.u32(total, extent, 8, total);
                        add.u32(e, ki, qt[w]);
                        add.u32(e, e, pk);
                        shl.b32(e, e, 3);
                        let last: u32;
                        add.u32(last, e, 7);
                        setp.lt.u32(near, last, total);
                        mad.wide.u32(at, e, 4, proj);
                        if near {
                            ld.global.nc.v4.u32((pw[0], pw[1], pw[2], pw[3]), [at]);
                            ld.global.nc.v4.u32((pw[4], pw[5], pw[6], pw[7]), [at + 16]);
                        }
                        for i in 0..8 {
                            let (bits, f): (u32, f32);
                            shl.b32(bits, pw[i], 16);
                            mov.b32(f, bits);
                            fma.rn.f32(bias, f, rel[16 * w + 2 * i], bias);
                            and.b32(bits, pw[i], 0xffff_0000);
                            mov.b32(f, bits);
                            fma.rn.f32(bias, f, rel[16 * w + 2 * i + 1], bias);
                        }
                        add.rn.f32(s[x], s[x], bias);
                        setp.lt.f32(keep, kd, fend);
                        setp.ge.and.s32(keep, di, 0, keep);
                        setp.lt.and.s32(keep, di, window, keep);
                        selp.f32(s[x], s[x], f32::NEG_INFINITY, keep);
                    }
                }
            }
            // The rows' most scores, and the factors of what they had.
            let (alpha, most): ([f32; 2], f32);
            for w in 0..2 {
                let t: f32;
                max.f32(most, s[2 * w], s[2 * w + 1]);
                max.f32(most, most, s[4 + 2 * w]);
                max.f32(most, most, s[4 + 2 * w + 1]);
                for half in [1u32, 2] {
                    shfl.sync.bfly.b32(t, most, half, 31, 0xffffffff);
                    max.f32(most, most, t);
                }
                max.f32(most, most, m[w]);
                sub.rn.f32(t, m[w], most);
                mul.rn.f32(t, t, 1.442_695);
                ex2.approx.f32(alpha[w], t);
                mov.f32(m[w], most);
                mul.rn.f32(l[w], l[w], alpha[w]);
                for nt in 0..2 {
                    for p in 0..2 {
                        let x = 4 * nt + 2 * w + p;
                        sub.rn.f32(t, s[x], most);
                        mul.rn.f32(t, t, 1.442_695);
                        ex2.approx.f32(s[x], t);
                        add.rn.f32(l[w], l[w], s[x]);
                    }
                }
            }
            // Each output tile's columns are queries 2c and 2c + 1 of its rows: their factors are lanes 8c and 8c + 4's.
            let fac: [f32; 4];
            for n in 0..2 {
                for p in 0..2 {
                    let src: u32;
                    mad.lo.u32(src, c, 8, (4 * p) as u32);
                    shfl.sync.idx.b32(fac[2 * n + p], alpha[n], src, 31, 0xffffffff);
                }
            }
            for mt in 0..8 {
                for n in 0..2 {
                    for i in 0..4 {
                        mul.rn.f32(o[8 * mt + 4 * n + i], o[8 * mt + 4 * n + i], fac[2 * n + i % 2]);
                    }
                }
            }
            // P, as the second operands of the output's products: keys 2c, 2c + 1, and 8 after, of query g of each row.
            let pb: [f16x2; 4];
            for n in 0..2 {
                for nt in 0..2 {
                    cvt.rn.f16x2.f32(pb[2 * n + nt], s[4 * nt + 2 * n + 1], s[4 * nt + 2 * n]);
                }
            }
            // V^T, as the first: dimensions g and g + 8 of each 16, of keys 2c, 2c + 1, and 8 after.
            let vkey: [u32; 4];
            for j in 0..4 {
                add.u32(vkey[j], kb, (8 * (j / 2) + j % 2) as u32);
                mad.lo.u32(vkey[j], c, 2, vkey[j]);
            }
            for mt in 0..8 {
                let va: [f16x2; 4];
                for hh in 0..2 {
                    for kh in 0..2 {
                        let pair: [f16; 2];
                        for p in 0..2 {
                            let (row, col): (u32, u32);
                            mov.b16(pair[p], 0);
                            mad.lo.u32(col, kvh, 128, g);
                            add.u32(col, col, (16 * mt + 8 * hh) as u32);
                            if run == 0 {
                                add.u32(row, row0, vkey[2 * kh + p]);
                            } else {
                                mov.u32(row, vkey[2 * kh + p]);
                            }
                            mad.lo.u32(e, row, 1024, col);
                            setp.lt.u32(inside, e, cv);
                            mad.wide.u32(at, e, 2, v);
                            if inside {
                                ld.global.nc.b16(pair[p], [at]);
                            }
                        }
                        mov.b32(va[2 * kh + hh], (pair[0], pair[1]));
                    }
                }
                for n in 0..2 {
                    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                        (o[8 * mt + 4 * n], o[8 * mt + 4 * n + 1], o[8 * mt + 4 * n + 2], o[8 * mt + 4 * n + 3]),
                        (va[0], va[1], va[2], va[3]),
                        (pb[2 * n], pb[2 * n + 1]),
                        (o[8 * mt + 4 * n], o[8 * mt + 4 * n + 1], o[8 * mt + 4 * n + 2], o[8 * mt + 4 * n + 3]),
                    );
                }
            }
            add.u32(kb, kb, 16);
            bra(each_block);
            label(run_done);
        }
        // Each row's sum, and the factor of its output: exp(m - mm) / (exp(-mm) + l exp(m - mm)), mm = max(m, 0).
        let (alpha, fac): ([f32; 2], [f32; 4]);
        for w in 0..2 {
            let (t, mm, x, z): (f32, f32, f32, f32);
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[w], half, 31, 0xffffffff);
                add.rn.f32(l[w], l[w], t);
            }
            max.f32(mm, m[w], 0.0);
            neg.f32(x, mm);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(x, x);
            sub.rn.f32(z, m[w], mm);
            mul.rn.f32(z, z, 1.442_695);
            ex2.approx.f32(z, z);
            fma.rn.f32(t, l[w], z, x);
            div.rn.f32(alpha[w], z, t);
        }
        for n in 0..2 {
            for p in 0..2 {
                let src: u32;
                mad.lo.u32(src, c, 8, (4 * p) as u32);
                shfl.sync.idx.b32(fac[2 * n + p], alpha[n], src, 31, 0xffffffff);
            }
        }
        for mt in 0..8 {
            for n in 0..2 {
                for i in 0..4 {
                    mul.rn.f32(o[8 * mt + 4 * n + i], o[8 * mt + 4 * n + i], fac[2 * n + i % 2]);
                }
            }
        }
        // Lane `c + 4 g` has dimensions g and g + 8 of each tile, `o[.. + 2 hh + p]`, of queries 2c + p. It takes
        // dimensions 4c + i of query g, of lane `g / 2 + 4 ((4c + i) % 8)`, its `o[.. + 2 hh + g % 2]` with hh = 1
        // where c >= 2: `outv[32 n + 4 mt + i]`.
        let outv: [f32; 64];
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
            for mt in 0..8 {
                for n in 0..2 {
                    for rr in 0..4 {
                        shfl.sync.idx.b32(parts[rr], o[8 * mt + 4 * n + rr], src, 31, 0xffffffff);
                    }
                    selp.f32(lo, parts[1], parts[0], odd_p);
                    selp.f32(hi, parts[3], parts[2], odd_p);
                    selp.f32(outv[32 * n + 4 * mt + i], hi, lo, upper);
                }
            }
        }
        // Each times the sigmoid of its gate, 1 / (1 + exp(-x)).
        mul.lo.u32(total, tokens, qstride);
        for n in 0..2 {
            // Token `8 (y + n ny) + g`, as the stores below have it.
            let t: u32;
            mul.lo.u32(t, ny, n as u32);
            add.u32(t, t, y);
            shl.b32(t, t, 3);
            add.u32(t, t, g);
            for mt in 0..8 {
                let gv: [f32; 4];
                for i in 0..4 {
                    mov.f32(gv[i], 0.0);
                }
                mad.lo.u32(e, t, qstride, gates);
                mad.lo.u32(e, h, 32, e);
                add.u32(e, e, (4 * mt) as u32);
                add.u32(e, e, c);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 16, qp);
                if inside {
                    ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at]);
                }
                for i in 0..4 {
                    let x = 32 * n + 4 * mt + i;
                    mul.rn.f32(gv[i], gv[i], -1.442_695);
                    ex2.approx.f32(gv[i], gv[i]);
                    add.rn.f32(gv[i], gv[i], 1.0);
                    div.rn.f32(outv[x], outv[x], gv[i]);
                }
            }
        }
        // The two rows' tiles, a grid's height of tokens apart, and the 8 of each row, a grid's width of quads apart.
        let (col, first, wx, wy, nr, mr, tok, size): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(first, ctaid.x);
        mov.u32(size, ntid.x);
        mad.lo.u32(first, first, size, c);
        mov.u32(e, nctaid.x);
        mul.lo.u32(wx, size, e);
        mov.u32(tok, ctaid.y);
        mov.u32(size, ntid.y);
        mad.lo.u32(tok, tok, size, g);
        mul.lo.u32(wy, size, ny);
        mov.u32(nr, 0);
        let off: u32;
        mul.lo.u32(off, j, 256);
        label(each_token);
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
        label(each_quad);
        setp.ge.u32(past, mr, 8);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, 256);
        if past {
            bra(quads_stored);
        }
        mad.lo.u32(e, tok, 768, off);
        add.u32(e, e, col);
        mad.wide.u32(at, e, 16, out);
        st.global.v4.f32([at], (outv[0], outv[1], outv[2], outv[3]));
        for i in 0..28 {
            mov.f32(outv[i], outv[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..32 {
            mov.f32(outv[i], outv[i + 32]);
        }
        add.u32(tok, tok, wy);
        add.u32(nr, nr, 1);
        bra(each_token);
        label(stored);
    }
}
