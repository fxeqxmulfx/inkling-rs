//! A prompt's tokens at once: the attention, on the tensor cores, of f16, which Ampere and `sm_120` both have. The
//! dense products are kernite-dense's `gemm`.

#[kernite_macros::kernels]
pub mod kernels {
    /// Copies the 16 keys of the caches from row `row`, `[cap][8][128]` f16 of `cv16` runs of 16 bytes, of kv head
    /// `kvh`, to a stage of shared memory, `cp.async`: lane `c + 4 g` of warp `j` copies key `g + 8 h`'s dimensions `8
    /// (c + 4 q)` on, of V at `v` for warp 0 to V's row `32 (2 q + h) + 8 c + g` from `vput`, and of K at `k` for warp
    /// 1 to K's row `32 (4 h + q) + 8 c + g` from `kput`. Other warps copy none, and none copies past the cache, nor a
    /// lane of a block of more than [4][8][3].
    fn copy(k: u64, v: u64, row: u32, c: u32, g: u32, j: u32, kvh: u32, cv16: u32, vput: u32, kput: u32) {
        let (e, u, key): (u32, u32, u32);
        let (at, past, inside): (u64, pred, pred);
        setp.ge.u32(past, c, 4);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, j, 2);
        if past {
            bra(copied);
        }
        setp.ge.u32(past, j, 1);
        if past {
            bra(copy_k);
        }
        for h in 0..2 {
            add.u32(key, row, g);
            add.u32(key, key, (8 * h) as u32);
            mad.lo.u32(e, key, 128, c);
            mad.lo.u32(e, kvh, 16, e);
            for q in 0..4 {
                add.u32(u, e, (4 * q) as u32);
                setp.lt.u32(inside, u, cv16);
                mad.wide.u32(at, u, 16, v);
                if inside {
                    cp.r#async.ca.shared.global([vput + (512 * h + 1024 * q) as u32], [at], 16);
                }
            }
        }
        bra(copied);
        label(copy_k);
        for h in 0..2 {
            add.u32(key, row, g);
            add.u32(key, key, (8 * h) as u32);
            mad.lo.u32(e, key, 128, c);
            mad.lo.u32(e, kvh, 16, e);
            for q in 0..4 {
                add.u32(u, e, (4 * q) as u32);
                setp.lt.u32(inside, u, cv16);
                mad.wide.u32(at, u, 16, k);
                if inside {
                    cp.r#async.ca.shared.global([kput + (2048 * h + 512 * q) as u32], [at], 16);
                }
            }
        }
        label(copied);
    }

    /// The attention of a batch of `tokens` at positions `pos` on, of the query heads `3 ctaid.x + j` of kv head
    /// `ctaid.x`, by the softmax of each key's score as it comes, of tiles of 16 queries by 16 keys. A block is 3
    /// warps, `[4][8][3]`, warp `j = tid.z` of head `3 ctaid.x + j` and lane `c + 4 g` of `c = tid.x` and `g = tid.y`,
    /// whose 16 queries are tokens `16 ctaid.y + i`, `i < 16`, the rows of `mma`'s tiles: the scores are `Q K^T` of
    /// each 16 keys, and the output `V^T P^T`, of 8 tiles of 16 dimensions, so that P is the second's operand as the
    /// first leaves it. Warp 0 copies each 16 keys' V to shared memory and warp 1 their K, 16 bytes at a time,
    /// `cp.async`, to one of three stages while the warps work on the 32 before, of the others, which they take by
    /// `ldmatrix`, V transposed: the three heads read each key from global memory once. A tile's keys are in once
    /// each thread has waited for its copies and the block has met at a barrier, past which each warp is done with the
    /// stage that the keys two tiles on then go to: a barrier a tile.
    ///
    /// `q` `[tokens][24][128]` are the queries, `r` `[tokens][24][16]` their relative states, and `qp` `[tokens][4
    /// qstride]` has the sinks at `sinks` and the gates at `4 gates` of each token's floats. The caches `k` and `v`
    /// `[cap][8][128]` are f16, the row of position `p` `cap - 1 - p % cap`, which hold the batch's keys and those
    /// before. A block reads the keys back from that of its last token, `P = pos + 16 ctaid.y + 15`, to its first
    /// token's window or to position 0, `cap` at most, from P's row to the cache's end and then from its start: the
    /// cache holds them, `window + 15` or `P + 1`. `window` is a sliding window's, or `cap` for one of all positions. A
    /// key at distance `d` from a query, 0 to `window - 1`, scores `scale q . k - sink`, plus `r . proj[pad + d]`,
    /// `proj` the BF16 profiles `[pad + extent][16]` as words, those of dimensions `2i` and `2i + 1` at `2 (i % 4) + i
    /// / 4`, the first `pad` rows 0, `16 nctaid.y` at least, and 0 past them; the others none, as the keys of the
    /// positions after the batch's that a block reads. The products of `r` and the profiles are `mma`s of the BF16
    /// pairs nearest each state's and what is left of it, of the 32 distances of a tile's 16 keys and 16 queries. A
    /// term of score 0 joins each softmax, and where `merged` is 1, the softmax of the keys before each query's window
    /// that `far` keeps in `held` and `stats`, which a launch of 0 does not read. The output, times the sigmoid of its
    /// gate, goes to `out` `[tokens][3072]`, dimension `16 m + i` of head `3 ctaid.x + j` at `1024 j + 128 m + 16
    /// ctaid.x + i`, as `reduce` writes it. Rows past the keys written may be read, so the caches are zeros before.
    /// Of 168 registers at most, 4 blocks an SM, as many as its shared memory holds: though 8 bytes spill, a prefill of
    /// 8192 tokens took 133 ms of flash; of 200 registers, before the stages' addresses were constants, 160, and of
    /// 224, 3 blocks an SM, 162.
    #[maxnreg(168)]
    pub extern "ptx-kernel" fn flash(
        q: *const f32,
        r: *const f32,
        qp: *const f32,
        k: *const u16,
        v: *const u16,
        proj: *const u32,
        held: *const f32,
        stats: *const f32,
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
        merged: u32,
        scale: f32,
    ) {
        let (c, g, h, kvh, y, e, total, tmax): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (past, inside): (pred, pred);
        let at: u64;
        // V's 16 keys of a tile, of each of three stages, as 256 rows of 8 dimensions of a key: lane L has rows `L + 32
        // u`, of key `L % 8 + 8 (u % 2)` and dimensions `8 (L / 8 + 4 (u / 2))` on.
        let (vs0, vs1, vs2): (shared<[u32; 1024], 16>, shared<[u32; 1024], 16>, shared<[u32; 1024], 16>);
        // K's 16 keys of a tile, of each of three stages, as 256 rows of 8 dimensions of a key, as `ldmatrix` takes
        // them for the scores' products: lane L has rows `L + 32 (4 nt + cg)`, of key `8 nt + L % 8` and dimensions `8
        // (4 cg + L / 8)` on.
        let (kt0, kt1, kt2): (shared<[u32; 1024], 16>, shared<[u32; 1024], 16>, shared<[u32; 1024], 16>);
        // Of each stage, lane `c + 4 g` reads a row of each from `mine` on past the stage's start, and copies key `g +
        // 8 h`'s dimensions `8 (c + 4 q)` on to a row of each from `put` on past it. The stages are variables of their
        // own, which kernite tells apart where a copy to one is in flight while the warps read another: each address
        // is worked out where it is used, of the stage's own, a constant that the load or the copy takes. Of 12
        // registers that held them, ptxas spilled some, and the warps waited for them at each `ldmatrix`.
        let (mine, put): (u32, u32);
        let j: u32;
        let (kp, vp): (u64, u64);
        mov.u64(kp, k);
        mov.u64(vp, v);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(j, tid.z);
        mul.lo.u32(mine, g, 64);
        mad.lo.u32(mine, c, 16, mine);
        mul.lo.u32(put, g, 16);
        mad.lo.u32(put, c, 128, put);
        // Each stage zero: a copy past the cache leaves a row as it was, zero or a key before, which a key of weight 0
        // then reads.
        let zero: u32;
        mov.u32(zero, 0);
        setp.ge.u32(past, c, 4);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, g, 8);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, j, 2);
        if past {
            bra(zeroed);
        }
        setp.ge.u32(past, j, 1);
        if past {
            bra(zero_k);
        }
        let (vat, kat): (u32, u32);
        for st in 0..3 {
            if st == 0 {
                mov.u32(vat, vs0);
            }
            if st == 1 {
                mov.u32(vat, vs1);
            }
            if st == 2 {
                mov.u32(vat, vs2);
            }
            add.u32(vat, vat, put);
            for h in 0..2 {
                for q in 0..4 {
                    st.shared.v4.b32([vat + (512 * h + 1024 * q) as u32], (zero, zero, zero, zero));
                }
            }
        }
        bra(zeroed);
        label(zero_k);
        for st in 0..3 {
            if st == 0 {
                mov.u32(kat, kt0);
            }
            if st == 1 {
                mov.u32(kat, kt1);
            }
            if st == 2 {
                mov.u32(kat, kt2);
            }
            add.u32(kat, kat, put);
            for h in 0..2 {
                for q in 0..4 {
                    st.shared.v4.b32([kat + (2048 * h + 512 * q) as u32], (zero, zero, zero, zero));
                }
            }
        }
        label(zeroed);
        bar.sync(0);
        mov.u32(kvh, ctaid.x);
        mov.u32(y, ctaid.y);
        setp.ge.u32(past, kvh, 8);
        if past {
            ret();
        }
        mad.lo.u32(h, kvh, 3, j);
        // The queries of rows g and g + 8, `qt[0]` and `qt[1]`, and how far each is before the block's last token.
        let qt: [u32; 2];
        let off: [f32; 2];
        shl.b32(qt[0], y, 4);
        add.u32(qt[0], qt[0], g);
        add.u32(qt[1], qt[0], 8);
        shl.b32(tmax, y, 4);
        add.u32(tmax, tmax, 15);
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
        // The relative states of the two queries, as the first operands of the biases' products: of rows g and g + 8,
        // dimensions 2c and 2c + 1, and 8 after, each pair as the nearest BF16 pair, `ra[..4]`, and the nearest of what
        // is left, `ra[4..]`, whose products together are as near as of the floats.
        let ra: [bf16x2; 8];
        mul.lo.u32(total, tokens, 192);
        for w in 0..2 {
            for half in 0..2 {
                let (lo, hi, f0, f1): (f32, f32, f32, f32);
                let (u, b): (u32, u32);
                mov.f32(lo, 0.0);
                mov.f32(hi, 0.0);
                mad.lo.u32(e, qt[w], 24, h);
                mad.lo.u32(e, e, 8, c);
                add.u32(e, e, (4 * half) as u32);
                setp.lt.u32(inside, e, total);
                mad.wide.u32(at, e, 8, r);
                if inside {
                    ld.global.nc.v2.f32((lo, hi), [at]);
                }
                let i = 2 * half + w;
                cvt.rn.bf16x2.f32(ra[i], hi, lo);
                mov.b32(u, ra[i]);
                shl.b32(b, u, 16);
                mov.b32(f0, b);
                and.b32(b, u, 0xffff0000);
                mov.b32(f1, b);
                sub.rn.f32(lo, lo, f0);
                sub.rn.f32(hi, hi, f1);
                cvt.rn.bf16x2.f32(ra[4 + i], hi, lo);
            }
        }
        // Their products with the profiles of a tile's distances leave the bias of row g + 8w and distance `8 nt + 2c
        // + p` at lane `c + 4 g`; key `8 nt + 2c + p` of row g + 8w is at distance `g + 8w + 2c + p + 8 nt`, of lane
        // `src[p] = (u % 8) / 2 + 4 g` of `u = g + 2c + p`. Of that lane's, it is that of n-tile `nt + w`, one after
        // where `carry[p]`, and the second of its pair where `odd[p]`, as the lane works out of its own `c` and `g`.
        let (src, odd, carry): ([u32; 2], [pred; 2], [pred; 2]);
        for p in 0..2 {
            let (u, v): (u32, u32);
            mad.lo.u32(u, c, 2, g);
            add.u32(u, u, p as u32);
            and.b32(v, u, 7);
            shr.u32(v, v, 1);
            mad.lo.u32(src[p], g, 4, v);
            add.u32(u, g, p as u32);
            and.b32(v, u, 1);
            setp.ne.u32(odd[p], v, 0);
            // `2c + (g + p) % 2 < g + p`, as c is less than half g + p.
            shr.u32(v, u, 1);
            setp.lt.u32(carry[p], c, v);
        }
        let sink: [f32; 2];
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
        // `cap` past the cache's end. The keys go back to the first query's window, `pos + 16 ctaid.y + 1 - window`, or
        // to position 0, `cap` at most: `ft` of them, as a float.
        let (row0, newest, kb, cv16, lap, wide, known): (u32, u32, u32, u32, u32, u32, u32);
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
        shl.b32(e, y, 4);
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
        mul.lo.u32(cv16, cap, 128);
        // The keys of the first query's window, `15 + window`, and of the positions to P's.
        add.u32(wide, window, 15);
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
            // Each tile's keys are copied to a stage two tiles ahead of the one the warps work on: stage `st` of the
            // loop's three steps.
            let (fk, frow): (u32, u32);
            mov.u32(kb, 0);
            for ahead in 0..2 {
                if run == 0 {
                    add.u32(frow, row0, (16 * ahead) as u32);
                } else {
                    mov.u32(frow, (16 * ahead) as u32);
                }
                if ahead == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if ahead == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                add.u32(vat, vat, put);
                add.u32(kat, kat, put);
                copy(kp, vp, frow, c, g, j, kvh, cv16, vat, kat);
                cp.r#async.commit_group();
            }
            label(each_triple);
            for st in 0..3 {
                setp.ge.u32(past, kb, rows);
                if past {
                    bra(leave);
                }
                if run == 0 {
                    mov.u32(first, kb);
                } else {
                    add.u32(first, kb, ca);
                }
                setp.ge.u32(past, first, wide);
                if past {
                    bra(leave);
                }
                setp.ge.u32(past, first, known);
                if past {
                    bra(leave);
                }
                bra(stay);
                // A thread leaves the run with none of its copies in flight: a wait of its own on each way out.
                label(leave);
                cp.r#async.wait_all();
                bra(run_done);
                label(stay);
                // The keys of `kb`, of stage `st`, in, and each warp done with the stage of the tile before, which
                // the keys two tiles on go to.
                cp.r#async.wait_group(1);
                bar.sync(0);
                add.u32(fk, kb, 32);
                if run == 0 {
                    add.u32(frow, fk, row0);
                } else {
                    mov.u32(frow, fk);
                }
                if (st + 2) % 3 == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if (st + 2) % 3 == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                if (st + 2) % 3 == 2 {
                    mov.u32(vat, vs2);
                    mov.u32(kat, kt2);
                }
                add.u32(vat, vat, put);
                add.u32(kat, kat, put);
                copy(kp, vp, frow, c, g, j, kvh, cv16, vat, kat);
                cp.r#async.commit_group();
                // The biases of distance d, row `ki + qt + pk` of `proj`: none where the tile's nearest key and query,
                // its first key and the warp's first query, are further apart than the profiles go, `first + 16 y -
                // tmax >= extent`, as most are of a long prompt's later batches. Their profiles load before the scores'
                // products, which they wait for no longer: of the 32 distances from the tile's least, rows `first + 16
                // y + pk` on, lane `c + 4 g` loads of row `8 nt + g` on dimensions 2c and 2c + 1 and 8 after, `pw[2
                // nt]` and `pw[2 nt + 1]`.
                let (nearest, far): (u32, pred);
                mad.lo.u32(nearest, y, 16, first);
                add.u32(e, extent, tmax);
                setp.ge.u32(far, nearest, e);
                let pw: [u32; 8];
                for i in 0..8 {
                    mov.u32(pw[i], 0);
                }
                if far {
                    bra(profiled);
                }
                let (row, near): (u32, pred);
                mul.lo.u32(total, pad, 4);
                mad.lo.u32(total, extent, 4, total);
                add.u32(row, first, g);
                mad.lo.u32(row, y, 16, row);
                add.u32(row, row, pk);
                for nt in 0..4 {
                    add.u32(e, row, (8 * nt) as u32);
                    mad.lo.u32(e, e, 4, c);
                    setp.lt.u32(near, e, total);
                    mad.wide.u32(at, e, 8, proj);
                    if near {
                        ld.global.nc.v2.u32((pw[2 * nt], pw[2 * nt + 1]), [at]);
                    }
                }
                label(profiled);
                // The scores of the 16 keys from `kb`: `s[4 nt + 2 w + p]` of row g + 8w and key `kb + 8 nt + 2c + p`.
                let s: [f32; 8];
                for i in 0..8 {
                    mov.f32(s[i], 0.0);
                }
                // Of keys `8 nt` on, dimensions `32 cg` on: the second operands of the products of dimensions `16 (2 cg
                // + h)` on.
                if st == 0 {
                    mov.u32(vat, vs0);
                    mov.u32(kat, kt0);
                }
                if st == 1 {
                    mov.u32(vat, vs1);
                    mov.u32(kat, kt1);
                }
                if st == 2 {
                    mov.u32(vat, vs2);
                    mov.u32(kat, kt2);
                }
                add.u32(vat, vat, mine);
                add.u32(kat, kat, mine);
                for nt in 0..2 {
                    for cg in 0..4 {
                        let kf: [f16x2; 4];
                        ldmatrix
                            .sync
                            .aligned
                            .m8n8
                            .x4
                            .shared
                            .b16((kf[0], kf[1], kf[2], kf[3]), [kat + (512 * (4 * nt + cg)) as u32]);
                        for h in 0..2 {
                            let ks = 2 * cg + h;
                            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                                (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                                (a[4 * ks], a[4 * ks + 1], a[4 * ks + 2], a[4 * ks + 3]),
                                (kf[2 * h], kf[2 * h + 1]),
                                (s[4 * nt], s[4 * nt + 1], s[4 * nt + 2], s[4 * nt + 3]),
                            );
                        }
                    }
                }
                // The products of the states and the profiles: `cb[4 nt + 2 w + p]` of row g + 8w and distance `8 nt +
                // 2c + p`.
                let biases: [f32; 8];
                for i in 0..8 {
                    mov.f32(biases[i], 0.0);
                }
                if far {
                    bra(biased);
                }
                let cb: [f32; 16];
                for i in 0..16 {
                    mov.f32(cb[i], 0.0);
                }
                for nt in 0..4 {
                    let pf: [bf16x2; 2];
                    mov.b32(pf[0], pw[2 * nt]);
                    mov.b32(pf[1], pw[2 * nt + 1]);
                    for part in 0..2 {
                        let o = 4 * part;
                        mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                            (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                            (ra[o], ra[o + 1], ra[o + 2], ra[o + 3]),
                            (pf[0], pf[1]),
                            (cb[4 * nt], cb[4 * nt + 1], cb[4 * nt + 2], cb[4 * nt + 3]),
                        );
                    }
                }
                // Each bias from the lane that has it: of each n-tile, the half of its pair that the lane's `odd`
                // says, then the n-tile that its `carry` says.
                for w in 0..2 {
                    for p in 0..2 {
                        let cp: [f32; 4];
                        for n in 0..4 {
                            selp.f32(cp[n], cb[4 * n + 2 * w + 1], cb[4 * n + 2 * w], odd[p]);
                        }
                        for nt in 0..2 {
                            let offer: f32;
                            selp.f32(offer, cp[nt + w + 1], cp[nt + w], carry[p]);
                            shfl.sync.idx.b32(biases[4 * nt + 2 * w + p], offer, src[p], 31, 0xffffffff);
                        }
                    }
                }
                label(biased);
                // Each score scaled, less the sink, plus the bias, or -inf where the key is past the run, after the
                // query, or out of its window.
                for nt in 0..2 {
                    for p in 0..2 {
                        let (ki, kd, d): (u32, f32, f32);
                        add.u32(ki, first, (8 * nt + p) as u32);
                        mad.lo.u32(ki, c, 2, ki);
                        cvt.rn.f32.u32(kd, ki);
                        for w in 0..2 {
                            let x = 4 * nt + 2 * w + p;
                            let keep: pred;
                            let di: s32;
                            mul.rn.f32(s[x], s[x], scale);
                            sub.rn.f32(s[x], s[x], sink[w]);
                            sub.rn.f32(d, kd, off[w]);
                            cvt.rzi.s32.f32(di, d);
                            add.rn.f32(s[x], s[x], biases[x]);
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
                // Each output tile's columns are queries 2c and 2c + 1 of its rows: their factors are lanes 8c and
                // 8c + 4's.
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
                // P, as the second operands of the output's products: keys 2c, 2c + 1, and 8 after, of query g of each
                // row.
                let pb: [f16x2; 4];
                for n in 0..2 {
                    for nt in 0..2 {
                        cvt.rn.f16x2.f32(pb[2 * n + nt], s[4 * nt + 2 * n + 1], s[4 * nt + 2 * n]);
                    }
                }
                // V^T, as the first operand: of tile mt, dimensions g and g + 8 of its 16, of keys 2c, 2c + 1 and 8
                // after. `ldmatrix` of rows `64 mu` on gives, transposed, matrix m of keys 0 to 7 and dimensions `8 (m
                // + 4 mu)` on, the rows of lanes `8 m` on; of rows `64 mu + 32` on, of keys 8 to 15: those of tile `2
                // mu + m / 2`.
                for mu in 0..4 {
                    let (lo, hi): ([f16x2; 4], [f16x2; 4]);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .trans
                        .shared
                        .b16((lo[0], lo[1], lo[2], lo[3]), [vat + (1024 * mu) as u32]);
                    ldmatrix
                        .sync
                        .aligned
                        .m8n8
                        .x4
                        .trans
                        .shared
                        .b16((hi[0], hi[1], hi[2], hi[3]), [vat + (1024 * mu + 512) as u32]);
                    for z in 0..2 {
                        let mt = 2 * mu + z;
                        for n in 0..2 {
                            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
                                (
                                    o[8 * mt + 4 * n],
                                    o[8 * mt + 4 * n + 1],
                                    o[8 * mt + 4 * n + 2],
                                    o[8 * mt + 4 * n + 3],
                                ),
                                (lo[2 * z], lo[2 * z + 1], hi[2 * z], hi[2 * z + 1]),
                                (pb[2 * n], pb[2 * n + 1]),
                                (
                                    o[8 * mt + 4 * n],
                                    o[8 * mt + 4 * n + 1],
                                    o[8 * mt + 4 * n + 2],
                                    o[8 * mt + 4 * n + 3],
                                ),
                            );
                        }
                    }
                }
                add.u32(kb, kb, 16);
            }
            bra(each_triple);
            label(run_done);
            bar.sync(0);
        }
        // Each row's sum.
        for w in 0..2 {
            let t: f32;
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[w], half, 31, 0xffffffff);
                add.rn.f32(l[w], l[w], t);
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
        // Each row's output, with that of the keys the nodes hold where `merged` is 1, and the term of score 0: of the
        // row's most score `m` and sum `l`, and the nodes' `mh` and `lh` and their output `oh`, `(o exp(m - mm) + oh
        // exp(mh - mm)) / (exp(-mm) + l exp(m - mm) + lh exp(mh - mm))`, `mm` the most of `m`, `mh` and 0. A lane has
        // query g of each row, which it has the softmax of.
        // The nodes' are as many as `merged` says, 0 or 1 of each, so that a launch of none needs no memory of them.
        let (along, quads): (u32, u32);
        mul.lo.u32(total, tokens, 96);
        mul.lo.u32(total, total, merged);
        mul.lo.u32(quads, tokens, 768);
        mul.lo.u32(quads, quads, merged);
        mad.lo.u32(along, kvh, 4, c);
        for n in 0..2 {
            let (mh, lh, mm, x, z, zh, sum, fo, fh): (f32, f32, f32, f32, f32, f32, f32, f32, f32);
            mov.f32(mh, -1.0e30);
            mov.f32(lh, 0.0);
            mad.lo.u32(e, j, tokens, qt[n]);
            shl.b32(e, e, 5);
            add.u32(e, e, along);
            setp.lt.u32(inside, e, total);
            mad.wide.u32(at, e, 8, stats);
            if inside {
                ld.global.nc.v2.f32((mh, lh), [at]);
            }
            max.f32(mm, m[n], mh);
            max.f32(mm, mm, 0.0);
            neg.f32(x, mm);
            mul.rn.f32(x, x, 1.442_695);
            ex2.approx.f32(x, x);
            sub.rn.f32(z, m[n], mm);
            mul.rn.f32(z, z, 1.442_695);
            ex2.approx.f32(z, z);
            sub.rn.f32(zh, mh, mm);
            mul.rn.f32(zh, zh, 1.442_695);
            ex2.approx.f32(zh, zh);
            fma.rn.f32(sum, l[n], z, x);
            fma.rn.f32(sum, lh, zh, sum);
            div.rn.f32(fo, z, sum);
            div.rn.f32(fh, zh, sum);
            for mt in 0..8 {
                let hv: [f32; 4];
                for i in 0..4 {
                    mov.f32(hv[i], 0.0);
                }
                mad.lo.u32(e, qt[n], 768, along);
                mad.lo.u32(e, j, 256, e);
                add.u32(e, e, (32 * mt) as u32);
                setp.lt.u32(inside, e, quads);
                mad.wide.u32(at, e, 16, held);
                if inside {
                    ld.global.nc.v4.f32((hv[0], hv[1], hv[2], hv[3]), [at]);
                }
                for i in 0..4 {
                    let x = 32 * n + 4 * mt + i;
                    mul.rn.f32(outv[x], outv[x], fo);
                    fma.rn.f32(outv[x], hv[i], fh, outv[x]);
                }
            }
        }
        // Each times the sigmoid of its gate, 1 / (1 + exp(-x)).
        mul.lo.u32(total, tokens, qstride);
        for n in 0..2 {
            // Token `16 y + g + 8 n`, as the stores below have it.
            let t: u32;
            mov.u32(t, qt[n]);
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
        // The two rows' tiles, a grid's height of tokens apart, and the 8 of each row, a grid's width of quads apart:
        // quad `4 ctaid.x + c` of head j's 256 of a token, of 4 lanes along x and 3 warps.
        let (col, first, wx, wy, nr, mr, tok, size): (u32, u32, u32, u32, u32, u32, u32, u32);
        setp.ge.u32(past, c, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, j, 3);
        if past {
            bra(stored);
        }
        mov.u32(first, ctaid.x);
        mad.lo.u32(first, first, 4, c);
        mov.u32(e, nctaid.x);
        shl.b32(wx, e, 2);
        // Tokens `16 ctaid.y + g` and 8 after, of a block of [4][8][3]: rows g and g + 8.
        mov.u32(tok, ctaid.y);
        mov.u32(size, ntid.y);
        mul.lo.u32(tok, tok, size);
        shl.b32(tok, tok, 1);
        add.u32(tok, tok, g);
        mov.u32(wy, size);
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

    /// The partials of a batch of `tokens` at positions `pos` on, of query head `3 ctaid.x + j` of kv head `ctaid.x`,
    /// of the keys of `blocks` blocks of `k` and `v` `[blocks][8][1024][128]`, f16, each block's kv heads' 128 values
    /// of each of its rows, a head's after another's, as `keep` writes them, of positions that node `node` of `nodes`
    /// holds, in blocks of 1024, `nodes` blocks apart: its blocks from block `last` of its down, and each block's
    /// positions from its last down, so that row `r` is position `1024 ((last - r / 1024) nodes + node) + 1023 - r %
    /// 1024`. A query at position `p` takes the keys before its window, `p + 1 - window`, and the others none; a key's
    /// score is `scale q . k - sink`, as `flash`'s of a key past the relative profiles. They join each query's softmax
    /// in `acc` and `ml`, or start it where `fresh` is 1: the sums of the values weighed, `[tokens][3072]`, as `flash`
    /// writes its output, and the most score and the sum of the exps, `[3][tokens][32][2]`, of head `3 kvh + j` at `4
    /// kvh` to `4 kvh + 3` of a token's 32, the same at each. The tiles are `flash`'s, and a block is a warp, `[4][8]`,
    /// lane `tid.x + 4 tid.y`, whose 16 queries are tokens `8 ctaid.y + i` and `8 (ctaid.y + nctaid.y) + i`, `i < 8`.
    pub extern "ptx-kernel" fn far(
        q: *const f32,
        qp: *const f32,
        k: *const u16,
        v: *const u16,
        acc: *mut f32,
        ml: *mut f32,
        tokens: u32,
        pos: u32,
        blocks: u32,
        last: u32,
        nodes: u32,
        node: u32,
        window: u32,
        qstride: u32,
        sinks: u32,
        j: u32,
        fresh: u32,
        scale: f32,
    ) {
        let (c, g, h, kvh, y, ny, e, total): (u32, u32, u32, u32, u32, u32, u32, u32);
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
        // The queries of rows g and g + 8, `qt[0]` and `qt[1]`, and their positions, as floats, which hold them to
        // 2^24:
        // as the keys' positions, which are worked out so, as no compare keeps their difference from wrapping.
        let qt: [u32; 2];
        let (qpos, flast, fnodes, fnode, fwin): ([f32; 2], f32, f32, f32, f32);
        shl.b32(qt[0], y, 3);
        add.u32(qt[0], qt[0], g);
        add.u32(qt[1], y, ny);
        shl.b32(qt[1], qt[1], 3);
        add.u32(qt[1], qt[1], g);
        for w in 0..2 {
            let f: f32;
            cvt.rn.f32.u32(qpos[w], pos);
            cvt.rn.f32.u32(f, qt[w]);
            add.rn.f32(qpos[w], qpos[w], f);
        }
        cvt.rn.f32.u32(flast, last);
        cvt.rn.f32.u32(fnodes, nodes);
        cvt.rn.f32.u32(fnode, node);
        cvt.rn.f32.u32(fwin, window);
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
        // The sinks of the two queries.
        let sink: [f32; 2];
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
        // The keys, 16 at a time.
        // Of each block, 16 at a time: key `kb` is row `tw` of block `bi`.
        let (kb, key, count, ce, cv, bi, tw, base): (u32, u32, u32, u32, u32, u32, u32, u32);
        mul.lo.u32(count, blocks, 1024);
        mul.lo.u32(ce, count, 512);
        shl.b32(cv, ce, 1);
        mov.u32(kb, 0);
        mov.u32(bi, 0);
        label(each_block);
        setp.ge.u32(past, bi, blocks);
        if past {
            bra(keys_done);
        }
        mov.u32(tw, 0);
        label(each_tile);
        setp.ge.u32(past, tw, 1024);
        if past {
            bra(block_done);
        }
        // The row of the kv head's 128 values of the tile's first key.
        mad.lo.u32(base, bi, 8, kvh);
        mad.lo.u32(base, base, 1024, tw);
        {
            // The scores of the 16 keys from `kb`: `s[4 nt + 2 w + p]` of row g + 8w and key `kb + 8 nt + 2c + p`.
            let s: [f32; 8];
            for i in 0..8 {
                mov.f32(s[i], 0.0);
            }
            for nt in 0..2 {
                let (row, col): (u32, u32);
                add.u32(row, base, (8 * nt) as u32);
                add.u32(row, row, g);
                for ks in 0..8 {
                    let b: [f16x2; 2];
                    let pair: [b16; 2];
                    for half in 0..2 {
                        cvt.rn.f16x2.f32(b[half], 0.0, 0.0);
                        add.u32(col, c, (8 * ks + 4 * half) as u32);
                        mad.lo.u32(e, row, 64, col);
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
            // Each score scaled, less the sink, or -inf where the key is past the rows, or in the query's window: its
            // position and the window past the query's.
            for nt in 0..2 {
                for p in 0..2 {
                    let (ki, blk, low): (u32, u32, u32);
                    let (kp, fb, fl): (f32, f32, f32);
                    let here: pred;
                    add.u32(ki, kb, (8 * nt + p) as u32);
                    mad.lo.u32(ki, c, 2, ki);
                    setp.lt.u32(here, ki, count);
                    shr.u32(blk, ki, 10);
                    and.b32(low, ki, 1023);
                    cvt.rn.f32.u32(fb, blk);
                    cvt.rn.f32.u32(fl, low);
                    sub.rn.f32(fb, flast, fb);
                    fma.rn.f32(fb, fb, fnodes, fnode);
                    fma.rn.f32(kp, fb, 1024.0, 1023.0);
                    sub.rn.f32(kp, kp, fl);
                    add.rn.f32(kp, kp, fwin);
                    for w in 0..2 {
                        let x = 4 * nt + 2 * w + p;
                        let keep: pred;
                        mul.rn.f32(s[x], s[x], scale);
                        sub.rn.f32(s[x], s[x], sink[w]);
                        setp.le.and.f32(keep, kp, qpos[w], here);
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
            // Each output tile's columns are queries 2c and 2c + 1 of its rows: their factors are lanes 8c and
            // 8c + 4's.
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
                add.u32(vkey[j], base, (8 * (j / 2) + j % 2) as u32);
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
                            add.u32(col, g, (16 * mt + 8 * hh) as u32);
                            mov.u32(row, vkey[2 * kh + p]);
                            mad.lo.u32(e, row, 128, col);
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
            add.u32(tw, tw, 16);
            bra(each_tile);
        }
        label(block_done);
        add.u32(bi, bi, 1);
        bra(each_block);
        label(keys_done);
        // Each row's sum.
        for w in 0..2 {
            let t: f32;
            for half in [1u32, 2] {
                shfl.sync.bfly.b32(t, l[w], half, 31, 0xffffffff);
                add.rn.f32(l[w], l[w], t);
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
        // The two rows' tokens, a grid's height apart, and the 8 quads of each, a grid's width apart, as `flash` writes
        // them: each joins what `acc` has of its token, and its row's most score and sum what `ml` has, at the quad's
        // place of the token's 32.
        let (col, first, wx, wy, nr, mr, tok, size): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (mn, ln, mo, lo, mm, a, b): (f32, f32, f32, f32, f32, f32, f32);
        let (old, top): (pred, pred);
        setp.eq.u32(old, fresh, 0);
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
        setp.eq.u32(top, nr, 0);
        selp.f32(mn, m[0], m[1], top);
        selp.f32(ln, l[0], l[1], top);
        mov.f32(mo, -1.0e30);
        mov.f32(lo, 0.0);
        setp.lt.u32(inside, first, 32);
        mad.lo.u32(e, j, tokens, tok);
        shl.b32(e, e, 5);
        add.u32(e, e, first);
        mad.wide.u32(at, e, 8, ml);
        if inside {
            ld.global.v2.f32((mo, lo), [at]);
        }
        selp.f32(mo, mo, -1.0e30, old);
        selp.f32(lo, lo, 0.0, old);
        max.f32(mm, mn, mo);
        sub.rn.f32(a, mn, mm);
        mul.rn.f32(a, a, 1.442_695);
        ex2.approx.f32(a, a);
        sub.rn.f32(b, mo, mm);
        mul.rn.f32(b, b, 1.442_695);
        ex2.approx.f32(b, b);
        mul.rn.f32(ln, ln, a);
        fma.rn.f32(ln, lo, b, ln);
        if inside {
            st.global.v2.f32([at], (mm, ln));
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
        mad.wide.u32(at, e, 16, acc);
        let had: [f32; 4];
        ld.global.v4.f32((had[0], had[1], had[2], had[3]), [at]);
        for i in 0..4 {
            selp.f32(had[i], had[i], 0.0, old);
        }
        for i in 0..4 {
            mul.rn.f32(outv[i], outv[i], a);
            fma.rn.f32(outv[i], had[i], b, outv[i]);
        }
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

    /// Copies rows `from` on of `ring` `[rows][1024]`, f16, the K or V of a run of positions in one block, a row each
    /// `ctaid.x`, to the rows from `base` on of a block of `kept` `[blocks][8][1024][128]`, whose kv heads' 128 values
    /// of each of its rows are a head's after another's: `base` is `32 (8192 b + w)` of row `w` of block `b`, as runs
    /// of 4 values are counted, and `runs` is 32 of each row, 32768 at most. A block of 32 threads takes a head's row,
    /// the head `ctaid.y`, and a thread a run.
    pub extern "ptx-kernel" fn keep(ring: *const u16, kept: *mut u16, from: u32, base: u32, runs: u32) {
        let (r, size, x, y, i, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let p: [b16; 4];
        mov.u32(r, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(x, tid.x);
        mov.u32(y, ctaid.y);
        mad.lo.u32(i, r, size, x);
        setp.ge.u32(past, i, 32768);
        if past {
            ret();
        }
        setp.ge.u32(past, i, runs);
        if past {
            ret();
        }
        add.u32(e, from, r);
        mad.lo.u32(e, e, 256, x);
        mad.lo.u32(e, y, 32, e);
        mad.wide.u32(at, e, 8, ring);
        ld.global.nc.v4.b16((p[0], p[1], p[2], p[3]), [at]);
        mad.lo.u32(e, y, 32768, i);
        add.u32(e, e, base);
        mad.wide.u32(at, e, 8, kept);
        st.global.v4.b16([at], (p[0], p[1], p[2], p[3]));
    }

    /// Copies back what `keep` copied: the rows from `base` on of a block of `kept`, a row each `ctaid.y`, to rows `to`
    /// on of `ring`, as `keep` has them. A block of 32 threads takes a head's row, the head `ctaid.x`.
    pub extern "ptx-kernel" fn back(kept: *const u16, ring: *mut u16, to: u32, base: u32) {
        let (y, size, x, r, i, e): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let at: u64;
        let p: [b16; 4];
        mov.u32(y, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(x, tid.x);
        mov.u32(r, ctaid.y);
        mad.lo.u32(i, y, size, x);
        setp.ge.u32(past, i, 256);
        if past {
            ret();
        }
        mad.lo.u32(e, y, 32768, base);
        mad.lo.u32(e, r, 32, e);
        add.u32(e, e, x);
        mad.wide.u32(at, e, 8, kept);
        ld.global.v4.b16((p[0], p[1], p[2], p[3]), [at]);
        add.u32(e, to, r);
        mad.lo.u32(e, e, 256, i);
        mad.wide.u32(at, e, 8, ring);
        st.global.v4.b16([at], (p[0], p[1], p[2], p[3]));
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid, f16};

    use super::kernels::Kernels;

    /// Rows of 1024 values, a multiple of 1024 of them, as `keep` writes them: of each block, each kv head's 128 values
    /// of each row, a head's after another's.
    fn heads(rows: &[u16]) -> Vec<u16> {
        let mut out = vec![];
        for b in rows.chunks(1024 * 1024) {
            for g in 0..8 {
                (0..1024).for_each(|r| out.extend_from_slice(&b[r * 1024 + g * 128..][..128]));
            }
        }
        out
    }

    /// `far`'s softmax of each query and head over the positions before its window, of two launches, a block each,
    /// the first of which starts it: the most score and the sum of the exps of the scores less it, and the values
    /// weighed so, are an f64 softmax's, to the f16 that the weights are taken in. The queries are 24 tokens, two rows
    /// of a block, the second short. It runs where a GPU is.
    #[test]
    fn far_keeps_the_softmax_of_the_positions_before_each_window() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 9u64;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let (t, pos, window, scale) = (24usize, 2000usize, 1024usize, 0.3f32);
        // Positions 0 to 2047: block 1 first, then block 0, each from its last position down.
        let row = |x: usize| (1 - x / 1024) * 1024 + 1023 - x % 1024;
        let (keys, values): (Vec<f32>, Vec<f32>) = (0..2048 * 1024).map(|_| (u(), u())).unzip();
        let halves = |x: &[f32]| x.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let (kh, vh) = (halves(&keys), halves(&values));
        let q: Vec<f32> = (0..t * 3072).map(|_| u()).collect();
        let qp: Vec<f32> = (0..t * 32).map(|_| u()).collect();
        let (qg, qpg) = (cuda.upload(&q).unwrap(), cuda.upload(&qp).unwrap());
        let (mut acc, mut ml) = (cuda.alloc::<f32>(t * 3072).unwrap(), cuda.alloc::<f32>(t * 192).unwrap());
        for (b, fresh) in [(1, 1), (0, 0)] {
            let at = (1 - b) * 1024 * 1024..(2 - b) * 1024 * 1024;
            let (kb, vb) = (cuda.upload(&heads(&kh[at.clone()])).unwrap(), cuda.upload(&heads(&vh[at])).unwrap());
            for j in 0..3 {
                let g = Grid::of([8, t.div_ceil(16), 1], [4, 8, 1]);
                let at = [t, pos, 1, b, 1, 0, window, 8, 0, j, fresh].map(|x| x as u32);
                k.far(
                    g, &qg, &qpg, &kb, &vb, &mut acc, &mut ml, at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7],
                    at[8], at[9], at[10], scale,
                )
                .unwrap();
            }
        }
        let (acc, ml) = (acc.read().unwrap(), ml.read().unwrap());
        let value = |x: f32| f64::from(f16::from_f32(x).to_f32());
        for tt in 0..t {
            for h in 0..24 {
                let (kvh, j) = (h / 3, h % 3);
                let before = pos + tt + 1 - window;
                let score = |x: usize| {
                    let key = &keys[row(x) * 1024 + kvh * 128..][..128];
                    let dot: f64 = (0..128).map(|d| f64::from(q[(tt * 24 + h) * 128 + d]) * value(key[d])).sum();
                    f64::from(scale) * dot - f64::from(qp[tt * 32 + h])
                };
                let scores: Vec<f64> = (0..before).map(score).collect();
                let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - most).exp()).sum();
                for c in 0..4 {
                    let pair = ((j * t + tt) * 32 + 4 * kvh + c) * 2;
                    let (m, l) = (f64::from(ml[pair]), f64::from(ml[pair + 1]));
                    let lse = (m + l.ln(), most + sum.ln());
                    assert!((lse.0 - lse.1).abs() < 1e-4, "token {tt} head {h}: {lse:?}");
                }
                let l = f64::from(ml[((j * t + tt) * 32 + 4 * kvh) * 2 + 1]);
                for d in 0..128 {
                    let want: f64 = (0..before)
                        .map(|x| (scores[x] - most).exp() * value(values[row(x) * 1024 + kvh * 128 + d]))
                        .sum::<f64>()
                        / sum;
                    let got = f64::from(acc[tt * 3072 + 1024 * j + 128 * (d / 16) + 16 * kvh + d % 16]) / l;
                    assert!((got - want).abs() < 2e-3, "token {tt} head {h} dimension {d}: {got} for {want}");
                }
            }
        }
    }

    /// `flash` of a window, which merges `far`'s softmax of the positions before it, gives `flash`'s output of all of
    /// them, to the f16 that the weights are taken in. The profiles are 0. It runs where a GPU is.
    #[test]
    fn flash_of_a_window_and_far_before_it_is_flash_of_all() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 5u64;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let (t, pos, cap, window, scale) = (24usize, 2000usize, 2048usize, 1024usize, 0.3f32);
        let halves = |n: usize, u: &mut dyn FnMut() -> f32| (0..n).map(|_| f16::from_f32(u()).to_bits()).collect();
        let (kh, vh): (Vec<u16>, Vec<u16>) = (halves(cap * 1024, &mut u), halves(cap * 1024, &mut u));
        let (q, r): (Vec<f32>, Vec<f32>) = ((0..t * 3072).map(|_| u()).collect(), vec![0.0; t * 24 * 16]);
        let qp: Vec<f32> = (0..t * 96).map(|_| u()).collect();
        let (qg, rg, qpg) = (cuda.upload(&q).unwrap(), cuda.upload(&r).unwrap(), cuda.upload(&qp).unwrap());
        let (kc, vc) = (cuda.upload(&kh).unwrap(), cuda.upload(&vh).unwrap());
        let proj = cuda.alloc::<u32>((32 + 1024) * 8).unwrap();
        // Positions 0 to 1023, the ring's last 1024 rows, as a node's block 0.
        let (kb, vb) =
            (cuda.upload(&heads(&kh[1024 * 1024..])).unwrap(), cuda.upload(&heads(&vh[1024 * 1024..])).unwrap());
        let (mut acc, mut ml) = (cuda.alloc::<f32>(t * 3072).unwrap(), cuda.alloc::<f32>(t * 192).unwrap());
        let g = Grid::of([8, t.div_ceil(16), 1], [4, 8, 1]);
        let gf = Grid { threads: [4, 8, 3], ..g };
        for j in 0..3 {
            let at = [t, pos, 1, 0, 1, 0, window, 24, 0, j, 1].map(|x| x as u32);
            k.far(
                g, &qg, &qpg, &kb, &vb, &mut acc, &mut ml, at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7],
                at[8], at[9], at[10], scale,
            )
            .unwrap();
        }
        let mut outs = vec![];
        for (window, merged) in [(cap, 0), (window, 1)] {
            let mut out = cuda.alloc::<f32>(t * 3072).unwrap();
            let at = [t, pos, cap, window, 1024, 32, 24, 0, 48, merged].map(|x| x as u32);
            k.flash(
                gf, &qg, &rg, &qpg, &kc, &vc, &proj, &acc, &ml, &mut out, at[0], at[1], at[2], at[3], at[4], at[5],
                at[6], at[7], at[8], at[9], scale,
            )
            .unwrap();
            outs.push(out.read().unwrap());
        }
        let worst = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let most = outs[0].iter().map(|a| a.abs()).fold(0.0, f32::max);
        assert!(worst <= 1e-3 * most, "{worst} apart of {most}");
    }
}
