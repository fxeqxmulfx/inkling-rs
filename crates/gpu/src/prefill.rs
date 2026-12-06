//! The products of a prompt's tokens at once, on the tensor cores: `mma` of BF16 with f32 sums, which Ampere and
//! `sm_120` both have.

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
}
