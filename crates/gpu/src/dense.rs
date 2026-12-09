//! The dense products of a token: a BF16 matrix, as the checkpoint stores it, times an f32 vector, which the product
//! may norm first.

#[kernite_macros::kernels]
pub mod kernels {
    /// `y[r]`, the dot product of row `r` of `w` and the input, for each `r < rows`. The input is `x`, `quads` runs of 8
    /// floats, of `P = 0`; `x / sqrt(mean(x²) + eps) g` of `P = 1`; and of `P = 2` two halves, `x` and `x2`, each normed
    /// so by its own mean and `g`. A row is `max(P, 1) quads` runs of 8 BF16 values, of 16 bytes, which `w` holds as
    /// words, two values each, the first in the low half: of `P = 2`, those of `x`, then those of `x2`.
    ///
    /// A block has `R` rows, the `ctaid.y`th `R`, and whole warps, 16 at most, which share each row: thread `tid.x`
    /// sums its runs `tid.x` and every `ntid.x` after, a run of each row at a time, so that a warp reads 512 bytes of a
    /// row at once, and a short matrix has as many warps reading as a tall one; and, of a normed input, its runs'
    /// squares and the runs times `g`. Then the lanes trade halves of their sums by shuffles until each has its own
    /// row's, `tid.x % R`, and add up those of the lanes of the same row; the warps' sums meet in shared memory, and the
    /// first `R` threads add them up, scale them by the inputs' norms and write them. A block whose rows are not all
    /// below `rows` sums none.
    ///
    /// A grid of more than one block along z makes as many products, `products`, side by side: product `ctaid.z` has rows
    /// `ctaid.z rows` on of `w` and of `y`, and its inputs `zx` runs of 8 on in `x`, and `zx2` in `x2`, of the `xs`
    /// runs `x` has and the `xs2` of `x2`: a run past them is 0. So do a block's rows from `second` on, and again
    /// from `third`, which are multiples of `R`, with `g` `zg` runs on, of the `gs` it has: three inputs of one
    /// matrix's rows, each its own norm.
    ///
    /// A block takes `T` tokens, `ctaid.x` and those a grid's width after it, `nctaid.x` apart, of the `tokens` there
    /// are: token `i`'s inputs are `i tx` runs on in `x` and `i tx2` in `x2`, of the `xs` and `xs2` runs that the two
    /// have, and its products `i ty` floats on in `y`, of which a product's rows past `ty` are not written. It reads
    /// each run of its rows once for all its tokens, and sums each token's products as a block of one token sums them,
    /// in the same order, so that they are the same whatever `T` is. Its sums, `(1 + P / 2) R T`, are 64 at most.
    #[instances(
        (2, 0, 1), (4, 0, 1), (8, 0, 1), (32, 0, 1), (2, 1, 1), (4, 1, 1), (8, 1, 1), (32, 1, 1), (2, 2, 1),
        (8, 2, 1), (32, 2, 1), (8, 0, 4), (8, 0, 8), (32, 1, 2), (4, 0, 2)
    )]
    pub extern "ptx-kernel" fn gemv<const R: usize, const P: usize, const T: usize>(
        w: *const u32,
        x: *const f32,
        x2: *const f32,
        g: *const f32,
        y: *mut f32,
        rows: u32,
        quads: u32,
        eps: f32,
        zx: u32,
        zx2: u32,
        xs: u32,
        xs2: u32,
        products: u32,
        second: u32,
        third: u32,
        zg: u32,
        gs: u32,
        tx: u32,
        tx2: u32,
        ty: u32,
        tokens: u32,
    ) {
        let sums: shared<[f32; 512]>;
        let sums2: shared<[f32; 512]>;
        let squares: shared<[f32; 1024]>;
        let (t, size, row, z, first, width, token): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(first, ctaid.x);
        mov.u32(width, nctaid.x);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        mov.u32(row, ctaid.y);
        mul.lo.u32(row, row, R as u32);
        mov.u32(z, ctaid.z);
        // Of each token, the sums of each row, of the first half and of the second, and the squares of each half:
        // token `k`'s sum of row `r` of half `h` is `acc[(k (1 + P / 2) + h) R + r]`, and its squares `ss[2 k + h]`.
        let acc: [f32; 64];
        let ss: [f32; 16];
        for k in 0..T {
            for h in 0..2 {
                mov.f32(ss[2 * k + h], 0.0);
            }
            for h in 0..1 + P / 2 {
                for r in 0..R {
                    mov.f32(acc[(k * (1 + P / 2) + h) * R + r], 0.0);
                }
            }
        }
        let (q, e, last): (u32, u32, u32);
        let past: pred;
        // Which of the three inputs the block's rows take: before `second`, before `third`, or from it on.
        let ins: [pred; 3];
        setp.lt.u32(ins[0], row, second);
        setp.lt.u32(ins[1], row, third);
        setp.ge.and.u32(ins[1], row, second, ins[1]);
        setp.ge.u32(ins[2], row, third);
        add.u32(last, row, R as u32 - 1);
        setp.ge.u32(past, last, rows);
        if past {
            bra(summed);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(summed);
        }
        for h in 0..1 + P / 2 {
            mov.u32(q, t);
            label(top);
            setp.ge.u32(past, q, quads);
            if past {
                bra(half_summed);
            }
            // Each token's run of 8 inputs, `xv[8 k]` on, of which the block's alone loads.
            let xv: [f32; 64];
            let (at_x, xq, xt): (u64, u32, u32);
            let has: pred;
            for i in 0..8 * T {
                mov.f32(xv[i], 0.0);
            }
            for k in 0..T {
                let o = 8 * k;
                mad.lo.u32(token, width, k as u32, first);
                if h == 0 {
                    // The run of each input, of which the block's alone loads.
                    mad.lo.u32(xq, z, zx, q);
                    mad.lo.u32(xt, token, tx, xq);
                    for j in 0..3 {
                        setp.ge.u32(has, xt, xs);
                        if has {
                            bra(past_x);
                        }
                        mad.wide.u32(at_x, xt, 32, x);
                        if ins[j] {
                            ld.global.nc.v4.f32((xv[o], xv[o + 1], xv[o + 2], xv[o + 3]), [at_x]);
                            ld.global.nc.v4.f32((xv[o + 4], xv[o + 5], xv[o + 6], xv[o + 7]), [at_x + 16]);
                        }
                        add.u32(xt, xt, zx);
                    }
                    label(past_x);
                } else {
                    mad.lo.u32(xq, z, zx2, q);
                    mad.lo.u32(xt, token, tx2, xq);
                    setp.lt.u32(has, xt, xs2);
                    mad.wide.u32(at_x, xt, 32, x2);
                    if has {
                        ld.global.nc.v4.f32((xv[o], xv[o + 1], xv[o + 2], xv[o + 3]), [at_x]);
                        ld.global.nc.v4.f32((xv[o + 4], xv[o + 5], xv[o + 6], xv[o + 7]), [at_x + 16]);
                    }
                }
            }
            if P > 0 {
                let gv: [f32; 8];
                let (at_g, gq): (u64, u32);
                for i in 0..8 {
                    mov.f32(gv[i], 0.0);
                }
                mov.u32(gq, q);
                for j in 0..3 {
                    setp.ge.u32(has, gq, gs);
                    if has {
                        bra(past_g);
                    }
                    mad.wide.u32(at_g, gq, 32, g);
                    if ins[j] {
                        ld.global.nc.v4.f32((gv[0], gv[1], gv[2], gv[3]), [at_g]);
                        ld.global.nc.v4.f32((gv[4], gv[5], gv[6], gv[7]), [at_g + 16]);
                    }
                    add.u32(gq, gq, zg);
                }
                label(past_g);
                for k in 0..T {
                    for i in 0..8 {
                        fma.rn.f32(ss[2 * k + h], xv[8 * k + i], xv[8 * k + i], ss[2 * k + h]);
                        mul.rn.f32(xv[8 * k + i], xv[8 * k + i], gv[i]);
                    }
                }
            }
            for r in 0..R {
                let (p, at_w): (u32, u64);
                add.u32(p, row, r as u32);
                mad.lo.u32(p, z, rows, p);
                if P == 2 {
                    mad.lo.u32(p, p, 2, h as u32);
                }
                mad.lo.u32(e, p, quads, q);
                mad.wide.u32(at_w, e, 16, w);
                let v: [u32; 4];
                ld.global.nc.v4.u32((v[0], v[1], v[2], v[3]), [at_w]);
                for j in 0..4 {
                    let (lo, hi): (f32, f32);
                    let b: u32;
                    shl.b32(b, v[j], 16);
                    mov.b32(lo, b);
                    and.b32(b, v[j], 0xffff0000);
                    mov.b32(hi, b);
                    for k in 0..T {
                        let a = (k * (1 + P / 2) + h) * R + r;
                        fma.rn.f32(acc[a], lo, xv[8 * k + 2 * j], acc[a]);
                        fma.rn.f32(acc[a], hi, xv[8 * k + 2 * j + 1], acc[a]);
                    }
                }
            }
            add.u32(q, q, size);
            bra(top);
            label(half_summed);
        }
        label(summed);
        // Of each token, each round halves the sums a lane has: it keeps the half of its rows whose bit is its own, and
        // adds the other lane's sums of them, which takes the half it gives. Then the lanes of a row add up their sums,
        // and of a normed input all the lanes their squares.
        for k in 0..T {
            for h in 0..1 + P / 2 {
                let a = (k * (1 + P / 2) + h) * R;
                for half in [16usize, 8, 4, 2, 1] {
                    if half < R {
                        let (bit, mine): (u32, pred);
                        and.b32(bit, t, half as u32);
                        setp.ne.u32(mine, bit, 0);
                        for i in 0..half {
                            let (keep, give, got): (f32, f32, f32);
                            selp.f32(keep, acc[a + i + half], acc[a + i], mine);
                            selp.f32(give, acc[a + i], acc[a + i + half], mine);
                            shfl.sync.bfly.b32(got, give, half as u32, 31, 0xffffffff);
                            add.rn.f32(acc[a + i], keep, got);
                        }
                    }
                }
                for apart in [1usize, 2, 4, 8, 16] {
                    let got: f32;
                    if apart >= R {
                        shfl.sync.bfly.b32(got, acc[a], apart as u32, 31, 0xffffffff);
                        add.rn.f32(acc[a], acc[a], got);
                    }
                    if P > 0 {
                        shfl.sync.bfly.b32(got, ss[2 * k + h], apart as u32, 31, 0xffffffff);
                        add.rn.f32(ss[2 * k + h], ss[2 * k + h], got);
                    }
                }
            }
        }
        // A token at a time: each thread's sums at `tid.x` of the shared sums; the first `R` threads add up each row's,
        // and of a normed input the first lane's squares of each warp, and write them; then the next token's sums take
        // the places of these, and its products are a grid's width on.
        let (base, base2, base_s, mine, round): (u32, u32, u32, u32, u32);
        mov.u32(base, sums);
        mov.u32(base2, sums2);
        mov.u32(base_s, squares);
        let (total, v): (f32, f32);
        let totals: [f32; 2];
        let (j, at): (u32, u32);
        let (own, at_y): (u32, u64);
        mov.u32(round, 0);
        mov.u32(token, first);
        label(each_token);
        setp.ge.u32(past, round, T as u32);
        if past {
            bra(done);
        }
        setp.ge.u32(past, t, 512);
        if past {
            bra(stored);
        }
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], acc[0]);
        if P == 2 {
            mad.lo.u32(mine, t, 4, base2);
            st.shared.f32([mine], acc[R]);
        }
        if P > 0 {
            for h in 0..1 + P / 2 {
                add.u32(mine, t, 512 * h as u32);
                mad.lo.u32(mine, mine, 4, base_s);
                st.shared.f32([mine], ss[h]);
            }
        }
        label(stored);
        bar.sync(0);
        setp.ge.u32(past, t, R as u32);
        if past {
            bra(written);
        }
        for h in 0..1 + P / 2 {
            mov.f32(totals[h], 0.0);
            mov.u32(j, t);
            label(adding);
            setp.ge.u32(past, j, size);
            if past {
                bra(added);
            }
            setp.ge.u32(past, j, 512);
            if past {
                bra(added);
            }
            if h == 0 {
                mad.lo.u32(at, j, 4, base);
            } else {
                mad.lo.u32(at, j, 4, base2);
            }
            ld.shared.f32(v, [at]);
            add.rn.f32(totals[h], totals[h], v);
            add.u32(j, j, 32);
            bra(adding);
            label(added);
        }
        mov.f32(total, totals[0]);
        if P > 0 {
            // Each half's sum times the inverse of its rms, `1 / sqrt(squares / k + eps)`.
            let (f, sq): (f32, f32);
            let k: u32;
            shl.b32(k, quads, 3);
            cvt.rn.f32.u32(f, k);
            mov.f32(total, 0.0);
            for h in 0..1 + P / 2 {
                mov.f32(sq, 0.0);
                for warp in 0..16 {
                    let has: pred;
                    setp.lt.u32(has, 32 * warp as u32, size);
                    if has {
                        ld.shared.f32(v, [base_s + 4 * (512 * h + 32 * warp) as u32]);
                        add.rn.f32(sq, sq, v);
                    }
                }
                div.rn.f32(sq, sq, f);
                add.rn.f32(sq, sq, eps);
                sqrt.rn.f32(sq, sq);
                div.rn.f32(v, totals[h], sq);
                add.rn.f32(total, total, v);
            }
        }
        // Only a row below `rows`, of a product below `products`, of a token below `tokens`.
        add.u32(own, row, t);
        setp.ge.u32(past, own, rows);
        if past {
            bra(written);
        }
        setp.ge.u32(past, z, products);
        if past {
            bra(written);
        }
        setp.ge.u32(past, token, tokens);
        if past {
            bra(written);
        }
        mad.lo.u32(own, z, rows, own);
        setp.ge.u32(past, own, ty);
        if past {
            bra(written);
        }
        mad.lo.u32(own, token, ty, own);
        mad.wide.u32(at_y, own, 4, y);
        st.global.f32([at_y], total);
        label(written);
        bar.sync(0);
        for i in 0..(T - 1) * (1 + P / 2) * R {
            mov.f32(acc[i], acc[i + (1 + P / 2) * R]);
        }
        for i in 0..2 * (T - 1) {
            mov.f32(ss[i], ss[i + 2]);
        }
        add.u32(token, token, width);
        add.u32(round, round, 1);
        bra(each_token);
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::kernels::Kernels;

    /// The products of `gemv` are within the rounding of f32 of the matrix's times the input, normed or not, of each
    /// count of rows a block; and a block of 2, 4 or 8 tokens gives each token's, bit for bit, as a block of one, of a
    /// count of tokens that is not a multiple of them, past whose products it writes nothing. It runs where a GPU is.
    #[test]
    fn a_block_of_tokens_sums_each_as_a_block_of_one() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the kernel is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let mut s = 11u64;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        const BEYOND: f32 = 12345.0;
        let (rows, eps) = (64, 1e-5);
        for (cols, tokens) in [(2304usize, 11usize), (3072, 3), (9216, 5)] {
            let halves: Vec<u16> = (0..rows * cols).map(|_| (u().to_bits() >> 16) as u16).collect();
            let words: Vec<u32> = halves.chunks(2).map(|h| h[0] as u32 | (h[1] as u32) << 16).collect();
            let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
            let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
            let (w, xg, gg) = (cuda.upload(&words).unwrap(), cuda.upload(&x).unwrap(), cuda.upload(&g).unwrap());
            let threads = 32 * cols.div_ceil(256).clamp(1, 16);
            let quads = (cols / 8) as u32;
            let run = |r: usize, p: usize, t: usize| -> Vec<f32> {
                let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows]).unwrap();
                let grid = Grid {
                    blocks: [tokens.div_ceil(t) as u32, (rows / r) as u32, 1],
                    threads: [threads as u32, 1, 1],
                    shared: 0,
                };
                let (rw, xs, n, one) = (rows as u32, tokens as u32 * quads, tokens as u32, u32::MAX);
                macro_rules! go {
                    ($r:literal, $p:literal, $t:literal) => {
                        k.gemv::<$r, $p, $t>(
                            grid, &w, &xg, &xg, &gg, &mut y, rw, quads, eps, 0, 0, xs, 0, 1, one, one, 0, quads, quads,
                            quads, rw, n,
                        )
                    };
                }
                match (r, p, t) {
                    (2, 0, 1) => go!(2, 0, 1),
                    (4, 0, 1) => go!(4, 0, 1),
                    (8, 0, 1) => go!(8, 0, 1),
                    (32, 0, 1) => go!(32, 0, 1),
                    (2, 1, 1) => go!(2, 1, 1),
                    (4, 1, 1) => go!(4, 1, 1),
                    (8, 1, 1) => go!(8, 1, 1),
                    (32, 1, 1) => go!(32, 1, 1),
                    (8, 0, 4) => go!(8, 0, 4),
                    (8, 0, 8) => go!(8, 0, 8),
                    (32, 1, 2) => go!(32, 1, 2),
                    (4, 0, 2) => go!(4, 0, 2),
                    _ => unreachable!(),
                }
                .unwrap();
                y.read().unwrap()
            };
            for p in [0, 1] {
                // Each token's products and the sum of the magnitudes of their terms, in f64.
                let mut want = vec![(0.0f64, 0.0f64); tokens * rows];
                for (i, row) in want.iter_mut().enumerate() {
                    let (tok, r) = (i / rows, i % rows);
                    let xt = &x[tok * cols..(tok + 1) * cols];
                    let norm = if p == 1 {
                        1.0 / (xt.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / cols as f64 + eps as f64).sqrt()
                    } else {
                        1.0
                    };
                    for (c, &v) in xt.iter().enumerate() {
                        let wv = f32::from_bits((halves[r * cols + c] as u32) << 16) as f64;
                        let term = wv * v as f64 * if p == 1 { g[c] as f64 * norm } else { 1.0 };
                        *row = (row.0 + term, row.1 + term.abs());
                    }
                }
                for r in [2, 4, 8, 32] {
                    let got = run(r, p, 1);
                    for (i, &(want, size)) in want.iter().enumerate() {
                        let far = (got[i] as f64 - want).abs();
                        assert!(far <= 1e-5 * size, "{rows}x{cols}, P {p}, R {r}: {} of {want}, at {i}", got[i]);
                    }
                    assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{rows}x{cols}, P {p}, R {r}");
                }
            }
            // Each of a block's tokens as a block of one's, of the blocks of tokens that the engine and the drafter take.
            let blocks = [(8, 0, 4), (8, 0, 8), (32, 1, 2), (4, 0, 2)];
            for (r, p, t) in blocks.into_iter().filter(|&(r, _, t)| r * t < 64 || threads <= 384) {
                let what = format!("{rows}x{cols}, P {p}, R {r}, of {tokens} tokens, {t} a block");
                assert_eq!(run(r, p, t), run(r, p, 1), "{what}");
            }
        }
    }
}
