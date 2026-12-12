//! A token drawn from the logits of each of a step's tokens, as a sampler of a temperature and a least share draws it,
//! on the GPU, which gives the host the token alone; and of a drafter's guess after a token, whether the draw takes it.

#[kernite_macros::kernels]
pub mod kernels {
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
