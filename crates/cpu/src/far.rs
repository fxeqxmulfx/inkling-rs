//! The attention of a token to the keys of a slot of full attention that the GPU's window has moved past, which the
//! host holds: blocks of rows of the slot's 8 kv heads' 128 f16 values, of K and of V, each kv head's values of each
//! row of a block a head's after another's, so that a head's keys are a run. A node takes chunks of the rows; each of its threads keeps the softmax of each kv head's 3 query heads over the chunks it
//! takes, as `partials` keeps a chunk's on the GPU, and the node merges its threads': the most score `m`, the sum `l`
//! of `e^(s - m)`, and the sum of the values weighed so, which `reduce` on the GPU merges with the GPU's chunks.

use std::ops::Range;

use kernite_cpu::{Error, Grid, Items, Rows, launch_parts};

/// The f16 values of a row of K or V: 8 kv heads of 128.
const ROW: usize = 1024;
/// The rows of a block, whose values are those of each kv head in turn: its 128 of each row, a row after another.
pub const BLOCK: usize = 1024;
/// The floats of the softmax of a kv head's 3 query heads: their most scores, their sums, and their values' sums.
const STATE: usize = 6 + 3 * 128;
/// A thread's floats: the softmax of each of the 8 kv heads, and the scores of a chunk's 128 keys of each query head.
pub const SCRATCH: usize = 8 * STATE + 3 * 128;

/// The softmax partials of a token's query heads, `q` `[24][128]`, over the keys and values `k` and `v`,
/// `[blocks][8][BLOCK][128]` and a row of 1024 after them, of the rows of each of `chunks`, 128 at most each, of one
/// block each, on the threads of `grid`.
/// Head `h`'s score of a key is `scale q[h] . k - sinks[h]`, as on the GPU. Of kv head `g`, the values' sum of query
/// head `3 g + j` goes to row `g` of `acc[j]`, `[8][128]`, and its most score and its sum to floats `j` and `3 + j` of
/// row `g` of `ml`, `[8][128]`: a sum of 0 where there is no key. `scratch` has [`SCRATCH`] floats for each thread; a
/// thread past them takes no chunk.
#[allow(clippy::too_many_arguments)]
pub fn partials(
    grid: Grid<'_>,
    q: &[f32],
    sinks: &[f32],
    scale: f32,
    [k, v]: [&[u16]; 2],
    chunks: &[Range<usize>],
    scratch: &mut [f32],
    acc: [&mut [f32]; 3],
    ml: &mut [f32],
) -> Result<(), Error> {
    assert!(q.len() == 24 * 128 && sinks.len() == 24, "{} queries' floats and {} sinks", q.len(), sinks.len());
    let rows = k.len().min(v.len()).saturating_sub(ROW) / ROW / BLOCK * BLOCK;
    let within = |c: &Range<usize>| c.is_empty() || c.start / BLOCK == (c.end - 1) / BLOCK;
    assert!(
        chunks.iter().all(|c| c.len() <= 128 && c.end <= rows && within(c)),
        "a chunk of more than 128 rows, or past {rows}, or of two blocks"
    );
    let q: Vec<f32> = q.iter().map(|x| x * scale).collect();
    // Each thread's softmax of each kv head has no key yet, and so has that of a thread that takes none.
    for thread in scratch.as_chunks_mut::<SCRATCH>().0 {
        for state in thread.as_chunks_mut::<STATE>().0 {
            state[..3].fill(f32::NEG_INFINITY);
            state[3..].fill(0.0);
        }
    }
    let items = Items::new(8 * chunks.len(), ());
    launch_parts(grid, Rows::new(scratch, SCRATCH).by_rows(1), |_, mut part| {
        let Some(mine) = part.row_mut(part.rows().start) else { return };
        let (states, s) = mine.split_at_mut(8 * STATE);
        let states = states.as_chunks_mut::<STATE>().0;
        for (i, ()) in &items {
            let (g, rows) = (i % 8, chunks.get(i / 8).cloned().unwrap_or_default());
            let (Some(state), Some(q), Some(sinks)) =
                (states.get_mut(g), q.get(g * 384..(g + 1) * 384), sinks.get(3 * g..3 * g + 3))
            else {
                continue;
            };
            // The kv head's 128 values of each row of the chunk, in a run in its block, and of V the 96 after, which
            // its last 32 dimensions' are as many from.
            let start = ((rows.start / BLOCK * 8 + g) * BLOCK + rows.start % BLOCK) * 128;
            let at = start..start + rows.len() * 128;
            let k = k.get(at.clone()).unwrap_or_default();
            let v = v.get(at.start..at.end + 96).unwrap_or_default();
            chunk(q, sinks, k, v, rows.len(), state, s);
        }
    })?;
    merge(scratch, acc, ml);
    Ok(())
}

/// Takes `count` keys and values into `state`, the softmax of a kv head's 3 query heads `q`, `[3][128]`, less their
/// `sinks`: `k` has 128 values of each key, and `v` so and 96 after. `s` is room for the scores.
fn chunk(q: &[f32], sinks: &[f32], k: &[u16], v: &[u16], count: usize, state: &mut [f32; STATE], s: &mut [f32]) {
    if count == 0 {
        return;
    }
    kernels::scores(q, k, s);
    let (ml, acc) = state.split_at_mut(6);
    let (m, l) = ml.split_at_mut(3);
    let rows = s.as_chunks_mut::<128>().0.iter_mut().zip(acc.as_chunks_mut::<128>().0);
    for (((row, acc), &sink), (m, l)) in rows.zip(sinks).zip(m.iter_mut().zip(l)) {
        let (keys, past) = row.split_at_mut(count.min(128));
        keys.iter_mut().for_each(|x| *x -= sink);
        past.fill(f32::NEG_INFINITY);
        let most = keys.iter().copied().fold(*m, f32::max);
        // What the state had, at the new most score.
        let alpha = (*m - most).exp();
        *l *= alpha;
        acc.iter_mut().for_each(|x| *x *= alpha);
        *m = most;
        kernels::exps(row, most);
        *l += row[..count.min(128)].iter().sum::<f32>();
    }
    for d in (0..128).step_by(32) {
        kernels::weigh(s, v.get(d..d + count * 128).unwrap_or_default(), &mut state[6 + d..]);
    }
}

/// Merges the threads' softmax in `scratch`, of each kv head, into `acc` and `ml`, as [`partials`] has them.
fn merge(scratch: &[f32], [acc0, acc1, acc2]: [&mut [f32]; 3], ml: &mut [f32]) {
    let (acc0, acc1, acc2, ml) = (
        acc0.as_chunks_mut::<128>().0,
        acc1.as_chunks_mut::<128>().0,
        acc2.as_chunks_mut::<128>().0,
        ml.as_chunks_mut::<128>().0,
    );
    let rows = acc0.iter_mut().zip(acc1.iter_mut()).zip(acc2.iter_mut()).zip(ml.iter_mut());
    for (g, (((a0, a1), a2), ml)) in rows.enumerate() {
        ml.fill(0.0);
        for (j, a) in [a0, a1, a2].into_iter().enumerate() {
            let (mut most, mut sum) = (f32::NEG_INFINITY, 0.0f32);
            a.fill(0.0);
            for thread in scratch.as_chunks::<SCRATCH>().0 {
                let Some(state) = thread.as_chunks::<STATE>().0.get(g) else { continue };
                let (m, l, acc) = (state[j], state[3 + j], &state[6 + 128 * j..6 + 128 * (j + 1)]);
                if l == 0.0 {
                    continue;
                }
                let top = most.max(m);
                let (old, new) = ((most - top).exp(), (m - top).exp());
                sum = sum * old + l * new;
                a.iter_mut().zip(acc).for_each(|(a, &x)| *a = *a * old + x * new);
                most = top;
            }
            (ml[j], ml[3 + j]) = (most, sum);
        }
    }
}

#[kernite_macros::kernels]
mod kernels {
    /// The sum of the 8 floats of `sum`, into its first; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// `e^x` in each lane of `x`, into `x`, for x in -87 to 88, by Cephes' expf as `situ`'s `em1` has it: `x = n ln 2 +
    /// r`, `e^r = 1 + r + r^2 p(r)`, and `e^x = e^r 2^n`; `n`, `r` and `y` are scratch.
    fn exp(x: ymm, n: ymm, r: ymm, y: ymm) {
        vmulps(n, x, [[std::f32::consts::LOG2_E; 8]]);
        vroundps(n, n, 8);
        vmovaps(r, x);
        vfnmadd231ps(r, n, [[0.693_359_4f32; 8]]);
        vfnmadd231ps(r, n, [[-2.121_944_4e-4f32; 8]]);
        vmovaps(y, [[1.987_569_1e-4f32; 8]]);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            vfmadd213ps(y, r, [[c; 8]]);
        }
        vmulps(x, r, r);
        vfmadd213ps(y, x, r);
        vcvtps2dq(n, n);
        vpaddd(n, n, [[127i32; 8]]);
        vpslld(n, n, 23);
        vfmadd231ps(n, y, n);
        vmovaps(x, n);
    }

    /// The scores of keys: `s[128 j + i]`, query `j` of `q`, `[3][128]`, times key `i`, f16 values `128 i` to `128 i +
    /// 127` of `k`: 128 keys at most, as many as `k` has rows of 128.
    ///
    /// Four keys at a time, whose 12 sums stay in registers with the queries' 3 vectors of each 8 dimensions, so that
    /// the loads of 4 rows are in flight at once and no sum waits for its last; then the keys left one at a time.
    pub extern "sysv64" fn scores(q: &[f32], k: &[u16], s: &mut [f32]) {
        let (i, e, end): (gpr, gpr, gpr);
        let t: ymm;
        let b: [ymm; 3];
        let a: [ymm; 12];
        cmp(q.len, 384);
        jb(done);
        zero(i);
        zero(e);
        label(four);
        lea(end, [i + 260]);
        cmp(end, s.len);
        ja(one);
        lea(end, [e + 512]);
        cmp(end, k.len);
        ja(one);
        for x in a {
            zero(x);
        }
        for d in 0..16 {
            for j in 0..3 {
                vmovups(b[j], [q + 512 * j + 32 * d]);
            }
            for n in 0..4 {
                vcvtph2ps(t, [k + e * 2 + 256 * n + 16 * d]);
                for j in 0..3 {
                    vfmadd231ps(a[4 * j + n], b[j], t);
                }
            }
        }
        // Of each query, the 4 keys' sums: pairs, then quads, of each half, and then the halves.
        for j in 0..3 {
            vhaddps(a[4 * j], a[4 * j], a[4 * j + 1]);
            vhaddps(a[4 * j + 2], a[4 * j + 2], a[4 * j + 3]);
            vhaddps(a[4 * j], a[4 * j], a[4 * j + 2]);
            vextractf128(t.xmm, a[4 * j], 1);
            vaddps(a[4 * j].xmm, a[4 * j].xmm, t.xmm);
            vmovups([s + i * 4 + 512 * j], a[4 * j].xmm);
        }
        add(i, 4);
        add(e, 512);
        jmp(four);
        label(one);
        lea(end, [i + 257]);
        cmp(end, s.len);
        ja(done);
        lea(end, [e + 128]);
        cmp(end, k.len);
        ja(done);
        for j in 0..3 {
            zero(a[j]);
        }
        for d in 0..16 {
            vcvtph2ps(t, [k + e * 2 + 16 * d]);
            for j in 0..3 {
                vfmadd231ps(a[j], t, [q + 512 * j + 32 * d]);
            }
        }
        for j in 0..3 {
            hsum(a[j], b[0]);
            vmovss([s + i * 4 + 512 * j], a[j].xmm);
        }
        add(i, 1);
        add(e, 128);
        jmp(one);
        label(done);
    }

    /// `e^(x - m)` of each float `x` of `s`, in place, 8 at a time, as many as `s` has; an exponent under -87 as -87.
    pub extern "sysv64" fn exps(s: &mut [f32], m: f32) {
        let (i, end): (gpr, gpr);
        let (mm, x, n, r, y): (ymm, ymm, ymm, ymm, ymm);
        vbroadcastss(mm, m);
        zero(i);
        label(each);
        lea(end, [i + 8]);
        cmp(end, s.len);
        ja(done);
        vmovups(x, [s + i * 4]);
        vsubps(x, x, mm);
        vmaxps(x, x, [[-87.0f32; 8]]);
        exp(x, n, r, y);
        vmovups([s + i * 4], x);
        add(i, 8);
        jmp(each);
        label(done);
    }

    /// `acc[128 j + d] += sum p[128 j + i] v_i[d]` of query `j` of 3 and dimension `d` of 32, of each value `i` of
    /// `v`, the first 32 f16 values of its elements `128 i` to `128 i + 127`: 128 at most, as many as `v` has rows of
    /// 128. `acc` has 288 floats at least.
    ///
    /// The 12 vectors of the sums stay in registers, and each value's 3 weights are broadcast once.
    pub extern "sysv64" fn weigh(p: &[f32], v: &[u16], acc: &mut [f32]) {
        let (i, e, end): (gpr, gpr, gpr);
        let t: ymm;
        let b: [ymm; 3];
        let a: [ymm; 12];
        cmp(acc.len, 288);
        jb(done);
        for j in 0..3 {
            for c in 0..4 {
                vmovups(a[4 * j + c], [acc + 512 * j + 32 * c]);
            }
        }
        zero(i);
        zero(e);
        label(key);
        lea(end, [i + 257]);
        cmp(end, p.len);
        ja(stored);
        lea(end, [e + 128]);
        cmp(end, v.len);
        ja(stored);
        for j in 0..3 {
            vbroadcastss(b[j], [p + i * 4 + 512 * j]);
        }
        for c in 0..4 {
            vcvtph2ps(t, [v + e * 2 + 16 * c]);
            for j in 0..3 {
                vfmadd231ps(a[4 * j + c], b[j], t);
            }
        }
        add(i, 1);
        add(e, 128);
        jmp(key);
        label(stored);
        for j in 0..3 {
            for c in 0..4 {
                vmovups([acc + 512 * j + 32 * c], a[4 * j + c]);
            }
        }
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// The f16 of `x`, rounded to nearest, for the values the test makes.
    fn half(x: f32) -> u16 {
        let bits = x.to_bits();
        let (sign, exp, man) = ((bits >> 16) & 0x8000, ((bits >> 23) & 0xff) as i32 - 127 + 15, bits & 0x7f_ffff);
        if exp <= 0 {
            return sign as u16;
        }
        let rounded = (man + 0x1000) >> 13;
        (sign | (((exp as u32) << 10) + rounded)) as u16
    }

    /// The value of f16 `h`, of normal numbers and 0.
    fn value(h: u16) -> f32 {
        let (sign, exp, man) = (u32::from(h & 0x8000) << 16, u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
        if exp == 0 {
            return 0.0;
        }
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (man << 13))
    }

    /// The partials of keys in uneven chunks, one empty, on 3 threads with room for 4, are each head's softmax over
    /// all of them, in f64, merged as `reduce` merges them.
    #[test]
    fn the_partials_are_the_softmax_of_the_chunks_keys() {
        let mut seed = 11u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32 % 2000) as f32 / 1000.0 - 1.0
        };
        let (k, v): (Vec<u16>, Vec<u16>) = (0..(BLOCK + 1) * ROW).map(|_| (half(next()), half(next()))).unzip();
        // Value `d` of kv head `g` of row `r` of the block.
        let at = |r: usize, g: usize, d: usize| (g * BLOCK + r) * 128 + d;
        let q: Vec<f32> = (0..24 * 128).map(|_| next()).collect();
        let sinks: Vec<f32> = (0..24).map(|_| next()).collect();
        let chunks = [0..128, 128..128, 128..200, 250..300];
        let scale = 0.25;
        let mut scratch = vec![f32::NAN; 4 * SCRATCH];
        let (mut a0, mut a1, mut a2, mut ml) = (vec![0.0; ROW], vec![0.0; ROW], vec![0.0; ROW], vec![0.0; ROW]);
        let grid = Grid::new(1, 3).spin(Duration::from_millis(1));
        partials(grid, &q, &sinks, scale, [&k, &v], &chunks, &mut scratch, [&mut a0, &mut a1, &mut a2], &mut ml)
            .unwrap();
        let keys: Vec<usize> = chunks.iter().flat_map(Clone::clone).collect();
        for h in 0..24 {
            let (g, j) = (h / 3, h % 3);
            let score = |r: usize| -> f64 {
                let dot: f64 = (0..128).map(|d| f64::from(q[h * 128 + d]) * f64::from(value(k[at(r, g, d)]))).sum();
                f64::from(scale) * dot - f64::from(sinks[h])
            };
            let most = keys.iter().map(|&r| score(r)).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = keys.iter().map(|&r| (score(r) - most).exp()).sum();
            let (m, l) = (f64::from(ml[g * 128 + j]), f64::from(ml[g * 128 + 3 + j]));
            // The partials' sum at the reference's most score.
            let l_at = l * (m - most).exp();
            assert!((l_at - sum).abs() <= 1e-4 * sum, "head {h}: sum {l_at} for {sum}");
            let acc = [&a0, &a1, &a2][j];
            for d in 0..128 {
                let want: f64 =
                    keys.iter().map(|&r| (score(r) - most).exp() * f64::from(value(v[at(r, g, d)]))).sum::<f64>() / sum;
                let got = f64::from(acc[g * 128 + d]) * (m - most).exp() / l_at;
                assert!((got - want).abs() <= 1e-4, "head {h} dimension {d}: {got} for {want}");
            }
        }
    }
}
