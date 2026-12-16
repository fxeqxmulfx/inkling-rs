//! BF16 matrices that a node holds where the GPU's memory has no room for them: rows of the vocabulary head, and the
//! attention's output projections. A row is `k` values, a multiple of 32, two a word, the first in the low half, as the
//! GPU's matrices have them: a BF16 is the high half of its float.

use std::ops::{Deref, Range};

use kernite_cpu::{Error, Grid, Items, Rows, launch};

/// The rows that a thread takes at a time, of a single input of many rows; of a batch, whose inputs each read them
/// from the core's cache, and of fewer rows, which the threads share more evenly so, [`SMALL_TILE`].
const TILE: usize = 64;
const SMALL_TILE: usize = 16;

/// Rows of a BF16 matrix, `[rows][k]`, two values a word, in memory `M`.
pub struct Matrix<M> {
    w: M,
    k: usize,
}

impl<M: Deref<Target = [u32]> + Sync> Matrix<M> {
    /// The rows that the words of `w` hold, each of `k` values, a multiple of 32.
    pub fn new(w: M, k: usize) -> Matrix<M> {
        assert!(k > 0 && k.is_multiple_of(32) && w.len().is_multiple_of(k / 2), "rows of {k} values in {}", w.len());
        Matrix { w, k }
    }

    /// How many rows it has.
    pub fn rows(&self) -> usize {
        self.w.len() / (self.k / 2)
    }

    /// Its words, row after row.
    pub fn words(&self) -> &[u32] {
        &self.w
    }

    /// `y[j][r]`, row `rows.start + r` times input `j` of `x`, `[t][k]`, of each of its rows `rows`, `y` being
    /// `[t][rows.len()]`, on the threads of `grid`, each taking [`TILE`] rows at a time or [`SMALL_TILE`].
    pub fn product(&self, grid: Grid<'_>, rows: Range<usize>, x: &[f32], y: &mut [f32]) -> Result<(), Error> {
        self.products(grid, [(rows, x, y)])
    }

    /// The products of each of `jobs`, its rows, inputs and products, as [`product`](Matrix::product) has them, in one
    /// launch: the threads take a job's tiles, and then the next's.
    pub fn products<const J: usize>(
        &self,
        grid: Grid<'_>,
        jobs: [(Range<usize>, &[f32], &mut [f32]); J],
    ) -> Result<(), Error> {
        let k = self.k;
        let jobs = jobs.map(|(rows, x, y)| {
            let (t, width) = (x.len() / k, rows.len());
            assert!(
                x.len() == t * k && y.len() == t * width && rows.end <= self.rows(),
                "rows {rows:?} of {} of {k} values, not {} values and {} products",
                self.rows(),
                x.len(),
                y.len()
            );
            let tile = if t == 1 && width >= 64 * TILE { TILE } else { SMALL_TILE };
            (rows.start, x, Items::new(width.div_ceil(tile), Rows::new(y, width).by_tiles(t, tile)))
        });
        launch(grid, |_| {
            for (first, x, items) in &jobs {
                for (_, mut tile) in items {
                    let at = tile.columns();
                    let w = self.w.get((first + at.start) * k / 2..(first + at.end) * k / 2).unwrap_or_default();
                    for (j, x) in x.chunks_exact(k).enumerate() {
                        kernels::rows(w, x, tile.row_mut(j).unwrap_or_default());
                    }
                }
            }
        })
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

    /// `y[r]`, row `r` of `w` times `x`, of rows of BF16 values two a word, as many as `x` has floats, a multiple of
    /// 32: as many rows as `y` has room for, while `w` has them.
    ///
    /// Each 8 values widen to words and shift up to floats, which 4 chains of FMAs take, 32 values a round.
    pub extern "sysv64" fn rows(w: &[u32], x: &[f32], y: &mut [f32]) {
        let (i, k, r, end): (gpr, gpr, gpr, gpr);
        let t: ymm;
        let a: [ymm; 4];
        zero(i);
        zero(r);
        label(row);
        lea(end, [r + 1]);
        cmp(end, y.len);
        ja(done);
        for c in 0..4 {
            zero(a[c]);
        }
        zero(k);
        label(round);
        lea(end, [k + 32]);
        cmp(end, x.len);
        ja(stored);
        lea(end, [i + 16]);
        cmp(end, w.len);
        ja(done);
        for c in 0..4 {
            vpmovzxwd(t, [w + i * 4 + 16 * c]);
            vpslld(t, t, 16);
            vfmadd231ps(a[c], t, [x + k * 4 + 32 * c]);
        }
        add(i, 16);
        add(k, 32);
        jmp(round);
        label(stored);
        vaddps(a[0], a[0], a[1]);
        vaddps(a[2], a[2], a[3]);
        vaddps(a[0], a[0], a[2]);
        hsum(a[0], t);
        vmovss([y + r * 4], a[0].xmm);
        add(r, 1);
        jmp(row);
        label(done);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// The value of BF16 `h`.
    fn value(h: u16) -> f32 {
        f32::from_bits(u32::from(h) << 16)
    }

    #[test]
    fn the_product_is_each_rows_sum_of_products() {
        let (rows, k) = (300, 2304);
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        // The high halves of floats of -2 to 2.
        let w: Vec<u16> =
            (0..rows * k).map(|_| (((next() % 512) as f32 / 128.0 - 2.0).to_bits() >> 16) as u16).collect();
        let x: Vec<f32> = (0..k).map(|_| (next() % 1000) as f32 / 500.0 - 1.0).collect();
        let words: Vec<u32> = w.as_chunks::<2>().0.iter().map(|&[a, b]| u32::from(a) | u32::from(b) << 16).collect();
        let m = Matrix::new(words, k);
        let grid = Grid::new(1, 3).spin(Duration::from_millis(1));
        // A single input of all the rows, and three of some, and both in one launch.
        let (x1, mut y1) = (x.clone(), vec![0.0; rows]);
        let (x3, mut y3) = (x.repeat(2), vec![0.0; 2 * 128]);
        m.products(grid, [(0..rows, &x1[..], &mut y1[..]), (100..228, &x3[..], &mut y3[..])]).unwrap();
        let mut single = vec![0.0; rows];
        m.product(grid, 0..rows, &x, &mut single).unwrap();
        assert_eq!(y1, single);
        assert_eq!(y3[..128], single[100..228]);
        assert_eq!(y3[128..], single[100..228]);
        for (t, at) in [(1, 0..rows), (3, 37..291)] {
            let x: Vec<f32> = (0..t * k).map(|i| x[(i * 7) % k] * if i < k { 1.0 } else { -0.5 }).collect();
            let mut y = vec![0.0; t * at.len()];
            m.product(grid, at.clone(), &x, &mut y).unwrap();
            for (i, &got) in y.iter().enumerate() {
                let (x, r) = (&x[i / at.len() * k..][..k], at.start + i % at.len());
                let want: f64 =
                    w[r * k..(r + 1) * k].iter().zip(x).map(|(&w, &x)| f64::from(value(w)) * f64::from(x)).sum();
                assert!((f64::from(got) - want).abs() <= 1e-4 * want.abs().max(1.0), "{t}, row {r}: {got} for {want}");
            }
        }
    }
}
