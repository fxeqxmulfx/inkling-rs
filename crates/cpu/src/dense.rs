//! BF16 matrices of which a node holds rows: the vocabulary head's that the GPU's memory has no room for. A row is `k`
//! values, a multiple of 32, as the checkpoint keeps them: a BF16 is the high half of its float.

use std::ops::Deref;

use kernite_cpu::{Error, Grid, Items, Rows, launch};

/// The rows that a thread takes at a time.
const TILE: usize = 64;

/// Rows of a BF16 matrix, `[rows][k]`, in memory `M`.
pub struct Matrix<M> {
    w: M,
    k: usize,
}

impl<M: Deref<Target = [u16]> + Sync> Matrix<M> {
    /// The rows that `w` holds, each of `k` values, a multiple of 32.
    pub fn new(w: M, k: usize) -> Matrix<M> {
        assert!(k > 0 && k.is_multiple_of(32) && w.len().is_multiple_of(k), "rows of {k} values in {}", w.len());
        Matrix { w, k }
    }

    /// How many rows it has.
    pub fn rows(&self) -> usize {
        self.w.len() / self.k
    }

    /// `y[r]`, row `r` times `x`, of each row, on the threads of `grid`, each taking [`TILE`] rows at a time.
    pub fn product(&self, grid: Grid<'_>, x: &[f32], y: &mut [f32]) -> Result<(), Error> {
        let (rows, k) = (self.rows(), self.k);
        assert!(
            x.len() == k && y.len() == rows,
            "{rows} rows of {k} values, not {} values and {} rows",
            x.len(),
            y.len()
        );
        let items = Items::new(rows.div_ceil(TILE), Rows::new(y, rows).by_tiles(1, TILE));
        launch(grid, |_| {
            for (_, mut tile) in &items {
                let at = tile.columns();
                let w = self.w.get(at.start * k..at.end * k).unwrap_or_default();
                kernels::rows(w, x, tile.row_mut(0).unwrap_or_default());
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

    /// `y[r]`, row `r` of `w` times `x`, of rows of BF16 values as many as `x` has floats, a multiple of 32: as many
    /// rows as `y` has room for, while `w` has them.
    ///
    /// Each 8 values widen to words and shift up to floats, which 4 chains of FMAs take, 32 values a round.
    pub extern "sysv64" fn rows(w: &[u16], x: &[f32], y: &mut [f32]) {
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
        lea(end, [i + 32]);
        cmp(end, w.len);
        ja(done);
        for c in 0..4 {
            vpmovzxwd(t, [w + i * 2 + 16 * c]);
            vpslld(t, t, 16);
            vfmadd231ps(a[c], t, [x + k * 4 + 32 * c]);
        }
        add(i, 32);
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
        let m = Matrix::new(w.clone(), k);
        let mut y = vec![0.0; rows];
        let grid = Grid::new(1, 3).spin(Duration::from_millis(1));
        m.product(grid, &x, &mut y).unwrap();
        for (r, &got) in y.iter().enumerate() {
            let want: f64 =
                w[r * k..(r + 1) * k].iter().zip(&x).map(|(&w, &x)| f64::from(value(w)) * f64::from(x)).sum();
            assert!((f64::from(got) - want).abs() <= 1e-4 * want.abs().max(1.0), "row {r}: {got} for {want}");
        }
    }
}
