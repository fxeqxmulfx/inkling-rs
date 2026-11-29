//! What the threads of a place have of a loop: their channels, partial sums, and rows of the products of vectors with the
//! place's matrices.

use std::ops::Range;

use kernite_cpu::{Error, Grid, Items, Place, Rows, Shares, launch, launch_parts};
use kernite_graph_engine::Near;

use crate::cpu::dot_bf16;
use crate::cpu_batch::{Rows as Decoded, Tile, rows_dot};
use crate::cpu_math::Simd;

/// What a loop over a place's threads gives.
pub type Looped<T = ()> = Result<T, Error>;

/// Rows of `width` channels, of which each thread of a loop has its own channels, the same in each loop: so it finds them
/// in its own cache.
pub fn by_channels<T>(x: &mut [T], width: usize) -> Shares<'_, T> {
    Rows::new(x, width).by_columns(16)
}

/// Rows of `width` elements, of each those in `columns`.
pub fn at_columns<T>(x: &mut [T], width: usize, columns: Range<usize>) -> Rows<'_, T> {
    Rows::new(x, width).split_at_column(columns.end).0.split_at_column(columns.start).1
}

/// Partial sums, of which each thread of a loop has its own, `width` of them, at cache lines of its own.
pub struct Sums<'s> {
    all: &'s mut [f32],
    width: usize,
    stride: usize,
}

impl<'s> Sums<'s> {
    /// Sums for `threads` threads, in `scratch`.
    pub fn new(scratch: &'s mut [f32], threads: usize, width: usize) -> Sums<'s> {
        let stride = width.next_multiple_of(32);
        Sums { all: &mut scratch[..stride * threads], width, stride }
    }

    /// The threads', a row for each.
    fn each(&mut self) -> Shares<'_, f32> {
        Rows::new(self.all, self.stride).by_rows(1)
    }

    /// The sums over the threads, into `out`.
    fn total(&self, out: &mut [f32]) {
        let out = &mut out[..self.width];
        out.fill(0.0);
        for of_thread in self.all.chunks_exact(self.stride.max(1)) {
            for (sum, part) in out.iter_mut().zip(of_thread) {
                *sum += part;
            }
        }
    }
}

/// Runs `f` on each thread of `grid`, given its place, its sums, which are zero, and its part of `of`; and gives the sums
/// over the threads, in `out`.
pub fn summed<S: kernite_cpu::Split>(
    grid: Grid, mut sums: Sums, out: &mut [f32], of: S, f: impl Fn(&Place, &mut [f32], S::Part) + Sync,
) -> Looped {
    let width = sums.width;
    launch_parts(grid, (sums.each(), of), |at, (mut sums, of)| {
        // one row is the thread's, or none, where the sums are none
        let row = sums.rows().start;
        let mine = &mut sums.row_mut(row).unwrap_or_default()[..width];
        mine.fill(0.0);
        f(at, mine, of)
    })?;
    sums.total(out);
    Ok(())
}

/// Rows of a BF16 matrix, `k` values each, on a place's node.
pub struct Matrix {
    pub w: Near<u16>,
    pub k: usize,
}

impl Matrix {
    pub fn rows(&self) -> usize {
        self.w.len() / self.k
    }

    /// All but the last `n`.
    pub fn but(&self, n: usize) -> Bf16<'_> {
        Bf16 { w: &self.w[..(self.rows() - n) * self.k], k: self.k }
    }
}

/// Rows of a BF16 matrix, `k` values each.
#[derive(Clone, Copy)]
pub struct Bf16<'m> {
    w: &'m [u16],
    k: usize,
}

impl<'m> Bf16<'m> {
    pub fn rows(&self) -> usize {
        self.w.len() / self.k
    }

    #[inline]
    fn row(&self, r: usize) -> &'m [u16] {
        &self.w[r * self.k..(r + 1) * self.k]
    }
}

/// Where the rows of several tokens are, of those one after another: token t's is row (first + t) % of.
#[derive(Clone, Copy)]
pub struct Ring {
    pub first: usize,
    pub of: usize,
}

impl Ring {
    /// Token t's is row t.
    pub const PLAIN: Ring = Ring { first: 0, of: usize::MAX };

    /// Token t's row.
    #[inline]
    pub fn at(&self, t: usize) -> usize {
        (self.first + t) % self.of
    }
}

/// A product of several tokens' vectors with a matrix: for each token t, y[t][r] = row r . x[t]. Token t's x is at
/// t * xw of `x`, and its y in its row of `y`, by `ring`, a column for each row of the matrix.
pub struct Product<'a> {
    pub m: Bf16<'a>,
    pub x: &'a [f32],
    pub xw: usize,
    pub y: Rows<'a, f32>,
    pub ring: Ring,
}

/// Rows of a matrix that a thread takes at a time: 2 rows (9 KB of weights for k = 2304) for one token, whose time is the
/// memory's, and 12 for several tokens, whose time is the kernels' (a multiple of 3, the rows of a tile).
fn chunk_rows(nt: usize) -> usize {
    if nt == 1 { 2 } else { 12 }
}

/// Computes the products for `nt` tokens: the threads take chunks of rows of the first, then of the next.
pub fn products<const N: usize>(grid: Grid, simd: Simd, nt: usize, of: [Product; N]) -> Looped {
    let ch = chunk_rows(nt);
    assert!(nt > 0);
    let of = of.map(|p| {
        let (rows, columns) = (p.m.rows(), p.y.columns());
        assert!(columns.len() == rows && p.x.len() >= (nt - 1) * p.xw + p.m.k, "{rows} rows into {columns:?}");
        (p.m, p.x, p.xw, p.ring, columns.start, Items::new(rows.div_ceil(ch), p.y.by_columns(ch)))
    });
    launch(grid, |_| {
        let mut decoded = None;
        for (m, x, xw, ring, first, items) in &of {
            let x_of = |t: usize| &x[t * xw..t * xw + m.k];
            for (_, mut y) in items {
                let r0 = y.columns().start - first;
                if nt == 1 || m.k > 4096 {
                    for t in 0..nt {
                        for (y, r) in y.row_mut(ring.at(t)).expect("the token's row").iter_mut().zip(r0..) {
                            *y = dot_bf16(m.row(r), x_of(t));
                        }
                    }
                } else {
                    let decoded = decoded.get_or_insert_with(|| Decoded([0.0; 3 * 4096]));
                    chunk_product(simd, nt, m, x_of, r0, &mut y, ring, decoded);
                }
            }
        }
    })
}

/// The rows from `r0` on of a product, as many as `y` has columns, for several tokens: 3 rows are decoded at a time, and
/// taken with 4 tokens at a time.
#[allow(clippy::too_many_arguments)]
fn chunk_product<'x>(
    simd: Simd, nt: usize, m: &Bf16, x_of: impl Fn(usize) -> &'x [f32], r0: usize, y: &mut Rows<f32>, ring: &Ring, decoded: &mut Decoded,
) {
    let (k, rows) = (m.k, y.columns().len());
    assert!(nt <= 96 && k.is_multiple_of(8), "{nt} tokens, rows of {k}");
    let mut acc = [Tile([0.0; 96]); 24];
    let acc = &mut acc[..nt.div_ceil(4)];
    let mut xs = [std::ptr::null::<f32>(); 96];
    for (t, x) in xs[..nt].iter_mut().enumerate() {
        *x = x_of(t).as_ptr();
    }
    let mut out = [0f32; 3 * 96];
    for j in (0..rows).step_by(3) {
        let g = (rows - j).min(3);
        for (i, row) in decoded.0.chunks_exact_mut(4096).enumerate().take(g) {
            simd.bf16_row(m.row(r0 + j + i), &mut row[..k]);
        }
        // SAFETY: the rows, at a multiple of 32 as Decoded is, and the tokens hold k values each, a multiple of 8; the CPU
        // has AVX2 and FMA (simd)
        unsafe { rows_dot(decoded.0.as_ptr(), g, k / 8, &xs[..nt], acc, &mut out[..g * nt]) };
        for t in 0..nt {
            let y = &mut y.row_mut(ring.at(t)).expect("the token's row")[j..j + g];
            for (i, y) in y.iter_mut().enumerate() {
                *y = out[i * nt + t];
            }
        }
    }
}
