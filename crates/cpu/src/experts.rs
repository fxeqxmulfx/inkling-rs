//! A layer's experts at a NUMA node. Each node has a range of each expert's pairs of gate and up rows, whole groups of
//! 64, and the columns of down of them, so that a node gives its part of a token's output with no other node's
//! activations, and the parts are summed after.

use std::ops::{Deref, DerefMut, Range};
use std::thread;

use kernite_cpu::{Error, Grid, Items, Rows, launch};

use crate::{Format, position, situ};

/// Pairs of gate and up rows that a thread takes at once.
const PAIRS: usize = 32;
/// Rows of down that a thread takes at once.
const ROWS: usize = 16;

/// A layer's experts as the checkpoint has them: of each, `gate_up` `[2 pairs][n]`, gate `i` its row `2 i` and up `i`
/// its row `2 i + 1`, and `down` `[n][pairs]`, the codes and the scales of their rows, `[experts][rows][..]`; the
/// factor of each expert's gate_up and down, 1 for MXFP8; and the activation's `beta` and `lb`.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub format: Format,
    pub n: usize,
    pub pairs: usize,
    pub gate_up: [&'a [u8]; 2],
    pub down: [&'a [u8]; 2],
    pub factors: [&'a [f32]; 2],
    pub beta: f32,
    pub lb: f32,
}

/// A layer's experts at a node, of a range of the pairs of each, in the layout, in memory of type `B`.
pub struct Experts<B> {
    format: Format,
    n: usize,
    pairs: Range<usize>,
    /// `[expert][pairs / 8][16][laid n]`: block `b` is 8 gate rows and then their 8 up rows, of the pairs whose
    /// activations are at `8 b` to `8 b + 7` of the node's in the layouts' order.
    gate_up: B,
    /// `[expert][n][laid pairs]`, the columns of the node's pairs.
    down: B,
    factors: [Vec<f32>; 2],
    beta: f32,
    lb: f32,
}

impl<B: DerefMut<Target = [u8]>> Experts<B> {
    /// The experts of `source` at a node that has `pairs` of each, whole groups of 64, in memory that `take` gives,
    /// all zero, of the length it is given.
    pub fn new<E>(
        source: &Source,
        pairs: Range<usize>,
        mut take: impl FnMut(usize) -> Result<B, E>,
    ) -> Result<Self, E> {
        let Source { format, n, .. } = *source;
        let count = source.factors[0].len();
        let width = pairs.len();
        assert!(n.is_multiple_of(64) && pairs.start.is_multiple_of(64) && width.is_multiple_of(64));
        assert!(pairs.end <= source.pairs && source.factors[1].len() == count, "{pairs:?} of {} pairs", source.pairs);
        let ([qw, sw], lw) = (format.row(n), format.laid(n));
        assert!(
            source.gate_up[0].len() == count * 2 * source.pairs * qw
                && source.gate_up[1].len() == count * 2 * source.pairs * sw
        );
        let mut gate_up = take(count * 2 * width * lw)?;
        fill(&mut gate_up, lw, |row, out| {
            // Row `16 b + c` of an expert is the gate, for c < 8, or the up of the pair at position `8 b + c % 8`.
            let (e, row) = (row / (2 * width), row % (2 * width));
            let pair = pairs.start + position(8 * (row / 16) + row % 8);
            let at = e * 2 * source.pairs + 2 * pair + row % 16 / 8;
            format.lay(&source.gate_up[0][at * qw..][..qw], &source.gate_up[1][at * sw..][..sw], out);
        });
        let ([qd, sd], [qc, sc], [q0, s0]) = (format.row(source.pairs), format.row(width), format.row(pairs.start));
        assert!(source.down[0].len() == count * n * qd && source.down[1].len() == count * n * sd);
        let mut down = take(count * n * format.laid(width))?;
        fill(&mut down, format.laid(width), |row, out| {
            format.lay(&source.down[0][row * qd + q0..][..qc], &source.down[1][row * sd + s0..][..sc], out);
        });
        let factors = source.factors.map(<[f32]>::to_vec);
        Ok(Experts { format, n, pairs, gate_up, down, factors, beta: source.beta, lb: source.lb })
    }
}

/// Each row of `out`, of `width` bytes, laid out by `lay`, given its number, on as many threads as the system has.
fn fill(out: &mut [u8], width: usize, lay: impl Fn(usize, &mut [u8]) + Sync) {
    let rows = out.len() / width;
    let each = rows.div_ceil(thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    thread::scope(|s| {
        for (c, chunk) in out.chunks_mut(each * width).enumerate() {
            let lay = &lay;
            s.spawn(move || {
                for (r, out) in chunk.chunks_exact_mut(width).enumerate() {
                    lay(c * each + r, out);
                }
            });
        }
    });
}

impl<B: Deref<Target = [u8]> + Sync> Experts<B> {
    /// The pairs of each expert that the node has.
    pub fn pairs(&self) -> Range<usize> {
        self.pairs.clone()
    }

    /// The node's part of a token's output from `experts`, each an expert's number and its weight: into `out`, the sum
    /// of each's weight times its down rows, of the node's pairs, times their activations of the token's input `x`, in
    /// the layouts' order. `act` is room for the activations, a node's pairs of each expert. It is two launches of
    /// `grid`: of the gate and up rows and their activations, which a thread takes 32 pairs of one expert of at once,
    /// and of down, which a thread takes 16 rows of, of all the experts, at once.
    pub fn step(
        &self,
        grid: Grid<'_>,
        x: &[f32],
        experts: &[(usize, f32)],
        act: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), Error> {
        let (n, width) = (self.n, self.pairs.len());
        let (lw, ld) = (self.format.laid(n), self.format.laid(width));
        assert!(
            x.len() == n && out.len() == n && act.len() >= experts.len() * width,
            "{n} of {} experts",
            experts.len()
        );
        let act = &mut act[..experts.len() * width];
        let items = Items::new(experts.len() * width.div_ceil(PAIRS), Rows::new(act, width).by_tiles(1, PAIRS));
        launch(grid, |_| {
            let mut gu = [0.0; 2 * PAIRS];
            for (_, mut tile) in &items {
                let (rows, pairs) = (tile.rows(), tile.columns());
                let (e, _) = experts[rows.start];
                let gu = &mut gu[..2 * pairs.len()];
                self.format.rows(&self.gate_up[(e * 2 * width + 2 * pairs.start) * lw..], x, gu, 1, self.factors[0][e]);
                situ(gu, tile.row_mut(rows.start).unwrap_or_default(), self.beta, self.lb);
            }
        })?;
        let act = &*act;
        let items = Items::new(n.div_ceil(ROWS), Rows::new(out, n).by_tiles(1, ROWS));
        launch(grid, |_| {
            let mut h = [0.0; ROWS];
            for (_, mut tile) in &items {
                let rows = tile.columns();
                let mut sum = [0.0; ROWS];
                for (a, &(e, weight)) in act.chunks_exact(width).zip(experts) {
                    let h = &mut h[..rows.len()];
                    self.format.rows(&self.down[(e * n + rows.start) * ld..], a, h, 1, self.factors[1][e] * weight);
                    sum.iter_mut().zip(h).for_each(|(s, h)| *s += *h);
                }
                tile.row_mut(0).unwrap_or_default().copy_from_slice(&sum[..rows.len()]);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4::{e2m1, e4m3_abs};
    use crate::situ::tests::exact;
    use crate::tests::{bytes, floats};
    use crate::{mxfp8, order};

    /// Codes and scales of `rows` rows of `k` values of `format`, from a seed, and the value of each.
    fn matrix(format: Format, rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
        let [qw, sw] = format.row(k);
        let codes: Vec<u8> = bytes(seed, rows * qw).iter().map(|&c| if c & 0x7f == 0x7f { 0x7e } else { c }).collect();
        let scales: Vec<u8> = match format {
            Format::Nvfp4 => bytes(seed + 1, rows * sw).iter().map(|s| 0x20 + s % 0x20).collect(),
            Format::Mxfp8 => bytes(seed + 1, rows * sw).iter().map(|s| 120 + s % 8).collect(),
        };
        let value = |i: usize| match format {
            Format::Nvfp4 => f64::from(e2m1(codes[i / 2] >> (4 * (i % 2)) & 15)) * f64::from(e4m3_abs(scales[i / 16])),
            Format::Mxfp8 => f64::from(mxfp8::e4m3(codes[i])) * 2f64.powi(i32::from(scales[i / 32]) - 127),
        };
        let values = (0..rows * k).map(value).collect();
        (codes, scales, values)
    }

    /// A token's output from some experts, summed over the parts of the nodes that have the pairs `split`, is what the
    /// checkpoint's matrices give, of each format.
    #[test]
    fn the_nodes_parts_sum_to_the_output() {
        let (n, pairs, count) = (128, 192, 4);
        let (beta, lb) = (4.0, 25.0);
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let (gq, gs, gv) = matrix(format, count * 2 * pairs, n, 10);
            let (dq, ds, dv) = matrix(format, count * n, pairs, 20);
            let factors = [vec![0.5, 1.5, 1.0, 2.0], vec![1.0, 0.25, 3.0, 0.5]];
            let source = Source {
                format,
                n,
                pairs,
                gate_up: [&gq, &gs],
                down: [&dq, &ds],
                factors: [&factors[0], &factors[1]],
                beta,
                lb,
            };
            let x: Vec<f32> = floats(30, n).iter().map(|x| x / 16.0).collect();
            let experts = [(1, 0.3), (3, -0.7), (0, 0.125)];
            let mut want = vec![0.0; n];
            for &(e, weight) in &experts {
                let act: Vec<f64> = (0..pairs)
                    .map(|p| {
                        let row = |r: usize| {
                            let w = &gv[(e * 2 * pairs + r) * n..][..n];
                            let dot: f64 = w.iter().zip(&x).map(|(w, x)| w * f64::from(*x)).sum();
                            (dot * f64::from(factors[0][e])) as f32
                        };
                        exact(row(2 * p), row(2 * p + 1), beta, lb)
                    })
                    .collect();
                for (r, want) in want.iter_mut().enumerate() {
                    let w = &dv[(e * n + r) * pairs..][..pairs];
                    let dot: f64 = w.iter().zip(&act).map(|(w, a)| w * a).sum();
                    *want += f64::from(weight) * f64::from(factors[1][e]) * dot;
                }
            }
            let mut ordered = vec![0.0; n];
            order(&[&x], &mut ordered);
            for split in [&[0, 192][..], &[0, 128, 192], &[0, 64, 128, 192]] {
                let mut got = vec![0.0; n];
                for range in split.windows(2) {
                    let node = Experts::new(&source, range[0]..range[1], |len| Ok::<_, ()>(vec![0; len])).unwrap();
                    let (mut act, mut out) = (vec![f32::NAN; 8 * pairs], vec![f32::NAN; n]);
                    node.step(Grid::new(1, 3), &ordered, &experts, &mut act, &mut out).unwrap();
                    got.iter_mut().zip(&out).for_each(|(g, o)| *g += f64::from(*o));
                }
                let scale = want.iter().map(|w: &f64| w.abs()).fold(1.0, f64::max);
                for (r, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!((got - want).abs() <= 1e-5 * scale, "{format:?} {split:?} row {r}: {got} {want}");
                }
            }
        }
    }
}
