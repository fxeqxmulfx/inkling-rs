//! A layer's experts at a NUMA node. Each node has a range of each expert's pairs of gate and up rows, whole groups of
//! 64, and the columns of down of them, so that a node gives its part of a token's output with no other node's
//! activations, and the parts are summed after.

use std::ops::{Deref, DerefMut, Range};
use std::thread;

use kernite_cpu::{Error, Grid, Items, Rows, launch};

use crate::{Format, order, position, situ};

/// Pairs of gate and up rows that a thread takes at once of a batch's group.
const PAIRS: usize = 32;
/// Pairs of gate and up rows that a thread takes at once of an expert of a token's: so few that the few experts of a
/// token keep each of a node's threads busy to the end.
const BLOCK: usize = 8;
/// Rows of down that a thread takes at once.
const ROWS: usize = 16;
/// The floats of a cache line.
const LINE: usize = 16;
/// The tokens of each class of a batch's groups, which a product takes at once.
const CLASSES: [usize; 3] = [4, 2, 1];

/// Tokens of a batch that one expert has, which its products take at once: the first `count` of `tokens`, with their
/// weights; the rest, to make up a class, are of no input and of weight 0.
#[derive(Clone, Copy, Debug)]
struct Group {
    expert: usize,
    count: usize,
    tokens: [usize; 4],
    weights: [f32; 4],
}

/// Room for the work of a batch at a node, which it keeps from one batch to the next: the batch's picks, by expert;
/// the tokens of each expert in groups of 4, and of 2 and 1 where fewer are left, 3 taken as 4; and of each class of
/// groups, their inputs, `[groups][n np]`, and activations, `[groups][pairs np]`, in the layouts' order.
#[derive(Default)]
pub struct Room {
    picks: Vec<(usize, usize, f32)>,
    groups: [Vec<Group>; 3],
    inputs: [Vec<f32>; 3],
    act: [Vec<f32>; 3],
}

impl Room {
    /// The groups of `picks`, each a token, an expert and its weight.
    fn group(&mut self, picks: &[(usize, usize, f32)]) {
        self.picks.clear();
        self.picks.extend_from_slice(picks);
        self.picks.sort_unstable_by_key(|&(t, e, _)| (e, t));
        self.groups.iter_mut().for_each(Vec::clear);
        for run in self.picks.chunk_by(|a, b| a.1 == b.1) {
            for part in run.chunks(4) {
                let class = match part.len() {
                    3 | 4 => 0,
                    2 => 1,
                    _ => 2,
                };
                let mut group =
                    Group { expert: part[0].1, count: part.len(), tokens: [part[0].0; 4], weights: [0.0; 4] };
                for (i, &(t, _, w)) in part.iter().enumerate() {
                    (group.tokens[i], group.weights[i]) = (t, w);
                }
                self.groups[class].push(group);
            }
        }
    }
}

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

    /// The layout's bytes of the node's part of all the experts, of gate and up, `m` 0, else of down, an expert's after
    /// another's.
    pub fn laid(&self, m: usize) -> &[u8] {
        if m == 0 { &self.gate_up } else { &self.down }
    }

    /// The node's part of a token's output from `experts`, each an expert's number and its weight: into `out`, the sum
    /// of each's weight times its down rows, of the node's pairs, times their activations of the token's input `x`, in
    /// the layouts' order. `act` is room for the activations, a node's pairs of each expert. It is two launches of
    /// `grid`: of the gate and up rows and their activations, which a thread takes 8 pairs of one expert of at once,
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
        let items = Items::new(experts.len() * width.div_ceil(BLOCK), Rows::new(act, width).by_tiles(1, BLOCK));
        launch(grid, |_| {
            let mut gu = [0.0; 2 * BLOCK];
            let mut room = Vec::new();
            let x = own(x, &mut room);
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
            let mut room = Vec::new();
            let act = own(act, &mut room);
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

impl<B: Deref<Target = [u8]> + Sync> Experts<B> {
    /// The node's part of the outputs of a batch of tokens, of inputs `x` `[tokens][n]`, from the experts that `picks`
    /// give, each a token's number, an expert's and its weight: into `out` `[tokens][n]`, of each token the sum of its
    /// picks' weights times their down rows, of the node's pairs, times their activations, and 0 of a token of none.
    /// The node takes an expert's tokens a group at a time, in `room`. It is three launches of `grid`: of the groups'
    /// inputs, in the layouts' order; of the gate and up rows and their activations, which a thread takes 32 pairs of
    /// one group at once; and of down, which a thread takes 16 rows of, of all the groups, at once.
    pub fn batch(
        &self,
        grid: Grid<'_>,
        x: &[f32],
        picks: &[(usize, usize, f32)],
        room: &mut Room,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let (n, width) = (self.n, self.pairs.len());
        let (lw, ld) = (self.format.laid(n), self.format.laid(width));
        let tokens = x.len() / n;
        let count = self.factors[0].len();
        assert!(x.len() == tokens * n && out.len() == x.len(), "{} inputs and {} outputs of {n}", x.len(), out.len());
        assert!(picks.iter().all(|&(t, e, _)| t < tokens && e < count), "picks of {tokens} tokens and {count} experts");
        room.group(picks);
        let Room { groups, inputs, act, .. } = room;
        for (c, np) in CLASSES.into_iter().enumerate() {
            inputs[c].resize(groups[c].len() * n * np, 0.0);
            act[c].resize(groups[c].len() * width * np, 0.0);
        }
        let groups = &*groups;
        let zero = vec![0.0; n];
        let items: Vec<_> = inputs
            .iter_mut()
            .zip(CLASSES)
            .map(|(v, np)| Items::new(v.len() / (n * np), Rows::new(v, n * np).by_tiles(1, n * np)))
            .collect();
        launch(grid, |_| {
            for (c, items) in items.iter().enumerate() {
                for (_, mut tile) in items {
                    let row = tile.rows().start;
                    let group = &groups[c][row];
                    let token = |i: usize| match i < group.count {
                        true => &x[group.tokens[i] * n..][..n],
                        false => &zero[..],
                    };
                    let xs: [&[f32]; 4] = std::array::from_fn(token);
                    order(&xs[..CLASSES[c]], tile.row_mut(row).unwrap_or_default());
                }
            }
        })?;
        let inputs = &*inputs;
        let items: Vec<_> = act
            .iter_mut()
            .zip(CLASSES)
            .map(|(a, np)| Items::new(a.len() / (PAIRS * np), Rows::new(a, width * np).by_tiles(1, PAIRS * np)))
            .collect();
        launch(grid, |_| {
            let (mut gu, mut one, mut a) = ([0.0; 8 * PAIRS], [0.0; 2 * PAIRS], [0.0; PAIRS]);
            for (c, items) in items.iter().enumerate() {
                let np = CLASSES[c];
                for (_, mut tile) in items {
                    let (row, columns) = (tile.rows().start, tile.columns());
                    let (pairs, e) = (columns.len() / np, groups[c][row].expert);
                    let (gu, one, a) = (&mut gu[..2 * pairs * np], &mut one[..2 * pairs], &mut a[..pairs]);
                    let w = &self.gate_up[(e * 2 * width + 2 * columns.start / np) * lw..];
                    self.format.rows(w, &inputs[c][row * n * np..][..n * np], gu, np, self.factors[0][e]);
                    let chunk = tile.row_mut(row).unwrap_or_default();
                    for t in 0..np {
                        one.iter_mut().zip(gu.iter().skip(t).step_by(np)).for_each(|(o, g)| *o = *g);
                        situ(one, a, self.beta, self.lb);
                        // Vector `v` of the token's activations is at vector `v np + t` of the group's.
                        for (p, &a) in a.iter().enumerate() {
                            chunk[8 * (p / 8 * np + t) + p % 8] = a;
                        }
                    }
                }
            }
        })?;
        let act = &*act;
        let items = Items::new(n.div_ceil(ROWS), Rows::new(out, n).by_tiles(tokens, ROWS));
        launch(grid, |_| {
            let mut h = [0.0; 4 * ROWS];
            for (_, mut tile) in &items {
                let rows = tile.columns();
                for t in tile.rows() {
                    tile.row_mut(t).unwrap_or_default().fill(0.0);
                }
                for (c, np) in CLASSES.into_iter().enumerate() {
                    for (group, a) in groups[c].iter().zip(act[c].chunks_exact(width * np)) {
                        let (h, e) = (&mut h[..rows.len() * np], group.expert);
                        self.format.rows(&self.down[(e * n + rows.start) * ld..], a, h, np, self.factors[1][e]);
                        for t in 0..group.count {
                            let (out, weight) = (tile.row_mut(group.tokens[t]).unwrap_or_default(), group.weights[t]);
                            out.iter_mut().zip(h.iter().skip(t).step_by(np)).for_each(|(o, h)| *o += weight * h);
                        }
                    }
                }
            }
        })
    }
}

/// A thread's own copy of `values`, in `room`, from a cache line on. The threads of a launch that read the same
/// values for each row, which the caller or other threads wrote last, had their loads of them cleared from the core
/// again and again, as the lines went from one core to another: a token's down took 100 to 170 microseconds where it
/// takes 20, as `act` lay.
fn own<'r>(values: &[f32], room: &'r mut Vec<f32>) -> &'r [f32] {
    room.clear();
    room.reserve(values.len() + LINE);
    let at = room.as_ptr().align_offset(4 * LINE).min(LINE);
    room.resize(at, 0.0);
    room.extend_from_slice(values);
    &room[at..]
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

    /// The experts of a layer of `count` experts of each format, in the checkpoint's form and as values, and the output
    /// of a token `x` from `experts`, each an expert's number and its weight, as the values give it.
    struct Layer {
        codes: [Vec<u8>; 4],
        values: [Vec<f64>; 2],
        factors: [Vec<f32>; 2],
    }

    const BETA: f32 = 4.0;
    const LB: f32 = 25.0;

    impl Layer {
        fn new(format: Format, n: usize, pairs: usize) -> Layer {
            let (gq, gs, gv) = matrix(format, 4 * 2 * pairs, n, 10);
            let (dq, ds, dv) = matrix(format, 4 * n, pairs, 20);
            let factors = [vec![0.5, 1.5, 1.0, 2.0], vec![1.0, 0.25, 3.0, 0.5]];
            Layer { codes: [gq, gs, dq, ds], values: [gv, dv], factors }
        }

        fn source(&self, format: Format, n: usize, pairs: usize) -> Source<'_> {
            let [gq, gs, dq, ds] = &self.codes;
            Source {
                format,
                n,
                pairs,
                gate_up: [gq, gs],
                down: [dq, ds],
                factors: [&self.factors[0], &self.factors[1]],
                beta: BETA,
                lb: LB,
            }
        }

        fn output(&self, n: usize, pairs: usize, x: &[f32], experts: &[(usize, f32)]) -> Vec<f64> {
            let ([gv, dv], factors) = (&self.values, &self.factors);
            let mut want = vec![0.0; n];
            for &(e, weight) in experts {
                let act: Vec<f64> = (0..pairs)
                    .map(|p| {
                        let row = |r: usize| {
                            let w = &gv[(e * 2 * pairs + r) * n..][..n];
                            let dot: f64 = w.iter().zip(x).map(|(w, x)| w * f64::from(*x)).sum();
                            (dot * f64::from(factors[0][e])) as f32
                        };
                        exact(row(2 * p), row(2 * p + 1), BETA, LB)
                    })
                    .collect();
                for (r, want) in want.iter_mut().enumerate() {
                    let w = &dv[(e * n + r) * pairs..][..pairs];
                    let dot: f64 = w.iter().zip(&act).map(|(w, a)| w * a).sum();
                    *want += f64::from(weight) * f64::from(factors[1][e]) * dot;
                }
            }
            want
        }
    }

    /// A token's output from some experts, summed over the parts of the nodes that have the pairs `split`, is what the
    /// checkpoint's matrices give, of each format.
    #[test]
    fn the_nodes_parts_sum_to_the_output() {
        let (n, pairs) = (128, 192);
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let layer = Layer::new(format, n, pairs);
            let source = layer.source(format, n, pairs);
            let x: Vec<f32> = floats(30, n).iter().map(|x| x / 16.0).collect();
            let experts = [(1, 0.3), (3, -0.7), (0, 0.125)];
            let want = layer.output(n, pairs, &x, &experts);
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

    /// A batch's outputs, summed over the parts of the nodes that have the pairs `split`, are what the checkpoint's
    /// matrices give each token, of each format: of groups of 4, of 3 taken as 4, of 2 and of 1, and 0 of a token of no
    /// pick.
    #[test]
    fn a_batch_is_each_tokens_output() {
        let (n, pairs, tokens) = (128, 192, 9);
        let mut picks = vec![];
        // Expert 1 of 7 tokens, a group of 4 and one of 3; 3 of 2; 0 of 1; 2 of 5, a group of 4 and one of 1; token 8
        // of none.
        for t in 0..7 {
            picks.push((t, 1, 0.1 * t as f32 - 0.3));
        }
        picks.extend([(2, 3, 0.5), (6, 3, -0.25), (4, 0, 0.75)]);
        for t in [0, 1, 3, 5, 7] {
            picks.push((t, 2, 0.2 + 0.05 * t as f32));
        }
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let layer = Layer::new(format, n, pairs);
            let source = layer.source(format, n, pairs);
            let x: Vec<f32> = (0..tokens as u64).flat_map(|t| floats(40 + t, n)).map(|x| x / 16.0).collect();
            for split in [&[0, 192][..], &[0, 64, 192]] {
                let mut got = vec![0.0; tokens * n];
                let mut room = Room::default();
                for range in split.windows(2) {
                    let node = Experts::new(&source, range[0]..range[1], |len| Ok::<_, ()>(vec![0; len])).unwrap();
                    // Twice, the second in the room of the first, of other picks.
                    let mut out = vec![f32::NAN; tokens * n];
                    node.batch(Grid::new(1, 3), &x, &picks[..4], &mut room, &mut out).unwrap();
                    node.batch(Grid::new(1, 3), &x, &picks, &mut room, &mut out).unwrap();
                    got.iter_mut().zip(&out).for_each(|(g, o)| *g += f64::from(*o));
                }
                for t in 0..tokens {
                    let experts: Vec<_> = picks.iter().filter(|p| p.0 == t).map(|&(_, e, w)| (e, w)).collect();
                    let want = layer.output(n, pairs, &x[t * n..][..n], &experts);
                    let scale = want.iter().map(|w: &f64| w.abs()).fold(1.0, f64::max);
                    for (r, (got, want)) in got[t * n..][..n].iter().zip(&want).enumerate() {
                        assert!(
                            (got - want).abs() <= 1e-5 * scale,
                            "{format:?} {split:?} token {t} row {r}: {got} {want}"
                        );
                    }
                }
            }
        }
    }
}
