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

/// Room for the work of a batch or of tokens each alone at a node, which it keeps from one to the next: the batch's
/// picks, by expert, and the tokens they are of, in order; the tokens of each expert in groups of 4, and of 2 and 1
/// where fewer are left, 3 taken as 4; and of each class of groups, their inputs, `[groups][n np]`, and activations,
/// `[groups][pairs np]`, in the layouts' order. Of tokens each alone, what [`Alone`] has.
#[derive(Default)]
pub struct Room {
    picks: Vec<(usize, usize, f32)>,
    tokens: Vec<usize>,
    groups: [Vec<Group>; 3],
    inputs: [Vec<f32>; 3],
    act: [Vec<f32>; 3],
    alone: Alone,
}

/// The picks of tokens each alone, by expert: the numbers of the picks of each expert in turn, the first of each
/// expert's and one past the last; as many rows of activations as the most of an expert's, for each expert; the row of
/// each pick; and the first of each token's picks, and one past the last.
#[derive(Default)]
struct Alone {
    by_expert: Vec<usize>,
    experts: Vec<usize>,
    most: usize,
    row: Vec<usize>,
    tokens: Vec<usize>,
    act: Vec<f32>,
}

impl Alone {
    /// The groups of `picks` of `tokens` tokens, each a token's number, an expert's and its weight, a token's after
    /// those of the ones before it.
    fn group(&mut self, picks: &[(usize, usize, f32)], tokens: usize) {
        self.by_expert.clear();
        self.by_expert.extend(0..picks.len());
        self.by_expert.sort_by_key(|&i| (picks[i].1, i));
        self.experts.clear();
        for (i, &p) in self.by_expert.iter().enumerate() {
            if i == 0 || picks[self.by_expert[i - 1]].1 != picks[p].1 {
                self.experts.push(i);
            }
        }
        self.experts.push(picks.len());
        self.most = self.experts.windows(2).map(|run| run[1] - run[0]).max().unwrap_or(0);
        // A pick's row is the `j`th of its expert's, the `g`th expert, whose first is row `g most`.
        self.row.resize(picks.len(), 0);
        for (g, run) in self.experts.windows(2).enumerate() {
            for (j, &p) in self.by_expert[run[0]..run[1]].iter().enumerate() {
                self.row[p] = g * self.most + j;
            }
        }
        self.tokens.clear();
        let mut at = 0;
        for t in 0..=tokens {
            while at < picks.len() && picks[at].0 < t {
                at += 1;
            }
            self.tokens.push(at);
        }
    }
}

impl Room {
    /// The groups of `picks`, each a token, an expert and its weight.
    fn group(&mut self, picks: &[(usize, usize, f32)]) {
        self.picks.clear();
        self.picks.extend_from_slice(picks);
        self.picks.sort_unstable_by_key(|&(t, e, _)| (e, t));
        self.tokens.clear();
        self.tokens.extend(picks.iter().map(|p| p.0));
        self.tokens.sort_unstable();
        self.tokens.dedup();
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

    /// The node's parts of the outputs of tokens each alone, of inputs `x` `[tokens][n]` in the layouts' order, from
    /// the experts that `picks` give, each a token's number, an expert's and its weight, a token's after those of the
    /// ones before it: into `out` `[tokens][n]`, of each token the sum of its picks' weights times their down rows, of
    /// the node's pairs, times their activations of its input, in the order of its picks, and 0 of a token of none.
    /// Each token's is what a step of it alone gives, bit for bit. The input of a token of no pick is not read. It is
    /// two launches of `grid`, in `room`: of the gate and up rows and their activations, which a thread takes 8 pairs
    /// of one expert of at once, of each token that has it, so that the second reads the rows from the core's cache;
    /// and of down, which a thread takes 16 rows of, of all the tokens, at once.
    pub fn step(
        &self,
        grid: Grid<'_>,
        x: &[f32],
        picks: &[(usize, usize, f32)],
        room: &mut Room,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let (n, width) = (self.n, self.pairs.len());
        let (lw, ld) = (self.format.laid(n), self.format.laid(width));
        let (tokens, count) = (x.len() / n, self.factors[0].len());
        assert!(x.len() == tokens * n && out.len() == x.len(), "{} inputs and {} outputs of {n}", x.len(), out.len());
        assert!(
            picks.iter().all(|&(t, e, _)| t < tokens && e < count) && picks.is_sorted_by_key(|&(t, ..)| t),
            "picks of {tokens} tokens, each's after the ones before it, and {count} experts"
        );
        let alone = &mut room.alone;
        alone.group(picks, tokens);
        let Alone { by_expert, experts, most, row, tokens: of_token, act } = alone;
        let most = *most;
        let act = lined(act, (experts.len() - 1) * most * width);
        let given: Vec<usize> = (0..tokens).filter(|&t| of_token[t] < of_token[t + 1]).collect();
        let mut slot = vec![0; tokens];
        given.iter().enumerate().for_each(|(i, &t)| slot[t] = i);
        let tiles = (experts.len() - 1) * width.div_ceil(BLOCK);
        let items = Items::new(tiles, Rows::new(act, width).by_tiles(most, BLOCK));
        let (by_expert, experts, slot) = (&*by_expert, &*experts, &slot);
        launch(grid, |_| {
            let mut gu = [0.0; 2 * BLOCK];
            let mut room = Vec::new();
            let x = own_rows(x, n, &given, &mut room);
            for (_, mut tile) in &items {
                let (rows, pairs) = (tile.rows(), tile.columns());
                let g = rows.start / most;
                for (j, &p) in by_expert[experts[g]..experts[g + 1]].iter().enumerate() {
                    let (t, e, _) = picks[p];
                    let gu = &mut gu[..2 * pairs.len()];
                    let w = &self.gate_up[(e * 2 * width + 2 * pairs.start) * lw..];
                    self.format.rows(w, &x[slot[t] * n..][..n], gu, 1, self.factors[0][e]);
                    situ(gu, tile.row_mut(rows.start + j).unwrap_or_default(), self.beta, self.lb);
                }
            }
        })?;
        let (act, row, of_token) = (&*act, &*row, &*of_token);
        let items = Items::new(n.div_ceil(ROWS), Rows::new(out, n).by_tiles(tokens, ROWS));
        launch(grid, |_| {
            let mut h = [0.0; ROWS];
            let mut room = Vec::new();
            let act = own_rows(act, act.len(), &[0], &mut room);
            for (_, mut tile) in &items {
                let rows = tile.columns();
                for t in tile.rows() {
                    let mut sum = [0.0; ROWS];
                    for (p, &(_, e, weight)) in picks.iter().enumerate().take(of_token[t + 1]).skip(of_token[t]) {
                        let (a, h) = (&act[row[p] * width..][..width], &mut h[..rows.len()]);
                        self.format.rows(&self.down[(e * n + rows.start) * ld..], a, h, 1, self.factors[1][e] * weight);
                        sum.iter_mut().zip(h).for_each(|(s, h)| *s += *h);
                    }
                    tile.row_mut(t).unwrap_or_default().copy_from_slice(&sum[..rows.len()]);
                }
            }
        })
    }
}

impl<B: Deref<Target = [u8]> + Sync> Experts<B> {
    /// The node's part of the outputs of a batch of tokens, of inputs `x` `[tokens][n / 2]`, BF16, two a word, the
    /// first in the low half, as the GPU sends them, from the experts that `picks` give, each a token's number, an
    /// expert's and its weight: into `out` `[tokens][n]`, of each token of a pick the sum of its picks' weights times
    /// their down rows, of the node's pairs, times their activations; the rows of the others are left as they were, as
    /// a batch's picks at the nodes are of a few of its tokens. The node takes an expert's tokens a group at a time, in
    /// `room`. It is three launches of `grid`: of the groups' inputs, in the layouts' order; of the gate and up rows
    /// and their activations, which a thread takes 32 pairs of one group at once; and of down, which a thread takes 16
    /// rows of, of all the groups, at once.
    pub fn batch(
        &self,
        grid: Grid<'_>,
        x: &[u32],
        picks: &[(usize, usize, f32)],
        room: &mut Room,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let (n, width) = (self.n, self.pairs.len());
        let (lw, ld) = (self.format.laid(n), self.format.laid(width));
        let tokens = out.len() / n;
        let count = self.factors[0].len();
        assert!(
            2 * x.len() == tokens * n && out.len() == tokens * n,
            "{} inputs and {} outputs of {n}",
            x.len(),
            out.len()
        );
        assert!(picks.iter().all(|&(t, e, _)| t < tokens && e < count), "picks of {tokens} tokens and {count} experts");
        room.group(picks);
        let Room { tokens: picked, groups, inputs, act, .. } = room;
        let groups = &*groups;
        let lens = |c: usize, width: usize| groups[c].len() * width * CLASSES[c];
        let mut inputs: Vec<_> = inputs.iter_mut().enumerate().map(|(c, v)| lined(v, lens(c, n))).collect();
        let mut act: Vec<_> = act.iter_mut().enumerate().map(|(c, v)| lined(v, lens(c, width))).collect();
        let items: Vec<_> = inputs
            .iter_mut()
            .zip(CLASSES)
            .map(|(v, np)| Items::new(v.len() / (n * np), Rows::new(v, n * np).by_tiles(1, n * np)))
            .collect();
        launch(grid, |_| {
            let mut rows = vec![0.0; 4 * n];
            for (c, items) in items.iter().enumerate() {
                for (_, mut tile) in items {
                    let row = tile.rows().start;
                    let group = &groups[c][row];
                    for (i, r) in rows.chunks_exact_mut(n).enumerate().take(CLASSES[c]) {
                        match i < group.count {
                            true => widen(&x[group.tokens[i] * n / 2..][..n / 2], r),
                            false => r.fill(0.0),
                        }
                    }
                    let xs: [&[f32]; 4] = std::array::from_fn(|i| &rows[i * n..][..n]);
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
                for &t in picked.iter() {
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

/// The floats of BF16 `pairs`, two a word, the first in the low half, into `out`.
fn widen(pairs: &[u32], out: &mut [f32]) {
    for (&p, out) in pairs.iter().zip(out.as_chunks_mut::<2>().0) {
        *out = [f32::from_bits(p << 16), f32::from_bits(p & 0xffff_0000)];
    }
}

/// `len` values of `room`, from a cache line on, for the kernels' `x`. Of a `Vec` as the allocator gave it, 16 bytes
/// past a line, one of each two loads of 32 bytes of it was of two lines, and a product took 40% longer.
fn lined(room: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if room.len() < len + LINE {
        room.resize(len + LINE, 0.0);
    }
    let at = room.as_ptr().align_offset(4 * LINE).min(LINE);
    &mut room[at..][..len]
}

/// A thread's own copy of rows `rows` of `values`, rows of `width`, one after another, in `room`, from a cache line
/// on. The threads of a launch that read the same values for each row, which the caller or other threads wrote last,
/// had their loads of them cleared from the core again and again, as the lines went from one core to another: a
/// token's down took 100 to 170 microseconds where it takes 20, as `act` lay.
fn own_rows<'r>(values: &[f32], width: usize, rows: &[usize], room: &'r mut Vec<f32>) -> &'r [f32] {
    room.clear();
    room.reserve(rows.len() * width + LINE);
    let at = room.as_ptr().align_offset(4 * LINE).min(LINE);
    room.resize(at, 0.0);
    for &r in rows {
        room.extend_from_slice(&values[r * width..][..width]);
    }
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
                    let (picks, mut out) = (experts.map(|(e, wt)| (0, e, wt)), vec![f32::NAN; n]);
                    node.step(Grid::new(1, 3), &ordered, &picks, &mut Room::default(), &mut out).unwrap();
                    got.iter_mut().zip(&out).for_each(|(g, o)| *g += f64::from(*o));
                }
                let scale = want.iter().map(|w: &f64| w.abs()).fold(1.0, f64::max);
                for (r, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!((got - want).abs() <= 1e-5 * scale, "{format:?} {split:?} row {r}: {got} {want}");
                }
            }
        }
    }

    /// Tokens each alone, stepped at once, have each the output that a step of it alone gives, bit for bit, of each
    /// format: of experts that several of them have, and 0 of a token of none, in a room that a step of other picks
    /// left.
    #[test]
    fn tokens_stepped_at_once_have_each_its_own_output() {
        let (n, pairs, tokens) = (128, 192, 4);
        let picks = [(0, 1, 0.3), (0, 3, -0.7), (2, 3, 0.5), (2, 0, 0.125), (2, 1, -0.2), (3, 1, 0.25)];
        for format in [Format::Nvfp4, Format::Mxfp8] {
            let layer = Layer::new(format, n, pairs);
            let source = layer.source(format, n, pairs);
            let mut x = vec![f32::NAN; tokens * n];
            for (t, x) in x.chunks_exact_mut(n).enumerate().filter(|&(t, _)| t != 1) {
                let raw: Vec<f32> = floats(50 + t as u64, n).iter().map(|x| x / 16.0).collect();
                order(&[&raw], x);
            }
            let node = Experts::new(&source, 64..192, |len| Ok::<_, ()>(vec![0; len])).unwrap();
            let (mut room, mut all) = (Room::default(), vec![f32::NAN; tokens * n]);
            node.step(Grid::new(1, 3), &x[..2 * n], &picks[..2], &mut room, &mut all[..2 * n]).unwrap();
            node.step(Grid::new(1, 3), &x, &picks, &mut room, &mut all).unwrap();
            for t in 0..tokens {
                let mine: Vec<_> = picks.iter().filter(|p| p.0 == t).map(|&(_, e, wt)| (0, e, wt)).collect();
                let mut one = vec![f32::NAN; n];
                match mine.is_empty() {
                    true => one.fill(0.0),
                    false => {
                        node.step(Grid::new(1, 2), &x[t * n..][..n], &mine, &mut Room::default(), &mut one).unwrap()
                    }
                }
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&all[t * n..][..n]), bits(&one), "{format:?} token {t}");
            }
        }
    }

    /// A batch's outputs, summed over the parts of the nodes that have the pairs `split`, are what the checkpoint's
    /// matrices give each token, of each format: of groups of 4, of 3 taken as 4, of 2 and of 1; and of a token of no
    /// pick, its row is left as it was.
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
            // As BF16, which has each of these, of 7 bits.
            let xb: Vec<u32> =
                x.as_chunks().0.iter().map(|[a, b]| a.to_bits() >> 16 | b.to_bits() & 0xffff_0000).collect();
            assert!(x.iter().all(|x| x.to_bits() & 0xffff == 0));
            for split in [&[0, 192][..], &[0, 64, 192]] {
                let mut got = vec![0.0; tokens * n];
                let mut room = Room::default();
                for range in split.windows(2) {
                    let node = Experts::new(&source, range[0]..range[1], |len| Ok::<_, ()>(vec![0; len])).unwrap();
                    // Twice, the second in the room of the first, of other picks.
                    let mut out = vec![f32::NAN; tokens * n];
                    node.batch(Grid::new(1, 3), &xb, &picks[..4], &mut room, &mut out).unwrap();
                    node.batch(Grid::new(1, 3), &xb, &picks, &mut room, &mut out).unwrap();
                    got.iter_mut().zip(&out).for_each(|(g, o)| *g += f64::from(*o));
                }
                assert!(
                    got[8 * n..][..n].iter().all(|g| g.is_nan()),
                    "{format:?} {split:?}: token 8's row was written"
                );
                for t in 0..8 {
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
