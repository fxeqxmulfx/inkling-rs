//! The routed experts of each layer: those that the GPU's cache holds, in its slots, as the checkpoint has them, and all
//! of them at the CPU's NUMA nodes, each node a range of each expert's pairs, in ik-cpu's layout, for those that the
//! cache does not hold. The cache holds the most used of each layer, as many as the memory of the GPU that the rest
//! leaves: it gives the least used back as the caches of K and V grow, and takes them again, from the checkpoint, as
//! they shrink.

use std::sync::Arc;

use ik_cpu::{Experts, Format, Source};
use ik_model::checkpoint::{Checkpoint, Dtype};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda, Plain};
use kernite_graph_engine::{Near, Node};

use crate::shape::EXPERTS;
use crate::{Result, text};

/// What `table` holds of an expert that the cache does not: a number not below any count of slots.
pub const NONE: u32 = u32::MAX;

/// A layer's experts as the checkpoint has them: the codes and the scales of gate_up and of down, each
/// `[experts][rows][.]`, and the factors of each expert's two.
pub struct Checkpointed {
    pub format: Format,
    pub codes: [Vec<u8>; 2],
    pub scales: [Vec<u8>; 2],
    pub factors: [Vec<f32>; 2],
}

/// The codes and scales of the experts of a matrix that the cache holds, `[slots][rows][.]`: the codes as words, and
/// the scales as the kernel of the format reads them, two E4M3 in a `u16` and a UE8M0 a byte. Its buffers are reserved
/// for all of a layer's experts, and have memory for the slots it has, one element at least, as the kernels are lent
/// them where it has none.
pub enum Bank {
    Nvfp4(Buffer<u32>, Buffer<u16>),
    Mxfp8(Buffer<u32>, Buffer<u8>),
}

impl Bank {
    /// The bank of the matrices of `format` of `rows` rows of `k` values, with no slot.
    fn new(cuda: &Cuda, format: Format, rows: usize, k: usize) -> Result<Bank> {
        let [qw, sw] = format.row(k);
        let (codes, scales) = (EXPERTS * rows * qw / 4, EXPERTS * rows * sw);
        let mut bank = match format {
            Format::Nvfp4 => Bank::Nvfp4(cuda.reserve(codes).map_err(text)?, cuda.reserve(scales / 2).map_err(text)?),
            Format::Mxfp8 => Bank::Mxfp8(cuda.reserve(codes).map_err(text)?, cuda.reserve(scales).map_err(text)?),
        };
        bank.resize(0, [0, 0])?;
        Ok(bank)
    }

    /// Makes it have `slots` slots, each of `each` codes and scales; those it keeps are as they were.
    fn resize(&mut self, slots: usize, each: [usize; 2]) -> Result<()> {
        fn set<T: Plain>(buffer: &mut Buffer<T>, len: usize) -> Result<()> {
            let len = len.max(1);
            match len > buffer.len() {
                true => buffer.grow(len).map_err(text),
                false => buffer.shrink(len).map_err(text),
            }
        }
        match self {
            Bank::Nvfp4(codes, scales) => set(codes, slots * each[0]).and_then(|()| set(scales, slots * each[1])),
            Bank::Mxfp8(codes, scales) => set(codes, slots * each[0]).and_then(|()| set(scales, slots * each[1])),
        }
    }

    /// Writes to slot `slot` an expert's `codes` and `scales` of the matrix, as the checkpoint has them.
    fn write(&mut self, slot: usize, codes: &[u8], scales: &[u8]) -> Result<()> {
        fn put<T: Plain>(buffer: &mut Buffer<T>, slot: usize, data: &[T]) -> Result<()> {
            let at = slot * data.len();
            buffer.part_mut(at..at + data.len()).ok_or("a slot past the bank")?.write(data).map_err(text)
        }
        let words: Vec<u32> = codes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect();
        match self {
            Bank::Nvfp4(c, s) => {
                put(c, slot, &words)?;
                put(s, slot, &scales.as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p)).collect::<Vec<_>>())
            }
            Bank::Mxfp8(c, s) => put(c, slot, &words).and_then(|()| put(s, slot, scales)),
        }
    }
}

/// Fills an expert's codes and scales of a matrix, as the checkpoint has them: `fill(expert, matrix, codes, scales)`,
/// of gate_up, 0, or down, 1.
pub type Fill<'a> = dyn FnMut(usize, usize, &mut [u8], &mut [u8]) -> Result<()> + 'a;

/// The experts of a layer that the GPU's cache holds: the first `slots` of its order, each in the slot of its place in
/// it.
pub struct Cached {
    pub format: Format,
    /// The layer's experts, the most used first.
    order: Vec<usize>,
    pub slots: usize,
    /// The slot of each expert, or [`NONE`]: on the GPU, and as the host has it.
    pub table: Buffer<u32>,
    pub held: Vec<u32>,
    pub gate_up: Bank,
    pub down: Bank,
    /// The factor of each expert's gate_up and down, `[128]` each.
    pub factors: [Buffer<f32>; 2],
}

impl Cached {
    /// The cache of a layer of `format` and of the `factors` of its experts, which holds none of them, and holds them
    /// in `order`, the most used first.
    pub fn new(cuda: &Cuda, hp: &Hp, format: Format, factors: &[Vec<f32>; 2], order: Vec<usize>) -> Result<Cached> {
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        let [gf, df] = [0, 1].map(|m| cuda.upload(&factors[m]).map_err(text));
        Ok(Cached {
            format,
            order,
            slots: 0,
            table: cuda.upload(&[NONE; EXPERTS]).map_err(text)?,
            held: vec![NONE; EXPERTS],
            gate_up: Bank::new(cuda, format, 2 * nff, n)?,
            down: Bank::new(cuda, format, n, nff)?,
            factors: [gf?, df?],
        })
    }

    /// The bytes of the GPU's memory that a slot takes.
    pub fn slot_bytes(&self, hp: &Hp) -> usize {
        slot_bytes(hp, self.format)
    }

    /// The codes and scales of a slot of gate_up and of down, as the banks hold them.
    fn each(&self, hp: &Hp) -> [[usize; 2]; 2] {
        let (n, nff) = (hp.n_embd, hp.n_ff_exp);
        [(2 * nff, n), (n, nff)].map(|(rows, k)| {
            let [qw, sw] = self.format.row(k);
            [rows * qw / 4, if self.format == Format::Nvfp4 { rows * sw / 2 } else { rows * sw }]
        })
    }

    /// Takes slots, so that it holds the first `slots` of its order, those that it did not, with what `fill` gives.
    pub fn grow(&mut self, hp: &Hp, slots: usize, fill: &mut Fill) -> Result<()> {
        let (n, nff, slots) = (hp.n_embd, hp.n_ff_exp, slots.min(EXPERTS));
        if slots <= self.slots {
            return Ok(());
        }
        let [gu, d] = self.each(hp);
        self.gate_up.resize(slots, gu)?;
        self.down.resize(slots, d)?;
        for (m, rows, k) in [(0, 2 * nff, n), (1, n, nff)] {
            let [qw, sw] = self.format.row(k);
            let (mut codes, mut scales) = (vec![0; rows * qw], vec![0; rows * sw]);
            for slot in self.slots..slots {
                fill(self.order[slot], m, &mut codes, &mut scales)?;
                let bank = if m == 0 { &mut self.gate_up } else { &mut self.down };
                bank.write(slot, &codes, &scales)?;
            }
        }
        for slot in self.slots..slots {
            self.held[self.order[slot]] = slot as u32;
        }
        self.slots = slots;
        self.table.write(&self.held).map_err(text)
    }

    /// Gives slots back, so that it holds the first `slots` of its order.
    pub fn shrink(&mut self, hp: &Hp, slots: usize) -> Result<()> {
        if slots >= self.slots {
            return Ok(());
        }
        for &e in &self.order[slots..self.slots] {
            self.held[e] = NONE;
        }
        self.table.write(&self.held).map_err(text)?;
        self.slots = slots;
        let [gu, d] = self.each(hp);
        self.gate_up.resize(slots, gu)?;
        self.down.resize(slots, d)
    }
}

/// The checkpoint's types of the codes and of the scales of experts of `format`.
fn dtypes(format: Format) -> (Dtype, Dtype) {
    match format {
        Format::Nvfp4 => (Dtype::U8, Dtype::F8E4M3),
        Format::Mxfp8 => (Dtype::F8E4M3, Dtype::U8),
    }
}

/// The name of matrix `m` of the experts of layer `i`, gate_up, 0, or down, 1, its rows and the values of a row.
fn matrix(hp: &Hp, i: usize, m: usize) -> (String, usize, usize) {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let (w, rows, k) = if m == 0 { ("w13", 2 * nff, n) } else { ("w2", n, nff) };
    (format!("model.llm.layers.{i}.mlp.experts.{w}"), rows, k)
}

/// Fills `codes` and `scales` with expert `e`'s of matrix `m` of layer `i`, of `format`, from the checkpoint's file.
#[allow(clippy::too_many_arguments)]
pub fn fill(
    ck: &Checkpoint,
    hp: &Hp,
    i: usize,
    format: Format,
    e: usize,
    m: usize,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<()> {
    let ((qt, st), (name, rows, k)) = (dtypes(format), matrix(hp, i, m));
    let [qw, sw] = format.row(k);
    ck.read(ck.of(&format!("{name}_weight"), qt, &[hp.n_expert, rows, qw])?, e * rows * qw, codes)?;
    ck.read(ck.of(&format!("{name}_weight_scale"), st, &[hp.n_expert, rows, sw])?, e * rows * sw, scales)
}

/// The experts of layer `i` as the checkpoint has them.
pub fn read(ck: &Checkpoint, hp: &Hp, i: usize) -> Result<Checkpointed> {
    let ne = hp.n_expert;
    let format = match ck.tensor(&format!("{}_weight", matrix(hp, i, 0).0))?.dtype {
        Dtype::U8 => Format::Nvfp4,
        Dtype::F8E4M3 => Format::Mxfp8,
        d => return Err(format!("layer {i}: experts of {d:?}; the engine reads NVFP4 (U8 codes) or MXFP8 (F8_E4M3)")),
    };
    let (qt, st) = dtypes(format);
    let mut parts = vec![];
    for m in 0..2 {
        let (name, rows, k) = matrix(hp, i, m);
        let [qw, sw] = format.row(k);
        let codes = ck.bytes(&format!("{name}_weight"), qt, &[ne, rows, qw])?;
        let scales = ck.bytes(&format!("{name}_weight_scale"), st, &[ne, rows, sw])?;
        let factors = match format {
            Format::Nvfp4 => {
                let amax = ck.floats(&format!("{name}_weight_amax"))?;
                let denominator = ck.floats(&format!("{name}_weight_outer_scale_denominator"))?;
                let denominator = denominator.first().ok_or("an NVFP4 matrix's denominator is empty")?;
                amax.iter().map(|a| a / denominator).collect()
            }
            Format::Mxfp8 => vec![1.0; ne],
        };
        if factors.len() != ne {
            return Err(format!("layer {i}: {} factors of {name} for {ne} experts", factors.len()));
        }
        parts.push((codes, scales, factors));
    }
    let [(gq, gs, gf), (dq, ds, df)]: [_; 2] = parts.try_into().map_err(|_| "two matrices")?;
    Ok(Checkpointed { format, codes: [gq, dq], scales: [gs, ds], factors: [gf, df] })
}

impl Checkpointed {
    /// Fills `codes` and `scales` with expert `e`'s of matrix `m`, as [`Fill`] does.
    pub fn fill(&self, e: usize, m: usize, codes: &mut [u8], scales: &mut [u8]) -> Result<()> {
        let (c, s) = (&self.codes[m], &self.scales[m]);
        let (c, s) = (c.get(e * codes.len()..(e + 1) * codes.len()), s.get(e * scales.len()..(e + 1) * scales.len()));
        codes.copy_from_slice(c.ok_or("an expert past the layer's")?);
        scales.copy_from_slice(s.ok_or("an expert past the layer's")?);
        Ok(())
    }
}

/// A layer's experts, the most used first, by `counts` of each; in their order where it is none.
pub fn order(counts: Option<&[u64]>) -> Vec<usize> {
    let mut experts: Vec<usize> = (0..EXPERTS).collect();
    if let Some(counts) = counts {
        experts.sort_by_key(|&e| std::cmp::Reverse(counts.get(e).copied().unwrap_or(0)));
    }
    experts
}

/// The bytes that a slot of the cache takes of a layer of `format`.
pub fn slot_bytes(hp: &Hp, format: Format) -> usize {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let [q, s] = format.row(n);
    let [dq, ds] = format.row(nff);
    2 * nff * (q + s) + n * (dq + ds)
}

/// The pairs of each expert that node `p` of `nodes` has: as many groups of 64 as another, or one more.
pub fn pairs(nff: usize, p: usize, nodes: usize) -> std::ops::Range<usize> {
    let groups = nff / 64;
    let at = |p: usize| p * groups / nodes * 64;
    at(p)..at(p + 1)
}

/// The experts of `layer` at each of `nodes`, in memory of each.
pub fn at_nodes(hp: &Hp, layer: &Checkpointed, nodes: &[Node]) -> Result<Vec<Arc<Experts<Near<u8>>>>> {
    let source = Source {
        format: layer.format,
        n: hp.n_embd,
        pairs: hp.n_ff_exp,
        gate_up: [&layer.codes[0], &layer.scales[0]],
        down: [&layer.codes[1], &layer.scales[1]],
        factors: [&layer.factors[0], &layer.factors[1]],
        beta: hp.situ_beta,
        lb: hp.situ_lb,
    };
    let each = nodes.iter().enumerate().map(|(p, node)| {
        let pairs = pairs(hp.n_ff_exp, p, nodes.len());
        Experts::new(&source, pairs, |len| node.zeros::<u8>(len).map_err(text)).map(Arc::new)
    });
    each.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nodes_have_all_the_pairs_once_in_whole_groups() {
        for nodes in 1..=8 {
            let ranges: Vec<_> = (0..nodes).map(|p| pairs(1152, p, nodes)).collect();
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges[nodes - 1].end, 1152);
            for (a, b) in ranges.iter().zip(&ranges[1..]) {
                assert_eq!(a.end, b.start);
            }
            for r in &ranges {
                assert!(r.start.is_multiple_of(64) && r.len() >= 128, "{nodes}: {r:?}");
            }
        }
    }

    #[test]
    fn the_cache_holds_the_most_used() {
        let mut counts = vec![0; EXPERTS];
        counts[7] = 9;
        counts[3] = 5;
        counts[100] = 7;
        assert_eq!(order(Some(&counts))[..4], [7, 100, 3, 0]);
        assert_eq!(order(None)[..2], [0, 1]);
    }
}
