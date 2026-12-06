//! The routed experts of each layer: those that the GPU's cache holds, in its slots, as the checkpoint has them, and all
//! of them at the CPU's NUMA nodes, each node a range of each expert's pairs, in ik-cpu's layout, for those that the
//! cache does not hold.

use std::sync::Arc;

use ik_cpu::{Experts, Format, Source};
use ik_model::checkpoint::{Checkpoint, Dtype};
use ik_model::config::Hp;
use kernite_cuda::{Buffer, Cuda};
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
/// the scales as the kernel of the format reads them, two E4M3 in a `u16` and a UE8M0 a byte.
pub enum Bank {
    Nvfp4(Buffer<u32>, Buffer<u16>),
    Mxfp8(Buffer<u32>, Buffer<u8>),
}

/// The experts of a layer that the GPU's cache holds.
pub struct Cached {
    pub slots: usize,
    /// The slot of each expert, or [`NONE`]: on the GPU, and as the host has it.
    pub table: Buffer<u32>,
    pub held: Vec<u32>,
    pub gate_up: Bank,
    pub down: Bank,
    /// The factor of each expert's gate_up and down, `[128]` each.
    pub factors: [Buffer<f32>; 2],
}

/// The experts of layer `i` as the checkpoint has them.
pub fn read(ck: &Checkpoint, hp: &Hp, i: usize) -> Result<Checkpointed> {
    let (n, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    let name = |w: &str, part: &str| format!("model.llm.layers.{i}.mlp.experts.{w}_{part}");
    let format = match ck.tensor(&name("w13", "weight"))?.dtype {
        Dtype::U8 => Format::Nvfp4,
        Dtype::F8E4M3 => Format::Mxfp8,
        d => return Err(format!("layer {i}: experts of {d:?}; the engine reads NVFP4 (U8 codes) or MXFP8 (F8_E4M3)")),
    };
    let (qt, st) = match format {
        Format::Nvfp4 => (Dtype::U8, Dtype::F8E4M3),
        Format::Mxfp8 => (Dtype::F8E4M3, Dtype::U8),
    };
    let mut parts = vec![];
    for (w, rows, k) in [("w13", 2 * nff, n), ("w2", n, nff)] {
        let [qw, sw] = format.row(k);
        let codes = ck.bytes(&name(w, "weight"), qt, &[ne, rows, qw])?;
        let scales = ck.bytes(&name(w, "weight_scale"), st, &[ne, rows, sw])?;
        let factors = match format {
            Format::Nvfp4 => {
                let amax = ck.floats(&name(w, "weight_amax"))?;
                let denominator = ck.floats(&name(w, "weight_outer_scale_denominator"))?;
                let denominator = denominator.first().ok_or("an NVFP4 matrix's denominator is empty")?;
                amax.iter().map(|a| a / denominator).collect()
            }
            Format::Mxfp8 => vec![1.0; ne],
        };
        if factors.len() != ne {
            return Err(format!("layer {i}: {} factors of {w} for {ne} experts", factors.len()));
        }
        parts.push((codes, scales, factors));
    }
    let [(gq, gs, gf), (dq, ds, df)]: [_; 2] = parts.try_into().map_err(|_| "two matrices")?;
    Ok(Checkpointed { format, codes: [gq, dq], scales: [gs, ds], factors: [gf, df] })
}

/// The experts that a cache of `slots` holds: those most used, by `counts` of each, the first where it is none.
pub fn chosen(slots: usize, counts: Option<&[u64]>) -> Vec<usize> {
    let mut experts: Vec<usize> = (0..EXPERTS).collect();
    if let Some(counts) = counts {
        experts.sort_by_key(|&e| std::cmp::Reverse(counts.get(e).copied().unwrap_or(0)));
    }
    experts.truncate(slots);
    experts
}

/// The bytes that a slot of the cache takes of a layer of `format`.
pub fn slot_bytes(hp: &Hp, format: Format) -> usize {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let [q, s] = format.row(n);
    let [dq, ds] = format.row(nff);
    2 * nff * (q + s) + n * (dq + ds)
}

/// The GPU's cache of the experts `held` of a layer: gate_up's and down's codes and scales of each, in its slot.
pub fn cache(cuda: &Cuda, hp: &Hp, layer: &Checkpointed, held: &[usize]) -> Result<Cached> {
    let (n, nff) = (hp.n_embd, hp.n_ff_exp);
    let bank = |m: usize, rows: usize, k: usize| -> Result<Bank> {
        let [qw, sw] = layer.format.row(k);
        let (mut codes, mut scales) = (vec![], vec![]);
        for &e in held {
            codes.extend_from_slice(&layer.codes[m][e * rows * qw..][..rows * qw]);
            scales.extend_from_slice(&layer.scales[m][e * rows * sw..][..sw * rows]);
        }
        // A cache of no slots has buffers of one element, which no kernel is given.
        let words: Vec<u32> = match codes.is_empty() {
            true => vec![0],
            false => codes.as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect(),
        };
        let words = cuda.upload(&words).map_err(text)?;
        Ok(match layer.format {
            Format::Nvfp4 => {
                let pairs: Vec<u16> = match scales.is_empty() {
                    true => vec![0],
                    false => scales.as_chunks::<2>().0.iter().map(|&s| u16::from_le_bytes(s)).collect(),
                };
                Bank::Nvfp4(words, cuda.upload(&pairs).map_err(text)?)
            }
            Format::Mxfp8 => {
                if scales.is_empty() {
                    scales.push(0);
                }
                Bank::Mxfp8(words, cuda.upload(&scales).map_err(text)?)
            }
        })
    };
    let mut table = vec![NONE; EXPERTS];
    for (slot, &e) in held.iter().enumerate() {
        table[e] = slot as u32;
    }
    let [gf, df] = [0, 1].map(|m| cuda.upload(&layer.factors[m]).map_err(text));
    Ok(Cached {
        slots: held.len(),
        table: cuda.upload(&table).map_err(text)?,
        held: table,
        gate_up: bank(0, 2 * nff, n)?,
        down: bank(1, n, nff)?,
        factors: [gf?, df?],
    })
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
        assert_eq!(chosen(3, Some(&counts)), [7, 100, 3]);
        assert_eq!(chosen(2, None), [0, 1]);
    }
}
