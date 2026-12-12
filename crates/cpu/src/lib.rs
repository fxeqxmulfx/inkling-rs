//! CPU kernels of the engine: the products of the routed experts that the GPU's cache does not hold. Each is a safe
//! kernel of kernite's: kernite proves at compile time that it reaches only inside the slices it is given, and the
//! kernel checks, each time it is called, that the CPU has AVX2, FMA and F16C, and panics where it has not.
//!
//! A matrix is laid out once, when it is loaded, a row at a time, in groups of 64 values that the kernels read in
//! order: of 8 vectors of 8 floats, whose lane `j` is values `8 j` to `8 j + 7` of the group, so that the scales of a
//! group are one vector. [`nvfp4`] and [`mxfp8`] say how each format's group is kept. The activations of a product are
//! put in the same order first, by [`order`], which the rows share.
//!
//! [`Experts`] are a layer's experts at one NUMA node, which has a part of each expert's pairs of gate and up rows,
//! and a step of theirs gives the node's part of a token's output, and a batch the node's part of a batch's outputs.

mod dense;
mod experts;
pub mod far;
pub mod mxfp8;
pub mod nvfp4;
mod situ;

pub use dense::Matrix;
pub use experts::{Experts, Room, Source};
pub use situ::situ;

/// The format of a layer's experts, as the checkpoint has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// E2M1 codes, an E4M3 scale for each 16, and a factor for each expert.
    Nvfp4,
    /// E4M3 codes and a UE8M0 scale for each 32.
    Mxfp8,
}

impl Format {
    /// The bytes of the checkpoint's codes and scales of a row of `k` values.
    pub fn row(self, k: usize) -> [usize; 2] {
        match self {
            Format::Nvfp4 => [k / 2, k / 16],
            Format::Mxfp8 => [k, k / 32],
        }
    }

    /// The bytes of a row of `k` values in the layout.
    pub fn laid(self, k: usize) -> usize {
        k / 64
            * match self {
                Format::Nvfp4 => nvfp4::GROUP,
                Format::Mxfp8 => mxfp8::GROUP,
            }
    }

    /// A row of `k` values, a multiple of 64, in the layout, into `out`, of [`Format::laid`] bytes, from the
    /// checkpoint's codes and scales of it.
    pub fn lay(self, codes: &[u8], scales: &[u8], out: &mut [u8]) {
        match self {
            Format::Nvfp4 => nvfp4::lay(codes, scales, out),
            Format::Mxfp8 => mxfp8::lay(codes, scales, out),
        }
    }

    /// `y[r][t] = factor (row r . token t)` for the rows of a matrix in the layout, `w`, and the activations of `np`
    /// tokens, 1, 2 or 4, in its order, `x` from [`order`]: as many rows as `y` has room for, while `w` has them.
    pub fn rows(self, w: &[u8], x: &[f32], y: &mut [f32], np: usize, factor: f32) {
        match self {
            Format::Nvfp4 => nvfp4::rows(w, x, y, np, factor),
            Format::Mxfp8 => mxfp8::rows(w, x, y, np, factor),
        }
    }
}

/// Where the layouts' order has value `i` of a token's activations: of group `g`, lane `j` and vector `v`, `i = 64 g +
/// 8 j + v`, at `64 g + 8 v + j`. The order is its own inverse.
pub const fn position(i: usize) -> usize {
    i & !63 | (i & 7) << 3 | i >> 3 & 7
}

/// The activations of `x.len()` tokens, 1, 2 or 4, each of `k` values, a multiple of 64, in the layouts' order, into
/// `out` `[k x.len()]`: vector `v` of group `g` of token `t` is the 8 floats at `8 ((8 g + v) np + t)`.
pub fn order(x: &[&[f32]], out: &mut [f32]) {
    let (np, k) = (x.len(), x.first().map_or(0, |x| x.len()));
    assert!(matches!(np, 1 | 2 | 4) && k.is_multiple_of(64), "{np} tokens of {k} values");
    assert!(x.iter().all(|x| x.len() == k) && out.len() == k * np, "{np} tokens of {k} values into {}", out.len());
    for (t, x) in x.iter().enumerate() {
        for (i, &x) in x.iter().enumerate() {
            let p = position(i);
            out[(p & !7) * np + 8 * t + (p & 7)] = x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes from a seed, the same on every machine: xorshift64*.
    pub(crate) fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
            })
            .collect()
    }

    /// Floats in -2 to 2 from a seed.
    pub(crate) fn floats(seed: u64, n: usize) -> Vec<f32> {
        bytes(seed, n).iter().map(|&b| f32::from(b) / 64.0 - 2.0).collect()
    }

    /// `count` rows of `k` values of `format` in the layout, from the checkpoint's codes and scales.
    pub(crate) fn laid(format: Format, count: usize, k: usize, codes: &[u8], scales: &[u8]) -> Vec<u8> {
        let [qw, sw] = format.row(k);
        let mut w = vec![0; count * format.laid(k)];
        for (r, out) in w.chunks_exact_mut(format.laid(k)).enumerate() {
            format.lay(&codes[r * qw..][..qw], &scales[r * sw..][..sw], out);
        }
        w
    }

    #[test]
    fn the_order_is_its_own_inverse_and_keeps_groups() {
        for i in 0..256 {
            assert_eq!(position(position(i)), i);
            assert_eq!(position(i) / 64, i / 64);
        }
    }

    /// Each row of a matrix of each format, times 1, 2 and 4 tokens, is what the checkpoint's codes and scales give it,
    /// up to the rounding of floats.
    pub(crate) fn check(
        format: Format,
        count: usize,
        k: usize,
        codes: &[u8],
        scales: &[u8],
        value: impl Fn(usize, usize) -> f64,
    ) {
        let w = laid(format, count, k, codes, scales);
        let x: Vec<Vec<f32>> = (0..4).map(|t| floats(3 + t, k)).collect();
        for np in [1, 2, 4] {
            let xs: Vec<&[f32]> = x.iter().take(np).map(Vec::as_slice).collect();
            let mut ordered = vec![0.0; k * np];
            order(&xs, &mut ordered);
            let mut y = vec![f32::NAN; count * np];
            format.rows(&w, &ordered, &mut y, np, 0.75);
            for r in 0..count {
                for (t, x) in xs.iter().enumerate() {
                    let want = 0.75 * x.iter().enumerate().map(|(i, &x)| value(r, i) * f64::from(x)).sum::<f64>();
                    let got = f64::from(y[r * np + t]);
                    assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "np {np} row {r} token {t}: {got} {want}");
                }
            }
        }
    }
}
