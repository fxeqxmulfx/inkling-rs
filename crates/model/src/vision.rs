//! The vision tower of Inkling-2-Mini (config.json's `vision_config`, the checkpoint's `model.visual.*`), and a
//! picture as it reads it, in plain Rust with each weight an f32, as [`reference`](crate::reference) has the model:
//! what the engine's kernels compute, to test them against.
//!
//! - A picture: decoded, its transparency over a checkerboard of 8-pixel squares of 204 and 153, and at the top left of
//!   a canvas of whole cells of 40 pixels, the rest of which is padding. Each cell becomes a row of the text model's
//!   width, the cells in raster order, which the prompt holds as many image pad tokens of: a picture of more cells than
//!   103 by 103, the most of the model card's largest, is scaled down to fewer, bicubic, as Pillow scales.
//! - Its patches: each 20 pixels square, a cell's four after one another, each value of the pixel's over 255 less 0.5,
//!   over 0.5, and -1 over 255 so of the padding's, rounded to BF16 as the reference's processor has them.
//! - The tower: the patches' products by the patch embedding, each plus the learned positions resampled to the grid,
//!   bilinear; a row of the class's before them; a layer norm; then 23 layers of a ViT, each the attention of all rows
//!   of all, q and k rotated by the patch's column and row, and an MLP of GELU, each output times its layer scale onto
//!   the rows.
//! - Each cell's four rows of patches as one, `proj_in`, GELU, and `proj_out`: the row of the cell, which stands in for
//!   an image pad token's embedding as it is, with no norm.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use serde_json::Value;

use crate::checkpoint::Checkpoint;
use crate::reference::{Mat, Numbers, dot};

/// The width of a head of the tower's attention, which its kernels are written for.
pub const HEAD: usize = 64;

/// The most cells of a picture: of 4096 pixels a side, the model card's largest picture.
pub const MOST_CELLS: usize = 103 * 103;

/// The most pixels of a picture that is decoded: more is refused before it is.
pub const MOST_PIXELS: u64 = 64 << 20;

/// OpenAI CLIP's means and deviations of the colors, which the reference's processor norms the pixels by before the
/// model's own, so that each value is rounded to BF16 twice.
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// The vision tower's shape, of config.json's `vision_config`, and the pixels' means and deviations of
/// processor_config.json's `image_processor`.
#[derive(Clone, Debug)]
pub struct VisionHp {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    /// pixels of a side of a patch
    pub patch: usize,
    /// patches of a side of a cell
    pub merge: usize,
    /// rows and columns of the learned positions
    pub grid: usize,
    pub eps: f32,
    /// the width of `proj_in`'s output
    pub n_mid: usize,
    /// the text model's width
    pub n_out: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl VisionHp {
    /// The tower's shape of the checkpoint's config.json and processor_config.json, where it has one.
    pub fn from_config(c: &Value, processor: Option<&Value>) -> Result<Option<VisionHp>, String> {
        let Some(t) = c.get("vision_config") else {
            return Ok(None);
        };
        let get = |k: &str| t.get(k).ok_or_else(|| format!("config.json: vision_config has no {k}"));
        let u =
            |k: &str| get(k)?.as_u64().map(|v| v as usize).ok_or_else(|| format!("config.json: {k} is not a count"));
        let f = |k: &str| get(k)?.as_f64().ok_or_else(|| format!("config.json: {k} is not a number"));
        if get("model_type")? != "inkling2_vision" || get("projector_bias")? != false {
            return Err("config.json: a vision tower that is not Inkling 2's".into());
        }
        let n_embd = u("hidden_size")?;
        let pixels = processor.and_then(|p| p.get("image_processor"));
        let three = |k: &str| -> Result<[f32; 3], String> {
            let Some(v) = pixels.and_then(|p| p.get(k)) else {
                return Ok([0.5; 3]);
            };
            let v: Vec<f32> = v.as_array().into_iter().flatten().filter_map(Value::as_f64).map(|x| x as f32).collect();
            v.try_into().map_err(|_| format!("processor_config.json: {k} is not 3 numbers"))
        };
        let hp = VisionHp {
            n_embd,
            n_head: u("num_attention_heads")?,
            n_layer: u("num_hidden_layers")?,
            n_ff: (n_embd as f64 * f("mlp_ratio")?) as usize,
            patch: u("native_patch_size")?,
            merge: u("adapter_merge_size")?,
            grid: u("posemb_grid_size")?,
            eps: f("layer_norm_eps")? as f32,
            n_mid: u("projection_hidden_dim")?,
            n_out: u("text_hidden_size")?,
            mean: three("image_mean")?,
            std: three("image_std")?,
        };
        hp.check()?;
        Ok(Some(hp))
    }

    /// A tower of a model of width `n_out` at small sizes, for tests: 2 layers of 2 heads, its positions of a grid of 4
    /// by 4.
    pub fn small(n_out: usize) -> VisionHp {
        VisionHp {
            n_embd: 2 * HEAD,
            n_head: 2,
            n_layer: 2,
            n_ff: 256,
            patch: 20,
            merge: 2,
            grid: 4,
            eps: 1e-5,
            n_mid: 256,
            n_out,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    /// Whether the kernels take this shape: heads of [`HEAD`], cells of 2 by 2 patches, widths of multiples of 16.
    pub fn check(&self) -> Result<(), String> {
        let sixteens = [self.n_embd, self.n_ff, self.n_mid, self.n_out, self.patch_len()].iter().all(|w| w % 16 == 0);
        if self.n_embd != HEAD * self.n_head || self.merge != 2 || self.grid < 2 || !sixteens {
            return Err(format!("a vision tower of a shape the engine does not take: {self:?}"));
        }
        Ok(())
    }

    /// Pixels of a side of a cell.
    pub fn cell(&self) -> usize {
        self.patch * self.merge
    }

    /// Values of a patch: its pixels' three colors.
    pub fn patch_len(&self) -> usize {
        3 * self.patch * self.patch
    }
}

/// A picture's pixels, row after row, each red, green and blue.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl Picture {
    /// The picture of a PNG, JPEG, GIF or WebP file: its first frame, its transparency over a checkerboard of 8-pixel
    /// squares of 204 and 153, as the reference's processor has it. One of more than [`MOST_PIXELS`] is refused.
    pub fn decode(bytes: &[u8]) -> Result<Picture, String> {
        let reader = || image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format();
        let bad = |e: &dyn std::fmt::Display| format!("an image that cannot be read: {e}");
        let (w, h) = reader().map_err(|e| bad(&e))?.into_dimensions().map_err(|e| bad(&e))?;
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > MOST_PIXELS {
            return Err(format!("an image of {w} by {h} pixels; the engine reads {MOST_PIXELS} pixels at most"));
        }
        let mut reader = reader().map_err(|e| bad(&e))?;
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(16 * MOST_PIXELS);
        reader.limits(limits);
        let image = reader.decode().map_err(|e| bad(&e))?;
        let (w, h) = (image.width() as usize, image.height() as usize);
        let rgb = if image.color().has_alpha() {
            let rgba = image.to_rgba8().into_raw();
            let mut rgb = Vec::with_capacity(3 * w * h);
            for (i, p) in rgba.as_chunks::<4>().0.iter().enumerate() {
                let (x, y, a) = (i % w, i / w, u32::from(p[3]));
                let back = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
                rgb.extend(p[..3].iter().map(|&c| ((u32::from(c) * a + back * (255 - a) + 127) / 255) as u8));
            }
            rgb
        } else {
            image.to_rgb8().into_raw()
        };
        Ok(Picture { w, h, rgb })
    }

    /// The picture as the tower of `hp` reads it: as it is where its cells are [`MOST_CELLS`] at most, else scaled to
    /// the largest whole cells that are, as the reference's `smart_resize` has them.
    pub fn planned(self, hp: &VisionHp) -> Picture {
        let c = hp.cell();
        if self.w.div_ceil(c) * self.h.div_ceil(c) <= MOST_CELLS {
            return self;
        }
        let (w, h) = fit(self.w, self.h, c, MOST_CELLS);
        self.resized(w, h)
    }

    /// The cells of the picture across and down, of `hp`'s.
    pub fn cells(&self, hp: &VisionHp) -> (usize, usize) {
        (self.w.div_ceil(hp.cell()), self.h.div_ceil(hp.cell()))
    }

    /// The patches of the picture on its canvas, `[cells][4][patch_len]`: each cell's four in turn, its top left, top
    /// right, bottom left and bottom right, the cells row after row; a patch's values by its pixels' rows, then their
    /// columns, then their colors, as the patch embedding has its columns.
    pub fn patches(&self, hp: &VisionHp) -> Vec<f32> {
        let (cols, rows) = self.cells(hp);
        let (p, m) = (hp.patch, hp.merge);
        let bf = |c: usize| (bf16(CLIP_STD[c]), bf16(CLIP_MEAN[c]));
        let clip = [bf(0), bf(1), bf(2)];
        let mut out = Vec::with_capacity(cols * rows * m * m * hp.patch_len());
        for cy in 0..rows {
            for cx in 0..cols {
                for dy in 0..m {
                    for dx in 0..m {
                        for ky in 0..p {
                            for kx in 0..p {
                                let (x, y) = ((cx * m + dx) * p + kx, (cy * m + dy) * p + ky);
                                for (c, &(cs, cm)) in clip.iter().enumerate() {
                                    let v = match x < self.w && y < self.h {
                                        true => f32::from(self.rgb[3 * (y * self.w + x) + c]),
                                        false => -1.0,
                                    };
                                    let v = bf16((v / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c]);
                                    out.push(bf16((v * cs + cm - hp.mean[c]) / hp.std[c]));
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The picture scaled to `w` by `h`, bicubic of a = -0.5 as Pillow scales, of 22-bit fixed point: the columns,
    /// then the rows.
    fn resized(&self, w: usize, h: usize) -> Picture {
        let mut rgb = self.rgb.clone();
        let mut at = (self.w, self.h);
        if w != at.0 {
            let taps = taps(at.0, w);
            let mut out = vec![0; 3 * w * at.1];
            for (row, out) in rgb.chunks_exact(3 * at.0).zip(out.chunks_exact_mut(3 * w)) {
                for (x, (start, k)) in taps.iter().enumerate() {
                    for c in 0..3 {
                        let s = k.iter().enumerate().map(|(i, &k)| i32::from(row[3 * (start + i) + c]) * k).sum();
                        out[3 * x + c] = clip8(s);
                    }
                }
            }
            (rgb, at) = (out, (w, at.1));
        }
        if h != at.1 {
            let (taps, line) = (taps(at.1, h), 3 * at.0);
            let mut out = vec![0; line * h];
            for (y, (start, k)) in taps.iter().enumerate() {
                for j in 0..line {
                    let s = k.iter().enumerate().map(|(i, &k)| i32::from(rgb[(start + i) * line + j]) * k).sum();
                    out[y * line + j] = clip8(s);
                }
            }
            (rgb, at) = (out, (at.0, h));
        }
        Picture { w: at.0, h: at.1, rgb }
    }
}

/// The bits of the fraction of [`Picture::resized`]'s weights.
const BITS: u32 = 22;

/// A sum of weighed pixels, as a pixel: rounded to the nearest, within 0 and 255.
fn clip8(s: i32) -> u8 {
    ((s + (1 << (BITS - 1))) >> BITS).clamp(0, 255) as u8
}

/// The cubic of Pillow's bicubic filter, a = -0.5.
fn cubic(x: f64) -> f64 {
    let (a, x) = (-0.5, x.abs());
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Of each of `out` samples of `len`, the first sample it weighs and their weights, in [`BITS`] of fraction.
fn taps(len: usize, out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = len as f64 / out as f64;
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    (0..out)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(len as i64) as usize;
            let w: Vec<f64> = (lo..hi).map(|i| cubic((i as f64 - center + 0.5) / fscale)).collect();
            let sum: f64 = w.iter().sum();
            let fixed = w.iter().map(|&v| {
                let v = if sum != 0.0 { v / sum } else { v };
                let s = v * f64::from(1u32 << BITS);
                (s + if v < 0.0 { -0.5 } else { 0.5 }) as i32
            });
            (lo, fixed.collect())
        })
        .collect()
}

/// Of a picture of `w` by `h` pixels, the size of whole cells of `f` pixels, `most` of them at most, as the reference's
/// `smart_resize` gives it: rounded to cells, half to even, and of more than `most`, the size times the root of the
/// share that holds `most`, floored to cells, then less a cell of its longer side until it holds them.
fn fit(w: usize, h: usize, f: usize, most: usize) -> (usize, usize) {
    let fl = f as f64;
    let round = |x: f64| ((x / fl).round_ties_even() as usize) * f;
    let floor = |x: f64| ((x / fl).floor() as usize) * f;
    let ceil = |x: f64| ((x / fl).ceil() as usize) * f;
    let (wf, hf, most_px) = (w as f64, h as f64, (most * f * f) as f64);
    let (mut wb, mut hb) = (round(wf), round(hf));
    if (hb * wb) as f64 > most_px {
        let beta = (hf * wf / most_px).sqrt();
        (hb, wb) = (floor(hf / beta).max(f), floor(wf / beta).max(f));
    } else if hb * wb < f * f {
        let beta = ((f * f) as f64 / (hf * wf)).sqrt();
        (hb, wb) = (ceil(hf * beta), ceil(wf * beta));
    }
    (hb, wb) = (hb.max(f), wb.max(f));
    while (hb / f) * (wb / f) > most {
        if hb == f && wb == f {
            break;
        }
        if hb == f {
            wb = (most * f).max(f);
        } else if wb == f {
            hb = (most * f).max(f);
        } else {
            let beta = ((hb * wb) as f64 / most_px).sqrt();
            let (h2, w2) = (floor(hb as f64 / beta).max(f), floor(wb as f64 / beta).max(f));
            if (h2, w2) == (hb, wb) {
                if hb > wb {
                    hb -= f;
                } else {
                    wb -= f;
                }
            } else {
                (hb, wb) = (h2, w2);
            }
        }
    }
    (wb, hb)
}

/// `x` rounded to the nearest BF16, ties to even.
pub fn bf16(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u + 0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

/// A layer of the tower: its norms' gains and biases, its layer scales, and its products' weights and biases.
#[derive(Clone, Debug)]
pub struct VisionLayer {
    pub ln1: [Vec<f32>; 2],
    pub ln2: [Vec<f32>; 2],
    pub ls1: Vec<f32>,
    pub ls2: Vec<f32>,
    /// q, k and v's rows, one after another, and their biases
    pub qkv: Mat,
    pub qkv_b: Vec<f32>,
    pub out: Mat,
    pub out_b: Vec<f32>,
    pub fc: Mat,
    pub fc_b: Vec<f32>,
    pub proj: Mat,
    pub proj_b: Vec<f32>,
}

/// The tower's weights, each an f32.
#[derive(Clone, Debug)]
pub struct VisionWeights {
    /// `[n_embd][patch_len]`
    pub patch: Mat,
    /// `[grid][grid][n_embd]`
    pub pos: Vec<f32>,
    pub class: Vec<f32>,
    pub class_pos: Vec<f32>,
    pub pre: [Vec<f32>; 2],
    pub layers: Vec<VisionLayer>,
    /// `[n_mid][4 n_embd]`
    pub proj_in: Mat,
    /// `[n_out][n_mid]`
    pub proj_out: Mat,
}

/// The name of the tower's tensor `s`.
pub fn tensor(s: &str) -> String {
    format!("model.visual.{s}")
}

/// The name of layer `l`'s tensor `s`.
pub fn layer_tensor(l: usize, s: &str) -> String {
    tensor(&format!("backbone.layers.{l}.{s}"))
}

impl VisionWeights {
    /// The tower's weights of checkpoint `ck`, of shape `hp`.
    pub fn read(ck: &Checkpoint, hp: &VisionHp) -> Result<VisionWeights, String> {
        let (e, f) = (hp.n_embd, hp.n_ff);
        let floats = |name: String, len: usize| -> Result<Vec<f32>, String> {
            let v = ck.floats(&name)?;
            if v.len() != len {
                return Err(format!("{name} has {} values, not {len}", v.len()));
            }
            Ok(v)
        };
        let mat = |name: String, rows: usize, cols: usize| -> Result<Mat, String> {
            Ok(Mat::new(rows, cols, floats(name, rows * cols)?))
        };
        let embed = |s: &str| tensor(&format!("backbone.embeddings.{s}"));
        let layers = (0..hp.n_layer)
            .map(|l| {
                let t = |s: &str| layer_tensor(l, s);
                let mut qkv = Vec::with_capacity(3 * e * e);
                let mut qkv_b = Vec::with_capacity(3 * e);
                for s in ["q", "k", "v"] {
                    qkv.extend(floats(t(&format!("self_attn.{s}_proj.weight")), e * e)?);
                    qkv_b.extend(floats(t(&format!("self_attn.{s}_proj.bias")), e)?);
                }
                Ok(VisionLayer {
                    ln1: [floats(t("ln_1.weight"), e)?, floats(t("ln_1.bias"), e)?],
                    ln2: [floats(t("ln_2.weight"), e)?, floats(t("ln_2.bias"), e)?],
                    ls1: floats(t("ls_1.gamma"), e)?,
                    ls2: floats(t("ls_2.gamma"), e)?,
                    qkv: Mat::new(3 * e, e, qkv),
                    qkv_b,
                    out: mat(t("self_attn.out_proj.weight"), e, e)?,
                    out_b: floats(t("self_attn.out_proj.bias"), e)?,
                    fc: mat(t("mlp.c_fc.weight"), f, e)?,
                    fc_b: floats(t("mlp.c_fc.bias"), f)?,
                    proj: mat(t("mlp.c_proj.weight"), e, f)?,
                    proj_b: floats(t("mlp.c_proj.bias"), e)?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(VisionWeights {
            patch: mat(embed("patch_embedding.weight"), e, hp.patch_len())?,
            pos: floats(embed("position_embedding"), hp.grid * hp.grid * e)?,
            class: floats(embed("class_embedding"), e)?,
            class_pos: floats(embed("cls_position_embedding"), e)?,
            pre: [floats(tensor("backbone.ln_pre.weight"), e)?, floats(tensor("backbone.ln_pre.bias"), e)?],
            layers,
            proj_in: mat(tensor("proj_in.weight"), hp.n_mid, hp.merge * hp.merge * e)?,
            proj_out: mat(tensor("proj_out.weight"), hp.n_out, hp.n_mid)?,
        })
    }

    /// Weights of tower `hp` from `seed`, of about the sizes that keep the rows near 1 through a layer, each a BF16.
    pub fn random(hp: &VisionHp, seed: u64) -> VisionWeights {
        let mut r = Numbers::new(seed);
        let (e, f) = (hp.n_embd, hp.n_ff);
        let ones = |r: &mut Numbers, len: usize| -> Vec<f32> { r.floats(len, 0.25).iter().map(|x| 1.0 + x).collect() };
        let layers = (0..hp.n_layer)
            .map(|_| VisionLayer {
                ln1: [ones(&mut r, e), r.floats(e, 0.1)],
                ln2: [ones(&mut r, e), r.floats(e, 0.1)],
                ls1: r.floats(e, 0.5),
                ls2: r.floats(e, 0.5),
                qkv: r.mat(3 * e, e),
                qkv_b: r.floats(3 * e, 0.1),
                out: r.mat(e, e),
                out_b: r.floats(e, 0.1),
                fc: r.mat(f, e),
                fc_b: r.floats(f, 0.1),
                proj: r.mat(e, f),
                proj_b: r.floats(e, 0.1),
            })
            .collect();
        let mut w = VisionWeights {
            patch: r.mat(e, hp.patch_len()),
            pos: r.floats(hp.grid * hp.grid * e, 0.5),
            class: r.floats(e, 0.5),
            class_pos: r.floats(e, 0.5),
            pre: [ones(&mut r, e), r.floats(e, 0.1)],
            layers,
            proj_in: r.mat(hp.n_mid, hp.merge * hp.merge * e),
            proj_out: r.mat(hp.n_out, hp.n_mid),
        };
        w.round();
        w
    }

    /// Each weight rounded to BF16, as a checkpoint holds them.
    fn round(&mut self) {
        let mut all: Vec<&mut Vec<f32>> = vec![
            &mut self.patch.w,
            &mut self.pos,
            &mut self.class,
            &mut self.class_pos,
            &mut self.proj_in.w,
            &mut self.proj_out.w,
        ];
        let [pw, pb] = &mut self.pre;
        all.extend([pw, pb]);
        for l in &mut self.layers {
            let [a, b] = &mut l.ln1;
            let [c, d] = &mut l.ln2;
            all.extend([a, b, c, d, &mut l.ls1, &mut l.ls2, &mut l.qkv.w, &mut l.qkv_b, &mut l.out.w, &mut l.out_b]);
            all.extend([&mut l.fc.w, &mut l.fc_b, &mut l.proj.w, &mut l.proj_b]);
        }
        for v in all {
            v.iter_mut().for_each(|x| *x = bf16(*x));
        }
    }
}

/// The error function, of Numerical Recipes' Chebyshev fit of its complement, of a relative error below 1.2e-7.
pub fn erf(x: f32) -> f32 {
    let z = f64::from(x).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    (if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }) as f32
}

/// GELU of the error function, as the tower's MLPs and projector have it.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// A layer norm of `x` with gain `w` and bias `b`.
pub fn layer_norm(x: &[f32], [w, b]: &[Vec<f32>; 2], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) * r * w + b).collect()
}

/// Of patch `t` of a picture of `cols` cells across, as [`Picture::patches`] has them, its row and column of patches.
pub fn place(t: usize, cols: usize) -> (usize, usize) {
    let (cell, i) = (t / 4, t % 4);
    (2 * (cell / cols) + i / 2, 2 * (cell % cols) + i % 2)
}

/// Of `i` of `size` positions, the two of `grid` that its bilinear resample weighs, and their weights: torch's taps,
/// of corners not aligned, within the grid.
pub fn taps_of(i: usize, size: usize, grid: usize) -> [(usize, f32); 2] {
    let src = (i as f32 + 0.5) * grid as f32 / size as f32 - 0.5;
    let fl = src.floor();
    let w0 = (1.0 - (src - fl).abs()).max(0.0);
    let w1 = (1.0 - (src - fl - 1.0).abs()).max(0.0);
    let at = |k: f32| (k.max(0.0) as usize).min(grid - 1);
    [(at(fl), w0), (at(fl + 1.0), w1)]
}

/// The rotation of q and k's pair `j` of a head, of a patch at `(row, col)`: by its column plus 1 of pairs below 16
/// and its row plus 1 of the others, each at the frequency of `j % 16`; the class's row, at `None`, is not turned.
pub fn turn(j: usize, at: Option<(usize, usize)>) -> (f32, f32) {
    let quarter = HEAD / 4;
    let inv = 1.0 / 10000f32.powf((2 * (j % quarter)) as f32 / (2 * quarter) as f32);
    let k = at.map_or(0, |(row, col)| if j < quarter { col + 1 } else { row + 1 });
    let th = k as f32 * inv;
    (th.cos(), th.sin())
}

/// The rows of the cells of a picture of `cols` by `rows` cells, `[cells][n_out]`, of its `patches` as
/// [`Picture::patches`] gives them.
pub fn encode(hp: &VisionHp, w: &VisionWeights, (cols, rows): (usize, usize), patches: &[f32]) -> Vec<f32> {
    let (e, heads) = (hp.n_embd, hp.n_head);
    let n = 4 * cols * rows;
    let (gx, gy) = (2 * cols, 2 * rows);
    assert_eq!(patches.len(), n * hp.patch_len());
    // The class's row, then each patch's product plus its position's.
    let mut x: Vec<Vec<f32>> = vec![w.class.iter().zip(&w.class_pos).map(|(a, b)| a + b).collect()];
    for (t, p) in patches.chunks_exact(hp.patch_len()).enumerate() {
        let (py, px) = place(t, cols);
        let mut row = w.patch.times(p);
        for (y, wy) in taps_of(py, gy, hp.grid) {
            for (xx, wx) in taps_of(px, gx, hp.grid) {
                let pos = &w.pos[(y * hp.grid + xx) * e..(y * hp.grid + xx + 1) * e];
                row.iter_mut().zip(pos).for_each(|(r, p)| *r += p * wy * wx);
            }
        }
        x.push(row);
    }
    let mut x: Vec<Vec<f32>> = x.iter().map(|r| layer_norm(r, &w.pre, hp.eps)).collect();
    let at = |t: usize| (t > 0).then(|| place(t - 1, cols));
    let scale = 1.0 / (HEAD as f32).sqrt();
    for l in &w.layers {
        // q, k and v of each row, q and k turned.
        let qkv: Vec<Vec<f32>> = x
            .iter()
            .enumerate()
            .map(|(t, r)| {
                let mut v = l.qkv.times(&layer_norm(r, &l.ln1, hp.eps));
                v.iter_mut().zip(&l.qkv_b).for_each(|(v, b)| *v += b);
                for h in 0..2 * heads {
                    let head = &mut v[h * HEAD..(h + 1) * HEAD];
                    for j in 0..HEAD / 2 {
                        let (c, s) = turn(j, at(t));
                        let (a, b) = (head[2 * j], head[2 * j + 1]);
                        (head[2 * j], head[2 * j + 1]) = (a * c - b * s, b * c + a * s);
                    }
                }
                v
            })
            .collect();
        for (t, r) in x.iter_mut().enumerate() {
            let mut att = vec![0.0; e];
            for h in 0..heads {
                let q = &qkv[t][h * HEAD..(h + 1) * HEAD];
                let scores: Vec<f32> =
                    qkv.iter().map(|k| dot(q, &k[e + h * HEAD..e + (h + 1) * HEAD]) * scale).collect();
                let most = scores.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
                let exps: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (p, v) in exps.iter().zip(&qkv) {
                    let v = &v[2 * e + h * HEAD..2 * e + (h + 1) * HEAD];
                    att[h * HEAD..(h + 1) * HEAD].iter_mut().zip(v).for_each(|(a, v)| *a += p / sum * v);
                }
            }
            let o = l.out.times(&att);
            for (((r, o), b), s) in r.iter_mut().zip(o).zip(&l.out_b).zip(&l.ls1) {
                *r += s * (o + b);
            }
            let mut f = l.fc.times(&layer_norm(r, &l.ln2, hp.eps));
            f.iter_mut().zip(&l.fc_b).for_each(|(f, b)| *f = gelu(*f + b));
            let o = l.proj.times(&f);
            for (((r, o), b), s) in r.iter_mut().zip(o).zip(&l.proj_b).zip(&l.ls2) {
                *r += s * (o + b);
            }
        }
    }
    // Each cell's four patches' rows as one.
    let mut out = Vec::with_capacity(cols * rows * hp.n_out);
    for cell in x[1..].as_chunks::<4>().0 {
        let joined: Vec<f32> = cell.concat();
        let mid: Vec<f32> = w.proj_in.times(&joined).into_iter().map(gelu).collect();
        out.extend(w.proj_out.times(&mid));
    }
    out
}

/// The first id of the rows of pictures: ids past any vocabulary's, each a row of a picture that stands in for an
/// image pad token's embedding, so that a sequence's ids say which picture it read, and a prompt that has the same
/// picture reuses what the sequence has of it.
pub const PICTURES: u32 = 1 << 31;

/// The bytes of pictures' rows that [`Pictures`] holds at most, of those used the longest ago past it.
const HELD: usize = 1 << 30;

/// A picture's rows and the first of their ids.
#[derive(Clone, Debug)]
struct Held {
    key: u64,
    first: u32,
    rows: Arc<Vec<f32>>,
}

/// The pictures a sequence may read: each one's rows `[cells][width]` and their ids, one each, by a key of its file's
/// bytes. It holds [`HELD`] bytes of rows, those used the longest ago going past them.
#[derive(Clone, Debug)]
pub struct Pictures {
    width: usize,
    next: u32,
    held: Vec<Held>,
}

impl Pictures {
    /// The pictures of rows of `width`.
    pub fn new(width: usize) -> Pictures {
        Pictures { width, next: PICTURES, held: vec![] }
    }

    /// The key of a picture's file of `bytes`.
    pub fn key(bytes: &[u8]) -> u64 {
        let mut h = DefaultHasher::new();
        bytes.hash(&mut h);
        h.finish()
    }

    /// The ids of the rows of the picture of `key`, which is now the last used, where it is held.
    pub fn find(&mut self, key: u64) -> Option<Range<u32>> {
        let at = self.held.iter().position(|p| p.key == key)?;
        let p = self.held.remove(at);
        let ids = p.first..p.first + (p.rows.len() / self.width) as u32;
        self.held.push(p);
        Some(ids)
    }

    /// Holds the `rows` of the picture of `key`: the ids of its rows.
    pub fn put(&mut self, key: u64, rows: Vec<f32>) -> Result<Range<u32>, String> {
        let cells = rows.len() / self.width;
        if cells == 0 || !rows.len().is_multiple_of(self.width) {
            return Err(format!("a picture's rows of {} values, of rows of {}", rows.len(), self.width));
        }
        let first = self.next;
        self.next = first.checked_add(cells as u32).ok_or("no ids left for the rows of pictures")?;
        self.held.retain(|p| p.key != key);
        self.held.push(Held { key, first, rows: Arc::new(rows) });
        let mut bytes: usize = self.held.iter().map(|p| 4 * p.rows.len()).sum();
        while bytes > HELD && self.held.len() > 1 {
            bytes -= 4 * self.held.remove(0).rows.len();
        }
        Ok(first..first + cells as u32)
    }

    /// The row of `id`, where it is a held picture's.
    pub fn row(&self, id: u32) -> Option<&[f32]> {
        self.held.iter().find_map(|p| {
            let i = id.checked_sub(p.first)? as usize;
            p.rows.get(i * self.width..(i + 1) * self.width)
        })
    }

    /// The width of the rows.
    pub fn width(&self) -> usize {
        self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of `w` by `h` of a gradient of each color.
    fn gradient(w: usize, h: usize) -> Picture {
        let rgb = (0..w * h).flat_map(|i| [(i % w * 255 / w) as u8, (i / w * 255 / h) as u8, 128]).collect();
        Picture { w, h, rgb }
    }

    #[test]
    fn a_picture_takes_whole_cells_and_the_padding_is_minus_one_over_255() {
        let hp = VisionHp::small(64);
        let p = gradient(50, 30);
        assert_eq!(p.cells(&hp), (2, 1));
        let rows = p.patches(&hp);
        assert_eq!(rows.len(), 2 * 4 * hp.patch_len());
        // The second cell's top right patch is past the picture's 50 columns: all padding.
        let pad = &rows[7 * hp.patch_len()..8 * hp.patch_len()];
        let v = bf16(
            (bf16((-1.0 / 255.0 - CLIP_MEAN[0]) / CLIP_STD[0]) * bf16(CLIP_STD[0]) + bf16(CLIP_MEAN[0]) - 0.5) / 0.5,
        );
        assert_eq!(pad[0], v);
        assert!((v + 1.0078).abs() < 0.01, "{v}");
        // The first patch's first pixel is the picture's, near -1 of red 0 and -0.0 of the blue 128.
        let first = &rows[..3];
        assert!((first[0] + 1.0).abs() < 0.01 && first[2].abs() < 0.01, "{first:?}");
    }

    #[test]
    fn the_patches_of_a_cell_are_its_four_in_raster_order() {
        assert_eq!(
            (0..8).map(|t| place(t, 2)).collect::<Vec<_>>(),
            [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
        );
    }

    #[test]
    fn a_picture_of_too_many_cells_is_scaled_to_fewer() {
        let (w, h) = fit(4400, 4400, 40, MOST_CELLS);
        assert!(w % 40 == 0 && h % 40 == 0 && (w / 40) * (h / 40) <= MOST_CELLS, "{w} {h}");
        assert!(w == h && w >= 4080, "{w} {h}");
        let (w, h) = fit(100_000, 50, 40, MOST_CELLS);
        assert!((w / 40) * (h / 40) <= MOST_CELLS && h == 40, "{w} {h}");
        // Pillow's bicubic of a flat picture is flat.
        let p = Picture { w: 9, h: 7, rgb: vec![77; 9 * 7 * 3] };
        let q = p.resized(4, 3);
        assert_eq!((q.w, q.h), (4, 3));
        assert!(q.rgb.iter().all(|&v| v == 77));
    }

    #[test]
    fn the_positions_resample_within_the_grid() {
        // Of a grid of 32 to 64 positions, each sample weighs two of the grid by fractions summing to 1.
        for i in 0..64 {
            let [(a, wa), (b, wb)] = taps_of(i, 64, 32);
            assert!(a < 32 && b < 32 && (wa + wb - 1.0).abs() < 1e-6);
        }
        // The first weighs the grid's first alone.
        let [(a, _), (b, _)] = taps_of(0, 64, 32);
        assert_eq!((a, b), (0, 0));
    }

    #[test]
    fn the_error_function_is_near_its_values() {
        for (x, want) in [(0.0, 0.0), (0.5, 0.520_499_9), (1.0, 0.842_700_8), (-2.0, -0.995_322_3), (3.5, 0.999_999_3)]
        {
            assert!((erf(x) - want).abs() < 2e-7, "{x}: {}", erf(x));
        }
    }

    #[test]
    fn the_tower_gives_a_row_of_each_cell_that_depends_on_the_picture() {
        let hp = VisionHp::small(64);
        let w = VisionWeights::random(&hp, 3);
        let a = gradient(70, 45);
        let rows = encode(&hp, &w, a.cells(&hp), &a.patches(&hp));
        assert_eq!(rows.len(), 2 * 2 * 64);
        assert!(rows.iter().all(|v| v.is_finite()));
        let mut b = a.clone();
        b.rgb[0] = 255;
        assert_ne!(encode(&hp, &w, b.cells(&hp), &b.patches(&hp)), rows);
    }

    #[test]
    fn pictures_keep_their_ids_and_their_rows() {
        let mut p = Pictures::new(2);
        let a = p.put(7, vec![1.0, 2.0, 3.0, 4.0]).unwrap_or(0..0);
        assert_eq!(a, PICTURES..PICTURES + 2);
        let b = p.put(8, vec![5.0, 6.0]).unwrap_or(0..0);
        assert_eq!(b, PICTURES + 2..PICTURES + 3);
        assert_eq!(p.find(7), Some(a.clone()));
        assert_eq!(p.row(a.start + 1), Some(&[3.0, 4.0][..]));
        assert_eq!(p.row(b.start), Some(&[5.0, 6.0][..]));
        assert_eq!(p.row(b.end), None);
        assert_eq!(p.find(9), None);
    }
}
