//! The vision tower on the GPU: a picture's patches to the rows that stand in for its image pad tokens, as
//! [`encode`](ik_model::vision::encode) has them, of BF16 products and of q, k and v in f16. The host holds the
//! products' weights, page-locked, and the GPU two layers' at a time, that it works and the next, which it copies
//! beside its work, so that the cache of experts keeps its memory; it holds the norms', the biases and the positions
//! always, which are small. The rows of a big picture go through the products in runs of [`RUN`], of bounded memory.

use std::ops::Range;
use std::rc::Rc;

use ik_model::reference::Mat;
use ik_model::vision::{HEAD, VisionHp, VisionWeights, place, taps_of, turn};
use kernite_cuda::{Buffer, Cuda, Part, Unified};

use crate::step::{Kernels, grid};
use crate::{Result, text};

/// The rows of the tower's products at once at most: of the MLP's, 2048 rows of 4096 floats are 32 MiB.
const RUN: usize = 2048;

/// The threads of a block of a row's kernels.
const THREADS: usize = 256;

/// The BF16 words of `m`, two values each, as `gemm` takes them: each value BF16 already, as a checkpoint has it.
fn words(m: &Mat) -> Vec<u32> {
    m.w.as_chunks::<2>().0.iter().map(|p| (p[0].to_bits() >> 16) | (p[1].to_bits() & 0xffff_0000)).collect()
}

/// Writes the words of `mats` after those that `at` says are written to `to`, and gives where they are.
fn put_words(to: &mut [u32], at: &mut usize, mats: &[&Mat]) -> Result<Range<usize>> {
    let first = *at;
    for m in mats {
        let words = words(m);
        let end = *at + words.len();
        to.get_mut(*at..end).ok_or("the tower's words past their memory")?.copy_from_slice(&words);
        *at = end;
    }
    Ok(first..*at)
}

/// `m`, the attention's output product, of its columns in the order of `attend`'s output: column `8 heads j + 8 h + r`
/// is value `8 j + r` of head `h`, of 8 runs of 8 values a head.
fn heads_inside(m: &Mat, heads: usize) -> Mat {
    let mut w = Vec::with_capacity(m.w.len());
    for row in m.w.chunks_exact(m.cols) {
        w.extend((0..m.cols).map(|c| row[HEAD * (c / 8 % heads) + 8 * (c / (8 * heads)) + c % 8]));
    }
    Mat::new(m.rows, m.cols, w)
}

/// Where a layer's vectors are in the tower's buffer of them.
struct Vectors {
    ln1: [Range<usize>; 2],
    ln2: [Range<usize>; 2],
    ls1: Range<usize>,
    ls2: Range<usize>,
    qkv_b: Range<usize>,
    out_b: Range<usize>,
    fc_b: Range<usize>,
    proj_b: Range<usize>,
}

/// The tower of a checkpoint's, on a GPU.
pub struct Tower {
    hp: VisionHp,
    /// The words of the products, page-locked: where each layer's are in it, q, k and v's, the attention's output's,
    /// of its columns as [`heads_inside`] has them, the MLP's up and down; and where the merge's two are.
    host: Rc<Unified<'static, u32>>,
    layers: Vec<Range<usize>>,
    merge: Range<usize>,
    /// The patches' product, and the vectors: the positions, the class's row plus its position, the norm before the
    /// layers, a bias of zeros of the merge's first product, and each layer's.
    patch: Buffer<u32>,
    small: Buffer<f32>,
    pos: Range<usize>,
    class: Range<usize>,
    pre: [Range<usize>; 2],
    zeros: Range<usize>,
    vectors: Vec<Vectors>,
}

/// A part of `b` or an error.
fn part<T: kernite_cuda::Plain>(b: &Buffer<T>, r: Range<usize>) -> Result<Part<&Buffer<T>>> {
    b.part(r.clone()).ok_or_else(|| format!("{r:?} is past a buffer of {}", b.len()))
}

/// A part of `b` to write, or an error.
fn part_mut<T: kernite_cuda::Plain>(b: &mut Buffer<T>, r: Range<usize>) -> Result<Part<&mut Buffer<T>>> {
    let len = b.len();
    b.part_mut(r.clone()).ok_or_else(|| format!("{r:?} is past a buffer of {len}"))
}

impl Tower {
    /// The tower of shape `hp` and weights `w`, its vectors on the GPU of `cuda`.
    pub fn new(cuda: &Cuda, hp: &VisionHp, w: &VisionWeights) -> Result<Tower> {
        hp.check()?;
        let mut all = vec![];
        let mut put = |v: &[f32]| {
            all.extend_from_slice(v);
            all.len() - v.len()..all.len()
        };
        let class: Vec<f32> = w.class.iter().zip(&w.class_pos).map(|(a, b)| a + b).collect();
        let (pos, class) = (put(&w.pos), put(&class));
        let pre = [put(&w.pre[0]), put(&w.pre[1])];
        let zeros = put(&vec![0.0; hp.n_mid]);
        let mut vectors = vec![];
        let len = |m: &Mat| m.w.len() / 2;
        let of_layers: usize = w.layers.iter().map(|l| len(&l.qkv) + len(&l.out) + len(&l.fc) + len(&l.proj)).sum();
        let mut host = cuda.pinned::<u32>(of_layers + len(&w.proj_in) + len(&w.proj_out)).map_err(text)?;
        let (to, mut at) = (host.host_mut().map_err(text)?, 0);
        let mut layers = vec![];
        for l in &w.layers {
            vectors.push(Vectors {
                ln1: [put(&l.ln1[0]), put(&l.ln1[1])],
                ln2: [put(&l.ln2[0]), put(&l.ln2[1])],
                ls1: put(&l.ls1),
                ls2: put(&l.ls2),
                qkv_b: put(&l.qkv_b),
                out_b: put(&l.out_b),
                fc_b: put(&l.fc_b),
                proj_b: put(&l.proj_b),
            });
            layers.push(put_words(to, &mut at, &[&l.qkv, &heads_inside(&l.out, hp.n_head), &l.fc, &l.proj])?);
        }
        let merge = put_words(to, &mut at, &[&w.proj_in, &w.proj_out])?;
        Ok(Tower {
            hp: hp.clone(),
            host: Rc::new(host),
            layers,
            merge,
            patch: cuda.upload(&words(&w.patch)).map_err(text)?,
            small: cuda.upload(&all).map_err(text)?,
            pos,
            class,
            pre,
            zeros,
            vectors,
        })
    }

    /// The bytes of the GPU's memory that [`encode`](Tower::encode) takes of a picture of `cells` cells.
    pub fn bytes(&self, cells: usize) -> usize {
        let hp = &self.hp;
        let (e, rows) = (hp.n_embd, 1 + 4 * cells);
        let run = RUN.min(rows);
        let weights = self.layers.iter().chain([&self.merge]).map(Range::len).max().unwrap_or(0);
        let wide = (3 * e).max(hp.n_ff).max(hp.n_mid);
        4 * (2 * rows * e + run * (wide + hp.patch_len() + hp.n_out) + rows * 72 + 2 * weights)
            + 2 * (2 * rows * e + e * rows.next_multiple_of(16))
    }

    /// The rows of a picture of `cols` by `rows` cells, `[cells][n_out]`, of its `patches` as
    /// [`Picture::patches`](ik_model::vision::Picture::patches) gives them.
    pub fn encode(&self, cuda: &Cuda, k: &Kernels, (cols, rows): (usize, usize), patches: &[f32]) -> Result<Vec<f32>> {
        let hp = &self.hp;
        let (e, f, heads, pl) = (hp.n_embd, hp.n_ff, hp.n_head, hp.patch_len());
        let (cells, (gx, gy)) = (cols * rows, (2 * cols, 2 * rows));
        let (p, n) = (4 * cells, 1 + 4 * cells);
        if cells == 0 || patches.len() != p * pl {
            return Err(format!("a picture of {cols} by {rows} cells, of {} values of patches", patches.len()));
        }
        let keys = n.div_ceil(16) * 8;
        let (e32, n32, pairs, keys32) = (e as u32, n as u32, (e / 2) as u32, keys as u32);
        let row_runs = (e / 8) as u32;
        let alloc = |len: usize| cuda.alloc::<f32>(len).map_err(text);
        // The angles of each row's pairs, and the taps of its positions and their weights.
        let at = |t: usize| (t > 0).then(|| place(t - 1, cols));
        let cs: Vec<f32> =
            (0..n).flat_map(|t| (0..HEAD / 2).flat_map(move |j| <[f32; 2]>::from(turn(j, at(t))))).collect();
        let (mut taps, mut weights) = (vec![0u32; 4 * n], vec![0f32; 4 * n]);
        for t in 1..n {
            let (py, px) = place(t - 1, cols);
            let (ty, tx) = (taps_of(py, gy, hp.grid), taps_of(px, gx, hp.grid));
            for (i, ((y, wy), (x, wx))) in ty.iter().flat_map(|a| tx.iter().map(move |b| (a, b))).enumerate() {
                taps[4 * t + i] = (y * hp.grid + x) as u32;
                weights[4 * t + i] = wy * wx;
            }
        }
        let (cs, taps, weights) =
            (cuda.upload(&cs).map_err(text)?, cuda.upload(&taps).map_err(text)?, cuda.upload(&weights).map_err(text)?);
        let (mut x, mut s) = (alloc(n * e)?, alloc(n * e)?);
        let (mut q, mut kk) = (cuda.alloc::<u16>(n * e).map_err(text)?, cuda.alloc::<u16>(n * e).map_err(text)?);
        let mut vt = cuda.alloc::<u16>(e * 2 * keys).map_err(text)?;
        vt.zero().map_err(text)?;
        let wide = (3 * e).max(f).max(hp.n_mid);
        let run = RUN.min(n);
        let mut y = alloc(run * wide)?;
        // The weights of the layer worked, and of the next, which the GPU copies beside the work.
        let most = self.layers.iter().chain([&self.merge]).map(Range::len).max().unwrap_or(0);
        let upload = |to: Buffer<u32>, words: &Range<usize>| {
            cuda.copy_beside(to, Rc::clone(&self.host), &[(0, words.clone())]).map_err(text)
        };
        let first = self.layers.first().unwrap_or(&self.merge);
        let (mut w, _) = upload(cuda.alloc::<u32>(most).map_err(text)?, first)?.join().map_err(text)?;
        let mut spare = Some(cuda.alloc::<u32>(most).map_err(text)?);
        let v = |r: &Range<usize>| part(&self.small, r.clone());
        let rowly = |rows: usize| grid([rows, 1, 1], [THREADS.max(e / 4).next_multiple_of(32), 1, 1]);
        let product = |rows: usize, tokens: usize| grid([rows.div_ceil(64), tokens.div_ceil(32), 1], [4, 8, 1]);
        // The patches' products, into rows 1 on, then the class's row and the positions, and the norm before the
        // layers, into `s`: `s` is the rows from then on, and `x` what the products take.
        {
            let mut pt = alloc(run * pl)?;
            for first in (0..p).step_by(RUN) {
                let c = RUN.min(p - first);
                part_mut(&mut pt, 0..c * pl)?.write(&patches[first * pl..(first + c) * pl]).map_err(text)?;
                let mut out = part_mut(&mut x, (1 + first) * e..(1 + first + c) * e)?;
                let (quads, runs) = ((e / 4) as u32, (pl / 8) as u32);
                k.dense
                    .gemm(product(e, c), &self.patch, &part(&pt, 0..c * pl)?, &mut out, quads, runs, c as u32)
                    .map_err(text)?;
            }
        }
        let places = (hp.grid * hp.grid) as u32;
        let (pos, class) = (v(&self.pos)?, v(&self.class)?);
        k.vision.positions(rowly(n), &mut x, &pos, &class, &taps, &weights, e32, n32, places).map_err(text)?;
        let (pw, pb) = (v(&self.pre[0])?, v(&self.pre[1])?);
        k.vision.layer_norm(rowly(n), &x, &pw, &pb, &mut s, e32, n32, hp.eps).map_err(text)?;
        let (mut a, mut s) = (s, x);
        let runs: Vec<Range<usize>> = (0..n).step_by(RUN).map(|r| r..(r + RUN).min(n)).collect();
        for (i, l) in self.vectors.iter().enumerate() {
            let next = self.layers.get(i + 1).unwrap_or(&self.merge);
            let copying = upload(spare.take().ok_or("no buffer for the next layer's weights")?, next)?;
            let at = [0, 3 * e * e, 4 * e * e, (4 * e + f) * e, (4 * e + 2 * f) * e].map(|x| x / 2);
            let [wq, wo, wf, wp] = [0, 1, 2, 3].map(|i| part(&w, at[i]..at[i + 1]));
            let (wq, wo, wf, wp) = (wq?, wo?, wf?, wp?);
            let (lw, lb) = (v(&l.ln1[0])?, v(&l.ln1[1])?);
            k.vision.layer_norm(rowly(n), &a, &lw, &lb, &mut s, e32, n32, hp.eps).map_err(text)?;
            let qkv_b = v(&l.qkv_b)?;
            for r in &runs {
                let c = r.len();
                let mut out = part_mut(&mut y, 0..c * 3 * e)?;
                k.dense
                    .gemm(
                        product(3 * e, c),
                        &wq,
                        &part(&s, r.start * e..r.end * e)?,
                        &mut out,
                        3 * e32 / 4,
                        row_runs,
                        c as u32,
                    )
                    .map_err(text)?;
                let (angles, from) = (part(&cs, r.start * HEAD..r.end * HEAD)?, part(&y, 0..c * 3 * e)?);
                let (mut qr, mut kr) =
                    (part_mut(&mut q, r.start * e..r.end * e)?, part_mut(&mut kk, r.start * e..r.end * e)?);
                let at32 = r.start as u32;
                k.vision
                    .turned(rowly(c), &from, &qkv_b, &angles, &mut qr, &mut kr, &mut vt, pairs, c as u32, keys32, at32)
                    .map_err(text)?;
            }
            let scale = 1.0 / (HEAD as f32).sqrt();
            let g = grid([heads, n.div_ceil(16), 1], [4, 8, 1]);
            k.vision.attend(g, &q, &kk, &vt, &mut s, pairs, n32, keys32, scale).map_err(text)?;
            let (out_b, ls1) = (v(&l.out_b)?, v(&l.ls1)?);
            for r in &runs {
                let c = r.len();
                let mut out = part_mut(&mut y, 0..c * e)?;
                k.dense
                    .gemm(product(e, c), &wo, &part(&s, r.start * e..r.end * e)?, &mut out, e32 / 4, row_runs, c as u32)
                    .map_err(text)?;
                let mut onto = part_mut(&mut a, r.start * e..r.end * e)?;
                k.vision
                    .scaled_add(rowly(c), &mut onto, &part(&y, 0..c * e)?, &out_b, &ls1, e32, c as u32)
                    .map_err(text)?;
            }
            let (lw, lb) = (v(&l.ln2[0])?, v(&l.ln2[1])?);
            k.vision.layer_norm(rowly(n), &a, &lw, &lb, &mut s, e32, n32, hp.eps).map_err(text)?;
            let (fc_b, proj_b, ls2) = (v(&l.fc_b)?, v(&l.proj_b)?, v(&l.ls2)?);
            let f32_ = f as u32;
            for r in &runs {
                let c = r.len();
                let mut up = part_mut(&mut y, 0..c * f)?;
                k.dense
                    .gemm(product(f, c), &wf, &part(&s, r.start * e..r.end * e)?, &mut up, f32_ / 4, row_runs, c as u32)
                    .map_err(text)?;
                k.vision.gelu_add(rowly(c), &mut up, &fc_b, f32_, c as u32).map_err(text)?;
                let mut down = part_mut(&mut s, r.start * e..r.end * e)?;
                k.dense
                    .gemm(product(e, c), &wp, &part(&y, 0..c * f)?, &mut down, e32 / 4, f32_ / 8, c as u32)
                    .map_err(text)?;
                let mut onto = part_mut(&mut a, r.start * e..r.end * e)?;
                let from = part(&s, r.start * e..r.end * e)?;
                k.vision.scaled_add(rowly(c), &mut onto, &from, &proj_b, &ls2, e32, c as u32).map_err(text)?;
            }
            let (landed, _) = copying.join().map_err(text)?;
            spare = Some(std::mem::replace(&mut w, landed));
        }
        // Each cell's four rows as one, through the merge's products, a run of cells at a time.
        let (mid, out_w) = (hp.n_mid, hp.n_out);
        let split = mid * 4 * e / 2;
        let (w_in, w_out) = (part(&w, 0..split)?, part(&w, split..self.merge.len())?);
        let mut o = alloc(RUN.min(cells) * out_w)?;
        let zeros = v(&self.zeros)?;
        let mut rows_out = Vec::with_capacity(cells * out_w);
        for first in (0..cells).step_by(RUN) {
            let c = RUN.min(cells - first);
            let joined = part(&a, (1 + 4 * first) * e..(1 + 4 * (first + c)) * e)?;
            let mut m = part_mut(&mut y, 0..c * mid)?;
            k.dense.gemm(product(mid, c), &w_in, &joined, &mut m, (mid / 4) as u32, e32 / 2, c as u32).map_err(text)?;
            k.vision.gelu_add(rowly(c), &mut m, &zeros, mid as u32, c as u32).map_err(text)?;
            let mut out = part_mut(&mut o, 0..c * out_w)?;
            let runs = (mid / 8) as u32;
            k.dense
                .gemm(product(out_w, c), &w_out, &part(&y, 0..c * mid)?, &mut out, (out_w / 4) as u32, runs, c as u32)
                .map_err(text)?;
            rows_out.extend(part(&o, 0..c * out_w)?.read().map_err(text)?);
        }
        Ok(rows_out)
    }
}

#[cfg(test)]
mod tests {
    use ik_model::reference::Numbers;
    use ik_model::vision::encode;

    use super::*;

    /// The GPU's tower gives the rows of the reference's to 1%, of BF16 products and f16 attention, some 0.3%: of 3
    /// by 2 cells, and of 23 by 23, whose 2117 rows take two runs of the products. It runs where a GPU is.
    #[test]
    fn the_gpus_tower_gives_the_references_rows() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("no GPU: the tower is not run");
            return;
        };
        let k = Kernels::load(&cuda).unwrap();
        let hp = VisionHp::small(64);
        let w = VisionWeights::random(&hp, 7);
        let tower = Tower::new(&cuda, &hp, &w).unwrap();
        for (cols, rows) in [(3, 2), (23, 23)] {
            let mut r = Numbers::new(cols as u64);
            let patches = r.floats(4 * cols * rows * hp.patch_len(), 1.0);
            let want = encode(&hp, &w, (cols, rows), &patches);
            let got = tower.encode(&cuda, &k, (cols, rows), &patches).unwrap();
            assert_eq!(got.len(), want.len());
            let (mut diff, mut norm) = (0.0f64, 0.0f64);
            for (g, w) in got.iter().zip(&want) {
                diff += f64::from(g - w).powi(2);
                norm += f64::from(*w).powi(2);
            }
            let rel = (diff / norm).sqrt();
            assert!(rel < 1e-2, "{cols} by {rows} cells: a relative error of {rel}");
        }
    }
}
