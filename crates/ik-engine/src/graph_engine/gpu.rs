//! What a GPU makes of a run of one token, beside the two places: the products of some rows of the dense matrices, of
//! which it has copies in its own memory. The places make the others, and all of them where a run is of more tokens.

use kernite_cuda::{Buffer, Cuda, Error, Grid, Memory as _, Part, Unified};

use super::steps::Env;
use super::weights::{TensorRows, dense_rows, vocab_rows};
use super::{Dims, Result, text};
use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu_attn::DIM;
use crate::hp::Hp;

#[kernite_macros::kernels]
pub mod kernels {
    /// The sum of `v` over the warp, in every lane.
    fn warp_sum(v: f32) {
        for lanes in [16, 8, 4, 2, 1] {
            let o: f32;
            shfl.sync.bfly.b32(o, v, lanes, 31, 0xffff_ffff);
            add.rn.f32(v, v, o);
        }
    }

    /// acc += the two bf16 of `w` times xa (the first) and xb.
    fn fma_bf16x2(acc: f32, w: u32, xa: f32, xb: f32) {
        let (a, b): (u32, u32);
        let (lo, hi): (f32, f32);
        shl.b32(a, w, 16);
        and.b32(b, w, 0xFFFF_0000);
        mov.b32(lo, a);
        mov.b32(hi, b);
        fma.rn.f32(acc, lo, xa, acc);
        fma.rn.f32(acc, hi, xb, acc);
    }

    /// The place of float c of every 1024 that thread `t` has of x, at `held` in the shared memory and at `x`.
    fn floats_at(sh: u32, gl: u64, c: u32, held: u32, x: u64) {
        mad.lo.u32(sh, c, 4, held);
        mad.wide.u32(gl, c, 4, x);
    }

    /// y[r] = the sum of w[r][c] xs[c] for each row r < rows of the BF16 matrix `w` [rows][256 S], with xs in the block's
    /// shared memory at `held`. A block takes 32 rows, a warp of it 4, one after another, and a lane 8 columns of each
    /// 256, so that a warp loads 512 bytes of its row at a time.
    fn rows_of<const S: usize>(w: u64, y: u64, rows: u32, held: u32) {
        let (t, lane, r, c, o, to): (u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        and.b32(lane, t, 31);
        shr.u32(t, t, 5);
        shl.b32(c, lane, 3);
        mad.lo.u32(to, c, 4, held);
        mov.u32(r, ctaid.x);
        mad.lo.u32(r, r, 8, t);
        shl.b32(r, r, 2);
        mad.lo.u32(o, r, 256 * S, c);
        let (row, at): (u64, u64);
        mad.wide.u32(row, o, 2, w);
        mad.wide.u32(at, r, 4, y);
        let (first, past): (pred, pred);
        setp.eq.u32(first, lane, 0);
        for _ in 0..4 {
            setp.ge.u32(past, r, rows);
            if past {
                ret();
            }
            let p: [u32; 4 * S];
            for s in 0..S {
                ld.global.v4.u32((p[4 * s], p[4 * s + 1], p[4 * s + 2], p[4 * s + 3]), [row + 512 * s]);
            }
            let acc: f32;
            mov.f32(acc, 0.0);
            for s in 0..S {
                let xs: [f32; 8];
                ld.shared.v4.f32((xs[0], xs[1], xs[2], xs[3]), [to + 1024 * s]);
                ld.shared.v4.f32((xs[4], xs[5], xs[6], xs[7]), [to + 1024 * s + 16]);
                for i in 0..4 {
                    fma_bf16x2(acc, p[4 * s + i], xs[2 * i], xs[2 * i + 1]);
                }
            }
            warp_sum(acc);
            if first {
                st.global.f32([at], acc);
            }
            add.u64(row, row, 512 * S);
            add.u64(at, at, 4);
            add.u32(r, r, 1);
        }
    }

    /// The 256 S floats at `x` to the shared memory at `held`, 4 a thread at a time, and to `kept` too if KEEP is 1.
    fn bring<const S: usize, const KEEP: u32>(x: u64, held: u32, kept: u64) {
        let (c, sh): (u32, u32);
        let gl: u64;
        let past: pred;
        let v: [f32; 4];
        mov.u32(c, tid.x);
        shl.b32(c, c, 2);
        label(load);
        setp.ge.u32(past, c, 256 * S);
        if past {
            bra(loaded);
        }
        floats_at(sh, gl, c, held, x);
        ld.global.v4.f32((v[0], v[1], v[2], v[3]), [gl]);
        st.shared.v4.f32([sh], (v[0], v[1], v[2], v[3]));
        if KEEP == 1 {
            mad.wide.u32(gl, c, 4, kept);
            st.global.v4.f32([gl], (v[0], v[1], v[2], v[3]));
        }
        add.u32(c, c, 1024);
        bra(load);
        label(loaded);
    }

    /// y = w x, of `rows` rows of 256 S BF16 values.
    #[instances(9, 12)]
    #[reqntid(256)]
    pub unsafe extern "ptx-kernel" fn gemv<const S: usize>(w: *const u16, x: *const f32, y: *mut f32, rows: u32) {
        let held: shared<[f32; 256 * S], 16>;
        let to: u32;
        mov.u32(to, held);
        bring::<S, 0>(x, to, x);
        bar.sync(0);
        rows_of::<S>(w, y, rows, to);
        ret();
    }

    /// As `gemv`, of an x that is in the host's memory, at `from`. Block 0 brings it to the GPU's, at `x`, where the others
    /// and the kernels after this one find it, and then writes `turn` after the longest there is, which the others wait
    /// for: it is another than the launch's before.
    #[instances(9, 12)]
    #[reqntid(256)]
    pub unsafe extern "ptx-kernel" fn gemv_from<const S: usize>(from: *const f32, turn: u32, w: *const u16, x: *mut f32, y: *mut f32, rows: u32) {
        let held: shared<[f32; 256 * S], 16>;
        let (to, b, t, seen): (u32, u32, u32, u32);
        let (brings, first, not): (pred, pred, pred);
        let flag: u64;
        mov.u32(to, held);
        mov.u32(b, ctaid.x);
        mov.u32(t, tid.x);
        setp.eq.u32(brings, b, 0);
        setp.eq.u32(first, t, 0);
        add.u64(flag, x, 1024 * 12);
        if !brings {
            bra(others);
        }
        bring::<S, 1>(from, to, x);
        membar.gl();
        bar.sync(0);
        if first {
            st.volatile.global.u32([flag], turn);
        }
        bra(here);

        label(others);
        if !first {
            bra(wait);
        }
        label(look);
        ld.volatile.global.u32(seen, [flag]);
        setp.ne.u32(not, seen, turn);
        if not {
            bra(look);
        }
        membar.gl();
        label(wait);
        bar.sync(0);
        bring::<S, 0>(x, to, x);
        bar.sync(0);
        label(here);
        rows_of::<S>(w, y, rows, to);
        ret();
    }
}

/// The floats of the GPU's memory that a vector of the host's comes to: those of the longest, and the launch's number.
pub const X: usize = 256 * 12 + 1;

/// How much of a run of one token the GPU makes, and the two places make the rest. It makes none of a run of more.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Share {
    /// Whether it makes any: it then makes the relative states, the sinks and the output gates of all heads.
    pub on: bool,
    /// The heads of each place, the last, whose queries it makes.
    pub heads: usize,
    /// The channels of each place, the last, at which it makes the attention's output.
    pub output: usize,
    /// The logits of each place, the last, that it makes.
    pub vocab: usize,
}

/// `off`, or the heads, the channels and the logits, as `2,448,44032`.
impl std::str::FromStr for Share {
    type Err = String;

    fn from_str(s: &str) -> Result<Share> {
        if s == "off" {
            return Ok(Share::default());
        }
        match s.split(',').map(str::parse).collect::<std::result::Result<Vec<usize>, _>>().as_deref() {
            Ok([heads, output, vocab]) => Ok(Share { on: true, heads: *heads, output: *output, vocab: *vocab }),
            _ => Err(format!("a GPU's share is `off`, or the heads, channels and logits that it makes for each place, as `2,448,44032`, and not `{s}`")),
        }
    }
}

impl Share {
    /// Whether the places have so much for it to make.
    pub fn check(&self, hp: &Hp, d: &Dims) -> Result<()> {
        let most = [d.hh, d.h, vocab_rows(hp, 0).len().min(vocab_rows(hp, 1).len())];
        if [self.heads, self.output, self.vocab].iter().zip(most).any(|(n, most)| *n > most) {
            return Err(format!("a place has {most:?} heads, channels and logits, and the GPU's share is {self:?}"));
        }
        Ok(())
    }

    /// Products of a place's that it makes of the q input, which the attention waits for.
    pub fn early(&self, d: &Dims) -> usize {
        if self.on { self.heads * DIM + d.hr + d.hh } else { 0 }
    }
    /// And those that wait for the attention.
    pub fn gates(&self, d: &Dims) -> usize {
        if self.on { d.hq } else { 0 }
    }
}

/// Rows of a BF16 matrix, `k` values each, in the GPU's memory.
struct Matrix {
    w: Buffer<u16>,
    rows: usize,
    k: usize,
}

/// A matrix of a layer's, of which the GPU has rows, place 0's and then place 1's; or the unembedding.
#[derive(Clone, Copy)]
pub enum Of {
    /// Of the projections of the q input: the last heads' queries, the relative states and the sinks.
    Early(usize),
    Gates(usize),
    Output(usize),
    Unembed,
}

/// What a call at the GPU needs besides vectors: the kernels, and the weights that the GPU has.
pub struct Card {
    kernels: kernels::Kernels,
    /// The early, the gates' and the output matrix of each layer, and the unembedding's.
    layers: Vec<[Matrix; 3]>,
    unembed: Matrix,
    /// The number of the last launch that brought a vector.
    turn: u32,
}

impl Card {
    /// What the GPU of `cuda` takes for `share`, of the checkpoint `ck`.
    pub fn new(cuda: &Cuda, ck: &Checkpoint, hp: &Hp, d: &Dims, share: &Share) -> Result<Card> {
        if !(d.n == 9 * 256 && d.nh == 12 * 256) {
            return Err(format!("the GPU's kernels have no such sizes: {d:?}"));
        }
        // some is left for the display
        let weights = bytes(d, hp.n_phys, share);
        let (needed, (free, _)) = (weights + (64 << 20), cuda.memory().map_err(text)?);
        if needed + (128 << 20) > free {
            return Err(format!("the GPU's share is {} MiB, and it has {} free", needed >> 20, free >> 20));
        }
        let began = std::time::Instant::now();
        // rows of tensors [total][k], one under the other
        let matrix = |parts: &[TensorRows], k: usize| -> Result<Matrix> {
            let mut w: Vec<u16> = vec![];
            for (name, total, range) in parts {
                let b = ck.get(name, Dtype::BF16, &[*total, k])?;
                w.extend(b[range.start * k * 2..range.end * k * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            }
            Ok(Matrix { rows: w.len() / k, w: cuda.upload(&w).map_err(text)?, k })
        };
        let layers = (0..hp.n_phys).map(|i| {
            let (mut early, mut gates, mut output) = (vec![], vec![], vec![]);
            for p in 0..2 {
                let [(q, qn, qr), gate, rel, sink] = dense_rows(hp, i, p);
                early.extend([(q, qn, qr.end - share.heads * DIM..qr.end), rel, sink]);
                gates.push(gate);
                let end = (p + 1) * d.h;
                output.push((format!("model.llm.layers.{i}.attn.wo_ud.weight"), d.n, end - share.output..end));
            }
            Ok([matrix(&early, d.n)?, matrix(&gates, d.n)?, matrix(&output, d.nh)?])
        });
        let layers = layers.collect::<Result<_>>()?;
        let vocab = [0, 1].map(|p| {
            let end = vocab_rows(hp, p).end;
            ("model.llm.unembed.weight".to_string(), hp.n_vocab_padded, end - share.vocab..end)
        });
        let unembed = matrix(&vocab, d.n)?;
        eprintln!("{} MiB of weights on the GPU, in {:.1} s", weights >> 20, began.elapsed().as_secs_f64());
        Ok(Card { kernels: kernels::Kernels::load(cuda).map_err(text)?, layers, unembed, turn: 0 })
    }

    fn matrix(&self, of: Of) -> &Matrix {
        match of {
            Of::Early(i) => &self.layers[i][0],
            Of::Gates(i) => &self.layers[i][1],
            Of::Output(i) => &self.layers[i][2],
            Of::Unembed => &self.unembed,
        }
    }
}

/// The bytes of the weights that the GPU takes for `share`, of `layers` layers.
fn bytes(d: &Dims, layers: usize, share: &Share) -> usize {
    let rows = 2 * (share.early(d) + share.gates(d)) * d.n + 2 * share.output * d.nh;
    2 * (layers * rows + 2 * share.vocab * d.n)
}

/// y = m x, where m is the matrix `of` of the card, and x comes from the host's memory `from`, and is left on the GPU for
/// the calls after this one. In a run of several tokens the GPU does nothing.
pub fn product_from(
    env: &[Env], card: &mut [Card], of: Of, from: &Part<&Unified<'static, f32>>, x: &mut Part<&mut Buffer<f32>>, y: &mut Part<&mut Unified<'static, f32>>,
) -> std::result::Result<(), Error> {
    card[0].turn = card[0].turn.wrapping_add(1);
    let (card, turn) = (&card[0], card[0].turn);
    let m = card.matrix(of);
    if env[0].run.tokens != 1 || m.rows == 0 {
        return Ok(());
    }
    let grid = Grid::new(m.rows.div_ceil(32) as u32, 256);
    let (from, w, x, y, rows) = (from.ptr(), m.w.ptr(), x.ptr(), y.ptr(), m.rows as u32);
    // SAFETY: the matrix has `rows` rows of `k` values, as `Card::new` made it, and the graph's calls give k floats of the
    // host's, X of the GPU's, and a y of as many as there are rows, which nothing else reaches until the call has ended.
    // `turn` is another than the launch's before.
    unsafe {
        match m.k / 256 {
            9 => card.kernels.gemv_from::<9>(grid, from, turn, w, x, y, rows),
            _ => card.kernels.gemv_from::<12>(grid, from, turn, w, x, y, rows),
        }
    }
}

/// y = m x, where m is the matrix `of` of the card.
pub fn product(
    env: &[Env], card: &[Card], of: Of, x: &Part<&Buffer<f32>>, y: &mut Part<&mut Unified<'static, f32>>,
) -> std::result::Result<(), Error> {
    let m = card[0].matrix(of);
    if env[0].run.tokens != 1 || m.rows == 0 {
        return Ok(());
    }
    let grid = Grid::new(m.rows.div_ceil(32) as u32, 256);
    let (w, x, y, rows) = (m.w.ptr(), x.ptr(), y.ptr(), m.rows as u32);
    // SAFETY: as in `product_from`
    unsafe {
        match m.k / 256 {
            9 => card[0].kernels.gemv::<9>(grid, w, x, y, rows),
            _ => card[0].kernels.gemv::<12>(grid, w, x, y, rows),
        }
    }
}
