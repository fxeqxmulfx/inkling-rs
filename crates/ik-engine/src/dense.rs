//! BF16 matrices of the checkpoint, their rows split over the NUMA nodes: node n reads only its own rows. Products of a
//! row with several tokens' vectors at once (batches) decode the row to f32 once.

use std::sync::Arc;

use crate::checkpoint::{Checkpoint, Dtype};
use crate::cpu::dot_bf16;
use crate::cpu_batch::{Rows, Tile, rows_dot};
use crate::cpu_math::Simd;
use crate::numa::NodeMem;
use crate::team::{Queues, Team};

pub type Result<T> = std::result::Result<T, String>;

/// Rows that a thread takes at a time: 2 rows (9 KB of weights for k = 2304) for one token, whose time is the memory's,
/// and 12 for several tokens, whose time is the kernels' (a multiple of 3, the rows of a tile). Software prefetches of
/// the next rows, in either cache, made the batches slower.
fn chunk_rows(tokens: usize) -> usize {
    if tokens == 1 { 2 } else { 12 }
}

/// A BF16 matrix [rows][k], row-major, its rows in halves (parts) on the nodes.
pub struct Dense {
    pub rows: usize,
    pub k: usize,
    /// per node: the first row of its part, the row after its last, and the part
    parts: Vec<(usize, usize, *const u16)>,
    _mem: Arc<Vec<NodeMem>>,
}

// SAFETY: the memory is written once, when the matrix is made
unsafe impl Send for Dense {}
unsafe impl Sync for Dense {}

/// The rows [a, b) of node n when `rows` are split over `nodes` nodes, at multiples of 16.
pub fn split_rows(rows: usize, nodes: usize, n: usize) -> (usize, usize) {
    let at = |i: usize| (rows * i / nodes).next_multiple_of(16).min(rows);
    (at(n), at(n + 1))
}

/// A matrix product in a region: for each token t, ys[t][r] = row r . xs[t]. The caller owns the vectors: each y has
/// the matrix's rows, each x its k values.
pub struct Job<'a> {
    pub m: &'a Dense,
    pub xs: &'a [*const f32],
    pub ys: &'a [*mut f32],
}

// SAFETY: the pointers are of the caller's vectors, which outlive the region; each thread writes rows of its own
unsafe impl Sync for Job<'_> {}

/// Runs the jobs in one region: each node's threads take chunks of rows of the jobs, one after another.
pub fn run_jobs(team: &Team, simd: Simd, jobs: &[Job]) {
    let nodes = team.nodes;
    let pre: Vec<Vec<usize>> = (0..nodes)
        .map(|n| {
            let mut v = vec![0];
            let mut acc = 0;
            for j in jobs {
                acc += j.m.items(n, j.xs.len());
                v.push(acc);
            }
            v
        })
        .collect();
    let q = Queues::new(&pre.iter().map(|v| v[jobs.len()]).collect::<Vec<_>>());
    team.run(|tc| {
        let pre = &pre[tc.node];
        while let Some(i) = q.take(tc) {
            let j = pre.partition_point(|&p| p <= i) - 1;
            let job = &jobs[j];
            job.m.chunk_product(simd, tc.node, i - pre[j], job.xs, job.ys);
        }
    });
}

impl Dense {
    /// The matrix of the first `take` rows of each tensor `name` [total][k] of the checkpoint (BF16), one under the
    /// other, copied to the nodes.
    pub fn load(ck: &Checkpoint, mem: &Arc<Vec<NodeMem>>, team: &Team, parts: &[(&str, usize, usize)], k: usize) -> Result<Dense> {
        let mut segs = vec![];
        for &(name, total, take) in parts {
            let b = ck.get(name, Dtype::BF16, &[total, k])?;
            segs.push(&b[..take * k * 2]);
        }
        Self::from_segments(mem, team, &segs, k)
    }

    /// A matrix of these bytes (BF16 rows of k values, one segment under the other), copied to the nodes.
    pub fn from_segments(mem: &Arc<Vec<NodeMem>>, team: &Team, segs: &[&[u8]], k: usize) -> Result<Dense> {
        // rows of each segment, and where each begins
        let mut starts = vec![0];
        for s in segs {
            assert_eq!(s.len() % (2 * k), 0);
            starts.push(starts.last().unwrap() + s.len() / (2 * k));
        }
        let rows = *starts.last().unwrap();
        let nodes = team.nodes;
        let mut parts = vec![];
        for n in 0..nodes {
            let (a, b) = split_rows(rows, nodes, n);
            let p: *mut u16 = mem[n].take((b - a) * k)?;
            parts.push((a, b, p as *const u16));
        }
        let d = Dense { rows, k, parts, _mem: mem.clone() };
        // the copy: 32 rows an item
        let step = 32;
        let items: Vec<usize> = d.parts.iter().map(|p| (p.1 - p.0).div_ceil(step)).collect();
        let dst: Vec<(usize, usize, usize)> = d.parts.iter().map(|&(a, b, p)| (a, b, p as usize)).collect();
        team.for_items(&items, |tc, c| {
            let (a, b, p) = dst[tc.node];
            for r in a + c * step..(a + (c + 1) * step).min(b) {
                let s = starts.partition_point(|&x| x <= r) - 1;
                let src = &segs[s][(r - starts[s]) * k * 2..][..k * 2];
                // SAFETY: the part holds rows a..b of k values, this item's rows r are its own, and src has 2 k bytes
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (p as *mut u8).add((r - a) * k * 2), k * 2) };
            }
        });
        Ok(d)
    }

    /// The rows [a, b) that node n has, at its memory.
    pub fn part(&self, n: usize) -> (usize, usize, *const u16) {
        self.parts[n]
    }

    /// Work items of node n, in chunks of rows, for products with `tokens` vectors.
    pub fn items(&self, n: usize, tokens: usize) -> usize {
        (self.parts[n].1 - self.parts[n].0).div_ceil(chunk_rows(tokens))
    }

    /// Row r (which is the caller's to know is node n's) as a slice.
    pub fn row(&self, n: usize, r: usize) -> &[u16] {
        let (a, b, p) = self.parts[n];
        assert!((a..b).contains(&r));
        // SAFETY: the part holds rows a..b of k values
        unsafe { std::slice::from_raw_parts(p.add((r - a) * self.k), self.k) }
    }

    /// Row r as a slice, from the node that has it.
    pub fn row_of(&self, r: usize) -> &[u16] {
        let n = self.parts.iter().position(|p| (p.0..p.1).contains(&r)).expect("a row of the matrix");
        self.row(n, r)
    }

    /// The rows of node n, as one slice.
    pub fn rows_of(&self, n: usize) -> &[u16] {
        let (a, b, p) = self.parts[n];
        // SAFETY: the part holds rows a..b of k values
        unsafe { std::slice::from_raw_parts(p, (b - a) * self.k) }
    }

    /// Chunk i of node n: ys[t][r] = row r . xs[t] for the chunk's rows r and each token t.
    fn chunk_product(&self, simd: Simd, n: usize, i: usize, xs: &[*const f32], ys: &[*mut f32]) {
        let nt = xs.len();
        let (a, b, _) = self.parts[n];
        let ch = chunk_rows(nt);
        let r0 = a + i * ch;
        let rows = ch.min(b - r0);
        // SAFETY: the caller's vectors hold k values (xs) and rows values (ys), and rows r0.. are this chunk's alone
        let x_of = |t: usize| unsafe { std::slice::from_raw_parts(xs[t], self.k) };
        if nt == 1 || self.k > 4096 {
            for r in r0..r0 + rows {
                let w = self.row(n, r);
                for t in 0..nt {
                    let v = dot_bf16(w, x_of(t));
                    // SAFETY: as above
                    unsafe { *ys[t].add(r) = v };
                }
            }
            return;
        }
        // rows decoded 3 at a time, taken with the tokens 4 at a time
        let mut buf = std::mem::MaybeUninit::<Rows>::uninit();
        let wp = buf.as_mut_ptr() as *mut f32;
        let mut acc = [Tile([0.0; 96]); 24];
        let acc = &mut acc[..nt.div_ceil(4)];
        assert!(nt <= 96, "more than 96 tokens");
        let mut out = [0f32; 3 * 96];
        for j in (0..rows).step_by(3) {
            let g = (rows - j).min(3);
            for i in 0..g {
                // SAFETY: the buffer has room for 3 rows of 4096 values, the row k of them
                let dst = unsafe { std::slice::from_raw_parts_mut(wp.add(4096 * i), self.k) };
                simd.bf16_row(self.row(n, r0 + j + i), dst);
            }
            // SAFETY: the rows were written above, at a multiple of 32 as Rows is; the tokens hold k values each, a
            // multiple of 8; the CPU has AVX2 and FMA (simd)
            unsafe { rows_dot(wp, g, self.k / 8, xs, acc, &mut out[..g * nt]) };
            for i in 0..g {
                for t in 0..nt {
                    // SAFETY: as above
                    unsafe { *ys[t].add(r0 + j + i) = out[i * nt + t] };
                }
            }
        }
    }

    /// y[r] = row r . x for each row, by the team.
    pub fn gemv(&self, team: &Team, simd: Simd, x: &[f32], y: &mut [f32]) {
        assert!(x.len() >= self.k && y.len() >= self.rows);
        run_jobs(team, simd, &[Job { m: self, xs: &[x.as_ptr()], ys: &[y.as_mut_ptr()] }]);
    }

    /// y[t][r] = row r . x[t], for each of the tokens' vectors.
    pub fn gemm(&self, team: &Team, simd: Simd, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        assert!(xs.len() == ys.len() && xs.iter().all(|x| x.len() >= self.k) && ys.iter().all(|y| y.len() >= self.rows));
        let xp: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
        let yp: Vec<*mut f32> = ys.iter_mut().map(|y| y.as_mut_ptr()).collect();
        run_jobs(team, simd, &[Job { m: self, xs: &xp, ys: &yp }]);
    }

    /// Bytes of the matrix.
    pub fn bytes(&self) -> usize {
        self.rows * self.k * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numa::Topology;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u32 << 23) as f32) - 1.0
    }

    /// The team, the nodes' memory, and a random BF16 matrix as bytes
    fn setup(mb: usize) -> (Team, Arc<Vec<NodeMem>>) {
        let team = Team::new(&Topology::detect(), Some(3)).unwrap();
        let mem: Arc<Vec<NodeMem>> = Arc::new((0..team.nodes).map(|n| NodeMem::new(n, mb << 20).unwrap()).collect());
        (team, mem)
    }

    fn random_bytes(rows: usize, k: usize, seed: &mut u64) -> Vec<u8> {
        (0..rows * k)
            .flat_map(|_| {
                let v = rnd(seed);
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn reference(bytes: &[u8], rows: usize, k: usize, x: &[f32]) -> Vec<f64> {
        (0..rows)
            .map(|r| {
                (0..k)
                    .map(|c| {
                        let b = &bytes[(r * k + c) * 2..];
                        f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64 * x[c] as f64
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn products_match_f64() {
        let simd = Simd::detect().unwrap();
        let (team, mem) = setup(128);
        let mut seed = 0xabc_def1;
        for (rows, k) in [(100, 2304), (33, 3072), (64, 4608), (1, 1024), (96, 1152)] {
            let bytes = random_bytes(rows, k, &mut seed);
            // the matrix in two segments
            let cut = rows / 3 * k * 2;
            let m = Dense::from_segments(&mem, &team, &[&bytes[..cut], &bytes[cut..]], k).unwrap();
            assert_eq!((m.rows, m.bytes()), (rows, bytes.len()));
            for nt in [1usize, 2, 3, 4, 5, 8, 9] {
                let xs: Vec<Vec<f32>> = (0..nt).map(|_| (0..k).map(|_| rnd(&mut seed)).collect()).collect();
                let mut ys: Vec<Vec<f32>> = (0..nt).map(|_| vec![f32::NAN; rows]).collect();
                {
                    let xr: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
                    let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|y| &mut y[..]).collect();
                    m.gemm(&team, simd, &xr, &mut yr);
                }
                for t in 0..nt {
                    let want = reference(&bytes, rows, k, &xs[t]);
                    for r in 0..rows {
                        let w = want[r];
                        assert!((ys[t][r] as f64 - w).abs() <= 1e-4 * (1.0 + w.abs()), "{rows}x{k} nt {nt} token {t} row {r}: {} vs {w}", ys[t][r]);
                    }
                }
            }
        }
    }

    #[test]
    fn several_jobs_in_a_region() {
        let simd = Simd::detect().unwrap();
        let (team, mem) = setup(128);
        let mut seed = 0x1111;
        let (a, b) = (random_bytes(50, 2304, &mut seed), random_bytes(200, 2304, &mut seed));
        let ma = Dense::from_segments(&mem, &team, &[&a], 2304).unwrap();
        let mb = Dense::from_segments(&mem, &team, &[&b], 2304).unwrap();
        let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..2304).map(|_| rnd(&mut seed)).collect()).collect();
        let mut ya = [vec![0f32; 50], vec![0f32; 50]];
        let mut yb = vec![0f32; 200];
        {
            let xp: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
            let yap: Vec<*mut f32> = ya.iter_mut().map(|y| y.as_mut_ptr()).collect();
            let ybp = [yb.as_mut_ptr()];
            run_jobs(&team, simd, &[Job { m: &ma, xs: &xp, ys: &yap }, Job { m: &mb, xs: &xp[1..2], ys: &ybp }]);
        }
        let (wa0, wa1, wb) = (reference(&a, 50, 2304, &xs[0]), reference(&a, 50, 2304, &xs[1]), reference(&b, 200, 2304, &xs[1]));
        for r in 0..50 {
            assert!((ya[0][r] as f64 - wa0[r]).abs() < 1e-3 && (ya[1][r] as f64 - wa1[r]).abs() < 1e-3);
        }
        for r in 0..200 {
            assert!((yb[r] as f64 - wb[r]).abs() < 1e-3);
        }
    }

    #[test]
    fn splits() {
        assert_eq!(split_rows(100, 2, 0), (0, 64));
        assert_eq!(split_rows(100, 2, 1), (64, 100));
        // a matrix of fewer rows than a part is in the last node's
        assert_eq!(split_rows(1, 2, 0), (0, 0));
        assert_eq!(split_rows(1, 2, 1), (0, 1));
        assert_eq!(split_rows(32, 2, 0), (0, 16));
    }
}
