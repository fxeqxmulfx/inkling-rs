//! Token sampling from logits: penalties, temperature, top-k, top-p, min-p.

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
        }
    }
}

/// A key of `v` whose order as an `i32` is the order of `f32::total_cmp`.
fn key(v: f32) -> i32 {
    let bits = v.to_bits() as i32;
    bits ^ (((bits >> 31) as u32) >> 1) as i32
}

/// The index of the greatest of `logits` by `f32::total_cmp`, the last of those equal, as `Iterator::max_by` gives
/// it; 0 if there are none. Each of 8 lanes keeps its own greatest, so that the compiler makes vector code of it.
pub fn argmax(logits: &[f32]) -> u32 {
    let (chunks, rest) = logits.as_chunks::<8>();
    let (mut lanes, mut at) = ([i32::MIN; 8], [0u32; 8]);
    for (c, chunk) in chunks.iter().enumerate() {
        for j in 0..8 {
            let k = key(chunk[j]);
            let take = k >= lanes[j];
            lanes[j] = if take { k } else { lanes[j] };
            at[j] = if take { (8 * c + j) as u32 } else { at[j] };
        }
    }
    let lanes = lanes.into_iter().zip(at);
    let rest = rest.iter().enumerate().map(|(i, &v)| (key(v), (8 * chunks.len() + i) as u32));
    lanes.chain(rest).max().map_or(0, |(_, i)| i)
}

/// The indices of the `k` greatest of `logits` by `f32::total_cmp`, the greatest first. It keeps those at least the
/// least it holds, up to `4k`, then the `k` greatest of them, which raises that least: after the first thousands of a
/// model's logits few come near it, and it skips 16 at a time where none does.
fn top(logits: &[f32], k: usize) -> Vec<u32> {
    let k = k.min(logits.len());
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    let mut near: Vec<u32> = Vec::with_capacity(4 * k + 16);
    let mut floor = i32::MIN;
    let (chunks, _) = logits.as_chunks::<16>();
    for (c, chunk) in chunks.iter().enumerate() {
        if k == 0 || chunk.iter().fold(i32::MIN, |m, &v| m.max(key(v))) < floor {
            continue;
        }
        near.extend((16 * c..16 * c + 16).filter(|&i| key(logits[i]) >= floor).map(|i| i as u32));
        if near.len() >= 4 * k {
            near.select_nth_unstable_by(k - 1, by);
            near.truncate(k);
            floor = key(logits[near[k - 1] as usize]);
        }
    }
    near.extend((16 * chunks.len()..logits.len()).filter(|&i| key(logits[i]) >= floor).map(|i| i as u32));
    if k < near.len() {
        near.select_nth_unstable_by(k - 1, by);
    }
    near.truncate(k);
    near.sort_unstable_by(by);
    near
}

pub struct Sampler {
    pub p: SamplingParams,
    state: u64,
}

impl Sampler {
    pub fn new(p: SamplingParams) -> Sampler {
        let seed = if p.seed == 0 {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        } else {
            p.seed
        };
        Sampler { p, state: seed | 1 }
    }

    /// Whether [`sample`](Sampler::sample) gives the greatest of the logits as they are, the greedy choice: of a
    /// temperature of 0 or less, and no penalties.
    pub fn is_greedy(&self) -> bool {
        let p = &self.p;
        p.temperature <= 0.0 && p.repeat_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0
    }

    fn uniform(&mut self) -> f32 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Picks the next token; `history` is the sequence so far (for the penalties). `banned` tokens are never picked.
    pub fn sample(&mut self, logits: &[f32], history: &[u32], banned: &[u32]) -> u32 {
        let p = &self.p;
        let mut cand: Vec<(u32, f32)> = Vec::with_capacity(256);
        let mut work: Vec<f32>;
        let src: &[f32] =
            if p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || !banned.is_empty()
            {
                work = logits.to_vec();
                let recent = &history[history.len().saturating_sub(p.repeat_last_n)..];
                let mut counts = std::collections::HashMap::new();
                for &t in recent {
                    *counts.entry(t).or_insert(0u32) += 1;
                }
                for (&t, &c) in &counts {
                    if let Some(l) = work.get_mut(t as usize) {
                        *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty };
                        *l -= p.presence_penalty + p.frequency_penalty * c as f32;
                    }
                }
                for &b in banned {
                    if let Some(l) = work.get_mut(b as usize) {
                        *l = f32::NEG_INFINITY;
                    }
                }
                &work
            } else {
                logits
            };
        if p.temperature <= 0.0 {
            return argmax(src);
        }
        // top-k (0 = all, capped for speed)
        let k = if p.top_k == 0 { 1000 } else { p.top_k.min(1000) };
        let idx = top(src, k);
        let max = src[idx[0] as usize];
        let mut sum = 0.0;
        for &i in &idx {
            let w = ((src[i as usize] - max) / p.temperature).exp();
            cand.push((i, w));
            sum += w;
        }
        // min-p, then top-p
        let pmax = cand[0].1 / sum;
        cand.retain(|&(_, w)| w / sum >= p.min_p * pmax);
        let mut acc = 0.0;
        let total: f32 = cand.iter().map(|c| c.1).sum();
        let mut cut = cand.len();
        for (i, c) in cand.iter().enumerate() {
            acc += c.1 / total;
            if acc >= p.top_p {
                cut = i + 1;
                break;
            }
        }
        cand.truncate(cut.max(1));
        let total: f32 = cand.iter().map(|c| c.1).sum();
        let mut r = self.uniform() * total;
        for &(t, w) in &cand {
            if r < w {
                return t;
            }
            r -= w;
        }
        cand.last().map(|c| c.0).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that are the same on every run, by xorshift, in [0, 1).
    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// Logits of `n` of a few kinds: spread, flat, with ties, with infinities.
    fn kinds(n: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut u = numbers(seed);
        let spread: Vec<f32> = (0..n).map(|i| (u() - 0.5) * 10.0 + if i % 997 == 0 { 20.0 } else { 0.0 }).collect();
        let flat: Vec<f32> = (0..n).map(|_| u() * 1e-3).collect();
        let ties: Vec<f32> = (0..n).map(|_| (u() * 8.0).floor() - 30.0).collect();
        let mut odd = spread.clone();
        for (i, v) in odd.iter_mut().enumerate().step_by(101) {
            *v = if i % 2 == 0 { f32::NEG_INFINITY } else { -0.0 };
        }
        vec![spread, flat, ties, odd, vec![-3.0; n]]
    }

    /// A sampler is greedy of a temperature of 0 and no penalties, and then gives the greatest logit, as `argmax`
    /// does; of any penalty, or a temperature, it is not.
    #[test]
    fn a_greedy_sampler_gives_the_greatest() {
        let greedy = SamplingParams { temperature: 0.0, seed: 1, ..SamplingParams::default() };
        let mut sampler = Sampler::new(greedy.clone());
        assert!(sampler.is_greedy());
        for logits in kinds(5000, 3) {
            assert_eq!(sampler.sample(&logits, &[1, 2], &[]), argmax(&logits));
        }
        let others = [
            SamplingParams { temperature: 0.7, ..greedy.clone() },
            SamplingParams { repeat_penalty: 1.1, ..greedy.clone() },
            SamplingParams { presence_penalty: 0.5, ..greedy.clone() },
            SamplingParams { frequency_penalty: 0.5, ..greedy },
        ];
        assert!(others.into_iter().all(|p| !Sampler::new(p).is_greedy()));
    }

    /// The greatest is the one `max_by` of `total_cmp` gives, the last of those equal.
    #[test]
    fn argmax_is_the_last_greatest_as_max_by_gives_it() {
        for n in [1, 15, 16, 17, 1000, 201_024] {
            for logits in kinds(n, n as u64) {
                let want = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
                assert_eq!(argmax(&logits), want, "{n}");
            }
        }
        assert_eq!(argmax(&[]), 0);
    }

    /// The `k` greatest are those a partition and sort of all of them give, greatest first.
    #[test]
    fn top_has_the_k_greatest_in_order() {
        for n in [1, 15, 16, 33, 1000, 201_024] {
            for logits in kinds(n, 7 + n as u64) {
                for k in [1, 40, 1000] {
                    let mut all: Vec<f32> = logits.clone();
                    all.sort_unstable_by(|a, b| b.total_cmp(a));
                    all.truncate(k);
                    let got: Vec<f32> = top(&logits, k).iter().map(|&i| logits[i as usize]).collect();
                    let same = got.iter().zip(&all).all(|(a, b)| a.total_cmp(b).is_eq());
                    assert!(got.len() == all.len() && same, "{n} logits, top {k}");
                }
            }
        }
    }
}
