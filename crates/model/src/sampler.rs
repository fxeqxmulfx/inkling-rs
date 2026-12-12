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

/// The least share of the most likely token's weight that a token of a draw has, `e^-30`, whatever `min_p` says: the
/// weights below it, 201088 of them at most, are less than `2^-24` of the most likely's alone, so that no draw of 24
/// bits tells them apart from none.
pub const LEAST: f32 = 9.357_623e-14;

/// The tokens that a draw of a top-p of no top-k weighs first, the greatest; 4 times as many again where they hold
/// less than its share.
const NEAR: usize = 1000;

/// A draw of the logits' weights alone, in no order of the logits: each token's weight is `2^((l - m) scale)`, `l` its
/// logit and `m` the greatest, and none where that is below `least`, and it is drawn with its weight's share of all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    pub scale: f32,
    pub least: f32,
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

    /// A sampler of the most likely token: of a temperature of 0, and no penalties.
    pub fn greedy() -> Sampler {
        Sampler::new(SamplingParams { temperature: 0.0, seed: 1, ..SamplingParams::default() })
    }

    /// Whether [`sample`](Sampler::sample) gives the greatest of the logits as they are, the greedy choice: of a
    /// temperature of 0 or less, and no penalties.
    pub fn is_greedy(&self) -> bool {
        let p = &self.p;
        p.temperature <= 0.0 && p.repeat_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0
    }

    /// The draw of the weights alone that [`sample`](Sampler::sample) makes, where it makes one: of a temperature
    /// above 0, a top-k of 0 and a top-p of 1, and no penalties; its least share is `min_p`, or [`LEAST`]. An engine
    /// that has the logits elsewhere than the host draws there, of numbers it takes of
    /// [`uniform`](Sampler::uniform).
    pub fn draw(&self) -> Option<Draw> {
        let p = &self.p;
        let plain = p.repeat_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0;
        (plain && p.temperature > 0.0 && p.top_k == 0 && p.top_p >= 1.0)
            .then(|| Draw { scale: std::f32::consts::LOG2_E / p.temperature, least: p.min_p.max(LEAST) })
    }

    /// A number drawn evenly from `[0, 1)`, of 24 bits.
    pub fn uniform(&mut self) -> f32 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Of `weighed` tokens, `total` their weights' sum, the one whose weight holds a number drawn of `[0, total)`,
    /// past the weights of those before it; of rounding past the last, the last that has a weight.
    fn walk(&mut self, weighed: impl Iterator<Item = (u32, f32)>, total: f32) -> Option<u32> {
        let (mut r, mut last) = (self.uniform() * total, None);
        for (t, w) in weighed.filter(|&(_, w)| w > 0.0) {
            if r < w {
                return Some(t);
            }
            r -= w;
            last = Some(t);
        }
        last
    }

    /// Picks the next token; `history` is the sequence so far (for the penalties). `banned` tokens are never picked.
    /// A token's weight is `e^((l - m) / temperature)`, `l` its logit and `m` the greatest, and none below the least
    /// share, `min_p` or [`LEAST`]: of the whole vocabulary, or of the `top_k` greatest; then of `top_p`, of the
    /// greatest first, the fewest whose weights hold its share of all; the token drawn has its weight's share of
    /// theirs.
    pub fn sample(&mut self, logits: &[f32], history: &[u32], banned: &[u32]) -> u32 {
        let p = &self.p;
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
        let best = argmax(src);
        if p.temperature <= 0.0 {
            return best;
        }
        let (scale, least) = (std::f32::consts::LOG2_E / p.temperature, p.min_p.max(LEAST));
        let m = src.get(best as usize).copied().unwrap_or(0.0);
        // A logit below `lo` has a weight below the least share, which it takes no power of 2 to tell.
        let lo = m + (least.log2() - 1.0) / scale;
        let weight = |l: f32| {
            let w = if l >= lo { ((l - m) * scale).exp2() } else { 0.0 };
            if w >= least { w } else { 0.0 }
        };
        let (top_k, top_p) = (p.top_k, p.top_p);
        if top_k == 0 && top_p >= 1.0 {
            let total = src.iter().map(|&l| weight(l)).sum();
            return self.walk(src.iter().enumerate().map(|(i, &l)| (i as u32, weight(l))), total).unwrap_or(best);
        }
        let all: f32 = if top_k == 0 { src.iter().map(|&l| weight(l)).sum() } else { 0.0 };
        let mut k = if top_k > 0 { top_k } else { NEAR };
        let cand: Vec<(u32, f32)> = loop {
            let cand: Vec<(u32, f32)> = top(src, k).into_iter().map(|i| (i, weight(src[i as usize]))).collect();
            if top_k > 0 || k >= src.len() || cand.iter().map(|c| c.1).sum::<f32>() >= top_p * all {
                break cand;
            }
            k = k.saturating_mul(4);
        };
        let total = if top_k == 0 { all } else { cand.iter().map(|c| c.1).sum() };
        let mut cut = cand.len();
        if top_p < 1.0 {
            let mut acc = 0.0;
            for (i, c) in cand.iter().enumerate() {
                acc += c.1;
                if acc >= top_p * total {
                    cut = i + 1;
                    break;
                }
            }
        }
        let cand = &cand[..cut.max(1).min(cand.len())];
        let total = cand.iter().map(|c| c.1).sum();
        self.walk(cand.iter().copied(), total).unwrap_or(best)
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

    /// The chances of `logits` at a temperature, of a share at least `least` of the most likely's, in f64.
    fn chances(logits: &[f32], temperature: f64, least: f64) -> Vec<f64> {
        let m = logits.iter().fold(f32::MIN, |m, &l| m.max(l));
        let w: Vec<f64> = logits.iter().map(|&l| (f64::from(l - m) / temperature).exp()).collect();
        let w: Vec<f64> = w.into_iter().map(|w| if w < least { 0.0 } else { w }).collect();
        let sum: f64 = w.iter().sum();
        w.into_iter().map(|w| w / sum).collect()
    }

    /// Whether `draws` of `counts` are as `p` says: a chi-square, of a bin for each token of 5 draws due or more and
    /// one of the others, within 6 standard deviations of its bins.
    fn as_chances(counts: &[usize], p: &[f64]) -> Result<(), String> {
        let all = counts.iter().sum::<usize>() as f64;
        let (mut chi, mut bins, mut rest) = (0.0, 0usize, (0.0, 0.0));
        for (&c, &p) in counts.iter().zip(p) {
            let due = all * p;
            if due < 5.0 {
                rest = (rest.0 + c as f64, rest.1 + due);
                continue;
            }
            chi += (c as f64 - due).powi(2) / due;
            bins += 1;
        }
        chi += (rest.0 - rest.1).powi(2) / rest.1.max(1.0);
        let df = bins as f64;
        (chi <= df + 6.0 * (2.0 * df).sqrt()).then_some(()).ok_or(format!("chi-square {chi:.0} of {bins} bins"))
    }

    /// Of 400 logits spread over 14, at a temperature of 0.8 and 100000 draws: of top-k 0 and top-p 1, a draw of the
    /// weights alone, each token as often as its chance of all the vocabulary; of a least share of 0.01 too, none of
    /// those below it; of top-p 0.5, only the fewest greatest that hold half, as often as their chances of theirs; of
    /// top-k 20, the 20 greatest.
    #[test]
    fn a_sampler_draws_each_token_with_its_chance() {
        let logits: Vec<f32> = (0..400).map(|i| 8.0 * (0.37 * i as f32).sin() - 2.0 * (i % 4) as f32).collect();
        let params =
            SamplingParams { temperature: 0.8, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 5, ..Default::default() };
        let draws = |params: SamplingParams| {
            let mut sampler = Sampler::new(params);
            let mut counts = vec![0usize; logits.len()];
            for _ in 0..100_000 {
                counts[sampler.sample(&logits, &[], &[]) as usize] += 1;
            }
            counts
        };
        let all = chances(&logits, 0.8, 0.0);
        let draw = Sampler::new(params.clone()).draw();
        assert_eq!(draw, Some(Draw { scale: std::f32::consts::LOG2_E / 0.8, least: LEAST }));
        as_chances(&draws(params.clone()), &all).unwrap();
        as_chances(&draws(SamplingParams { min_p: 0.01, ..params.clone() }), &chances(&logits, 0.8, 0.01)).unwrap();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let keep = |p: &[f64], kept: usize| {
            let mut q = vec![0.0; p.len()];
            order.iter().take(kept).for_each(|&i| q[i] = p[i]);
            let sum: f64 = q.iter().sum();
            q.into_iter().map(|q| q / sum).collect::<Vec<f64>>()
        };
        let half = order.iter().scan(0.0, |acc, &i| (*acc < 0.5).then(|| *acc += all[i])).count();
        let nucleus = draws(SamplingParams { top_p: 0.5, ..params.clone() });
        assert!(order.iter().skip(half).all(|&i| nucleus[i] == 0), "a token past the nucleus of {half}");
        as_chances(&nucleus, &keep(&all, half)).unwrap();
        let top = draws(SamplingParams { top_k: 20, ..params.clone() });
        assert!(order.iter().skip(20).all(|&i| top[i] == 0), "a token past the top 20");
        as_chances(&top, &keep(&all, 20)).unwrap();
        let others = [SamplingParams { top_k: 20, ..params.clone() }, SamplingParams { top_p: 0.5, ..params.clone() }];
        assert!(others.into_iter().all(|p| Sampler::new(p).draw().is_none()));
    }

    /// Of 3000 logits near each other, top-p 0.5 draws of a nucleus of more than the [`NEAR`] greatest, which the
    /// draw takes 4 times as many of: none past it, and each of it as often as its chance of its own.
    #[test]
    fn a_nucleus_past_the_near_tokens_is_drawn_whole() {
        let logits: Vec<f32> = (0..3000).map(|i| 0.5 * (0.37 * i as f32).sin()).collect();
        let params =
            SamplingParams { temperature: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0, seed: 9, ..Default::default() };
        let all = chances(&logits, 1.0, 0.0);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let half = order.iter().scan(0.0, |acc, &i| (*acc < 0.5).then(|| *acc += all[i])).count();
        assert!(half > NEAR, "a nucleus of {half}");
        let mut sampler = Sampler::new(params);
        let mut counts = vec![0usize; logits.len()];
        for _ in 0..60_000 {
            counts[sampler.sample(&logits, &[], &[]) as usize] += 1;
        }
        assert!(order.iter().skip(half).all(|&i| counts[i] == 0), "a token past the nucleus of {half}");
        let mut q = vec![0.0; all.len()];
        order.iter().take(half).for_each(|&i| q[i] = all[i]);
        let sum: f64 = q.iter().sum();
        as_chances(&counts, &q.into_iter().map(|q| q / sum).collect::<Vec<f64>>()).unwrap();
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
