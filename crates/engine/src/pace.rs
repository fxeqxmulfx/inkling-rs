//! When a drafter's cycles pay: the engine times its steps of a token and its cycles, and cycles until their tokens
//! come clearly slower than the steps' do, then steps a while, longer each time the cycles did not pay, and tries them
//! again.
//! A step or a cycle that writes its graph first is not timed, and a cycle of no guesses, the first after steps, is
//! not counted.

use std::time::Duration;

/// The steps of a token before the first cycle, which time them.
const FIRST: usize = 4;
/// The steps of the first pause of the cycles, and of the longest.
const PAUSE: usize = 16;
const LONGEST: usize = 1024;
/// The cycles timed before the engine weighs them, and those after which the next pause is the first's again.
const WEIGHED: usize = 4;
const PAID: usize = 64;
/// The share of the cycles' time under which their tokens' time at the steps' pace is clearly less: as a cycle keeps 1
/// token to 8, the mean of 8 strays, and at 1, as of a sampled draw at temperature 1.0, the cycles paused for a quarter
/// to a half of the tokens, which they would have decoded at 157 t/s, of code, where plain steps do 110. Replayed of
/// cycles logged, at 0.85: 130 -> 158 t/s, and of prose 138 -> 146; of greedy decoding the same; and of cycles that
/// check all guesses, of prose, which do not pay, 110 -> 112, where plain steps do 110.
const CLEAR: f64 = 0.85;

/// The times of a drafter's cycles and of the steps between them, and which of the two comes next.
pub struct Pace {
    /// The seconds of a step and of a cycle, and the tokens a cycle keeps: each the mean of the latest 8 or so, as
    /// [`next`] has it; and the steps timed, the cycles since the last step, and those of them timed.
    step: f64,
    cycle: f64,
    kept: f64,
    steps: usize,
    cycles: usize,
    timed: usize,
    /// The steps before the next cycle, and those of the next pause.
    left: usize,
    pause: usize,
    /// Whether it weighs the cycles, or has them go on whatever they take.
    weighs: bool,
}

/// `mean`, of `n - 1` numbers, with `x` the `n`th: their mean, of 8 of them at most, after which `x` is an eighth of
/// it.
fn next(mean: f64, x: f64, n: usize) -> f64 {
    mean + (x - mean) / n.clamp(1, 8) as f64
}

impl Pace {
    pub fn new() -> Pace {
        let (step, cycle, kept) = (0.0, 0.0, 0.0);
        Pace { step, cycle, kept, steps: 0, cycles: 0, timed: 0, left: FIRST, pause: PAUSE, weighs: true }
    }

    /// A pace of cycles alone, which go on whatever they take.
    #[cfg(test)]
    pub fn unweighed() -> Pace {
        Pace { left: 0, weighs: false, ..Pace::new() }
    }

    /// Whether the next token comes of a cycle.
    pub fn cycles(&self) -> bool {
        self.left == 0
    }

    /// A step of a token, which took `took` where it was timed.
    pub fn stepped(&mut self, took: Option<Duration>) {
        if let Some(took) = took {
            self.steps += 1;
            self.step = next(self.step, took.as_secs_f64(), self.steps);
        }
        self.left = self.left.saturating_sub(1);
        if self.left == 0 {
            (self.cycles, self.timed) = (0, 0);
        }
    }

    /// A cycle of guesses that kept `kept` tokens, and took `took` where it was timed: of the cycles since the last
    /// step, the latest. After more than [`WEIGHED`] of them timed, whose tokens come slower than the steps', by
    /// [`CLEAR`], a pause, twice as long as the last.
    pub fn cycled(&mut self, kept: usize, took: Option<Duration>) {
        self.cycles += 1;
        self.kept = next(self.kept, kept as f64, self.cycles);
        if let Some(took) = took {
            self.timed += 1;
            self.cycle = next(self.cycle, took.as_secs_f64(), self.timed);
        }
        if self.weighs && self.timed > WEIGHED && self.kept * self.step < CLEAR * self.cycle {
            (self.left, self.pause) = (self.pause, (2 * self.pause).min(LONGEST));
        } else if self.cycles == PAID {
            self.pause = PAUSE;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{FIRST, PAUSE, Pace};

    /// Of `ms` milliseconds.
    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    /// The pace steps first, and cycles while the cycles' tokens come faster than the steps': cycles of 20 ms that
    /// keep 3 tokens each against steps of 10; then of 1.5 each, which it pauses after, longer each time, until they
    /// pay again.
    #[test]
    fn the_cycles_go_on_while_they_pay() {
        let mut p = Pace::new();
        for _ in 0..FIRST {
            assert!(!p.cycles());
            p.stepped(Some(ms(10)));
        }
        for _ in 0..100 {
            assert!(p.cycles());
            p.cycled(3, Some(ms(20)));
        }
        // Cycles of 1.5 tokens of 20 ms: the mean of the tokens they keep falls under 1.7 after 16 of them.
        let mut cycled = 0;
        while p.cycles() {
            p.cycled(1 + cycled % 2, Some(ms(20)));
            cycled += 1;
        }
        assert!((12..=20).contains(&cycled), "{cycled} cycles that did not pay");
        let mut pauses = vec![];
        for _ in 0..3 {
            let mut steps = 0;
            while !p.cycles() {
                p.stepped(Some(ms(10)));
                steps += 1;
            }
            pauses.push(steps);
            while p.cycles() {
                p.cycled(1, Some(ms(20)));
            }
        }
        assert_eq!(pauses, [PAUSE, 2 * PAUSE, 4 * PAUSE]);
        // Cycles that pay again go on.
        while !p.cycles() {
            p.stepped(Some(ms(10)));
        }
        for _ in 0..100 {
            assert!(p.cycles());
            p.cycled(4, Some(ms(20)));
        }
    }
}
