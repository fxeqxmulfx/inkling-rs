//! The CPU engine's threads: one pinned to each physical core, in groups by NUMA node, that run a closure together.
//!
//! A token is a few hundred parallel regions of some 5 to 400 microseconds, so a region must cost about a microsecond:
//! the threads spin for the next one (`pause`), and park only after `SPIN` with none. The leader is the thread that
//! calls [`Team::run`]; it takes part as thread 0, on the first core of node 0, and returns once all have ended.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use crate::numa::{Topology, pin_to, unpin};

/// Sets flush-to-zero and denormals-are-zero in the calling thread. BF16 weights as small as 1e-38 or less (exponent
/// field 0) are subnormal floats, and an FMA with one takes a microcode assist of some 150 cycles; zero is what they
/// are to any f32 result of the engine's magnitudes.
pub fn flush_denormals() {
    #[cfg(target_arch = "x86_64")]
    {
        let mut v: u32 = 0;
        // SAFETY: stmxcsr and ldmxcsr read and write one u32, and set only the FTZ (bit 15) and DAZ (bit 6) bits
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags));
            v |= 0x8040;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags));
        }
    }
}

/// How long a thread with no region to run spins before it parks.
const SPIN: Duration = Duration::from_millis(20);

/// A value on cache lines of its own (two, as the adjacent-line prefetcher fetches pairs).
#[repr(align(128))]
pub struct Pad<T>(pub T);

/// A thread in a region.
#[derive(Debug, Clone, Copy)]
pub struct Tc {
    /// the thread, 0 the leader
    pub t: usize,
    /// its node, and its index among the node's threads
    pub node: usize,
    pub rank: usize,
    /// the threads of the node, and of the team
    pub node_threads: usize,
    pub threads: usize,
}

type Job = dyn Fn(Tc) + Sync;

struct Shared {
    /// bumped to start a region
    epoch: Pad<AtomicU32>,
    /// the region's closure, while one runs: set by the leader before it bumps the epoch
    job: UnsafeCell<*const Job>,
    /// per node: the helpers that ended the region
    done: Vec<Pad<AtomicU32>>,
    /// per node: the helpers (the leader is none)
    helpers: Vec<u32>,
    parked: Vec<Pad<AtomicBool>>,
    stop: AtomicBool,
    panicked: AtomicBool,
}

// SAFETY: `job` is written by the leader before the epoch changes (Release) and read after (Acquire), and the leader
// waits for every helper to be done before it returns, so no helper reads it after.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Team {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
    places: Vec<Tc>,
    /// the thread that made the team, which is pinned while it lasts
    leader: std::thread::ThreadId,
    /// the nodes that the team has threads on
    pub nodes: usize,
    cpus: Vec<usize>,
}

/// What a helper does with its time: spins, checks the clock now and then, parks.
fn idle_wait(shared: &Shared, seen: u32, w: usize) -> u32 {
    let start = Instant::now();
    let mut n = 0u32;
    loop {
        let e = shared.epoch.0.load(Ordering::Acquire);
        if e != seen {
            return e;
        }
        n = n.wrapping_add(1);
        if n & 1023 != 0 {
            std::hint::spin_loop();
            continue;
        }
        if start.elapsed() < SPIN {
            continue;
        }
        shared.parked[w].0.store(true, Ordering::SeqCst);
        if shared.epoch.0.load(Ordering::SeqCst) == seen && !shared.stop.load(Ordering::SeqCst) {
            std::thread::park();
        }
        shared.parked[w].0.store(false, Ordering::SeqCst);
        // woken (or the epoch changed, or a stray token): spin again
        let e = shared.epoch.0.load(Ordering::Acquire);
        if e != seen {
            return e;
        }
        if shared.stop.load(Ordering::Acquire) {
            return seen;
        }
    }
}

impl Team {
    /// A team with `per_node` threads on each node (`None` = every core), the calling thread its leader, on the first
    /// core of the first node.
    pub fn new(topo: &Topology, per_node: Option<usize>) -> Result<Team, String> {
        let mut cpus = vec![];
        let mut places = vec![];
        let nodes: Vec<Vec<usize>> = topo.nodes.iter().map(|n| n[..per_node.unwrap_or(n.len()).min(n.len()).max(1)].to_vec()).collect();
        let threads: usize = nodes.iter().map(Vec::len).sum();
        for (node, list) in nodes.iter().enumerate() {
            for (rank, &cpu) in list.iter().enumerate() {
                places.push(Tc { t: places.len(), node, rank, node_threads: list.len(), threads });
                cpus.push(cpu);
            }
        }
        let helpers: Vec<u32> = nodes.iter().enumerate().map(|(i, l)| (l.len() - usize::from(i == 0)) as u32).collect();
        let shared = Arc::new(Shared {
            epoch: Pad(AtomicU32::new(0)),
            job: UnsafeCell::new(NOOP as *const Job),
            done: nodes.iter().map(|_| Pad(AtomicU32::new(0))).collect(),
            helpers,
            parked: (0..threads).map(|_| Pad(AtomicBool::new(false))).collect(),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
        });
        pin_to(cpus[0]);
        flush_denormals();
        let mut handles = vec![];
        for w in 1..threads {
            let (sh, tc, cpu) = (shared.clone(), places[w], cpus[w]);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("ik-cpu-{w}"))
                    .stack_size(4 << 20)
                    .spawn(move || helper(&sh, tc, cpu))
                    .map_err(|e| format!("the CPU team's thread {w}: {e}"))?,
            );
        }
        let threads_v = handles.iter().map(|h| h.thread().clone()).collect();
        Ok(Team { shared, handles, threads: threads_v, places, leader: std::thread::current().id(), nodes: nodes.len(), cpus })
    }

    /// How many threads the team has.
    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// The threads of node `node`.
    pub fn node_threads(&self, node: usize) -> usize {
        self.places.iter().filter(|p| p.node == node).count()
    }

    /// The CPU of thread t.
    pub fn cpu(&self, t: usize) -> usize {
        self.cpus[t]
    }

    /// Runs `f` on each thread, and returns once all have ended. A panic in one ends the region and is raised here.
    pub fn run<F: Fn(Tc) + Sync>(&self, f: F) {
        self.run_dyn(&f)
    }

    pub fn run_dyn(&self, f: &(dyn Fn(Tc) + Sync)) {
        let sh = &*self.shared;
        for d in &sh.done {
            d.0.store(0, Ordering::Relaxed);
        }
        // SAFETY: the pointer is read only by helpers between the epoch bump and their `done`, and the leader waits
        // for that below, before `f` can go out of scope
        unsafe { *sh.job.get() = std::mem::transmute::<*const (dyn Fn(Tc) + Sync + '_), *const Job>(f as *const _) };
        let e = sh.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        sh.epoch.0.store(e, Ordering::SeqCst);
        for (w, th) in self.threads.iter().enumerate() {
            let p = &sh.parked[w + 1].0;
            if p.load(Ordering::SeqCst) && p.swap(false, Ordering::SeqCst) {
                th.unpark();
            }
        }
        let r = catch_unwind(AssertUnwindSafe(|| f(self.places[0])));
        for (d, &n) in sh.done.iter().zip(&sh.helpers) {
            while d.0.load(Ordering::Acquire) < n {
                std::hint::spin_loop();
            }
        }
        if sh.panicked.swap(false, Ordering::SeqCst) {
            panic!("a thread of the CPU team panicked");
        }
        if let Err(p) = r {
            std::panic::resume_unwind(p);
        }
    }

    /// Runs `f(thread, item)` for each item of each node: the node's threads take its items (0..items[node]) one after
    /// another.
    pub fn for_items<F: Fn(Tc, usize) + Sync>(&self, items: &[usize], f: F) {
        let q = Queues::new(items);
        self.run(|tc| {
            while let Some(i) = q.take(tc) {
                f(tc, i);
            }
        });
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        let e = self.shared.epoch.0.load(Ordering::Relaxed).wrapping_add(1);
        // an empty region, after which the helpers see the stop
        self.shared.epoch.0.store(e, Ordering::SeqCst);
        for th in &self.threads {
            th.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        if std::thread::current().id() == self.leader {
            unpin();
        }
    }
}

fn noop(_: Tc) {}
static NOOP: &(dyn Fn(Tc) + Sync) = &noop;

fn helper(sh: &Shared, tc: Tc, cpu: usize) {
    pin_to(cpu);
    flush_denormals();
    let mut seen = 0;
    loop {
        seen = idle_wait(sh, seen, tc.t);
        if sh.stop.load(Ordering::SeqCst) {
            return;
        }
        // SAFETY: the leader set the job before the epoch that this thread saw, and waits for it to be done
        let job = unsafe { &**sh.job.get() };
        if catch_unwind(AssertUnwindSafe(|| job(tc))).is_err() {
            sh.panicked.store(true, Ordering::SeqCst);
        }
        sh.done[tc.node].0.fetch_add(1, Ordering::Release);
    }
}

/// The work of each node in items: a thread takes the next of its node's.
pub struct Queues {
    next: Vec<Pad<AtomicUsize>>,
    total: Vec<usize>,
}

impl Queues {
    /// `items[node]` items for node `node`.
    pub fn new(items: &[usize]) -> Queues {
        Queues { next: items.iter().map(|_| Pad(AtomicUsize::new(0))).collect(), total: items.to_vec() }
    }

    /// The next item of the thread's node, if any is left.
    pub fn take(&self, tc: Tc) -> Option<usize> {
        let i = self.next[tc.node].0.fetch_add(1, Ordering::Relaxed);
        (i < self.total[tc.node]).then_some(i)
    }
}

/// A region's end barrier within a node's threads: the threads that come to it wait for the others of their node.
pub struct Barrier {
    count: Pad<AtomicU32>,
    phase: Pad<AtomicU32>,
    n: u32,
}

impl Barrier {
    pub fn new(n: usize) -> Barrier {
        Barrier { count: Pad(AtomicU32::new(0)), phase: Pad(AtomicU32::new(0)), n: n as u32 }
    }

    /// Waits for `n` threads to come. The last to come resets it for the next use.
    pub fn wait(&self) {
        let p = self.phase.0.load(Ordering::Acquire);
        if self.count.0.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.0.store(0, Ordering::Relaxed);
            self.phase.0.store(p.wrapping_add(1), Ordering::Release);
        } else {
            while self.phase.0.load(Ordering::Acquire) == p {
                std::hint::spin_loop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_run_on_every_thread() {
        let topo = Topology::detect();
        let team = Team::new(&topo, Some(2)).unwrap();
        let n = team.len();
        for _ in 0..200 {
            let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
            team.run(|tc| {
                hits[tc.t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn items_are_taken_once_each() {
        let topo = Topology::detect();
        let team = Team::new(&topo, Some(3)).unwrap();
        let nodes = team.nodes;
        let items: Vec<usize> = (0..nodes).map(|i| 100 + 7 * i).collect();
        let hits: Vec<Vec<AtomicU32>> = items.iter().map(|&n| (0..n).map(|_| AtomicU32::new(0)).collect()).collect();
        team.for_items(&items, |tc, i| {
            hits[tc.node][i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().flatten().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn a_panic_is_raised_and_the_team_goes_on() {
        let topo = Topology::detect();
        let team = Team::new(&topo, Some(2)).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| team.run(|tc| assert_ne!(tc.t, 1, "thread 1 fails"))));
        assert!(r.is_err());
        let sum = AtomicUsize::new(0);
        team.run(|tc| {
            sum.fetch_add(tc.t, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..team.len()).sum::<usize>());
    }
}
