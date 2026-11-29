//! The machine's NUMA nodes and cores, threads pinned to them, and memory placed on a node.
//!
//! The weights of the CPU engine are split over the nodes by rows, so that each node's threads read only their own
//! node's memory: on a 2-socket Xeon E5 v4 a thread reads its own node at 4.7 GB/s (the node gives 67 GB/s to 14
//! threads) and the other node at 2.2 (30 GB/s to all of it).
//!
//! Memory of a node is an anonymous mapping bound to it by mbind, on huge pages: a bound mapping is left alone by the
//! kernel's automatic NUMA balancing, which would fault the pages of the weights to see who reads them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The nodes of the machine, each with a CPU of each of its physical cores (the first hyperthread), in order.
#[derive(Debug, Clone)]
pub struct Topology {
    pub nodes: Vec<Vec<usize>>,
}

fn read(p: &str) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

/// The CPUs that a list as /sys has them ("0-13,28-41") names.
fn cpu_list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter_map(|r| {
            let r = r.trim();
            match r.split_once('-') {
                Some((a, b)) => Some((a.parse().ok()?, b.parse().ok()?)),
                None => r.parse().ok().map(|a| (a, a)),
            }
        })
        .flat_map(|(a, b): (usize, usize)| a..=b)
        .collect()
}

/// Another CPU of the core of `cpu`, if it has one.
pub fn sibling(cpu: usize) -> Option<usize> {
    let list = read(&format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))?;
    cpu_list(&list).into_iter().find(|c| *c != cpu)
}

impl Topology {
    /// The machine's: nodes with CPUs the process may run on, and of each core the lowest-numbered of them.
    pub fn detect() -> Topology {
        let allowed: Vec<usize> = match allowed_cpus() {
            Some(v) => v,
            None => (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect(),
        };
        let mut nodes = vec![];
        for n in 0.. {
            let Some(list) = read(&format!("/sys/devices/system/node/node{n}/cpulist")) else { break };
            let mut cpus: Vec<usize> = cpu_list(&list).into_iter().filter(|c| allowed.contains(c)).collect();
            cpus.sort_unstable();
            // the first hyperthread of each core
            cpus.retain(|&c| {
                read(&format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).is_none_or(|s| cpu_list(&s).into_iter().filter(|x| allowed.contains(x)).min() == Some(c))
            });
            if !cpus.is_empty() {
                nodes.push(cpus);
            }
        }
        if nodes.is_empty() {
            nodes.push(allowed);
        }
        Topology { nodes }
    }

    /// Cores in all.
    pub fn cores(&self) -> usize {
        self.nodes.iter().map(Vec::len).sum()
    }
}

/// The CPUs the process may run on: the calling thread's, when they were first asked for. Team::new pins the thread that
/// makes it, so a second team's would otherwise be that one CPU: one thread, and all the memory on one node.
fn allowed_cpus() -> Option<Vec<usize>> {
    static ALLOWED: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    ALLOWED.get_or_init(thread_cpus).clone()
}

/// The CPUs the calling thread may run on.
fn thread_cpus() -> Option<Vec<usize>> {
    // SAFETY: a zeroed set is valid, and the call writes no more than its size
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return None;
        }
        Some((0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect())
    }
}

/// Puts the calling thread on `cpu` alone. False if the system refuses.
pub fn pin_to(cpu: usize) -> bool {
    // what the process may run on is asked for before a thread of it is pinned
    allowed_cpus();
    // SAFETY: a zeroed set is valid, and only the calling thread is moved
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

/// Lets the calling thread run wherever the process may.
pub fn unpin() {
    let Some(cpus) = allowed_cpus() else { return };
    // SAFETY: a zeroed set is valid, and only the calling thread is moved
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
    }
}

/// The bytes that node `node` can still give: what is free, and the page cache, which the kernel drops for it. None if
/// the kernel does not say.
pub fn available(node: usize) -> Option<usize> {
    let info = read(&format!("/sys/devices/system/node/node{node}/meminfo"))?;
    available_of(&info)
}

fn available_of(info: &str) -> Option<usize> {
    // "Node 0 MemFree:       63748392 kB"
    let kb = |key: &str| info.lines().find_map(|l| l.split_whitespace().skip(2).collect::<Vec<_>>().strip_prefix(&[key])?.first()?.parse::<usize>().ok());
    Some((kb("MemFree:")? + kb("Active(file):").unwrap_or(0) + kb("Inactive(file):").unwrap_or(0)) << 10)
}

/// Whether `need` bytes are to be had on each of `nodes` nodes: memory bound to a node that has none left is not taken
/// from another, the kernel kills the process for it (and systemd, by default, all that its terminal runs).
pub fn check_room(nodes: usize, need: usize) -> Result<(), String> {
    // left for the rest of the system
    const SPARE: usize = 1 << 30;
    for n in 0..nodes {
        if let Some(a) = available(n).filter(|&a| a < need + SPARE) {
            let g = |b: usize| b as f64 / (1u64 << 30) as f64;
            return Err(format!("node {n} has {:.1} GiB of memory left, and the CPU engine needs {:.1} on it (and 1 to spare): is another engine running?", g(a), g(need)));
        }
    }
    Ok(())
}

/// Anonymous memory on one node's RAM, zeroed, on huge pages.
pub struct NodeMem {
    ptr: *mut u8,
    len: usize,
    /// the mapping, as mmap gave it: more than the 2 MiB aligned range at ptr
    map: (*mut libc::c_void, usize),
    used: AtomicUsize,
    node: usize,
    /// whether mbind was accepted (a kernel without NUMA gives ENOSYS: the memory is then wherever it is first touched)
    bound: bool,
}

unsafe impl Send for NodeMem {}
unsafe impl Sync for NodeMem {}

const MPOL_BIND: libc::c_int = 2;
/// Alignment of allocations: a cache line pair, for the prefetcher
const ALIGN: usize = 256;

impl NodeMem {
    /// Room for `len` bytes on node `node` (a multiple of 2 MiB is reserved).
    pub fn new(node: usize, len: usize) -> Result<NodeMem, String> {
        const HUGE: usize = 2 << 20;
        let len = len.div_ceil(HUGE) * HUGE;
        // SAFETY: a fresh private anonymous mapping, over-reserved so that a 2 MiB aligned range of `len` is in it
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len + HUGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap of {len} bytes for node {node} failed"));
        }
        let ptr = ((p as usize).next_multiple_of(HUGE)) as *mut u8;
        let mut mask: libc::c_ulong = 1 << node;
        // SAFETY: the range is in the mapping; mask is one word of the node's bit, and the call reads it
        let bound = unsafe { libc::syscall(libc::SYS_mbind, ptr as *mut libc::c_void, len, MPOL_BIND, &mut mask as *mut libc::c_ulong, 8 * size_of::<libc::c_ulong>(), 0) } == 0;
        if std::env::var("IK_NO_HUGE").is_err() {
            // SAFETY: the range is in the mapping
            unsafe { libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
        }
        Ok(NodeMem { ptr, len, map: (p, len + HUGE), used: AtomicUsize::new(0), node, bound })
    }

    /// The node the memory is on.
    pub fn node(&self) -> usize {
        self.node
    }

    /// Whether the kernel bound it there.
    pub fn bound(&self) -> bool {
        self.bound
    }

    /// Room for `n` more values of T, not initialized: the caller writes them before reading (see Arena::filled).
    pub fn take<T: Copy>(&self, n: usize) -> Result<*mut T, String> {
        let size = n * size_of::<T>();
        let at = self.used.try_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
            let at = u.next_multiple_of(ALIGN.max(align_of::<T>()));
            (at + size <= self.len).then_some(at + size)
        });
        match at {
            Ok(u) => {
                let at = u.next_multiple_of(ALIGN.max(align_of::<T>()));
                // SAFETY: the range at..at + size is in the mapping and taken by no other call
                Ok(unsafe { self.ptr.add(at) } as *mut T)
            }
            Err(u) => Err(format!("node {} memory: {size} more bytes after {u} of {} reserved", self.node, self.len)),
        }
    }

    /// The memory taken so far.
    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// The bytes reserved.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for NodeMem {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made, unmapped once; what points into it keeps the NodeMem (an Arc) beside it
        unsafe { libc::munmap(self.map.0, self.map.1) };
    }
}

/// The node that the page at `p` is on, or None if the kernel cannot say.
pub fn node_of(p: *const u8) -> Option<usize> {
    let mut status: libc::c_int = -1;
    let mut page = (p as usize & !4095) as *mut libc::c_void;
    // SAFETY: the call reads the one address and writes the one status: SYS_move_pages with no target nodes asks
    let r = unsafe { libc::syscall(libc::SYS_move_pages, 0, 1usize, &mut page as *mut *mut libc::c_void, std::ptr::null::<libc::c_int>(), &mut status as *mut libc::c_int, 0) };
    (r == 0 && status >= 0).then_some(status as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists() {
        assert_eq!(cpu_list("0-3,28,40-41"), vec![0, 1, 2, 3, 28, 40, 41]);
        assert_eq!(cpu_list(""), Vec::<usize>::new());
    }

    #[test]
    fn topology_has_cores() {
        let t = Topology::detect();
        assert!(!t.nodes.is_empty() && t.cores() >= 1);
        for n in &t.nodes {
            assert!(n.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn a_pinned_thread_sees_the_whole_machine() {
        let t = Topology::detect();
        std::thread::spawn(move || {
            assert!(pin_to(t.nodes[0][0]));
            assert_eq!(thread_cpus().unwrap(), vec![t.nodes[0][0]]);
            assert_eq!(Topology::detect().nodes, t.nodes);
            unpin();
            assert_eq!(thread_cpus(), allowed_cpus());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn available_counts_the_page_cache() {
        let info = "\nNode 0 MemTotal:       65608056 kB\nNode 0 MemFree:        100 kB\nNode 0 Active:          7 kB\nNode 0 Active(file):    20 kB\nNode 0 Inactive(file):  3 kB\n";
        assert_eq!(available_of(info), Some(123 << 10));
        assert_eq!(available_of(""), None);
        assert!(check_room(1, 1 << 60).is_err());
    }

    #[test]
    fn memory_is_on_its_node() {
        let t = Topology::detect();
        for n in 0..t.nodes.len() {
            let m = NodeMem::new(n, 8 << 20).unwrap();
            let p = m.take::<u64>(1024).unwrap();
            // SAFETY: the memory is this block's, not initialized
            unsafe {
                for i in 0..1024 {
                    p.add(i).write(i as u64);
                }
                assert!(*p.add(1023) == 1023);
            }
            if let Some(got) = node_of(p as *const u8)
                && m.bound()
            {
                assert_eq!(got, n, "a page on node {got} bound to {n}");
            }
        }
    }
}
