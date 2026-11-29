//! What a place has: memory on its node, its rows of the matrices, and loops over its threads.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use kernite_cpu::{Grid, launch};

use crate::cpu::dot_bf16;
use crate::cpu_attn::Partial;
use crate::cpu_batch::{Rows as Decoded, Tile, rows_dot};
use crate::cpu_math::Simd;
use crate::numa::NodeMem;

/// What a loop over a place's threads gives.
pub type Looped<T = ()> = Result<T, kernite_cpu::Error>;

/// Memory on a place's node, given out in buffers that no other is near: each ends a page before the next begins, for
/// the L2 streamer, which prefetches past a stream's end within its page, and they start at offsets that differ, so that
/// no two alias in the low 12 bits of their addresses (see abuf.rs).
pub struct PlaceMem {
    mem: NodeMem,
    color: Cell<usize>,
}

const PAGE: usize = 4096;
/// Offsets of the buffers step by this many bytes: 10 buffers in a row differ in their low bits.
const COLOR: usize = 3 * 128;

impl PlaceMem {
    /// Room for `len` bytes of buffers, on the node numbered `node`.
    pub fn new(node: usize, len: usize) -> Result<PlaceMem, String> {
        Ok(PlaceMem { mem: NodeMem::new(node, len)?, color: Cell::new(0) })
    }

    /// The bytes given out.
    pub fn used(&self) -> usize {
        self.mem.used()
    }

    /// A buffer of `len` values, zero.
    #[allow(clippy::mut_from_ref)]
    pub fn take<T: Zero>(&self, len: usize) -> Result<&mut [T], String> {
        let color = self.color.get();
        self.color.set((color + COLOR) % PAGE);
        let bytes = (color + len * size_of::<T>()).next_multiple_of(PAGE) + PAGE;
        let p: *mut u8 = self.mem.take(bytes)?;
        // SAFETY: the node's memory gives each range once, and it is of zeros, which the system maps, and which T has a
        // value of; it lasts as long as `self`
        Ok(unsafe { std::slice::from_raw_parts_mut(p.add(color).cast(), len) })
    }

    /// `len` values, zero, whose buffer begins on a cache line pair: what many buffers are made of.
    #[allow(clippy::mut_from_ref)]
    pub fn take_packed<T: Zero>(&self, len: usize) -> Result<&mut [T], String> {
        let p: *mut T = self.mem.take(len)?;
        // SAFETY: as in `take`
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }

    /// `values`, here.
    pub fn copy<T: Zero>(&self, values: &[T]) -> Result<&[T], String> {
        let to = self.take_packed(values.len())?;
        to.copy_from_slice(values);
        Ok(to)
    }
}

/// A value that bytes of zero are one of.
///
/// # Safety
/// They are.
pub unsafe trait Zero: Copy {}
// SAFETY: zero is a value of each
unsafe impl Zero for f32 {}
// SAFETY: as above
unsafe impl Zero for u32 {}
// SAFETY: as above
unsafe impl Zero for u16 {}
// SAFETY: as above
unsafe impl Zero for u8 {}
// SAFETY: as above, for each of its floats
unsafe impl Zero for Partial {}

/// A slice that the threads of a loop write parts of, each its own.
pub struct Out<'a, T> {
    first: *mut T,
    len: usize,
    of: PhantomData<&'a mut [T]>,
}

// SAFETY: the threads take parts that do not overlap: the callers' of `part` and `set`
unsafe impl<T: Send> Sync for Out<'_, T> {}
// SAFETY: as above
unsafe impl<T: Send> Send for Out<'_, T> {}

impl<T> Clone for Out<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Out<'_, T> {}

impl<'a, T> Out<'a, T> {
    pub fn new(x: &'a mut [T]) -> Out<'a, T> {
        Out { first: x.as_mut_ptr(), len: x.len(), of: PhantomData }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// What of it is from element `from` on.
    pub fn from(&self, from: usize) -> Out<'a, T> {
        assert!(from <= self.len);
        Out { first: self.first.wrapping_add(from), len: self.len - from, of: PhantomData }
    }

    /// The elements from `from` on, `len` of them.
    ///
    /// # Safety
    /// No other part that overlaps it is there at the same time.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, from: usize, len: usize) -> &'a mut [T] {
        assert!(from + len <= self.len, "elements {from} to {} of {}", from + len, self.len);
        // SAFETY: inside the slice, which is borrowed for 'a, and no other part overlaps it (the caller's)
        unsafe { std::slice::from_raw_parts_mut(self.first.add(from), len) }
    }

    /// Writes element `i`.
    ///
    /// # Safety
    /// It is inside the slice, and no other thread reads or writes it at the same time.
    #[inline]
    pub unsafe fn set(&self, i: usize, v: T) {
        debug_assert!(i < self.len);
        // SAFETY: the caller's
        unsafe { self.first.add(i).write(v) }
    }
}

/// The part of 0..n that thread `t` of `threads` has, in whole units.
#[inline]
pub fn share(n: usize, unit: usize, t: usize, threads: usize) -> Range<usize> {
    let units = n.div_ceil(unit);
    (units * t / threads * unit).min(n)..(units * (t + 1) / threads * unit).min(n)
}

/// Runs f(thread, its part of 0..n in whole units) on the threads of the grid.
pub fn split(grid: Grid, n: usize, unit: usize, f: impl Fn(usize, Range<usize>) + Sync) -> Looped {
    launch(grid, |at| {
        let t = at.thread() as usize;
        let r = share(n, unit, t, at.threads() as usize);
        if !r.is_empty() {
            f(t, r)
        }
    })
}

/// A count on cache lines of its own.
#[repr(align(128))]
#[derive(Default)]
pub struct Count(AtomicUsize);

impl Count {
    /// The next of `n` items, if one is left.
    #[inline]
    pub fn take(&self, n: usize) -> Option<usize> {
        let i = self.0.fetch_add(1, Relaxed);
        (i < n).then_some(i)
    }
}

/// Runs f(item) for each of n items, each thread of the grid taking the next when it ends one.
pub fn items(grid: Grid, n: usize, f: impl Fn(usize) + Sync) -> Looped {
    let next = Count::default();
    launch(grid, |_| {
        while let Some(i) = next.take(n) {
            f(i)
        }
    })
}

/// Partial sums, of which each thread of a loop has its own, `width` of them, at cache lines of its own.
pub struct Sums<'s> {
    all: Out<'s, f32>,
    threads: usize,
    width: usize,
    stride: usize,
}

impl<'s> Sums<'s> {
    /// Sums for `threads` threads, in `scratch`.
    pub fn new(scratch: &'s mut [f32], threads: usize, width: usize) -> Sums<'s> {
        let stride = width.next_multiple_of(32);
        assert!(scratch.len() >= stride * threads, "{} floats for {threads} threads' {width} sums", scratch.len());
        Sums { all: Out::new(scratch), threads, width, stride }
    }

    /// Those of thread `t`, zero.
    ///
    /// # Safety
    /// They are taken once in a loop, by that thread.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn mine(&self, t: usize) -> &mut [f32] {
        // SAFETY: the thread's own
        let mine = unsafe { self.all.part(t * self.stride, self.width) };
        mine.fill(0.0);
        mine
    }

    /// The sums over the threads, into `out`, once a loop has ended in which each of them took its own.
    pub fn total(self, out: &mut [f32]) {
        // SAFETY: the loop has ended
        let all = unsafe { self.all.part(0, self.stride * self.threads) };
        out[..self.width].copy_from_slice(&all[..self.width]);
        for t in 1..self.threads {
            for (s, v) in out[..self.width].iter_mut().zip(&all[t * self.stride..]) {
                *s += v;
            }
        }
    }
}

/// Rows of a BF16 matrix, k values each, in a place's memory.
#[derive(Clone, Copy)]
pub struct Rows<'m> {
    pub w: &'m [u16],
    pub k: usize,
}

impl<'m> Rows<'m> {
    pub fn rows(&self) -> usize {
        self.w.len() / self.k
    }

    /// All but the last `n`.
    pub fn but(&self, n: usize) -> Rows<'m> {
        Rows { w: &self.w[..(self.rows() - n) * self.k], k: self.k }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &'m [u16] {
        &self.w[r * self.k..(r + 1) * self.k]
    }
}

/// Where the rows of several tokens are: token t's at row (first + t) % of, `width` values a row.
#[derive(Clone, Copy)]
pub struct Ring {
    pub first: usize,
    pub of: usize,
    pub width: usize,
}

impl Ring {
    /// Rows one after another.
    pub fn plain(width: usize) -> Ring {
        Ring { first: 0, of: usize::MAX, width }
    }

    /// Where token t's row begins.
    #[inline]
    pub fn at(&self, t: usize) -> usize {
        (self.first + t) % self.of * self.width
    }
}

/// A product of several tokens' vectors with a matrix: for each token t, y[t][r] = row r . x[t]. Token t's x is at
/// t * xw of `x`, and its y in its row of `y`, by `yr`.
pub struct Product<'a> {
    pub m: Rows<'a>,
    pub x: &'a [f32],
    pub xw: usize,
    pub y: Out<'a, f32>,
    pub yr: Ring,
}

/// Rows that a thread takes at a time: 2 rows (9 KB of weights for k = 2304) for one token, whose time is the memory's,
/// and 12 for several tokens, whose time is the kernels' (a multiple of 3, the rows of a tile).
fn chunk_rows(nt: usize) -> usize {
    if nt == 1 { 2 } else { 12 }
}

/// Computes the products for `nt` tokens: the threads take chunks of rows of the first, then of the next.
pub fn products(grid: Grid, simd: Simd, nt: usize, of: &[Product]) -> Looped {
    let ch = chunk_rows(nt);
    let mut ends = [0usize; 8];
    let mut all = 0;
    assert!(of.len() <= ends.len() && nt > 0);
    for (p, end) in of.iter().zip(&mut ends) {
        let rows = p.m.rows();
        assert!(p.x.len() >= (nt - 1) * p.xw + p.m.k && p.yr.width >= rows);
        assert!((0..nt).all(|t| p.yr.at(t) + rows <= p.y.len()));
        all += rows.div_ceil(ch);
        *end = all;
    }
    let next = Count::default();
    launch(grid, |_| {
        while let Some(i) = next.take(all) {
            let j = ends[..of.len()].partition_point(|&e| e <= i);
            let first = if j == 0 { 0 } else { ends[j - 1] };
            chunk_product(simd, nt, &of[j], (i - first) * ch, ch);
        }
    })
}

/// The rows r0..r0 + ch of a product.
fn chunk_product(simd: Simd, nt: usize, p: &Product, r0: usize, ch: usize) {
    let (m, k) = (&p.m, p.m.k);
    let rows = ch.min(m.rows() - r0);
    let x_of = |t: usize| &p.x[t * p.xw..t * p.xw + k];
    if nt == 1 || k > 4096 {
        for r in r0..r0 + rows {
            let w = m.row(r);
            for t in 0..nt {
                // SAFETY: the row of the token is this chunk's alone, and inside y (`products`)
                unsafe { p.y.set(p.yr.at(t) + r, dot_bf16(w, x_of(t))) };
            }
        }
        return;
    }
    // rows decoded 3 at a time, taken with the tokens 4 at a time
    let mut buf = std::mem::MaybeUninit::<Decoded>::uninit();
    let wp = buf.as_mut_ptr() as *mut f32;
    assert!(nt <= 96 && k.is_multiple_of(8), "{nt} tokens, rows of {k}");
    let mut acc = [Tile([0.0; 96]); 24];
    let acc = &mut acc[..nt.div_ceil(4)];
    let mut xs = [std::ptr::null::<f32>(); 96];
    for (t, x) in xs[..nt].iter_mut().enumerate() {
        *x = x_of(t).as_ptr();
    }
    let mut out = [0f32; 3 * 96];
    for j in (0..rows).step_by(3) {
        let g = (rows - j).min(3);
        for i in 0..g {
            // SAFETY: the buffer has room for 3 rows of 4096 values, the row k of them
            let dst = unsafe { std::slice::from_raw_parts_mut(wp.add(4096 * i), k) };
            simd.bf16_row(m.row(r0 + j + i), dst);
        }
        // SAFETY: the rows were written above, at a multiple of 32 as Decoded is; the tokens hold k values each, a
        // multiple of 8; the CPU has AVX2 and FMA (simd)
        unsafe { rows_dot(wp, g, k / 8, &xs[..nt], acc, &mut out[..g * nt]) };
        for i in 0..g {
            for t in 0..nt {
                // SAFETY: as above
                unsafe { p.y.set(p.yr.at(t) + r0 + j + i, out[i * nt + t]) };
            }
        }
    }
}
