//! Buffers that no other value is near: aligned to 128 bytes (two lines, as the adjacent-line prefetcher fetches pairs)
//! and followed by a page of padding, so that a thread that writes a buffer does not slow those that read another. The
//! L2 streamer prefetches up to 20 lines past the end of a stream within its 4 KiB page: a vector that 28 threads read
//! whose end is next to the first lines of an output that they write made the gemv of a 2304 x 3072 matrix take 129 us
//! for 34 (measured with a vector's end 128 bytes before the next buffer's start). Buffers start at offsets that differ
//! from one to the next, so that no two of them alias in the low 12 bits of their addresses (a load after a store to the
//! same low bits waits for it).

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};

const LINE: usize = 128;
/// The page that a buffer's end is padded to, and the step of their starting offsets.
const PAGE: usize = 4096;
/// Offsets step by this many bytes: 32 buffers in a row differ in their low bits.
const COLOR: usize = 3 * LINE;

static NEXT_COLOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `n` values of T, zeroed, on cache lines of their own.
pub struct ABuf<T: Copy> {
    ptr: *mut T,
    base: *mut u8,
    len: usize,
    layout: Layout,
}

// SAFETY: a plain buffer of values
unsafe impl<T: Copy + Send> Send for ABuf<T> {}
unsafe impl<T: Copy + Sync> Sync for ABuf<T> {}

impl<T: Copy> ABuf<T> {
    pub fn new(len: usize) -> ABuf<T> {
        let bytes = len * size_of::<T>();
        let color = NEXT_COLOR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) * COLOR % PAGE;
        // whole pages of the content (from an offset), and one after it: the streamer does not cross pages
        let size = (color + bytes).next_multiple_of(PAGE) + PAGE;
        let layout = Layout::from_size_align(size, PAGE).expect("a layout of some pages");
        // SAFETY: the layout's size is not 0
        let base = unsafe { alloc_zeroed(layout) };
        if base.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: color is less than a page, and the size has the content after it
        let ptr = unsafe { base.add(color) } as *mut T;
        ABuf { ptr, base, len, layout }
    }

    /// The pointer, for writing parts of the buffer from several threads at once (each its own).
    pub fn ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T: Copy> Drop for ABuf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`
        unsafe { dealloc(self.base, self.layout) };
    }
}

impl<T: Copy> Deref for ABuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: the buffer holds len values, zeroed or written
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Copy> DerefMut for ABuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and the borrow is exclusive
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_are_zeroed_aligned_and_whole_lines() {
        for n in [1usize, 7, 64, 2304, 3072] {
            let b: ABuf<f32> = ABuf::new(n);
            assert_eq!(b.ptr() as usize % LINE, 0, "color {}", (b.ptr() as usize) % PAGE);
            assert!(b.iter().all(|&v| v == 0.0));
            assert_eq!(b.len(), n);
        }
    }
}
