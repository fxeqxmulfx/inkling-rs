//! The engine's GPU, as a layer over kernite-cuda that keeps the engine's explicit streams and raw addresses: its
//! context, streams, events, graphs and memory. kernite writes the kernels, and kernels.rs launches them.

use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;

use kernite_cuda::{Buffer, Cuda, Plain, Ptr, Unified};
pub use kernite_cuda::{Timed, Untimed};

pub type CUdevice = i32;
pub type CUdeviceptr = u64;

pub type Result<T> = std::result::Result<T, String>;

/// kernite-cuda's result, its error in words.
pub fn ck<T>(r: std::result::Result<T, kernite_cuda::Error>) -> Result<T> {
    r.map_err(|e| e.to_string())
}

thread_local! {
    /// The GPU that `Ctx::new` took on this thread: the memory, streams, events and kernels below are made on it.
    static GPU: RefCell<Option<Cuda>> = const { RefCell::new(None) };
}

/// What `f` gives of this thread's GPU.
pub fn with<R>(f: impl FnOnce(&Cuda) -> std::result::Result<R, kernite_cuda::Error>) -> Result<R> {
    GPU.with_borrow(|gpu| ck(f(gpu.as_ref().ok_or("no GPU on this thread: Ctx::new takes one")?)))
}

/// The GPU of this thread, which `new` takes.
pub struct Ctx {
    pub device: CUdevice,
    pub name: String,
    pub sm_count: u32,
    pub cc: (u32, u32),
}

impl Ctx {
    pub fn new(ordinal: i32) -> Result<Ctx> {
        let cuda = ck(Cuda::on(usize::try_from(ordinal).map_err(|_| format!("no GPU {ordinal}"))?))?;
        let ctx = Ctx { device: ordinal, name: cuda.name().to_string(), sm_count: cuda.multiprocessors(), cc: (cuda.sm() / 10, cuda.sm() % 10) };
        GPU.set(Some(cuda));
        Ok(ctx)
    }

    pub fn sync(&self) -> Result<()> {
        with(Cuda::sync)
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        with(Cuda::memory)
    }
}

/// A stream of the GPU's work. A clone is the same stream, as a capture needs while the engine enqueues on it.
#[derive(Clone)]
pub struct Stream(Rc<kernite_cuda::Stream>);

impl Stream {
    /// A stream that the synchronous copies (on the legacy default stream) are ordered with.
    pub fn new() -> Result<Stream> {
        with(Cuda::stream).map(|s| Stream(Rc::new(s)))
    }

    /// A stream that runs apart from the legacy default stream: only async copies on it are ordered with it.
    pub fn new_nonblocking() -> Result<Stream> {
        with(|c| c.stream_apart(false)).map(|s| Stream(Rc::new(s)))
    }

    /// new_nonblocking at the context's highest priority: once a block of another stream's kernel ends, a waiting block
    /// of this one's starts first.
    pub fn new_nonblocking_high() -> Result<Stream> {
        with(|c| c.stream_apart(true)).map(|s| Stream(Rc::new(s)))
    }

    pub fn sync(&self) -> Result<()> {
        ck(self.0.sync())
    }

    /// The work queued on the stream from now on waits for the work the event was recorded after.
    pub fn wait<T>(&self, e: &Event<T>) -> Result<()> {
        self.run(|| ck(e.0.wait()))
    }

    /// What `work` queues on the stream, recorded as a graph instead of run; `work`'s error first, then the driver's.
    pub fn capture(&self, work: impl FnOnce() -> Result<()>) -> Result<Graph> {
        let mut worked = Ok(());
        let graph = self.0.capture(|| {
            worked = work();
            Ok(())
        });
        worked?;
        ck(graph).map(Graph)
    }

    /// What `work` gives, with this stream the thread's current one: the work it queues goes to the stream.
    pub(crate) fn run<R>(&self, work: impl FnOnce() -> R) -> R {
        // SAFETY: the engine orders the work of its streams by events and syncs, and keeps what the work reaches until
        // it is done, as it did on the driver's calls.
        unsafe { self.0.run(work) }
    }
}

/// A point in a stream's work; `Event<Timed>` times the work between two.
pub struct Event<T = Untimed>(kernite_cuda::Event<T>);

impl Event {
    pub fn new() -> Result<Event> {
        with(Cuda::event).map(Event)
    }
}

impl Event<Timed> {
    pub fn timed() -> Result<Event<Timed>> {
        with(Cuda::timed_event).map(Event)
    }

    pub fn ms_since(&self, start: &Event<Timed>) -> Result<f32> {
        ck(self.0.duration_since(&start.0)).map(|d| d.as_secs_f32() * 1e3)
    }
}

impl<T> Event<T> {
    pub fn record(&self, s: &Stream) -> Result<()> {
        s.run(|| ck(self.0.record()))
    }

    pub fn sync(&self) -> Result<()> {
        ck(self.0.sync())
    }

    pub fn done(&self) -> bool {
        self.0.done().unwrap_or(false)
    }
}

pub struct Graph(kernite_cuda::Graph);

impl Graph {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        // SAFETY: the engine keeps the memory and the kernels that the graph reaches, and orders its work as a token's.
        s.run(|| ck(unsafe { self.0.launch() }))
    }
}

/// Device memory, in bytes: its own, or a view of memory that something else owns (a Region's).
pub struct DevBuf {
    pub ptr: CUdeviceptr,
    pub len: usize,
    /// the buffer that holds the memory, none for a view
    _own: Option<Box<dyn Any>>,
}

impl DevBuf {
    /// `len` bytes, zeroed on the null stream.
    pub fn new(len: usize) -> Result<DevBuf> {
        with(|c| c.alloc::<u8>(len)).map(DevBuf::owning)
    }

    /// `len` bytes at `ptr`, which the view does not free.
    pub fn view(ptr: CUdeviceptr, len: usize) -> DevBuf {
        DevBuf { ptr, len, _own: None }
    }

    pub fn zeroed(len: usize, s: &Stream) -> Result<DevBuf> {
        s.run(|| DevBuf::new(len))
    }

    pub fn from_slice<T: Plain + 'static>(data: &[T]) -> Result<DevBuf> {
        with(|c| c.upload(data)).map(DevBuf::owning)
    }

    fn owning<T: Plain + 'static>(b: Buffer<T>) -> DevBuf {
        DevBuf { ptr: b.ptr().addr(), len: b.len() * size_of::<T>(), _own: Some(Box::new(b)) }
    }

    pub fn upload<T: Plain>(&self, data: &[T]) -> Result<()> {
        self.upload_at(0, data)
    }

    pub fn upload_at<T: Plain>(&self, off: usize, data: &[T]) -> Result<()> {
        let n = size_of_val(data);
        assert!(off + n <= self.len, "upload of {n} bytes at {off} past {}", self.len);
        write(self.ptr + off as u64, data)
    }

    pub fn download<T: Plain + Default>(&self, n: usize) -> Result<Vec<T>> {
        self.download_at(0, n)
    }

    pub fn download_at<T: Plain + Default>(&self, off: usize, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        assert!(off + n * size_of::<T>() <= self.len);
        // SAFETY: the bytes are this buffer's, and the copy waits for the kernels launched before, as the engine's
        // reads expect.
        with(|c| unsafe { c.read_at(Ptr::new(self.ptr + off as u64), &mut v) })?;
        Ok(v)
    }

    pub fn zero(&self, s: &Stream) -> Result<()> {
        // SAFETY: the bytes are this buffer's, and the engine orders the zeros with the work that reaches them.
        s.run(|| with(|c| unsafe { c.zero_at(Ptr::<u8>::new(self.ptr), self.len) }))
    }

    pub fn at(&self, off: usize) -> CUdeviceptr {
        assert!(off <= self.len);
        self.ptr + off as u64
    }
}

/// Copies `data` to the GPU at `at`, after the kernels launched before.
fn write<T: Plain>(at: CUdeviceptr, data: &[T]) -> Result<()> {
    // SAFETY: the caller's bytes, which the engine orders with the work that reaches them.
    with(|c| unsafe { c.write_at(Ptr::new(at), data) })
}

/// Buffers at fixed addresses in one VmBuf that is mapped only at times: views handed out one after another, usable
/// while `on`. Prefill's buffers live in one, whose pages are the expert cache's while decode runs.
pub struct Region {
    vm: VmBuf,
    used: usize,
}

impl Region {
    /// Addresses for `len` bytes of views; no memory yet.
    pub fn reserve(len: usize, dev: CUdevice) -> Result<Region> {
        Ok(Region { vm: VmBuf::reserve(len, dev)?, used: 0 })
    }

    /// A view of `len` bytes after the last one, at a multiple of 256 bytes.
    pub fn take(&mut self, len: usize) -> DevBuf {
        let at = self.used.next_multiple_of(256);
        assert!(at + len <= self.vm.len, "region of {} bytes: {len} more at {at}", self.vm.len);
        self.used = at + len;
        DevBuf::view(self.vm.ptr + at as u64, len)
    }

    /// The memory that the views take when mapped: whole pages.
    pub fn bytes(&self) -> usize {
        self.vm.pages_for(self.used)
    }

    /// Forgets the views, to lay them out again; the region must have no memory.
    pub fn clear(&mut self) {
        assert_eq!(self.vm.mapped(), 0);
        self.used = 0;
    }

    /// Maps the views' pages (zeroed on `s`) or releases them. The caller makes sure no work in flight uses them.
    pub fn set(&mut self, on: bool, s: &Stream) -> Result<()> {
        self.vm.resize(if on { self.used } else { 0 }, s)
    }
}

/// Device memory at a fixed address range whose pages are backed on demand: the first `mapped()` bytes are usable.
/// Kernels and CUDA graphs keep the address while pages come and go, so memory can move between buffers. Pages from
/// `split()` on are page-locked host memory at the same addresses: kernels read and write them over PCIe.
pub struct VmBuf {
    pub ptr: CUdeviceptr,
    /// the reserved bytes, a whole number of pages
    pub len: usize,
    page: usize,
    buf: Buffer<u8>,
}

impl VmBuf {
    /// The page size: the driver's granularity (2 MiB on current GPUs).
    pub fn granularity(_dev: CUdevice) -> Result<usize> {
        with(Cuda::granule)
    }

    /// Whether pages can be host memory: a buffer of none puts its split at 0 where they can.
    pub fn host_pages_supported(_dev: CUdevice) -> bool {
        // SAFETY: the buffer has no pages to move.
        with(|c| c.reserve::<u8>(1).and_then(|mut b| unsafe { b.move_split(0) })).is_ok()
    }

    /// Reserves addresses for `len` bytes (rounded up to pages); no memory is mapped yet.
    pub fn reserve(len: usize, dev: CUdevice) -> Result<VmBuf> {
        let page = Self::granularity(dev)?;
        let len = len.max(1).div_ceil(page) * page;
        let buf = with(|c| c.reserve::<u8>(len))?;
        Ok(VmBuf { ptr: buf.ptr().addr(), len, page, buf })
    }

    /// The mapped bytes in host memory.
    pub fn host_bytes(&self) -> usize {
        self.mapped().saturating_sub(self.split())
    }

    /// The byte from which pages are host memory.
    pub fn split(&self) -> usize {
        self.buf.split()
    }

    /// Moves the split between device and host pages to byte `bytes` (rounded up to pages): each mapped page on the
    /// wrong side moves over with its contents, on `s`, one at a time with the split, which so stays true if one fails.
    /// Pages mapped later follow the split. The caller makes sure no work in flight uses the pages that move.
    pub fn move_split(&mut self, bytes: usize, s: &Stream) -> Result<()> {
        // SAFETY: the caller's, as above.
        s.run(|| ck(unsafe { self.buf.move_split(bytes) }))
    }

    /// The bytes that `bytes` of content take: whole pages.
    pub fn pages_for(&self, bytes: usize) -> usize {
        bytes.div_ceil(self.page) * self.page
    }

    pub fn mapped(&self) -> usize {
        self.buf.len()
    }

    /// Backs the first `bytes` (rounded up to pages) with memory, mapping or releasing pages at the end; new pages are
    /// zeroed on `s`. The caller makes sure no work in flight reads released pages.
    pub fn resize(&mut self, bytes: usize, s: &Stream) -> Result<()> {
        let want = self.pages_for(bytes).min(self.len);
        match want.cmp(&self.mapped()) {
            // SAFETY: the caller's, as above.
            std::cmp::Ordering::Less => ck(unsafe { self.buf.shrink(want) }),
            std::cmp::Ordering::Greater => s.run(|| ck(self.buf.grow(want))),
            std::cmp::Ordering::Equal => Ok(()),
        }
    }

    pub fn upload_at<T: Plain>(&self, off: usize, data: &[T]) -> Result<()> {
        let n = size_of_val(data);
        assert!(off + n <= self.mapped(), "upload of {n} bytes at {off} past {}", self.mapped());
        write(self.ptr + off as u64, data)
    }

    pub fn at(&self, off: usize) -> CUdeviceptr {
        assert!(off <= self.mapped());
        self.ptr + off as u64
    }
}

/// Copies `n` bytes from `from` to `to` on `s`: addresses of the GPU's memory, or of page-locked host memory, which the
/// copy tells apart.
pub fn copy(to: CUdeviceptr, from: CUdeviceptr, n: usize, s: &Stream) -> Result<()> {
    // SAFETY: the engine's addresses are of its buffers, and it orders the copy with the work that reaches them.
    s.run(|| with(|c| unsafe { c.copy_at(Ptr::<u8>::new(to), Ptr::new(from), n) }))
}

/// Page-locked host memory, which the GPU reaches at the host's address.
pub struct HostBuf {
    pub ptr: *mut u8,
    pub dev: CUdeviceptr,
    pub len: usize,
    _own: Unified<'static, u8>,
}

impl HostBuf {
    pub fn new(len: usize) -> Result<HostBuf> {
        let mut own = with(|c| c.pinned::<u8>(len))?;
        // SAFETY: no work reaches memory made now; from now on the host and the GPU reach it at `ptr`, as the engine
        // orders.
        let ptr = unsafe { own.host_now_mut() }.as_mut_ptr();
        Ok(HostBuf { ptr, dev: own.ptr().addr(), len, _own: own })
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len / size_of::<T>()) }
    }

    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice<T: Copy>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / size_of::<T>()) }
    }
}
