//! GPU kernels of the engine. Each is a safe kernel of kernite's: kernite proves at compile time that its threads reach
//! only the memory their launch lends them, and that no thread writes what another reaches; the launch checks what the
//! proof leaves to it before any thread runs.
//!
//! The crate is built for Ampere, `sm_86`, by the feature `ampere`, or for the family of `sm_120` by `blackwell`, the
//! default: the kernels of a decode step, which wait for memory, are the same for both, and those of the tensor cores
//! are each GPU's own.

#[cfg(all(feature = "ampere", feature = "blackwell"))]
compile_error!("ik-gpu is built for one set of GPUs: the feature `ampere` or `blackwell`, not both");
#[cfg(not(any(feature = "ampere", feature = "blackwell")))]
compile_error!("ik-gpu is built for one set of GPUs: the feature `ampere` or `blackwell`");

pub mod attention;
pub mod dense;
pub mod experts;
pub mod prefill;
pub mod vector;
