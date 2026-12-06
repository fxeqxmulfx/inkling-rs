//! GPU kernels of the engine. Each is a safe kernel of kernite's: kernite proves at compile time that its threads reach
//! only the memory their launch lends them, and that no thread writes what another reaches; the launch checks what the
//! proof leaves to it before any thread runs.

pub mod dense;
