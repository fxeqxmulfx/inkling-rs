//! CPU kernels of the engine: the products of the routed experts that the GPU's cache does not hold. Each is a safe
//! kernel of kernite's: kernite proves at compile time that it reaches only inside the slices it is given, and the
//! kernel checks, each time it is called, that the CPU has AVX2, FMA and F16C, and panics where it has not.
//!
//! A matrix is laid out once, when it is loaded, in groups that the kernels read in order: [`nvfp4`] and [`mxfp8`] say
//! how. The activations of a product are put in the order of its layout first, which a matrix's rows share.

pub mod mxfp8;
pub mod nvfp4;
