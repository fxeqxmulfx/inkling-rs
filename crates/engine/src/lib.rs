//! The Inkling-2-Mini engine: a step of a token, or of a prompt's batch, as a graph of calls of safe kernels,
//! kernite-graph's, on a GPU and on the CPU's NUMA nodes.

mod draft;
mod engine;
mod experts;
mod pace;
mod shape;
mod step;
#[cfg(test)]
mod synthetic;
mod vision;
mod weights;

pub use engine::{Engine, Options};
pub use ik_model::decoder::{Decoder, Result};

/// The words of an error.
fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}
