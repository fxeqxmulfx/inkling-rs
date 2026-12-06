//! The Inkling-2-Mini engine: a decode step as a graph of calls of safe kernels, kernite-graph's, on a GPU and on the
//! CPU's NUMA nodes.

mod engine;
mod experts;
mod shape;
mod step;
#[cfg(test)]
mod synthetic;
mod weights;

pub use engine::{Engine, Options};

/// What the engine's calls give: an error's words.
pub type Result<T> = std::result::Result<T, String>;

/// The words of an error.
fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}
