//! Inkling-2-Mini as its checkpoint has it: the configuration of the model, the tensors of its weights, its tokenizer,
//! and the sampling of a token from its logits. Nothing here runs the model.

pub mod checkpoint;
pub mod config;
pub mod reference;
pub mod sampler;
pub mod tokenizer;

pub use checkpoint::{Checkpoint, Dtype, Tensor};
pub use config::{Hp, Step};
pub use sampler::{Sampler, SamplingParams};
pub use tokenizer::Tokenizer;
