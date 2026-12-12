//! The Inkling-2-Mini server, after mini-SGLang: an HTTP front end of the OpenAI API, which renders and tokenizes the
//! requests, a scheduler that owns a [`Decoder`](ik_model::Decoder) and runs them, and the chat's parser and
//! compaction; and the tools that the chat UI's model may call.

pub mod chat;
pub mod compact;
pub mod server;
pub mod tools;
