//! The shape of the model that the kernels are written for: Inkling-2-Mini's heads, gates and experts, of which a
//! checkpoint must have the same.

use ik_model::config::Hp;

/// Values of a head.
pub const HEAD: usize = 128;
/// Query heads, kv heads, and the query heads of a kv head.
pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const GROUP: usize = HEADS / KV_HEADS;
/// Floats of a K or V row.
pub const KV: usize = KV_HEADS * HEAD;
/// Floats of a head's relative state.
pub const REL: usize = 16;
/// Gates of a controller of the loop.
pub const GATES: usize = 64;
/// The experts of a layer, and those a token has.
pub const EXPERTS: usize = 128;
pub const USED: usize = 8;
/// Keys of a chunk of the attention's partials.
pub const CHUNK: usize = 128;
/// Rows of a warp of a dense product, which the matrices' row counts are rounded up to.
pub const WARP_ROWS: usize = 32;
/// Rows of a block of the GPU's experts: 4 warps of 8.
pub const EXPERT_ROWS: usize = 32;
/// The most states that a mix takes.
pub const STATES: usize = 6;
/// The context that the GPU keeps room for the caches of before it gives the nodes rows of its vocabulary head: a
/// small GPU gives some speed for it.
pub const KEPT_CTX: usize = 8192;

/// The most tokens of a branch that a checkpoint comes back from: the caches of a sliding window have as many rows
/// past the window, so that the branch leaves the window's rows of the checkpoint as they are.
pub const T_MAX: usize = ik_model::decoder::BRANCH;
/// The most tokens of a step of tokens each alone, whose sums are each those of a step of it alone, bit for bit: a
/// draft's tokens, which the model checks at once.
pub const ALONE: usize = 8;

/// Where the attention's output has dimension `d` of head `h`, as `flash` and `reduce` write it: the heads of a query
/// head's place in its kv head, `h % 3`, by 1024 floats, then the 16 dimensions of each run of 16 of each kv head, so
/// that each kernel writes runs of 16 floats.
pub fn att_col(h: usize, d: usize) -> usize {
    1024 * (h % GROUP) + 128 * (d / 16) + 16 * (h / GROUP) + d % 16
}

/// Whether `hp` is of the shape the kernels are written for; an error says what is not.
pub fn check(hp: &Hp) -> Result<(), String> {
    let fixed = [
        ("head_dim", hp.head_dim, HEAD),
        ("num_attention_heads", hp.n_head, HEADS),
        ("num_key_value_heads", hp.n_head_kv, KV_HEADS),
        ("relative states", hp.n_rel, REL),
        ("gate rank", hp.gate_rank, GATES),
        ("experts", hp.n_expert, EXPERTS),
        ("experts of a token", hp.n_used, USED),
        ("inputs of a short convolution", hp.n_conv, 4),
    ];
    for (what, has, kernels) in fixed {
        if has != kernels {
            return Err(format!("the model has {has} {what}; the kernels are written for {kernels}"));
        }
    }
    let multiples = [
        ("hidden size", hp.n_embd, EXPERT_ROWS),
        ("experts' intermediate size", hp.n_ff_exp, 64),
        ("padded vocabulary", hp.n_vocab_padded, WARP_ROWS),
    ];
    for (what, has, of) in multiples {
        if !has.is_multiple_of(of) {
            return Err(format!("the model's {what}, {has}, is no multiple of {of}"));
        }
    }
    Ok(())
}
