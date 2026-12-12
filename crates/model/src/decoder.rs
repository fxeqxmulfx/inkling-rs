//! What a server needs of an engine: a sequence of tokens that each token fed joins, which gives the logits of the
//! token after, and goes back to the end of the last prompt, or to a checkpoint.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::Sampler;

/// What an engine's calls give: an error of any kind, which says its words, as `?` makes it of any error.
pub type Result<T> = std::result::Result<T, Error>;

/// An error of an engine's calls.
pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The tokens of a branch that a decoder comes back from to its checkpoint, at most: the server's progress notes'. A
/// decoder keeps as many rows past each sliding window, which a small GPU has little room for.
pub const BRANCH: usize = 256;

/// The error of a feed that stopped as its flag was set, as [`Decoder::cancel_on`] says: the sequence keeps what was
/// fed, for the next prompt.
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// A model's sequence of tokens.
pub trait Decoder {
    /// The tokens of the sequence.
    fn tokens(&self) -> &[u32];

    /// The most tokens of a sequence.
    fn n_ctx(&self) -> usize;

    /// The logits after `token`, which joins the sequence.
    fn decode(&mut self, token: u32) -> Result<Vec<f32>>;

    /// The token after `token`, which joins the sequence, as `sampler` samples it of the logits that
    /// [`decode`](Decoder::decode) gives. An engine that has the logits elsewhere than the host finds the most likely
    /// there, or makes the sampler's [`draw`](Sampler::draw), and gives the host the token alone.
    fn decode_sampled(&mut self, token: u32, sampler: &mut Sampler) -> Result<u32> {
        let logits = self.decode(token)?;
        Ok(sampler.sample(&logits, self.tokens(), &[]))
    }

    /// Feeds `prompt`, from what of it the sequence has: the logits after its last token, and how many of its tokens
    /// the sequence had. `progress(fed, reused)` as the tokens come, `fed` the sequence's tokens. The end of the prompt
    /// is what [`rollback`](Decoder::rollback) goes back to.
    fn feed(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)>;

    /// Appends `tokens` to the sequence: the logits after the last, none where there are none. `progress(fed)` as
    /// they come.
    fn extend(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>>;

    /// The end of the last prompt fed, which [`rollback`](Decoder::rollback) goes back to, while the sequence has it.
    fn snapshot_pos(&self) -> Option<usize>;

    /// Goes back to the end of the last prompt, before `upcoming` tokens: that position.
    fn rollback(&mut self, upcoming: usize) -> Result<usize>;

    /// Marks the end of the sequence, to come back to after a branch.
    fn checkpoint(&mut self) -> Result<()>;

    /// Goes back to the checkpoint, dropping the branch after it, of [`BRANCH`] tokens at most.
    fn back_to_checkpoint(&mut self) -> Result<()>;

    /// Starts a new sequence.
    fn reset(&mut self) -> Result<()>;

    /// The ids that stand in for an image pad token of the picture whose file is `bytes`, a PNG, JPEG, GIF or WebP:
    /// one for each of its cells, past the vocabulary's, each fed as a token is. A picture that the decoder holds
    /// already has the ids it had, so that a prompt that has it again reuses the sequence. A decoder of a model that
    /// sees no pictures refuses.
    fn picture(&mut self, bytes: &[u8]) -> Result<Range<u32>> {
        let _ = bytes;
        Err("this model takes no pictures".into())
    }

    /// From now on, a [`feed`](Decoder::feed) or an [`extend`](Decoder::extend) stops after the step in which `cancel`
    /// is set, with [`Cancelled`]: the sequence keeps the tokens fed, which a prompt that goes on from them reuses. A
    /// decoder that cannot stop between its steps feeds all.
    fn cancel_on(&mut self, cancel: Option<Arc<AtomicBool>>) {
        let _ = cancel;
    }
}

/// What of a prompt a sequence of `tokens` has, whose last prompt ended at `saved`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reuse {
    /// All its tokens: the prompt goes on from them.
    All,
    /// Those up to the end of the last prompt, which the sequence goes back to.
    Saved(usize),
    /// None: the sequence starts again.
    None,
}

impl Reuse {
    /// What of `prompt` a sequence of `tokens` has, whose last prompt ended at `saved`: it feeds one token at least.
    pub fn of(tokens: &[u32], saved: Option<usize>, prompt: &[u32]) -> Reuse {
        if prompt.len() > tokens.len() && prompt.starts_with(tokens) {
            Reuse::All
        } else if let Some(p) = saved.filter(|&p| p < prompt.len() && p <= tokens.len() && prompt[..p] == tokens[..p]) {
            Reuse::Saved(p)
        } else {
            Reuse::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_reuses_the_sequence_or_the_last_prompt() {
        assert_eq!(Reuse::of(&[1, 2], Some(2), &[1, 2, 3]), Reuse::All);
        // The answer after the last prompt is not this prompt's.
        assert_eq!(Reuse::of(&[1, 2, 7, 8], Some(2), &[1, 2, 3]), Reuse::Saved(2));
        // A prompt that the sequence has all of feeds its last token again.
        assert_eq!(Reuse::of(&[1, 2, 3], Some(3), &[1, 2, 3]), Reuse::None);
        assert_eq!(Reuse::of(&[1, 2, 3], Some(2), &[1, 2, 3]), Reuse::Saved(2));
        assert_eq!(Reuse::of(&[1, 2, 7], Some(2), &[1, 5, 3]), Reuse::None);
        assert_eq!(Reuse::of(&[], None, &[4]), Reuse::All);
    }
}
