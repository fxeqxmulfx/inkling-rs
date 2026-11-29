//! What the server needs of an engine: a sequence of tokens, the logits of the next, and ways back along the sequence.
//! The GPU's and the CPU's engine have it.

type Result<T> = std::result::Result<T, String>;

pub trait Model {
    /// The tokens of the sequence, those processed.
    fn tokens(&self) -> &[u32];
    /// The most tokens of a sequence.
    fn n_ctx(&self) -> usize;
    /// Processes `token`, at the end of the sequence; the logits of the next.
    fn decode(&mut self, token: u32) -> Result<Vec<f32>>;
    /// Feeds a prompt, from what of it the sequence has already; the logits after its last token and how many tokens were
    /// reused. `progress(processed, reused)` as the tokens come.
    fn feed_progress(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)>;
    /// Appends tokens to the sequence; the logits after the last. `progress(position)` as they come.
    fn extend(&mut self, toks: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>>;
    /// The end of the last prompt fed, to which `rollback` goes back.
    fn snapshot_pos(&self) -> Option<usize>;
    /// Goes back to the end of the last prompt; `upcoming` tokens will follow. Returns that position.
    fn rollback(&mut self, upcoming: usize) -> Result<usize>;
    /// Marks the current position, to come back to after a branch.
    fn checkpoint(&mut self) -> Result<()>;
    /// Goes back to the checkpoint, dropping the branch after it.
    fn back_to_checkpoint(&mut self) -> Result<()>;
    /// Starts a new sequence.
    fn reset(&mut self) -> Result<()>;
}

impl Model for crate::engine::Engine {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        crate::engine::Engine::decode(self, token)
    }
    fn feed_progress(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        crate::engine::Engine::feed_progress(self, prompt, progress)
    }
    fn extend(&mut self, toks: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        crate::engine::Engine::extend(self, toks, progress)
    }
    fn snapshot_pos(&self) -> Option<usize> {
        crate::engine::Engine::snapshot_pos(self)
    }
    fn rollback(&mut self, upcoming: usize) -> Result<usize> {
        crate::engine::Engine::rollback(self, upcoming)
    }
    fn checkpoint(&mut self) -> Result<()> {
        crate::engine::Engine::checkpoint(self)
    }
    fn back_to_checkpoint(&mut self) -> Result<()> {
        crate::engine::Engine::back_to_checkpoint(self)
    }
    fn reset(&mut self) -> Result<()> {
        crate::engine::Engine::reset(self)
    }
}

impl Model for crate::cpu_engine::CpuEngine {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        crate::cpu_engine::CpuEngine::decode(self, token)
    }
    fn feed_progress(&mut self, prompt: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<(Vec<f32>, usize)> {
        crate::cpu_engine::CpuEngine::feed_progress(self, prompt, progress)
    }
    fn extend(&mut self, toks: &[u32], progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>> {
        crate::cpu_engine::CpuEngine::extend(self, toks, progress)
    }
    fn snapshot_pos(&self) -> Option<usize> {
        crate::cpu_engine::CpuEngine::snapshot_pos(self)
    }
    fn rollback(&mut self, upcoming: usize) -> Result<usize> {
        crate::cpu_engine::CpuEngine::rollback(self, upcoming)
    }
    fn checkpoint(&mut self) -> Result<()> {
        crate::cpu_engine::CpuEngine::checkpoint(self)
    }
    fn back_to_checkpoint(&mut self) -> Result<()> {
        crate::cpu_engine::CpuEngine::back_to_checkpoint(self)
    }
    fn reset(&mut self) -> Result<()> {
        crate::cpu_engine::CpuEngine::reset(self);
        Ok(())
    }
}
