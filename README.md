# inkling-rs

An inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) that runs the
checkpoint as Thinking Machines publish it, from its original weights, on one NVIDIA GPU and the CPU beside it. Written
from scratch in Rust with no `unsafe` code: every crate forbids it. The GPU kernels and the CPU's AVX2 kernels are safe
kernels of [kernite](https://github.com/fxeqxmulfx/kernite), which proves at compile time that the threads of each
reach only the memory its launch lends it and that none writes what another reaches; the launch checks what the proof
leaves to it. A step of the model is one graph of kernite-graph: calls at the GPU and at each NUMA node of the CPU. It
serves an OpenAI-compatible API and llama.cpp's chat UI.

The model is a mixture of experts (128 experts, 8 per token) whose middle layers run three times per token; its
checkpoint is 19 GB, more than most GPUs hold. The GPU keeps the dense weights, the caches of K and V, and as many
experts as the rest of its memory holds; the CPU runs the others. On this PC, an RTX 5070 Ti of 16 GB on PCIe 3 x16
and two Xeon E5-2680 v4 (two NUMA nodes of 14 cores), it reads a prompt of 8K tokens at 5621 tokens a second, and of
32K at 5167; it decodes at 118 t/s, and with its drafter, Rust code at 213 to 247 and English prose at 166 to 172
(below).

## Requirements

- Linux on x86-64 with AVX2, FMA and F16C: each CPU kernel checks them where it is called.
- An NVIDIA GPU, Ampere (`sm_86`) or Blackwell (`sm_120`), and its driver. The engine is built for one of the two, which
  differ in the experts' FP4: Blackwell's kernels decode it by the instruction for it, Ampere's by arithmetic, and the
  driver runs Ampere's on Ada and Hopper too. The kernels are PTX built with the crate, ISA 7.0 at most for Ampere and
  8.8 for Blackwell's family (`sm_120f`): no CUDA toolkit is needed. The GPU holds the dense weights, 0.1 GiB, beside
  the driver's 0.2, and, as far as they leave room for the caches of K and V of 8192 tokens, the attention's
  projections, 1.2 GiB, and the vocabulary head's 0.9: the nodes hold what it does not. 2 GB at least, of any context:
  past the sequence whose caches of full attention the GPU's memory holds, the nodes hold them (below). Its other
  memory is the caches of K and V, which a longer sequence takes more of, and the experts'.
- RAM for the experts: the NUMA nodes hold all of them, 14.6 GiB, each node a part of each expert in its own memory;
  and where the GPU's memory does not hold the caches of K and V of `--ctx`, 32 KiB of each position: 4 GiB of
  131072.
- Rust through rustup: `rust-toolchain.toml` pins 1.100.0, which kernite needs.
- kernite 0.10.1, from crates.io, which cargo fetches with the other dependencies.
- The checkpoint [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): the
  safetensors weights (BF16 and F32 dense tensors, ModelOpt NVFP4 experts in layers 0-19, MXFP8 experts in 20-23),
  `config.json`, `tokenizer.json` and `chat_template.jinja`. The engine reads the tensors as the files store them;
  nothing is converted at load.

## Run

```sh
tools/fetch-safetensors.sh  # the checkpoint, into ~/models/thinkingmachines/Inkling-2-Mini (resumes, checks hashes)
tools/fetch-ui.sh           # llama.cpp's chat UI, into ./ui (optional)
./run-inkling-rs.sh         # builds, then serves on http://127.0.0.1:8080
```

Open http://127.0.0.1:8080 to chat. `run-inkling-rs.sh` reads `MODEL` (the checkpoint's directory), `CTX` (131072),
`PORT`, `HOST`, `RESERVE` (40960: compaction starts at `CTX - RESERVE`, 90112 tokens), `GPU` (`blackwell`, or
`ampere`: the GPUs the build is for, by the GPU's compute capability where it is not set) and `MEM_MAX` (28G). It
samples as the checkpoint's `generation_config.json` says (temperature 1.0, no other sampler), not with the server's
llama-server defaults. The server runs in a systemd scope of its own, with that memory limit and no swap. If memory runs
out, the server stops, not the terminal it was started from (systemd-oomd stops a whole cgroup). `MEM_MAX=` turns the
limit off. The script passes its arguments on to the server, ahead of its own defaults (the first occurrence of a flag
counts): `./run-inkling-rs.sh --tools` turns on the chat UI's tools (below), `--top-k 40` overrides its sampling.

The server's engine flags: `--ctx N` the longest sequence (16384), or the longest whose caches the GPU's memory holds
where that is shorter; `--nodes N` the NUMA nodes it takes, 1, 2, 4 or 8 (the machine's); `--batch N` the most tokens of
a prompt a step takes at once, a multiple of 16 (by the GPU's free memory: 512 from 3 GiB, else 256); `--long N` the
most of a prompt of more than 4 batches, with memory the cache of experts gives back until it ends (`--batch`'s where
that is given, else 2048 from 12 GiB, 4096 from 3 GiB, a batch's under that); `--reserve MiB` the GPU's memory that the
caches leave free (a 32nd of it, 64 to 512); `--slots N` the most experts of a layer the cache holds; `--draft N` the
guesses the drafter makes each cycle, under 8, of which a cycle checks those it is sure of (0, none: below).

## API

`/v1/chat/completions` (streaming, `reasoning_content`, tool calls), `/v1/completions`, `/v1/models`, `/health`, and the
llama-server endpoints the chat UI reads (`/props`, `/tools`, and the resumable streams below).

- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`, `max`.
  `chat_template_kwargs.enable_thinking: false` is `none`.
- Images, in a user's or a tool's message: a content part of type `image_url` or `input_image` whose URL is a data URL
  of base64, or of type `image` whose `source` is base64, of a PNG, JPEG, GIF or WebP. The server fetches no URL. A
  picture is a token for each cell of 40 by 40 pixels, 10609 cells at most (103 squared), past which it is scaled down;
  a picture sent again has the same tokens, so that a chat's next turn reuses the sequence.
- As in llama-server, no `max_tokens` (or 0, -1) generates until the context is full.
- Sampling: a request's `temperature`, `top_k` (0 = all), `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`,
  `frequency_penalty`, `repeat_last_n`, `seed`; otherwise the server's, set by `--temp`, `--top-k`, `--top-p`,
  `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n` (llama-server's
  defaults: 1.0, 40, 0.95, 0.05, 1.0, 0, 0, 64). The checkpoint's `generation_config.json` sets temperature 1.0 and no
  other sampler. A token's weight is its share of the most likely's, `e^((l - m) / temperature)`; a token below
  `min_p`, or below `e^-30`, where all the vocabulary's together are less than `2^-24` of the most likely's, has none.
  Of a temperature and no top-k, top-p or penalties, the GPU draws the token, and gives the host the token alone.
- The server ends a thinking block (it writes the tokens that close it, then the model answers) at
  `thinking_budget_tokens`, when a finite `max_tokens` has a quarter (at most 1024) left for the answer, or on
  `POST /v1/chat/completions/control {"action": "reasoning_end", "id": <completion id>}`.
- Compaction, after [Pi](https://docs.pi.dev/latest/compaction), inside an answer: when the thinking comes within
  `reserve_tokens` (16384, or an eighth of a smaller `--ctx`) of the context size, the model writes a summary of its
  reasoning on the cache it has (task, constraints, established facts, approaches tried, current approach, next steps,
  code), and the sequence is rebuilt as the prompt, the summary and the last `keep_recent_tokens` (20000) of the
  thinking, cut at a line start; it takes at most half the context before the reserve. The reply stays one message: the
  summary and a marker `[context compacted: ...]` go to `reasoning_content`, and stream chunks carry
  `compaction: {stage, done, total}` while it runs (`summary`, then `rebuild`). At most `max_compactions` (8) per
  answer; then, or when a summary cannot fit, the thinking is closed at the reserve (a chunk with stage `closed`) and
  the model answers.
- In a tool-using turn the compaction covers the whole turn, everything after the last user message: the model's
  earlier messages of the turn with their thinking, its tool calls and their results, and the thinking under way. The
  sequence is rebuilt as the prompt up to the turn, then one model message whose thinking is the summary and the
  turn's last `keep_recent_tokens` kept verbatim (tool calls and results in it as they were); a later compaction of
  the turn updates that summary. When a request's prompt and the reserve do not fit and the overflow is in its current
  turn, the prompt is fed up to the threshold (cut at a line end or between messages), the turn compacted the same
  way, and the rest fed after it, as often as it takes (stages `summary` and `rebuild` too, before the reply's text).
- Replies the server ended (stop or tool calls) are kept as the token sequence the cache holds, by a hash of the
  messages they stand for: the request's and the reply as a client sends it back (tool-call ids, content and
  arguments; the thinking, which may hold summaries, does not count). When the next request is that history plus
  new messages (tool results, or the user's next message), its prompt is the kept sequence and the new messages
  rendered after it: the cache is reused to the token (the model's own tokenization, which a new rendering of its text
  need not give), and a compacted turn stays compacted. The latest 16 are kept. A history that matches none (other ids,
  an edited message, a restarted server) is rendered as it is.
- Tool-call ids are unique (`call_<completion>_<n>`); a tool result's name is its nearest call with that id. Tool-call
  arguments come back as they were written: JSON objects as their text, arguments that do not parse verbatim (a
  malformed call the model wrote renders back as it was, instead of failing the request).
- Compaction between turns: when a chat's prompt and the reserve do not fit, its older messages are serialized
  (`[User]: ...`, `[Assistant]: ...`, tool calls and results, without the thinking), summarized in a separate
  generation (in chunks, each updating the summary, when they are longer than the context), and replaced by one system
  message; the last messages up to `keep_recent_tokens` stay, never split from a tool call. Summaries are kept by a hash
  of the messages they cover, so the next turn of the same chat reuses the summary and the KV cache.
- Compaction settings: request field `compaction`: `false`, or `{enabled, reserve_tokens, keep_recent_tokens,
  max_compactions, summary_tokens}`; server flags `--compact-reserve N`, `--compact-keep N`, `--compact-max N`,
  `--no-compact`. `POST /v1/chat/completions/control {"action": "compact", "id": ...}` compacts the thinking now (also
  with automatic compaction off). `timings` leave compaction out of the decode time and report `compactions` and
  `compact_ms`. Summaries are asked for in a system message (`IK_COMPACT_ROLE=user`: a user message).
- Progress notes, as chat apps show while a model thinks: `reasoning_summary`: `only` (also `auto`, `concise`,
  `detailed`, as in OpenAI's API) sends notes in place of the raw thinking, `inline` between it, `off` (the default;
  server flag `--reasoning-summary`). Every `reasoning_summary_interval` (1024; `--summary-every`) tokens of thinking,
  the first after a quarter of it, the model writes a bold title and one or two sentences on what it is doing, on a
  branch of the cache that is dropped after (its own context keeps the raw thinking); about 2.4 s each. Stream chunks
  carry each note in `delta.reasoning_summary` too, and `timings` report `notes` and `notes_ms`.
- `timings_per_token` puts `timings` on every chunk of a stream; `return_progress` adds `prompt_progress`.
- Streams send an SSE comment (`: keepalive`) after a second without data (thinking hidden behind notes, a compaction):
  the chat UI takes 3 s of silence, when its tab comes back, for a lost connection.
- Resumable streams, as llama-server's: a streaming request with an `X-Conversation-Id` header (the chat UI sends one)
  runs on when its connection drops or the page reloads. `GET /v1/stream?conv_id=ID&from=N` sends its bytes from byte N
  and follows, `DELETE /v1/stream?conv_id=ID` stops it (the UI's Stop button), `POST /v1/streams/lookup
  {"conversation_ids": [...]}` lists them; a new request in the same conversation stops the one before. Without the
  header, a client that leaves stops its request at the next token, or during the prompt at the end of the step it is in
  (the cache keeps the part fed, for the next request).
- The KV cache is reused when a prompt extends the previous one. When a chat UI sends the history again, the cache is
  rolled back to the end of the last prompt.
- `--tools` gives the chat UI's model the server tools it knows: `read_file`, `write_file`, `edit_file`,
  `file_glob_search`, `grep_search`, `exec_shell_command` and `get_info`, and `run_python` if `python3` is on the PATH
  (`GET /tools` lists them, `POST /tools {"tool", "params"}` runs one; without `--tools` both answer 403, which the UI
  reads as "off"). They act as the user the server runs as, and the UI asks before each call unless told to always
  allow it. A relative path, and a program's working directory, is the conversation's working directory (the UI's
  `x-tool-cwd`). `POST /tools` answers only connections from this machine whose `Host` is
  `localhost` or a loopback address on the server's port, and whose `Origin`, if they send one, is the server's own
  page: another site's page can't use the tools, nor one whose DNS name was rebound to 127.0.0.1. Other users of the
  same machine can, so use `--tools` on a machine that is yours alone. The searches walk nearest first, skip hidden
  directories, `node_modules` and build caches (a `CACHEDIR.TAG` inside, as in cargo's `target`) unless the search
  starts in one, and stop after 500k entries or 10 s. A command (`bash -c`) or a Python program (`python3 -c`) gets an
  empty stdin and a session of its own; its output, stdout and stderr together, streams to the UI as it comes, its
  first and last 32 KiB. It is killed with what it started after its `timeout` (120 s unless the call says, an hour at
  most), or when the client goes away. It runs inside the server's memory limit (`MEM_MAX`, which the model mostly
  fills), and goes first when that runs out (`oom_score_adj` 1000): a program that needs more is killed, not the
  server.

## Design

- Crates: `ik-model` (the configuration, the checkpoint read by plain reads, the tokenizer, the sampler, and the
  model's forward pass in plain Rust, the reference the kernels are checked against), `ik-gpu` (the GPU kernels of the
  model's own shape: attention, mixes, controllers, experts, the drafter), `ik-cpu` (the CPU kernels of the experts),
  `ik-engine` (the engine) and `ik-server`. The dense products, the rms norms and the vocabulary head's most likely
  token are kernite-dense's kernels.
- Images: the vision tower, 23 layers of width 1024 over a picture's patches of 20 by 20 pixels, then a product of each
  cell's 4 patches to a row of the text model's width, which stands in for an image pad token's embedding, as it is.
  The GPU runs it between steps, its rows at once (in runs of 2048 through the products): the products are
  kernite-dense's `gemm`, and the attention, of q, k and v in f16, `mma` of tiles of 16 queries by 16 keys. The host
  holds the tower's weights, page-locked, which it reads at the first picture (1.8 s), and the GPU two layers' at a
  time, the one it works and the next, which it copies over the bus beside the work, so that the cache of experts keeps
  its memory, or gives back what a big picture needs. On this PC a picture of 1024 by 768 pixels, 520 cells, takes 71
  ms, where it took 140 with each layer's weights copied before its work, and its prompt of 548 tokens 0.35 s more.
- A step is one graph of kernite-graph's calls: the GPU's kernels and copies, on its null stream, and a call at each
  NUMA node, a kernite-cpu grid of the node's cores, for its part of the experts that the GPU's cache does not hold.
  Each call waits for the calls before it that write what it reads or read what it writes, and for no other. A step is
  of one token, a decode step, or of a prompt's batch, which the attention, the dense products and the experts take at
  once; the graph is written once for a number of tokens and run for each step of that many.
- The weights stay as the checkpoint stores them: BF16 dense matrices, F32 where it has F32, NVFP4 experts (E2M1 pairs,
  an E4M3 scale per 16 values and a factor per expert) and MXFP8 experts (E4M3 values, a UE8M0 scale per 32).
  Activations are f32; the engine adds no quantization but these, of a prompt's experts on the GPU: on Blackwell, their
  inputs, as two terms of NVFP4, each value to about 8 bits; and their activations, kept as f16, which the SITU's caps
  hold under 100 in magnitude, and their outputs, as BF16.
- Decode: the dense products of a matrix of 256 rows or more run on the tensor cores, `mma` of BF16 by tiles of 16 rows
  and 8 tokens: each f32 input is three BF16 terms, the nearest and the nearest of what each leaves, whose sum it is,
  and a token is a column of the tiles, whose products are the same whatever the other columns are, so that each token's
  sums are the same, bit for bit, of any count of tokens. They read the rows once for 8 tokens: on this PC, of 8608 rows
  of 2304, 8 tokens take 50 us where the GEMVs below took 95, and one 52.7 in the engine where they took 50.4. The
  router's and the controllers', of 128 and 64 rows, which would leave the tensor cores too few blocks, are GEMVs whose
  threads each sum a part of a row and scatter it to the row's other threads, so each writes its own outputs: of 128
  rows of 2304, 2.3 us where the tensor cores take 3.9. The router runs on the GPU; the experts it picks that the GPU's
  cache holds run there, by a table of each layer's slots, and the routing is copied to page-locked memory, from which
  the nodes run the others. The GPU sums the nodes' parts with its own. Of tokens each alone, the blocks of each token's
  expert of a block of rows run one after another, so that of an expert that tokens share, the first reads the rows from
  memory and the others from L2: of a cycle of 8 tokens, the NVFP4 experts take 98 us a layer where they took 150. Their
  attention is one launch of the softmax partials of all their keys, a block of 8 warps of 16 keys each for a chunk of
  128 keys of a token's window, those before the ring's end and those after it apart, and one of their merges: on this
  PC, of a cycle of 8 tokens, it takes 2.0 ms where a launch of each token's took 6.4, and of 2 tokens 1.0 ms where 1.3;
  of a step of one token, its partials take 539 us where they took 587.
- The vocabulary head of a step that wants only each token's most likely, as greedy decoding and the drafter's greedy
  cycles do: where the GPU holds all of the head and room beside it, the engine keeps a sketch of each row, its values
  as whole numbers of 6 bits times a scale of the row's, and a bound of how far the sketch's product of any input is
  from the row's, of the norms of what the sketch leaves of the row and of the row. A step bounds each row's logit by
  the sketch and the input as two parts of whole numbers of 8 bits, whose products the tensor cores' `mma` of 8-bit
  integers sums exactly, a tile of 16 rows by 8 tokens, and the head's product then reads only the tiles of 16 rows
  whose upper bound, capped, is not below the greatest lower bound, capped: of 12564, some 14 a token of Rust code and
  50 of English prose. Each token's most likely is the whole head's. On this PC, the sketch's 347 MB take 419 us a step
  of 1 to 8 tokens, where `dp4a`'s sums took 415 of 1 token and 879 of 8; plain steps decode at 116.3 t/s, where with a
  sketch of 8 bits they did at 114.3 and with the whole head at 108.5. A drafter's cycle that draws its tokens reads
  the whole head: one block a token finds the greatest logit, sums the weights of each thread's tokens, and the thread
  whose run of the sums holds the number drawn walks its tokens to the one that holds it. A step that draws one token
  screens the head as one of the most likely does: it draws the row of the greatest key, its logit capped over the
  temperature plus Gumbel noise, which draws each token with its chance. A tile's greatest noise is drawn first, and
  its rows' below it, so that a tile whose bound plus its greatest noise is below a key that a row surely reaches holds
  no token drawn. On this PC, at temperature 1.0, plain steps decode Rust code at 119.5 t/s, as greedy ones do, where
  with the whole head they did at 110.9 and with the host's draw of the logits copied to it at 103.9; and English
  prose at 117, where they did at 110.3.
- Drafting: with `--draft N`, the checkpoint's DSpark drafter (`mtp.safetensors`: 3 layers over the stream at 4 of the
  model's visits, and a recurrent head) runs on the GPU beside the model, by kernels of its own, its weights BF16 and
  the keys and values of its context f16. A greedy decoding's cycle is one step of the token after the sequence and of
  the drafter's guesses after it that it is sure of, each alone, which gives each the logits that a step of it alone
  gives, bit for bit: the sequence keeps the guesses up to the first that is not the most likely after the one before,
  and the most likely after the last it keeps, so the tokens are greedy decoding's. Of its N guesses, the step checks
  the first ones while the product of their probabilities by the drafter's softmax is 0.9 at least, one at least: the
  sequence keeps 95% of the guesses it is 0.95 sure of, and fewer than 40% of those under 0.6, where each token more of
  a step takes some 4.4 ms. The graph keeps a page of calls of each count of tokens, so that a step of another count
  than the last writes none. The short convolutions' rings keep their states after each token of such a step, so that
  the sequence goes back to the tokens kept, whose rows of the caches of K and V the next steps write over; the drafter
  commits the step's taps of those, and guesses after the next, in the same graph. Its head takes the rows of the 32768
  tokens the model writes the most, the 6th of the vocabulary (`crates/engine/src/guessed.bits`). The engine times its
  cycles and its steps of a token, and pauses the cycles while their tokens come slower, twice as long each time. On
  this PC, past 2000 tokens of a prompt, it decodes Rust code with `--draft 7` at 213 to 247 tokens a second, of 3.3 to
  4.2 tokens a cycle, and English prose at 166 to 172, of 2.2 to 2.3 tokens a cycle, where plain steps decode it at 120.
  A cycle of no guess takes 14.6 ms where a plain step takes 10: the drafter's layers, and its heads of its N guesses,
  0.2 ms each; and its 700 MB take 160 experts from the cache. A sampled decoding's cycle, of a draw on the GPU, is
  speculative sampling of a drafter that guesses one token: the draw after each token takes the guess after it with its
  chance, and of a guess it does not take, another token with its chance of the others, so that each token is drawn with
  its chance. Its tokens differ from run to run, of a seed too: a cycle draws as many numbers as it has tokens, which
  the engine's pacing of its cycles by their times sets. At temperature 1.0 with `--draft 7`, of three runs, Rust code
  decodes at 143 to 164 t/s, of 2.0 to 2.4 tokens a cycle, and English prose at 170 and 171 of two, of 2.4, where plain
  steps decode 109.
- Prefill: the dense products are a BF16 GEMM on the tensor cores, attention runs on them by tiles of 16 queries in f16,
  and the cache's experts on them too, by items of 32 pairs of a token and an expert of one slot: on Blackwell, NVFP4's
  in FP4 with the block scales, the inputs as two terms of NVFP4, the second of what the first leaves, each term times
  the expert's codes; on Ampere, in f16. The nodes take the others grouped by expert, 4, 2 or 1 tokens at once. A
  product whose blocks fill the GPU stages 128 rows and 128 tokens in shared memory, kernite-dense's `gemm_shared`: on
  this PC, of a step of 2048 tokens, the queries' product takes 739 us where `gemm` took 955. A batch's controller makes
  its sums of the gates, of its forget and gain rows, on the tensor cores itself, in 72 us where a product of them and
  the controller took 122. On Blackwell, the experts' block stages two steps of its operands in shared memory, 24 KB, so
  that an SM holds three blocks: a full visit's gate and up of 2048 tokens takes 948 us where four stages took 1037.
  Their activations and outputs, of 2 bytes each, give the cache of experts 141 MB more at 2048 tokens a step.
- Streaming: where the GPU's cache cannot hold every expert, the GPU streams those of a batch that the nodes would
  take longer for: the experts with the most tokens, as many as make the longer of the two parts shortest, by the
  bytes of an expert over the speed of a copy measured at load, and a node's time for a group of tokens, which the
  nodes measure as they run. It copies them 4 at a time, 2 on a GPU of less than 3 GiB free, from the nodes' memory,
  which the engine page-locks once as it loads, at the link's full speed (12.5 GB/s on PCIe 3 x16, of 6 to 9 from
  memory that is not), puts each node's layout back as the checkpoint's in slots of its own, and runs them as the
  cache's, while the nodes run the rest. The copies run beside the kernels, by kernite-cuda's copies beside, into two
  stages in turn: a batch's first two rounds while the GPU runs its cache's experts, and each round after while it
  runs the round before. The nodes' memory is page-locked once before it is written, as the system would otherwise
  move pages that it holds for movable memory off their node as it locks them. On this PC's RTX 5070 Ti, held to 1800
  MiB free, a 2K prompt reads at 268 t/s, and a 4K one at 266 with a batch of 256; with all its memory, in steps of
  512, an 8K one at 3143, and a 16K one at 3049.
- Long prompts: a prompt of more than 4 batches takes steps of more tokens, by `--long`, with memory that the cache of
  experts gives back, each layer's least used experts, and the sliding windows' rings made again for them, each window's
  positions copied to the rows they go to; as the prompt ends, the cache takes back as many, the most used first, read
  from the checkpoint as swaps are, and swaps as many more as the steps of a batch would have. A prompt of more than 4
  such steps, where the GPU holds all of the vocabulary head and streams experts, lends the cache the head's memory too:
  the nodes hold the head as well, work out the last step's logits, and the GPU copies its head back from them beside
  that step (16K prompts 4.0% faster, 32K 6.0%). A larger step gives each expert more tokens, and does the work that
  does not grow with them fewer times. On this PC's RTX 5070 Ti, a 4K prompt reads at 5298 t/s (3001 in steps of 512),
  an 8K one at 5621 (3143), a 16K one at 5617 (3049) and a 32K one at 5167 (2868), and the tokens after decode about as
  fast; held to 7000 MiB free, an 8K one at 2470 (902), and to 3500 MiB, at 575 (575).
- Long decodings: past 256 tokens decoded after a prompt, the steps take 16 tokens at most, and the cache takes the
  memory of the batch's, read as the long prompt's end reads them, or where the GPU streams experts copied from the
  nodes beside the steps as swaps are, until a prompt of more tokens takes it back. On this PC, the cache holds some 90
  experts more, the GPU's 98.6% of the routing's experts where it held 97.9% with the drafter; giving the memory and
  reading the experts, and writing the graph's pages again, took some 100 ms, of which the reads, 74 ms, are now
  copies beside the steps: of 1024 tokens decoded with `--draft 7`, English prose decodes at 170.6 t/s where it did at
  169.5, and plain steps at 101.4 where they did at 100.7, and now at 192.1 and 120.3.
- The CPU's experts: each NUMA node holds, in its own memory, a range of each expert's pairs of gate and up rows, whole
  groups of 64, and the down columns of the same pairs, in a layout of groups of 64 values that its AVX2 kernels decode
  exactly: 32 bytes of NVFP4 codes and 4 of scales, or 64 bytes of MXFP8 codes and 2 of scales. A node computes its
  pairs of every expert of a token that the GPU does not, so the nodes' work is even, and their parts add up. Of a
  token, a node's threads take 8 pairs of an expert at a time, and each reads its own copy of the token's input and
  of the activations: loads of lines that another core wrote last were cleared from the cores again and again, and
  took the step up to 7 times as long, by where the lines lay. A node computes one NVFP4 expert in 68 us, two of a
  cycle's tokens in 148, and one MXFP8 expert in 105. A thread that waits for the next launch, or for the GPU, keeps
  the CPU's vector multiply units on, which the CPU turns off after some hundreds of microseconds of none.
- The caches of K and V, f16: of each sliding window, its 1024 rows and the 256 of a branch or a step's tokens past
  them, the more, the windows' all in one buffer of K and one of V, as the driver takes the GPU's memory in 2 MiB
  granules; of each slot of full attention, the sequence's rows in a multiple of 1024, which grow with it.
- The attention's projections and the vocabulary head: where the GPU's memory has no room for them beside the caches
  of K and V of 8192 tokens (or of a shorter `--ctx`), the GPU holds the projections of the layers a token visits the
  most first (the loop's three times, the others once), of each its output projection before its q, k and v, of more
  bytes a passage to the nodes, and then the head's first rows. Each node holds the other layers' projections and a
  part of the head's other rows, which its AVX2 kernel multiplies by the inputs that the GPU norms, the attention's
  output, or the output normed, in page-locked memory: of a token each node its rows, of a batch its tokens. The GPU
  takes their products back.
- The GPU's cache of experts holds the checkpoint's bytes of each expert, in slots of each layer, of the GPU's free
  memory past `--reserve`, counted in the driver's granules: each slot in turn to the layer whose next expert the
  routing chooses the most, of either format, as a slot spares the nodes reading its expert's bytes at each use and
  the GPU reads them instead, both in time of its bytes; a layer that a token visits three times counts each visit.
  Before the routing has chosen any, the uses are those of Inkling-2's routing of text of many kinds, the sources of
  the drafter's guessed tokens (`crates/engine/src/uses.bin`), and each layer takes its most used experts first; after,
  those that the first node counts. Where each layer took as many bytes, of 1024 tokens of Rust code stepped 4 at a
  time, each alone, the steps run 4.6% faster, 8 at a time 7.0%, English prose 4 at a time 2.6%, and single tokens
  0.9%; with 7000 MiB free, as of an 8 GB GPU, single tokens 3.1% and 4 at a time 10%, of 794 experts in the cache
  where it held 752. The context is at most the sequence whose caches of K and V that memory holds with no expert in
  it: the cache gives slots back as a sequence grows, of the layers whose experts are the least used first, and takes
  them again when a shorter one starts. The first node counts
  how often the routing chooses each expert, and every 32 tokens the engine puts the most used experts the cache does
  not hold in the slots of the least used it holds: where the first were used half again as often, up to 4 a layer.
  The counts are halved every 4096 tokens. Where the GPU streams experts, it copies them from the nodes beside the
  steps, 4 of a layer at a time, and puts each in its slot between two steps once it is there, where the host read them
  from the checkpoint between two steps and the GPU waited: 80 ms after a prompt, which put 81 experts in the cache,
  and 12 to 24 ms after each 32 tokens of the next 100.
- The caches of K and V hold f16, as the reference code keeps them in BF16: the f32 values the kernels compute,
  rounded once. A position's row comes before the rows of the positions before it, so a token's keys are one run of
  rows. A sliding window's caches are rings of its 1024 positions and of a batch's or a branch's, 256 at least. A
  full-attention slot's caches have the rows of the sequence, in granules of 1024 rows (2 MiB): they start with a
  batch's, and as the sequence passes them they are made anew a quarter bigger at least, the rows in use copied over,
  and the cache of experts gives back its least used slots for the memory. A new prompt that needs less than half the
  rows makes them smaller again, and the cache takes the experts back, from the checkpoint. A short chat runs with all
  of the GPU's memory for experts, whatever `--ctx` is.
- A sequence longer than the GPU's memory holds the caches of full attention of, 131072 tokens on a GPU of 2 GB: each of
  those caches is a ring of the window of a token's last positions, with room for a batch after them, and the NUMA nodes
  hold every position, in blocks of 1024 dealt to them in turn, in page-locked memory of each node's own, which the GPU
  writes each new row to (the kernel `keep`). Of a block, each kv head's keys are a run, so that a node's AVX2 kernels
  read them at 47 GB/s in a decode, of the 67 that a node's memory gives. A token's queries go to the nodes, whose cores
  give the softmax partials of the positions before its window, which the GPU merges with its ring's; a batch's stay on
  the GPU, which copies each node's blocks to it, 4 at a time, and the kernel `far` keeps the softmax of the positions
  before each query's window, which `flash` merges. A sequence that goes back to a position whose window its ring has
  moved past brings the window back from the nodes.
- At the end of a prompt the engine saves the rings of the short convolutions and the sliding windows' rows, in
  page-locked memory, so that a chat UI's history sent again goes back to it with no prefill; and at a checkpoint the
  rings, for a branch of up to 256 tokens that is dropped after (the progress notes of the API).
- Serving follows mini-SGLang: HTTP front end, chat template and tokenizer, a scheduler thread that owns the engine, an
  incremental detokenizer and a reply parser (thinking, text, tool calls), SSE.

## Tests

`cargo test` runs the CPU's tests, and with a GPU the engine's: a checkpoint of the engine's shape made from a seed,
whose logits the engine gives as the reference does, decoded and prefilled, with its experts on the GPU, on the nodes
and on both, as its caches of full attention grow and shrink, and as the nodes hold the positions past their rings;
and of a drafter of its shape, whose cycles decode greedy decoding's tokens, and whose guesses on the GPU are the
reference's; and of a vision tower of its shape, whose rows the GPU's tower gives to 1% of the reference's, and whose
pictures in a prompt give the reference's logits.

`ik-bench <checkpoint dir> [n_gen] [--text FILE] [--depth N] [--ctx N] [--batch N] [--long N] [--slots N] [--nodes N]
[--outputs N] [--qkv N] [--head N] [--ring N] [--draft N]` prefills a chat's question, or the first `--depth` tokens of
a text, and decodes; it says the speed, the share of the routing's experts that the GPU's cache held, every 32 tokens,
and the drafter's cycles.
`--ring N` makes each cache of full attention N rows at most, past which the nodes hold the positions, as on a smaller
GPU. `tools/ab.sh` runs it on variants of the environment, interleaved.
`tools/agentic-check.py [--url U] [--until 90000]` drives one long tool-using turn against a running server and checks
that it compacts without closing the thinking, that each call after the first reuses 95% of its prompt from the cache,
and that a malformed tool call in the history is accepted.

## Limits

One sequence at a time: requests are served in order. Images come as base64, not URLs. The longest sequence is fixed
at start (`--ctx`).

## License

MIT. The chat UI that `tools/fetch-ui.sh` downloads is llama.cpp's (MIT). The model is Apache-2.0.
