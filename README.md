# inkling-rs

An inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) that runs the
checkpoint as Thinking Machines publish it, from its original weights, on one laptop: RTX 3070 Ti Laptop (8 GB) +
i7-12700H + 64 GB DDR4-3200. Written from scratch in Rust on [kernite](https://github.com/fxeqxmulfx/kernite): the
GPU kernels and the CPU's AVX2 kernels are written in it, the GPU is driven by kernite-cuda, and the CPU threads are
a grid of kernite-cpu. It serves an OpenAI-compatible API and llama.cpp's chat UI.

The model is a mixture of experts (128 experts, 8 per token) whose middle layers run three times per token; its
checkpoint is 19 GB, so it does not fit in 8 GB of VRAM. The speeds below were measured before the engine moved to the
original checkpoint and are to be measured again.

## Requirements

- Linux on x86-64 with AVX2, FMA and F16C.
- An NVIDIA GPU with 8 GB and a driver for CUDA 12 (tested: sm_86, driver 550). The kernels are PTX for sm_70 and
  later, built with the crate; no CUDA toolkit is needed.
- RAM for the experts. Their copy takes 14.6 GiB, and the whole engine runs within a 20 GB memory limit (tested on
  30 GB). `IK_MAP_EXPERTS=1` needs less: it leaves the experts in the page cache, but the CPU experts run slower.
- Rust through rustup: `rust-toolchain.toml` pins 1.100.0, which kernite needs.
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
`PORT`, `HOST`, `IK_THREADS` (the CPU expert threads: a count, or a list of CPUs to pin) and `MEM_MAX` (20G). The
server runs in a systemd scope of its own, with that memory limit and no swap. If memory runs out, the server stops,
not the terminal it was started from (systemd-oomd stops a whole cgroup). `MEM_MAX=` turns the limit off. The
script passes its arguments on to the server: `./run-inkling-rs.sh --tools` turns on the chat UI's tools (below).

## API

`/v1/chat/completions` (streaming, `reasoning_content`, tool calls), `/v1/completions`, `/v1/models`, `/health`, and the
llama-server endpoints the chat UI reads (`/props`, `/tools`, and the resumable streams below).

- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`, `max`.
  `chat_template_kwargs.enable_thinking: false` is `none`.
- As in llama-server, no `max_tokens` (or 0, -1) generates until the context is full.
- Sampling: a request's `temperature`, `top_k` (0 = all), `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`,
  `frequency_penalty`, `repeat_last_n`, `seed`; otherwise the server's, set by `--temp`, `--top-k`, `--top-p`, `--min-p`,
  `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--repeat-last-n` (llama-server's defaults: 1.0,
  40, 0.95, 0.05, 1.0, 0, 0, 64). The checkpoint's `generation_config.json` sets temperature 1.0 and no other sampler.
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
  messages that are not the user's (tool results), its prompt is the kept sequence and the new messages rendered after
  it: the cache is reused to the token (the model's own tokenization, which a new rendering of its text need not
  give), and a compacted turn stays compacted. The latest 16 are kept. A history that matches none (other ids, an
  edited message, a restarted server) is rendered as it is.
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
  header, a client that leaves stops its request at the next token.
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

- Attention, router and output head stay on the GPU. The 3072 routed experts live in host RAM, on huge pages.
  - They are copied at load from the checkpoint as it stores them, and the file's pages are dropped from the page
    cache as they are copied.
  - The GPU and CPU kernels read the stored formats:
    - ModelOpt NVFP4: E2M1 pairs (element 2j in the low nibble of byte j), an E4M3 scale per 16, and a factor per
      expert (`weight_amax` over the denominator).
    - MXFP8: E4M3 values with a UE8M0 scale per 32.
  - A VRAM cache holds the hot experts, with LFU admission.
    - It has a bank of slots per format; the MXFP8 bank takes `IK_MX_SHARE` (0.15) of the VRAM.
    - It is keyed by physical layer, so the three loop passes share it.
    - A slot holds an expert's codes, then its scales, copied as they are.
  - Uploads copy between tokens. The copy is never page-locked: on a Ryzen 5 5600H laptop, locking its 15 GB stalled
    the kernel in reclaim for minutes, until systemd-oomd killed the terminal.
- The dense weights stay as the checkpoint stores them: BF16, and F32 for the residual-mix queries and the router
  bias. The GEMVs read BF16. The embedding stays in the mapped file; a token's row is converted on the host.
- Decode is one CUDA graph per token. At each MoE layer the GPU posts the routing to the CPU through pinned memory
  (`router_dispatch`), computes the cached experts while the CPU threads compute the misses (AVX2, in f32), and waits
  on a flag (`moe_wait`). No host round trip per layer.
- The CPU threads take work from shared counters with no barrier; each gate/up chunk also applies the activation to
  its block, which the down projection reads.
- Prefill runs ubatches of up to 1024 tokens. The dense matrices run as a tiled BF16 GEMM and attention by tiles of 16
  tokens and 32 keys, on the GPU, and so do the pairs of the cached experts: a cached expert with at least 12 of the
  ubatch's tokens runs them in one kernel by tiles of 128 rows and 32 tokens, each weight decoded once a tile, and the
  others a pair at a time. The other experts are grouped by expert, each read once per ubatch for all its tokens.
  The CPU threads take most of them; an expert stream takes those with the most tokens, as many as it can upload in
  the time the CPU takes for the rest. The host copies each to a small page-locked slot, the copy stream uploads it
  from there to a staging slot in VRAM, and the GPU runs its pairs by the same tiles and adds their outputs to its
  tokens' rows in VRAM; only the CPU's outputs cross PCIe back to the GPU. On an RTX 3050 Laptop one NVFP4 expert's
  gate_up and down take 381 us on 64 tokens (2.7 TFLOPS) and 1128 us on 256 (3.6), against 748 and 3001 us a pair at
  a time; an MXFP8 expert's 399 and 1226 us, against 861 and 3443. 8 experts on 12 tokens each take 1145 us by tiles
  and 1177 us a pair at a time (NVFP4), 1172 and 1392 us (MXFP8). `IK_PF_STREAM=0` turns the stream off.
- Activations stay f32; the engine adds no quantization. The KV caches hold K and V in f16, as the reference code keeps
  them in BF16: the f32 values the kernels compute, rounded once (2048 bytes each per position and layer pass). The
  sliding-window passes' caches are rings of 2048 positions (the window and a ubatch). Perplexity over the first 2048
  tokens of `/usr/share/common-licenses/GPL-3` is 1.5174, against 1.5265 with the int8 and int4 caches of before; but
  a new order of f32 sums alone moves it 0.3% on this text, so it does not tell the two apart. The kernels are checked
  against f64 instead (`ik-wcheck`).
- Decode attention splits the keys into chunks, a block per (kv head, chunk): 64 keys in the sliding-window passes,
  256 in the full ones. Scores are f32 FMAs against K converted from f16 (exactly); in the V pass a warp takes every
  4th key and a lane 4 dimensions, with 8 rows in flight. On an RTX 3050 Laptop (192 GB/s) attention over 1024 keys
  takes 36 us per layer pass, over 8192 keys 210 us (160 GB/s).
- The GPU expert kernels decode E2M1 exactly, two values at a time into an f16 pair by shifts and masks, and multiply
  in f32. In decode a warp reads 128 contiguous bytes of each of 4 rows and a thread keeps 4 rows; x is staged in
  shared memory, padded so that the 8 lanes of a row read different banks, and each chunk's codes load while the one
  before is summed. On an RTX 3050 Laptop the gate_up, activation and down of 8 NVFP4 experts take 218 us (165 GB/s).
- Kernels follow Marlin where it applies at these batch sizes: 16-byte loads and one pass over each weight byte. Here
  they read the weights in the checkpoint's own layouts.
- Serving follows mini-SGLang: HTTP front end, chat template and tokenizer, a scheduler thread that owns the engine, an
  incremental detokenizer and a reply parser (thinking, text, tool calls), SSE.

## Context

The model has 8 full-attention layer passes per token; the other 40 use a sliding window of 1024 tokens. The full
passes' KV cache takes 32 KiB per token (f16 K and V). It has addresses for all of `--ctx` from the start but memory
only for the tokens in use, mapped in 2 MiB pages (CUDA virtual memory) as the context grows: the expert cache gets the
rest, so a short chat runs with the whole budget whatever `--ctx` is, and each 1024 tokens of context take about 7
slots back. A new chat that is shorter than the last gives the pages back to the expert cache. Prefill's buffers (a
ubatch's activations, the expert stream's staging slots) are mapped the same way, only while prefill runs: decode
gets their pages as expert slots (49 more on an RTX 3050 Laptop), which fill at its first token. They are laid out for
each prompt, for the least power of two from 32 tokens that holds it in one ubatch, up to 1024: a short chat message
maps 52 MiB, a 1024-token ubatch 482 MiB. The KV rows in VRAM leave room for the 1024-token layout, or for 512 or 256
tokens where the whole `--ctx` would not fit beside it, so the longest context stays as long. At 8k of context
1024-token ubatches prefill about 1.5 times as fast as 256-token ones.

Decode slows as the context fills, from fewer expert slots and from attention over more keys. The table was measured
with the int4 caches of before, when full attention took about 0.22 ms per token for each 8k tokens; the f16 caches
take 3.6 times the bytes, and with them a context fills the VRAM 3.6 times sooner:

| Context in use | Expert slots | Decode | Prefill |
|---|---|---|---|
| 1k | 1267 | 51 t/s | |
| 16k | 1238 | 44 t/s | 94 t/s |
| 32k | 1203 | 38 t/s | 113 t/s |
| 98k | 1079 | 40 t/s | 82 t/s |

Measured with `ik-ctx` on one long text (code and the model's reasoning), 512 tokens decoded at each depth, prefill
the average up to it; the hit rate changes with the text, and runs vary 10-20% with load and heat. The server takes
`--ctx` up to what the VRAM holds (by the cache size, about 180k tokens with no expert cache left).

## Tools

| Binary | What it does |
|---|---|
| `ik-bench <model> [n_gen]` | decode speed and expert cache hit rate; `IK_PROF=1` adds the GPU time of each kernel kind, `IK_PREFILL=1` prefills the prompt |
| `ik-ctx <model> <text> <n_ctx> [n_gen] [max depth]` | prefill and decode speed as the context grows |
| `ik-ppl <model> <text> [n]` | perplexity |
| `ik-pfcheck <model> <text> [n]` | prefill against decode |
| `ik-rollback <model> [repeats]` | KV cache rollback against a fresh prefill |
| `ik-branch <model> [tokens]` | a branch taken at a checkpoint and dropped, against no branch |
| `ik-kbench`, `ik-kcmp` | GPU kernel timings; new kernels against the ones they replace |
| `ik-cpubench <model>` | CPU expert kernels on real rows, one token and batched |
| `ik-wcheck <model>` | the GPU kernels that read the checkpoint's weights, on its real tensors, against f64 references on the CPU |
| `ik-attnmass <model> <text> <n>` | how much of the context full attention needs at depth n |

`tools/agentic-check.py [--url U] [--until 90000]` drives one long tool-using turn against a running server and
checks that it compacts without closing the thinking, that each call after the first reuses 95% of its prompt from the
cache, and that a malformed tool call in the history is accepted.

`IK_FAKE_CPU=1` skips the CPU experts and so measures the GPU path alone; `IK_NO_GRAPH=1` (`ik-bench`) launches each
kernel instead of one CUDA graph per token.

## Limits

One sequence at a time: requests are served in order. No image input. The context size is fixed at start.

## License

MIT. The chat UI that `tools/fetch-ui.sh` downloads is llama.cpp's (MIT). The model is Apache-2.0.
