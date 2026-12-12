#!/usr/bin/env bash
# Run the Inkling-2-Mini engine (OpenAI-compatible server) on the checkpoint as Thinking Machines publish it.
#
# Usage:  ./run-inkling-rs.sh [extra args...]   (an extra flag takes precedence over the default below)
# Env:    MODEL (~/models/thinkingmachines/Inkling-2-Mini: the safetensors checkpoint, tools/fetch-safetensors.sh)
#         CTX (131072)  PORT (8080)  HOST (127.0.0.1)
#         RESERVE (40960)  compaction reserve: compaction starts at CTX - RESERVE tokens (90112 by default)
#         GPU  the GPUs the kernels are built for: blackwell (sm_120 and sm_121) or ampere (sm_80 to sm_90, which
#              take Ampere's kernels); by the first GPU's compute capability where it is not set
#         MEM_MAX (28G)  the server's memory limit: it runs in a systemd scope of its own with this MemoryMax and no
#                        swap, so that running out of memory stops the server, not the terminal it was started from.
#                        The experts take 14.6 GiB, and where the GPU's memory does not hold the caches of K and V of
#                        CTX, the NUMA nodes hold them, 32 KiB a position: 4 GiB of 131072. MEM_MAX= runs it without a
#                        limit.
# Defaults: sampling as the checkpoint's generation_config.json (temperature 1.0, no other sampler), not llama-server's.
# Endpoints: /v1/chat/completions (stream, reasoning_content, tools), /v1/completions, /v1/models, /props, /health;
#            the chat UI in a browser at http://HOST:PORT/
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${MODEL:-$HOME/models/thinkingmachines/Inkling-2-Mini}"
BIN=target/release/inkling-server
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "no checkpoint at $MODEL; download it (20.2 GB), or set MODEL=dir:" >&2
  echo "  tools/fetch-safetensors.sh" >&2
  exit 1
fi
if [[ -z ${GPU:-} ]]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)
  case "${cap%%.*}" in
    12) GPU=blackwell ;;
    8 | 9) GPU=ampere ;;
    *)
      echo "no GPU the engine is built for (compute capability '${cap:-none}'): Ampere or later; set GPU= to choose" >&2
      exit 1
      ;;
  esac
fi
# rebuild if the sources changed (a no-op otherwise); CPU features are detected at run time
cargo build --release -q -p ik-server --bin inkling-server --no-default-features --features "$GPU"
# the browser UI: llama.cpp's chat app in ./ui (tools/fetch-ui.sh downloads it); API only without it
UI_ARGS=()
if [[ -f ui/index.html ]]; then UI_ARGS=(--ui "$PWD/ui"); fi
# systemd-oomd stops the whole cgroup under memory pressure: with the server in its own, a terminal's other programs
# survive it
CAP=()
MEM_MAX="${MEM_MAX-28G}"
if [[ -n $MEM_MAX ]]; then
  if systemd-run --user --scope --quiet true 2>/dev/null; then
    CAP=(systemd-run --user --scope --quiet -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 --)
  else
    echo "no systemd user manager: running without the $MEM_MAX memory limit" >&2
  fi
fi
CTX="${CTX:-131072}"
RESERVE="${RESERVE:-40960}"
echo "context $CTX, compaction at $((CTX - RESERVE)) tokens" >&2
# the server takes a flag's first occurrence: the extra args come first
exec "${CAP[@]}" "$BIN" "$MODEL" "$@" --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" --ctx "$CTX" "${UI_ARGS[@]}" \
  --compact-reserve "$RESERVE" --temp 1.0 --top-k 0 --top-p 1.0 --min-p 0
