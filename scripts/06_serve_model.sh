#!/usr/bin/env bash
# Serve one candidate model on one GPU for the agent runs. Runs in the FOREGROUND: start it inside its own tmux session.
# Usage: bash 06_serve_model.sh <model_key> <gpu_index> [mem_fraction=0.8] [port=8765]
set -euo pipefail
NAME="${1:?model key: qwen3.8-27b | gpt-oss-120b | glm-4.7-flash}"; GPU="${2:?gpu index}"; FRAC="${3:-0.8}"; PORT="${4:-8765}"
source /srv/arbiter_root/arbiter/env.sh
export PATH="$ARBI_ROOT/envs/llm/bin:$PATH"
command -v ninja >/dev/null || { echo "ninja not on PATH"; exit 1; }
CFG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configs/serving.json"
KEYFILE="$ARBI_ROOT/serve_key.txt"
[ -f "$KEYFILE" ] || { head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEYFILE"; chmod 600 "$KEYFILE"; }
read -r MPATH SNAME EXTRA < <(python - "$CFG" "$NAME" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))[sys.argv[2]]
print(c["path"], c["served_name"], " ".join(c["extra"]) or "-")
PY
)
[ "$EXTRA" = "-" ] && EXTRA=""
echo "free memory on GPU $GPU:"; nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader
echo "serving $NAME (served name '$SNAME') on 127.0.0.1:$PORT, GPU $GPU, memory fraction $FRAC, extra flags: ${EXTRA:-none}"
echo "API key file: $KEYFILE   |   stop with Ctrl+C   |   an unauthenticated request must return 401"
# the key goes in the environment, not on the command line, where `ps` would show it to other users of this host
VLLM_API_KEY="$(cat "$KEYFILE")" CUDA_VISIBLE_DEVICES="$GPU" vllm serve "$MPATH" --served-model-name "$SNAME" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "$FRAC" --max-model-len 32768 --max-num-seqs 64 $EXTRA \
  2>&1 | tee -a "$ARBI_ROOT/logs/serve_${NAME}_$(date +%Y%m%d_%H%M%S).log"
