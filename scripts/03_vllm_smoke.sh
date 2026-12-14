#!/usr/bin/env bash
# Starts a SMALL model on ONE GPU, sends a request, measures speed, shuts down.
# Usage (inside tmux):  bash 03_vllm_smoke.sh <gpu_index> <mem_fraction> [port]
#   gpu_index    : 0 or 1 -- choose the one with more free memory in the 01 report
#   mem_fraction : fraction of THAT GPU's total memory vLLM may take, e.g. 0.25
#                  (must be below what is actually free, or other people's jobs can be hurt)
set -euo pipefail
GPU="${1:?gpu index}"; FRAC="${2:?memory fraction, e.g. 0.25}"; PORT="${3:-8765}"
source /srv/arbiter_root/arbiter/env.sh
export PATH="$ARBI_ROOT/envs/llm/bin:$PATH"       # vLLM/FlashInfer JIT needs ninja from this env
command -v ninja >/dev/null || { echo "ninja not found on PATH (expected in $ARBI_ROOT/envs/llm/bin). Run: $ARBI_ROOT/envs/llm/bin/python -m pip install ninja"; exit 1; }
echo "ninja: $(command -v ninja)"
MODEL="${SMOKE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
KEY="arbiter-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')"
LOG="$ARBI_ROOT/logs/vllm_smoke_$(date +%Y%m%d_%H%M%S).log"
PY="$ARBI_ROOT/envs/llm/bin/python"

echo "free memory on GPU $GPU before launch:"
nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv

# own session/process group, so the whole tree (including EngineCore workers) can be stopped together
VLLM_API_KEY="$KEY" CUDA_VISIBLE_DEVICES="$GPU" setsid "$ARBI_ROOT/envs/llm/bin/vllm" serve "$MODEL" \
  --served-model-name smoke --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "$FRAC" --max-model-len "${SMOKE_MAXLEN:-8192}" \
  --max-num-seqs "${SMOKE_MAXSEQS:-64}" ${SMOKE_EXTRA_ARGS:-} > "$LOG" 2>&1 &
PID=$!
cleanup() {
  kill -TERM -- -$PID 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $PID 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$PID 2>/dev/null || true
  echo "GPU $GPU memory after shutdown (should be back near 4 MiB):"
  nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader
}
trap cleanup EXIT

echo "waiting for the server (first run downloads the model and compiles kernels; up to 30 min for a large model)"
for i in $(seq 1 360); do
  if curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" | grep -q '"id"'; then READY=1; break; fi
  kill -0 $PID 2>/dev/null || { echo "SERVER DIED. Last log lines:"; tail -40 "$LOG"; exit 1; }
  sleep 5
done
[ "${READY:-0}" = 1 ] || { echo "TIMEOUT. Last log lines:"; tail -40 "$LOG"; exit 1; }
echo "server is up"

"$PY" - <<PY
import json, time, urllib.request
url = "http://127.0.0.1:$PORT/v1/chat/completions"
def call(max_tokens):
    body = json.dumps({"model": "smoke", "max_tokens": max_tokens, "temperature": 0,
        "messages": [{"role": "user", "content": "In two sentences, what is pseudo-replication in single-cell differential expression, and what is the usual fix?"}]}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": "Bearer $KEY"})
    return json.load(urllib.request.urlopen(req, timeout=600))
r = call(2000); m = r["choices"][0]["message"]
think = m.get("reasoning_content") or m.get("reasoning") or ""
c = (m.get("content") or "").replace("\n", " ")
print("ANSWER START:", c[:250])
print("ANSWER END  :", c[-450:])
print(f"REASONING: {len(think)} chars in a separate field" if think else "REASONING: none in a separate field")
print("FINISH   :", r["choices"][0]["finish_reason"], "| completion tokens:", r["usage"]["completion_tokens"])
import concurrent.futures as cf
t = time.time()
with cf.ThreadPoolExecutor(8) as ex: rs = list(ex.map(lambda _: call(512), range(8)))
dt = time.time() - t; tok = sum(x["usage"]["completion_tokens"] for x in rs)
print(f"8 concurrent requests: {tok} generated tokens in {dt:.1f}s = {tok/dt:.0f} tok/s aggregate")
PY
echo "GPU $GPU memory while serving:"; nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv
echo "SMOKE TEST PASSED -- server will now be shut down by the trap"
