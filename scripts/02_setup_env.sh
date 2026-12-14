#!/usr/bin/env bash
# Creates the ARBITER sandbox under /srv/arbiter_root/arbiter. Touches nothing outside it.
# Two environments on purpose: vLLM pins its own torch, and the bioinformatics stack must not fight it.
#   envs/llm : vLLM only (served as a local HTTP process)
#   envs/bio : arbiter library, scanpy/anndata, OpenAI-compatible client, pytest
# Run inside tmux:  tmux new -s arbiter_setup   then   bash 02_setup_env.sh 2>&1 | tee -a logs/setup.log
set -euo pipefail
ROOT=/srv/arbiter_root/arbiter
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT"/{logs,cache,tmp,envs,code,data/discovery,data/validation,locks,runs,models}
cp "$HERE/env.sh" "$ROOT/env.sh"
source "$ROOT/env.sh"
echo "# private conda config for ARBITER only" > "$CONDARC"
echo "auto_activate_base: false" >> "$CONDARC"

if [ ! -x "$ROOT/miniforge3/bin/conda" ]; then
  echo ">> installing a private Miniforge (conda-forge only, no licence prompt, no ~/.bashrc edits)"
  curl -fsSL -o "$ROOT/tmp/miniforge.sh" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  bash "$ROOT/tmp/miniforge.sh" -b -p "$ROOT/miniforge3"
fi

mk() {  # name, python version
  [ -d "$ROOT/envs/$1" ] && { echo ">> env $1 exists, skipping create"; return; }
  conda create -y -p "$ROOT/envs/$1" --override-channels -c conda-forge "python=$2" pip
}
mk llm 3.11
mk bio 3.11

echo ">> installing vLLM into envs/llm (large download; pulls its own torch)"
"$ROOT/envs/llm/bin/python" -m pip install --upgrade pip
"$ROOT/envs/llm/bin/python" -m pip install vllm
"$ROOT/envs/llm/bin/python" -m pip freeze > "$ROOT/envs/llm.lock.txt"

echo ">> installing the analysis stack into envs/bio"
"$ROOT/envs/bio/bin/python" -m pip install --upgrade pip
"$ROOT/envs/bio/bin/python" -m pip install -r "$HERE/../requirements-bio.txt"
"$ROOT/envs/bio/bin/python" -m pip freeze > "$ROOT/envs/bio.lock.txt"

echo ">> installing the arbiter library (editable) and running its tests"
"$ROOT/envs/bio/bin/python" -m pip install -e "$HERE/.."
(cd "$HERE/.." && "$ROOT/envs/bio/bin/python" -m pytest -q)

echo ">> versions"
"$ROOT/envs/llm/bin/python" - <<'PY'
import vllm, torch
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda runtime", torch.version.cuda,
      "| gpus visible", torch.cuda.device_count())
PY
echo "SETUP COMPLETE"
