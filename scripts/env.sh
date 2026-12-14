# Source this file; it never edits ~/.bashrc and never runs `conda init`.
# Everything ARBITER writes (packages, caches, models, temp files) stays under ARBI_ROOT.
export ARBI_ROOT=/srv/arbiter_root/arbiter
export PATH="$ARBI_ROOT/miniforge3/bin:$PATH"
export CONDARC="$ARBI_ROOT/condarc"
export CONDA_PKGS_DIRS="$ARBI_ROOT/cache/conda_pkgs"
export PIP_CACHE_DIR="$ARBI_ROOT/cache/pip"
export HF_HOME="$ARBI_ROOT/cache/huggingface"
export TORCH_HOME="$ARBI_ROOT/cache/torch"
export XDG_CACHE_HOME="$ARBI_ROOT/cache/xdg"
export VLLM_CACHE_ROOT="$ARBI_ROOT/cache/vllm"
export TRITON_CACHE_DIR="$ARBI_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ARBI_ROOT/cache/inductor"
export TMPDIR="$ARBI_ROOT/tmp"
export PYTHONNOUSERSITE=1                      # ignore ~/.local packages from other work
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$ARBI_ROOT/cache" "$ARBI_ROOT/logs"
arbi_llm() { source "$ARBI_ROOT/miniforge3/bin/activate" "$ARBI_ROOT/envs/llm"; }
arbi_bio() { source "$ARBI_ROOT/miniforge3/bin/activate" "$ARBI_ROOT/envs/bio"; }
