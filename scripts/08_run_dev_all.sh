#!/usr/bin/env bash
# Run every system on the development benchmark, one after another. Resumable: finished runs are skipped, so if the
# tmux session or the server drops you can start this again and it continues.
# Usage (inside tmux, model server already up):  bash scripts/08_run_dev_all.sh <bench_dir> <out_dir> [model=gpt-oss-120b] [workers=8]
set -uo pipefail
BENCH="${1:?bench dir}"; OUT="${2:?output dir}"; MODEL="${3:-gpt-oss-120b}"; WORKERS="${4:-8}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$OUT" in /srv/arbiter_root/*) ;; *) echo "REFUSING: output dir must be an absolute path under /srv/arbiter_root/ (got '$OUT'). Use full paths, not shell variables."; exit 1;; esac
[ -f "$BENCH/manifest.json" ] || { echo "REFUSING: no manifest.json in benchmark dir '$BENCH'"; exit 1; }
mkdir -p "$OUT/runs" || { echo "REFUSING: cannot create '$OUT/runs'"; exit 1; }
PY=/srv/arbiter_root/arbiter/envs/bio/bin/python
CLEAN="env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u CONDA_EXE -u CONDA_PYTHON_EXE -u PYTHONPATH -u LD_LIBRARY_PATH"
KEY=/srv/arbiter_root/arbiter/serve_key.txt
curl -s -H "Authorization: Bearer $(cat $KEY)" http://127.0.0.1:8765/v1/models | grep -q "\"$MODEL\"" || { echo "model server not answering with '$MODEL' on :8765"; exit 1; }
SYSTEMS="${SYSTEMS:-B1 B3 B5 B5a B5c}"          # e.g.  SYSTEMS="B1 B3 B5" bash scripts/08_run_dev_all.sh ...
for SYS in $SYSTEMS; do
  echo; echo "################ $SYS  $(date '+%H:%M:%S')"
  if ! $CLEAN $PY "$HERE/scripts/05_run_b1.py" --system $SYS --bench "$BENCH" --out "$OUT" --model "$MODEL" \
         --per-family 20 --seeds 1 2 3 --workers "$WORKERS" 2>&1 | tail -16 | cut -c1-220; then
    echo "!! $SYS FAILED -- stopping. Fix the error above, then run the same command again (finished runs are kept)."; exit 1
  fi
  D="$OUT/runs/$MODEL"; [ "$SYS" = B1 ] || D="${D}__$SYS"
  echo "   -> $(ls "$D" 2>/dev/null | grep -c '\.json$') run files in $D"
done
echo; echo "ALL DONE $(date '+%H:%M:%S'). Results are in $OUT/runs/"
