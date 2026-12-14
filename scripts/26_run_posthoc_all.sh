#!/usr/bin/env bash
# Post hoc runs for one served model. Start inside tmux, with the model already served (06_serve_model.sh).
# Usage: bash scripts/26_run_posthoc_all.sh CONF_BENCH OUT_DIR MODEL [PORT=8765] [WORKERS=8]
#   CONF_BENCH  the confirmatory benchmark directory (manifest sha256 04e49c74...); OUT_DIR under /srv/arbiter_root/
#   MODEL       served name: gpt-oss-120b | qwen3.8-27b
# Resumable: finished runs are skipped, so running it again continues.
set -uo pipefail
CONF="${1:?confirmatory bench dir}"; OUT="${2:?output dir}"; MODEL="${3:?served model name}"; PORT="${4:-8765}"; WORKERS="${5:-8}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$OUT" in /srv/arbiter_root/*) ;; *) echo "REFUSING: OUT must be under /srv/arbiter_root/"; exit 1;; esac
PY=/srv/arbiter_root/arbiter/envs/bio/bin/python
CLEAN="env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u CONDA_EXE -u CONDA_PYTHON_EXE -u PYTHONPATH -u LD_LIBRARY_PATH"
KEY=/srv/arbiter_root/arbiter/serve_key.txt; URL="http://127.0.0.1:$PORT/v1"
curl -s -H "Authorization: Bearer $(cat $KEY)" "$URL/models" | grep -q "\"$MODEL\"" || { echo "server on :$PORT does not serve '$MODEL'"; exit 1; }
GOT=$(sha256sum "$CONF/manifest.json" | cut -d' ' -f1)
[ "$GOT" = 04e49c74ae0090749f1181d95c02d55cb4ac00105ecc12c7e6e2cffa79b900a8 ] || { echo "REFUSING: manifest hash $GOT"; exit 1; }
mkdir -p "$OUT"
WITHIN="$OUT/bench_composition_within"
[ -f "$WITHIN/manifest.json" ] || $CLEAN $PY "$HERE/scripts/23_build_composition_within.py" "$CONF" "$WITHIN" || exit 1
FAM="donor_confounding modality_contradiction composition_shift direction_reversal dependent_replication clean clean_condition clean_replication clean_weak"
# 1. donor-aware guidance on the confirmatory tasks (label_permutation excluded: it carries no effect)
for SYS in B1g B3g; do
  echo "################ $SYS guidance  $(date '+%H:%M:%S')"
  $CLEAN $PY "$HERE/scripts/24_run_posthoc.py" --system $SYS --bench "$CONF" --out "$OUT/guidance" --model "$MODEL" \
     --base-url "$URL" --families $FAM --per-family 20 --seeds 1 2 3 --workers "$WORKERS" 2>&1 | tail -14 | cut -c1-200 || exit 1
done
# 2. composition_shift with the within-cell-type hypothesis, B1, B3 and B5
for SYS in B1 B3 B5; do
  echo "################ $SYS composition_within  $(date '+%H:%M:%S')"
  $CLEAN $PY "$HERE/scripts/24_run_posthoc.py" --system $SYS --bench "$WITHIN" --out "$OUT/within" --model "$MODEL" \
     --base-url "$URL" --per-family 20 --seeds 1 2 3 --workers "$WORKERS" 2>&1 | tail -14 | cut -c1-200 || exit 1
done
echo "ALL DONE $(date '+%H:%M:%S')"
