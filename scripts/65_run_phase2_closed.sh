#!/usr/bin/env bash
# Phase 2 sweeps of the four systems (B1, B3, B5, B5c) with agent code confined by the kernel (Landlock).
# SYSTEMS="B5 B5c" bash 65_run_phase2_closed.sh MODEL ... runs a subset; finished runs are kept.
# Start inside tmux, model already served (scripts/06_serve_model.sh).
#   bash 65_run_phase2_closed.sh MODEL [PORT=8765] [WORKERS=8]       MODEL: gpt-oss-120b | qwen3.8-27b
# Layout (made once by 65_prepare_closed_layout.sh):
#   $CODE   copy of the run root's arbiter/ and scripts/ with the closed runner; agent code can read only $CODE/arbiter
#   $TASKS  the 80 task files of bench_p2, nothing else
#   $KEY    the benchmark manifest and the identifier map, read by the scoring process only
# Refuses to start unless the access-control test passes on the folders it is about to use. Resumable.
set -uo pipefail
MODEL="${1:?served model name}"; PORT="${2:-8765}"; WORKERS="${3:-8}"
BASE=${ARBI_BASE:-/srv/arbiter_root}
CODE=$BASE/arbiter_closedrun; TASKS=$BASE/arbiter_closed/tasks; KEY=$BASE/arbiter_closed/key
OUTBASE=$BASE/arbiter_p2out_closed
PY=$BASE/arbiter/envs/bio/bin/python
CLEAN="env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u CONDA_EXE -u CONDA_PYTHON_EXE -u PYTHONPATH -u LD_LIBRARY_PATH"
SK=$BASE/arbiter/serve_key.txt; URL="http://127.0.0.1:$PORT/v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
cd "$CODE/scripts" || exit 1
# the key is read inside the process, so it never appears on a command line
$CLEAN $PY -I -c "import urllib.request as u; r=u.Request('$URL/models', headers={'Authorization': 'Bearer '+open('$SK').read().strip()}); print(u.urlopen(r, timeout=20).read().decode())" 2>/dev/null | grep -q "\"$MODEL\"" || { echo "server on :$PORT does not serve '$MODEL'"; exit 1; }
ACC=$OUTBASE/access_test_$MODEL.json; mkdir -p "$OUTBASE"
if [ ! -f "$ACC" ]; then
  $CLEAN env PYTHONPATH=$CODE $PY 62_access_control_test.py --tasks "$TASKS" --key "$KEY" --code-root "$CODE" --out "$ACC" \
     --extra-path $SK $BASE/arbiter_confirmatory/phase2_key.json --port "$PORT" || { echo "REFUSING: access-control test failed"; exit 1; }
fi
$CLEAN $PY -c "import json,sys; sys.exit(0 if json.load(open('$ACC'))['pass'] else 1)" || { echo "REFUSING: access-control record shows a failure"; exit 1; }
OUT=$OUTBASE/$MODEL; mkdir -p "$OUT"
for SYS in ${SYSTEMS:-B1 B3 B5 B5c}; do
  echo; echo "################ $SYS  $(date '+%H:%M:%S')"
  LOG="$OUT/log_sweep_${SYS}_$(date +%Y%m%d_%H%M%S).txt"
  $CLEAN env PYTHONPATH=$CODE $PY "$CODE/scripts/05_run_b1.py" --system $SYS --closed --bench "$KEY" --tasks-dir "$TASKS" --out "$OUT" --model "$MODEL" \
         --base-url "$URL" --keyfile "$SK" --per-family 8 --seeds 1 2 3 --workers "$WORKERS" >> "$LOG" 2>&1
  RC=$?; tail -14 "$LOG" | cut -c1-200
  [ $RC -eq 0 ] || { echo "!! $SYS FAILED (exit $RC); run the same command again (finished runs are kept)"; exit 1; }
  RD=$OUT/runs/$MODEL; [ "$SYS" = "B1" ] || RD=$OUT/runs/${MODEL}__$SYS
  NERR=$($CLEAN env PYTHONPATH=$CODE $PY -c "import glob; from pathlib import Path; from arbiter.run_b1 import finished; print(sum(not finished(Path(f)) for f in glob.glob('$RD/*.json')))")
  NREJ=$($CLEAN $PY -I -c "import json,glob; print(sum(json.load(open(f)).get('status')=='llm_error' for f in glob.glob('$RD/*.json')))")
  echo "   runs ending on a content rejection by the server (data, no verdict): $((NREJ - NERR))"
  [ "$NERR" = "0" ] || { echo "!! $SYS: $NERR runs ended on a transport, server or authorisation fault; run the same command again after fixing the cause."; exit 1; }
  D="$OUT/runs/$MODEL"; [ "$SYS" = B1 ] || D="${D}__$SYS"
  NF=$(ls "$D" 2>/dev/null | grep -c '\.json$'); echo "   -> $NF run files in $D (expected 240)"
  [ "$NF" -eq 240 ] || { echo "!! $SYS holds $NF run files, not 240; run the same command again"; exit 1; }
done
echo "ALL DONE $(date '+%H:%M:%S'). Results are in $OUT/runs/"
