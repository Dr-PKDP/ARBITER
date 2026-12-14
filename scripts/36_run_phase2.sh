#!/usr/bin/env bash
# Phase 2 runs for one served model (Amendment 1). Start inside tmux, model already served (scripts/06_serve_model.sh).
# Run from the working folder /srv/arbiter_root/arbiter_confirmatory.
#   SMOKE=1 bash 36_run_phase2.sh MODEL P1_BENCH P1_FREEZE [PORT=8765]           the 4 smoke runs of A1.8 for this model
#           bash 36_run_phase2.sh MODEL P1_BENCH P1_FREEZE [PORT=8765] [WORKERS=8]  the sweep: 4 systems x 80 tasks x 3 seeds
# MODEL: gpt-oss-120b | qwen3.8-27b. P1_BENCH, P1_FREEZE: the Phase 1 confirmatory benchmark directory and freeze manifest.
# Agent code runs from the clean run root, so build_final/ and the key are under the /data deny root and no allow root.
# Resumable: finished runs are skipped.
set -uo pipefail
MODEL="${1:?served model name}"; P1B="${2:?phase 1 bench dir}"; P1F="${3:?phase 1 freeze manifest}"
PORT="${4:-8765}"; WORKERS="${5:-8}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=/srv/arbiter_root/arbiter_p2run
BENCH=$ROOT/bench_p2
OUTBASE=/srv/arbiter_root/arbiter_p2out
PY=/srv/arbiter_root/arbiter/envs/bio/bin/python
CLEAN="env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u CONDA_EXE -u CONDA_PYTHON_EXE -u PYTHONPATH -u LD_LIBRARY_PATH"
KEY=/srv/arbiter_root/arbiter/serve_key.txt; URL="http://127.0.0.1:$PORT/v1"
cd "$HERE" || exit 1
export PYTHONDONTWRITEBYTECODE=1   # nothing is compiled into the sealed run root
PIN="env PYTHONPATH=$ROOT"     # the runner's own code root must be the run root, never an editable install
root_ok() {                    # every "code root:" line of a log names the run root, and there is at least one
  local n bad
  n=$(grep -c '^code root:' "$1"); bad=$(grep '^code root:' "$1" | grep -vxFc "code root: $ROOT")
  [ "$n" -ge 1 ] && [ "$bad" -eq 0 ]
}

curl -s -H "Authorization: Bearer $(cat $KEY)" "$URL/models" | grep -q "\"$MODEL\"" || { echo "server on :$PORT does not serve '$MODEL'"; exit 1; }
echo "== Phase 2 freezes";  $CLEAN $PY 35_freeze_phase2.py --verify --out phase2_freeze.json || { echo "REFUSING: phase2_freeze changed"; exit 1; }
$CLEAN $PY 40_freeze_phase2_v2.py --verify --out phase2_freeze_v2.json || { echo "REFUSING: phase2_freeze_v2 changed"; exit 1; }
echo "== import path"
$CLEAN $PIN $PY - "$ROOT" <<'PYEOF' || { echo "REFUSING: arbiter does not import from the run root"; exit 1; }
import sys
root = sys.argv[1]
sys.path[0] = root + "/scripts"        # the runner is a script in $ROOT/scripts, so that folder leads its import path
import arbiter
print("arbiter imported from", arbiter.__file__)
sys.exit(0 if arbiter.__file__.startswith(root + "/arbiter/") else 1)
PYEOF
echo "== Phase 1 freeze (from the run root)"
(cd "$ROOT" && $CLEAN $PY scripts/10_freeze_manifest.py --bench "$P1B" --verify "$P1F") | tail -2 | tee /tmp/p1v_$$.txt
grep -q "FREEZE INTACT" /tmp/p1v_$$.txt || { echo "REFUSING: Phase 1 freeze not intact"; exit 1; }
$CLEAN $PY - <<'PYEOF' || { echo "REFUSING: a record of the checks is missing, incomplete, failed, or not chained to the current freeze, document and scripts"; exit 1; }
import hashlib, json, sys
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
spec = {"phase2_g1_record.json": ("38_phase2_g1_checks.py", {"4", "4d", "5", "6", "7", "8", "9", "10", "11", "12", "13", "16", "17", "18"}, "checks"),
        "phase2_g1_record_stub.json": ("39_phase2_stub_checks.py", {"14", "15", "18b", "19"}, None)}
ok = True
for rec, (script, need, sub) in spec.items():
    d = json.load(open(rec))
    have = set(d["checks"]) if sub else {k for k in d if k not in ("chain", "failed")}
    c = d.get("chain", {})
    problems = []
    items = d["checks"] if sub else {k: v for k, v in d.items() if k not in ("chain", "failed")}
    if d.get("failed") != []: problems.append("failed checks")
    if any(not (isinstance(items.get(k), dict) and items[k].get("pass") is True) for k in need): problems.append("a check without pass true")
    if need - have: problems.append("missing " + str(sorted(need - have)))
    if c.get("freeze_v2_sha256") != sha("phase2_freeze_v2.json"): problems.append("freeze")
    if c.get("amendment_sha256") != sha("prespec_realdata_v1_amendment1.md"): problems.append("amendment")
    if c.get("script_sha256") != sha(script): problems.append("script")
    print(rec, "OK" if not problems else problems)
    ok = ok and not problems
sys.exit(0 if ok else 1)
PYEOF
SYSTEMS="B1 B3 B5 B5c"

if [ "${SMOKE:-0}" = "1" ]; then
  SB=$ROOT/bench_smoke; OUT=$OUTBASE/smoke_$MODEL
  [ -e "$OUT" ] && { echo "REFUSING: $OUT exists; smoke runs are made once"; exit 1; }
  if [ ! -f "$SB/manifest.json" ]; then
    mkdir -p "$SB"
    $CLEAN $PY - "$BENCH" "$SB" <<'PYEOF' || exit 1
import json, sys, io, os
import numpy as np, pandas as pd
bench, sb = sys.argv[1], sys.argv[2]
m = json.load(open(f"{bench}/manifest.json"))
d1 = [r for r in m if r["family"] == "rd_label_permutation"]
n = {r["task_id"]: len(pd.read_json(io.StringIO(str(np.load(f"{bench}/{r['task_id']}.npz")["obs"])), orient="split")) for r in d1}
pick = max(d1, key=lambda r: (n[r["task_id"]], r["task_id"]))
os.link(f"{bench}/{pick['task_id']}.npz", f"{sb}/{pick['task_id']}.npz")
json.dump([pick], open(f"{sb}/manifest.json", "w"), indent=1)
print("smoke task", pick["task_id"], n[pick["task_id"]], "cells")
PYEOF
  fi
  mkdir -p "$OUT"
  chmod -R a-w "$ROOT" || exit 1
  for SYS in $SYSTEMS; do
    echo "################ smoke $SYS  $(date '+%H:%M:%S')"
    $CLEAN $PIN $PY "$ROOT/scripts/05_run_b1.py" --system $SYS --bench "$SB" --out "$OUT" --model "$MODEL" \
       --base-url "$URL" --per-family 1 --seeds 1 --workers 1 > "$OUT/log_$SYS.txt" 2>&1
    echo "   exit $?"
    root_ok "$OUT/log_$SYS.txt" || { echo "!! $SYS log does not show code root $ROOT on every line"; exit 1; }
  done
  $CLEAN $PY 40_freeze_phase2_v2.py --verify --out phase2_freeze_v2.json || { echo "!! freeze changed during the smoke runs"; exit 1; }
  $CLEAN $PY 41_phase2_smoke_seal.py --smoke "$OUT" --out "phase2_smoke_seal_$MODEL.json"
  exit $?
fi

[ -f "phase2_smoke_seal_$MODEL.json" ] || { echo "REFUSING: no smoke seal for $MODEL"; exit 1; }
$PY -c "import json,sys; d=json.load(open('phase2_smoke_seal_$MODEL.json')); sys.exit(1 if d['stop'] else 0)" || { echo "REFUSING: smoke stop condition for $MODEL"; exit 1; }
OUT=$OUTBASE/$MODEL; mkdir -p "$OUT"
chmod -R a-w "$ROOT" || exit 1
for SYS in $SYSTEMS; do
  echo; echo "################ $SYS  $(date '+%H:%M:%S')"
  LOG="$OUT/log_sweep_${SYS}_$(date +%Y%m%d_%H%M%S).txt"
  $CLEAN $PIN $PY "$ROOT/scripts/05_run_b1.py" --system $SYS --bench "$BENCH" --out "$OUT" --model "$MODEL" \
         --base-url "$URL" --per-family 8 --seeds 1 2 3 --workers "$WORKERS" >> "$LOG" 2>&1
  RC=$?
  tail -16 "$LOG" | cut -c1-220
  if [ $RC -ne 0 ]; then
    echo "!! $SYS FAILED (exit $RC) -- stopping. Fix the error above, then run the same command again (finished runs are kept)."; exit 1
  fi
  root_ok "$LOG" || { echo "!! $SYS log does not show code root $ROOT on every line; runs of this system are set aside"; \
    mv "$OUT/runs/$MODEL$([ "$SYS" = B1 ] || echo "__$SYS")" "$OUT/wrongroot_${SYS}_$(date +%s)" 2>/dev/null; exit 1; }
  $CLEAN $PY 40_freeze_phase2_v2.py --verify --out phase2_freeze_v2.json || { echo "!! freeze changed during the $SYS sweep"; exit 1; }
  D="$OUT/runs/$MODEL"; [ "$SYS" = B1 ] || D="${D}__$SYS"
  NF=$(ls "$D" 2>/dev/null | grep -c '\.json$'); echo "   -> $NF run files in $D (expected 240)"
  [ "$NF" -eq 240 ] || { echo "!! $SYS holds $NF run files, not 240; run the same command again"; exit 1; }
done
echo "== Phase 1 freeze after the sweep"
(cd "$ROOT" && $CLEAN $PY scripts/10_freeze_manifest.py --bench "$P1B" --verify "$P1F") | tee "$OUT/phase1_verify_after_phase2_$MODEL.txt" "$HERE/phase1_verify_after_phase2_$MODEL.txt" | tail -2
grep -q "FREEZE INTACT" "$OUT/phase1_verify_after_phase2_$MODEL.txt" || { echo "!! Phase 1 freeze is not intact after the sweep"; exit 1; }
echo "ALL DONE $(date '+%H:%M:%S'). Results are in $OUT/runs/"
