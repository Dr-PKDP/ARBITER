#!/usr/bin/env bash
# Makes the closed layout of 65_run_phase2_closed.sh once. Reads the sealed run root and the Phase 2 key; changes neither.
set -euo pipefail
BASE=${ARBI_BASE:-/srv/arbiter_root}; SEALED=$BASE/arbiter_p2run; CODE=$BASE/arbiter_closedrun; CL=$BASE/arbiter_closed
PY=$BASE/arbiter/envs/bio/bin/python
[ ! -e "$CODE" ] && [ ! -e "$CL" ] || { echo "REFUSING: $CODE or $CL exists"; exit 1; }
mkdir -p "$CODE" "$CL/tasks" "$CL/key"
cp -r "$SEALED/arbiter" "$SEALED/scripts" "$CODE/"
chmod -R u+w "$CODE"
cd "${1:?folder holding landlock.py, executor.py, run_b1.py, 62_access_control_test.py}"
cp landlock.py executor.py run_b1.py "$CODE/arbiter/"
cp 62_access_control_test.py 65_run_phase2_closed.sh "$CODE/scripts/"
echo "== files that differ between the sealed code and the closed copy (expected: executor.py, run_b1.py, landlock.py only)"
diff -rq --exclude=__pycache__ "$SEALED/arbiter" "$CODE/arbiter" || true
cp "$SEALED"/bench_p2/T*.npz "$CL/tasks/"
cp "$SEALED/bench_p2/manifest.json" "$CL/key/manifest.json"
ls "$CL/tasks" | wc -l
env -u PYTHONPATH $PY -I -c "
import json,sys
m=json.load(open('$CL/key/manifest.json')); print(len(m),'tasks in the manifest;', sorted({r['family'] for r in m}))"
echo "layout ready"
