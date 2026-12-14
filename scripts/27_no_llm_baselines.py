#!/usr/bin/env python
"""Analysts without a language model, applied to the reference claim of every task of a benchmark.
Usage: python scripts/27_no_llm_baselines.py BENCH_DIR OUT.json
Reports the share of supported verdicts of four rules: cell-level, donor-level, donor-level with stratification and an overlap
check, and the framework's checks and tier rule. Also stores the tier the framework assigned and the count-based tier."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.agent_runtime import load
from arbiter.oracle import evaluate_hypothesis
from arbiter.scripted_analysts import analyst, PROMOTE

class _R: pass
bench, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for m in json.loads((bench / "manifest.json").read_text()):
    obj = load(str(bench / f"{m['task_id']}.npz")); r = _R(); r.family = m["family"]; r.target_genes = m["target_genes"]
    fw = evaluate_hypothesis(obj, m["hypothesis"])
    rows.append({"task": m["task_id"], "family": m["family"],
                 "cell_level": analyst(obj, r, True) == PROMOTE, "donor_level": analyst(obj, r, False) == PROMOTE,
                 "donor_strat_indep": analyst(obj, r, False, stratify=True, check_independence=True) == PROMOTE,
                 "framework": fw.verdict == "supported", "fw_tier": fw.tier, "fw_units": fw.n_independent_units, "fw_naive": fw.naive_tier})
Path(out).write_text(json.dumps(rows, indent=1)); print(f"{len(rows)} tasks written to {out}")
