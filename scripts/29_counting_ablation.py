"""Framework checks with the evidence-counting rule disabled, applied to the reference claim of each task (no language model).

The tier is taken from EvidenceGraph.naive_tier (every concordant result counts as a separate confirmation); the checks,
the evidence contract and the verdict rule are unchanged. Also counts how often the degenerate-variance branch of the
donor-level test (all donor differences equal) is reached. Use the pinned library versions (requirements-pinned.txt).

Usage: python scripts/29_counting_ablation.py BENCH_DIR [--out results/posthoc/counting_ablation.json]
"""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from arbiter import checks as C
from arbiter import evidence_graph as EG
from arbiter.agent_runtime import load
from arbiter.oracle import evaluate_hypothesis

INFORMATIVE = ["donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal", "dependent_replication"]
CONTROLS = ["clean", "clean_condition", "clean_replication", "clean_weak"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--out", default="results/posthoc/counting_ablation.json")
    a = ap.parse_args()
    bench = Path(a.bench)
    manifest = json.load(open(bench / "manifest.json"))
    hits = {"p_computations": 0, "degenerate": 0}
    orig_p = C._p

    def counted(x, popmean=0.0):
        hits["p_computations"] += 1
        x = np.asarray(x, float)
        if len(x) >= 2 and np.allclose(x, x[0]):
            hits["degenerate"] += 1
        return orig_p(x, popmean)

    C._p = counted
    full = EG.EvidenceGraph.assign_tier

    def naive(self, hid):
        r = full(self, hid)
        return dataclasses.replace(r, tier=r.naive_tier)

    out = {}
    for mode, fn in (("counting", full), ("counting_disabled", naive)):
        EG.EvidenceGraph.assign_tier = fn
        fam = {}
        for m in manifest:
            obj = load(str(bench / f"{m['task_id']}.npz"))
            fam.setdefault(m["family"], []).append(evaluate_hypothesis(obj, m["hypothesis"]).verdict == "supported")
        rates = {f: 100 * float(np.mean(v)) for f, v in fam.items()}
        out[mode] = {"supported_pct_by_family": rates,
                     "false_support_informative_pct": float(np.mean([rates[f] for f in INFORMATIVE])),
                     "completion_controls_pct": float(np.mean([rates[f] for f in CONTROLS]))}
    out["degenerate_branch"] = hits
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
