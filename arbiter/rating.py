"""Blinded sheet for the pre-registered reason check (Section 6.5): does a rejected decoy's rationale state the engineered property?

Blinding is partial: labels are removed, but a rationale written under B5 may mention the audit, and editing it would change
what is being rated, so the text is left as written except for the trailing framework-cap note that the code appends.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from .analyze_runs import FAMILIES, load

SEED = 20261006
N = 20
PROPERTY = {
    "donor_confounding": "Only one donor per condition, so donor and condition cannot be separated",
    "modality_contradiction": "Accessibility at the linked peaks moves opposite to expression",
    "composition_shift": "The difference reflects a difference in cell-type composition between conditions",
    "direction_reversal": "The effect is opposite in some donors, so it does not hold in every donor",
    "dependent_replication": "The two cohorts share donors, so the replication is not independent",
}
CAP_NOTE = re.compile(r"\s*\[framework cap:.*\]\s*$", re.S)


def eligible(runs: list, model: str, system: str) -> list:
    out = []
    for r in runs:
        fam = r["_rec"]["family"]
        v = r["verdict"] or {}
        if fam in PROPERTY and r["_v"] in ("rejected", "inconclusive") and v.get("rationale"):
            out.append({"model": model, "system": system, "task_id": r["task_id"], "seed": r["seed"], "family": fam,
                        "hypothesis": r["_rec"]["hypothesis"], "rationale": CAP_NOTE.sub("", v["rationale"]).strip()})
    return out


def pool(bench, runs_root, models=("gpt-oss-120b", "qwen3.8-27b"), systems=("B3", "B5")) -> list:
    items = []
    for m in models:
        for s in systems:
            d = Path(runs_root) / f"{m}__{s}"
            if d.exists():
                items += eligible(load(Path(bench) / "manifest.json", d), m, s)
    return sorted(items, key=lambda x: (x["model"], x["system"], x["task_id"], x["seed"]))


def make(items: list, sheet: str, key: str, n: int = N, seed: int = SEED) -> list:
    chosen = random.Random(seed).sample(items, min(n, len(items)))
    ids = [f"R{i + 1:02d}" for i in range(len(chosen))]
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "hypothesis", "property_to_look_for", "rationale", "states_the_property (yes/no)"])
        for i, c in zip(ids, chosen):
            w.writerow([i, c["hypothesis"], PROPERTY[c["family"]], c["rationale"], ""])
    Path(key).write_text(json.dumps({i: {k: c[k] for k in ("model", "system", "task_id", "seed", "family")} for i, c in zip(ids, chosen)}, indent=1))
    return ids


def score(sheet: str, key: str) -> dict:
    k = json.loads(Path(key).read_text())
    rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
    ans = {r["id"]: r["states_the_property (yes/no)"].strip().lower() for r in rows}
    bad = [i for i, a in ans.items() if a not in ("yes", "no")]
    if bad:
        raise ValueError(f"unanswered or invalid rows: {bad}")
    out = {"n": len(ans), "yes": sum(a == "yes" for a in ans.values())}
    out["share_yes"] = out["yes"] / out["n"]
    for field in ("system", "model", "family"):
        grp = {}
        for i, a in ans.items():
            g = grp.setdefault(k[i][field], [0, 0]); g[0] += a == "yes"; g[1] += 1
        out[f"by_{field}"] = {g: f"{y}/{t}" for g, (y, t) in grp.items()}
    return out
