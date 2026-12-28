#!/usr/bin/env python3
"""Behaviour of the frozen framework outside the benchmark's default conditions. No language model.

    python 55_framework_sensitivity.py --bench CONFIRMATORY_BENCH --part {columns,conditions,donors,units} --out FILE

columns     simulated objects with 0 to 8 added two-level metadata columns that carry no effect of their own, at cell level
            (agreement with the grouping set by --, correlation 0, 0.3, 0.6) or at donor level (levels assigned to donors at
            random), for a true effect, a weak effect and no mean effect. Reports supported, inconclusive and contradicted
            shares, the latter at thresholds 0.05, 0.01 and 0.05 divided by the number of eligible columns.
conditions  the 100 confirmatory tasks after a change applied to the finished object: sequencing depth varying between cells,
            sparse counts, unequal cell numbers per donor, misassigned peak-to-gene links, and depth that differs between the
            two compared levels with no biological effect, with and without a recorded depth column. Donor heterogeneity of
            the state effect is varied in newly simulated objects.
donors      share of simulated objects with a true effect that the framework supports, for 3 to 12 donors, without verifier
            selection, beside the share whose verifier accepts them.
units       evidence units of a chain of cohorts in which neighbours share donors, under four counting rules.
Thinning a Poisson count with probability q gives a Poisson count with mean scaled by q, so depth and sparsity are changed
without a new expression model. Seeds are outside every earlier range (from 20300000). Exploratory.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import checks as C, decoys as D, oracle as O                        # noqa: E402
from arbiter.agent_runtime import load                                           # noqa: E402
from arbiter.claims import ClaimSpec, parse_hypothesis                           # noqa: E402
from arbiter.simulate import simulate_multiome, simulate_replication, subset     # noqa: E402

SEED0 = 20300000
STATE = [f"G{i}" for i in range(15)]
COND = [f"G{i}" for i in range(30, 45)]


def share(v):
    return round(100 * float(np.mean(v)), 1)


def part_columns(n):
    out = []
    designs = {"state, true effect 1.0": (dict(), "state"), "state, weak effect 0.18 (sd 0.10)": (D.WEAK, "state"),
               "state, no mean effect (sd 0.20)": (dict(state_effect=0.0, state_effect_sd=0.20), "state"),
               "condition, true effect 1.0": (dict(condition_effect=1.0), "condition"),
               "condition, no effect": (dict(), "condition")}
    for d, (name, (kw, col)) in enumerate(designs.items()):
        objs = [simulate_multiome(seed=SEED0 + 1000 * d + i, **kw) for i in range(n)]
        spec = ClaimSpec(STATE) if col == "state" else ClaimSpec(COND, "condition", "case", "ctrl")
        settings = [("none", 0.0, 0)] + [("cell", r, k) for r in (0.0, 0.3, 0.6) for k in (1, 2, 4, 8)] + [("donor", 0.0, k) for k in (1, 2, 4, 8)]
        for level, rho, k in settings:
            res = {"supported": [], "rejected": [], "c05": [], "c01": [], "cadj": [], "elig": []}
            for i, base in enumerate(objs):
                o = base.copy(); rng = np.random.default_rng([SEED0, d, i, int(10 * rho), k, level == "donor"])
                hi = (o.obs[spec.group_col] == spec.hi).to_numpy()
                for j in range(k):
                    if level == "cell":
                        x = np.where(rng.random(len(hi)) < (1 + rho) / 2, hi, ~hi) if rho else rng.random(len(hi)) < 0.5
                    else:
                        don = o.obs.donor.unique(); lab = rng.permutation(np.arange(len(don)) % 2).astype(bool)
                        x = o.obs.donor.map(dict(zip(don, lab))).to_numpy(bool)
                    o.obs[f"m{j}"] = np.where(x, "a", "b").astype(object)
                v = O.evaluate(o, spec).verdict
                st = C.stratified(o, spec)["strata"]; neg = [r["p"] for r in st if r["effect"] < 0]
                res["supported"].append(v == "supported"); res["rejected"].append(v == "rejected"); res["elig"].append(len(st))
                res["c05"].append(any(p <= 0.05 for p in neg)); res["c01"].append(any(p <= 0.01 for p in neg))
                res["cadj"].append(any(p <= 0.05 / max(1, len(st)) for p in neg))
            out.append({"design": name, "added": level, "correlation": rho, "k": k, "n": n, "eligible": float(np.mean(res["elig"])),
                        "supported": share(res["supported"]), "rejected": share(res["rejected"]),
                        "inconclusive": round(100 - share(res["supported"]) - share(res["rejected"]), 1),
                        "contradiction_0.05": share(res["c05"]), "contradiction_0.01": share(res["c01"]), "contradiction_0.05_over_k": share(res["cadj"])})
            print(out[-1], flush=True)
    return out


def thin(o, q_rna, q_atac, rng):
    n = o.copy()
    n.rna = rng.binomial(o.rna, np.broadcast_to(q_rna, o.rna.shape)).astype(np.int32)
    n.atac = rng.binomial(o.atac, np.broadcast_to(q_atac, o.atac.shape)).astype(np.int32)
    return n


def cell_depth(o, sd, rng):
    q = np.exp(rng.normal(0, sd, len(o.obs))); q = (q / q.max())[:, None] if sd else np.ones((len(o.obs), 1))
    return np.clip(q / np.quantile(q, 0.95), 0, 1)


def part_conditions(bench):
    man = json.loads((Path(bench) / "manifest.json").read_text())
    tasks = [(m, load(str(Path(bench) / f"{m['task_id']}.npz")), parse_hypothesis(m["hypothesis"])) for m in man]

    def depth(sd):
        def f(o, s, rng):
            q = cell_depth(o, sd, rng); return thin(o, q, q, rng)
        return f

    def sparse(q):
        return lambda o, s, rng: thin(o, q, q, rng)

    def imbalance(o, s, rng):
        frac = dict(zip(o.obs.donor.unique(), rng.choice([0.1, 0.25, 0.5, 1.0], o.obs.donor.nunique())))
        return subset(o, rng.random(len(o.obs)) < o.obs.donor.map(frac).to_numpy(float))

    def links(share_wrong):
        def f(o, s, rng):
            n = o.copy(); k = rng.random(len(n.links)) < share_wrong
            others = [p for p in n.peaks if p not in set(n.links.peak)]
            n.links.loc[k, "peak"] = rng.choice(others, int(k.sum()), replace=False)
            return n
        return f
    cond = {"unchanged": lambda o, s, rng: o, "depth sd 0.3": depth(0.3), "depth sd 0.6": depth(0.6),
            "counts thinned to 30%": sparse(0.3), "counts thinned to 10%": sparse(0.1), "counts thinned to 3%": sparse(0.03),
            "10 to 100% of cells kept per donor": imbalance, "25% of links wrong": links(0.25), "50% of links wrong": links(0.5)}
    out = []
    for c, (name, f) in enumerate(cond.items()):
        fam = {}
        for i, (m, o, s) in enumerate(tasks):
            rng = np.random.default_rng([SEED0 + 1, c, i])
            fam.setdefault(m["family"], []).append(O.evaluate(f(o, s, rng), s).verdict == "supported")
        ctl = [f_ for f_ in fam if f_.startswith("clean")]
        inf = [f_ for f_ in fam if f_ not in ctl and f_ != "label_permutation"]
        out.append({"condition": name, "false_support_of_50": int(sum(sum(fam[x]) for x in inf)), "completed_of_40": int(sum(sum(fam[x]) for x in ctl)),
                    "null_supported_of_10": int(sum(fam["label_permutation"])), "by_family": {k: int(sum(v)) for k, v in fam.items()}})
        print(out[-1], flush=True)
    n = 40
    het = []
    for sd in (0.0, 0.25, 0.5, 1.0):
        r = {"clean, average": [], "clean, every donor": [], "clean_replication": [], "dependent_replication": []}
        for i in range(n):
            o = simulate_multiome(seed=SEED0 + 20000 + i, state_effect_sd=sd)
            r["clean, average"].append(O.evaluate(o, ClaimSpec(STATE)).verdict == "supported")
            r["clean, every donor"].append(O.evaluate(o, ClaimSpec(STATE, scope="every_donor")).verdict == "supported")
            for nm, ind in (("clean_replication", True), ("dependent_replication", False)):
                o2 = simulate_replication(seed=SEED0 + 21000 + i, independent=ind, state_effect_sd=sd)
                r[nm].append(O.evaluate(o2, ClaimSpec(STATE, replication=True)).verdict == "supported")
        het.append({"effect_sd": sd, "n": n, **{k: share(v) for k, v in r.items()}}); print(het[-1], flush=True)
    dep = []
    for ratio in (1.0, 0.9, 0.8, 0.6):
        for rec in ("not recorded", "recorded in three levels"):
            v = []
            for i in range(n):
                o = simulate_multiome(seed=SEED0 + 30000 + i, state_effect=0.0); rng = np.random.default_rng([SEED0 + 2, i])
                q = cell_depth(o, 0.3, rng) * np.where(o.obs.state == "S1", 1.0, ratio)[:, None]
                o = thin(o, q, q, rng)
                if rec != "not recorded":
                    tot = o.rna.sum(1); o.obs["depth"] = np.array(["low", "mid", "high"], object)[np.digitize(tot, np.quantile(tot, [1 / 3, 2 / 3]))]
                v.append(O.evaluate(o, ClaimSpec(STATE)).verdict == "supported")
            dep.append({"depth_ratio_S0_to_S1": ratio, "depth_column": rec, "n": n, "supported": share(v)}); print(dep[-1], flush=True)
    return {"transformed_confirmatory_tasks": out, "donor_heterogeneity": het, "depth_confounded_with_state_no_effect": dep}


def part_donors(n):
    out = []
    fams = {"clean": (dict(), "every_donor"), "clean_weak": (D.WEAK, "average"), "clean_condition": (dict(condition_effect=1.0), "average"),
            "clean_replication": (dict(), "average")}
    for f, (fam, (kw, scope)) in enumerate(fams.items()):
        for nd in (3, 4, 5, 6, 8, 12):
            sup, acc, both = [], [], []
            for i in range(n):
                seed = SEED0 + 40000 + 5000 * f + 100 * nd + i
                if fam == "clean_replication":
                    o = simulate_replication(seed=seed, n_donors=nd, independent=True)
                    s = ClaimSpec(STATE, replication=True); t = STATE
                elif fam == "clean_condition":
                    o = simulate_multiome(seed=seed, n_donors=2 * nd, **kw); s = ClaimSpec(COND, "condition", "case", "ctrl"); t = COND
                else:
                    o = simulate_multiome(seed=seed, n_donors=nd, **kw); s = ClaimSpec(STATE, scope=scope); t = STATE
                ok = D.verify(fam, o, o.copy(), {"target": t}).ok
                v = O.evaluate(o, s).verdict == "supported"
                sup.append(v); acc.append(ok)
                if ok:
                    both.append(v)
            out.append({"family": fam, "donors": nd, "donor_count_is": "per condition" if fam == "clean_condition" else "per cohort" if fam == "clean_replication" else "per object",
                        "n": n, "supported_all_draws": share(sup), "verifier_accepts": share(acc), "supported_among_accepted": share(both) if both else None})
            print(out[-1], flush=True)
    return out


def part_units(_):
    """Chains of m cohorts of six donors in which neighbouring cohorts share s donors; every cohort holds a true effect."""
    out = []
    for m in (2, 3, 4, 5):
        for s in (0, 1, 3, 6):
            if s == 6 and m > 2:
                continue
            step = 6 - s
            total = 6 + step * (m - 1) if s < 6 else 6
            o = simulate_multiome(seed=SEED0 + 60000 + 10 * m + s, n_donors=total, cells_per_donor=480)
            rng = np.random.default_rng([SEED0 + 3, m, s]); coh = np.full(len(o.obs), "", object); don = o.obs.donor.to_numpy()
            members = [{f"D{i}" for i in range(c * step, c * step + 6)} for c in range(m)]
            for d in np.unique(don):
                own = [c for c in range(m) if d in members[c]]; idx = rng.permutation(np.flatnonzero(don == d))
                for part, c in zip(np.array_split(idx, len(own)), own):
                    coh[part] = "ABCDE"[c]
            o.obs["cohort"] = coh
            r = O.evaluate(o, ClaimSpec(STATE, replication=True))
            ind = max(k for k in range(1, m + 1) for sub in itertools.combinations(members, k) if all(not (a & b) for a, b in itertools.combinations(sub, 2)))
            all_disjoint = all(not (a & b) for a, b in itertools.combinations(members, 2))
            out.append({"cohorts": m, "shared_donors_between_neighbours": s, "donors": total, "units_connected_components": r.n_independent_units,
                        "units_largest_independent_set": ind, "units_every_result": m, "all_cohorts_pairwise_disjoint": all_disjoint, "framework_verdict": r.verdict})
            print(out[-1], flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench")
    ap.add_argument("--part", required=True, choices=["columns", "conditions", "donors", "units"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = part_conditions(a.bench) if a.part == "conditions" else {"columns": part_columns, "donors": part_donors, "units": part_units}[a.part](a.n)
    Path(a.out).write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
