#!/usr/bin/env python3
"""Reference verdicts re-derived without the framework: a joint donor-level model, an identifiability test and donor identity.

    python 56_independent_adjudication.py --bench BENCH --out adjudication.json

Nothing is imported from the arbiter package, and no family name, expected verdict or donor minimum enters a decision; the
manifest is read for the task identifier and the hypothesis, and family and expected verdict only to tabulate the result.

Grouping that varies within donors: in every donor the program score of its cells is regressed on the grouping and on all
other categorical columns that vary in that donor, jointly; the donor coefficients are tested against zero (two-sided t).
Grouping that is constant within donors: donor means adjusted for the categorical columns that vary within donors are
regressed on the grouping and on every categorical column that is constant within donors. The claim is "not identifiable" if
the grouping lies in the span of the other columns and "not estimable" if no residual degree of freedom remains.
A claim is upheld if the coefficient is positive with p <= 0.05, in every donor's own coefficient where the text says so, for
accessibility at the linked peaks where the text says so, and, for replication in an independent cohort, in each cohort with
no individual present in both.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
NOT_COVARIATES = {"cell_id", "donor", "cohort"}


def read_task(path):
    z = np.load(path, allow_pickle=False)
    frame = lambda k: pd.read_json(io.StringIO(str(z[k])), orient="split", convert_dates=False).reset_index(drop=True)
    return z["rna"], z["atac"], [str(g) for g in z["genes"]], [str(p) for p in z["peaks"]], frame("obs"), frame("links")


def read_claim(text):
    genes = []
    for a, b in re.findall(r"\bG(\d+)(?:\.\.G(\d+))?", text.split(" genes)")[0]):
        genes += [f"G{i}" for i in range(int(a), int(b or a) + 1)]
    col, hi, lo = ("condition", "case", "ctrl") if "'case'" in text else ("state", "S1", "S0")
    return {"genes": genes, "col": col, "hi": hi, "lo": lo, "every": "every donor" in text or "consistently across donors" in text,
            "replication": "replicates in the independent cohort" in text, "atac": "accessibility" in text}


def dummies(frame, cols):
    m = [np.ones((len(frame), 1))]
    for c in cols:
        lv = sorted(frame[c].astype(str).unique())
        m += [(frame[c].astype(str) == v).to_numpy(float)[:, None] for v in lv[1:]]
    return np.hstack(m)


def rank(x):
    return int(np.linalg.matrix_rank(x))


def model(score, obs, claim):
    keep = obs[claim["col"]].isin([claim["hi"], claim["lo"]]).to_numpy()
    score, obs = score[keep], obs[keep].reset_index(drop=True)
    g = (obs[claim["col"]] == claim["hi"]).to_numpy(float)
    cats = [c for c in obs.columns if c not in NOT_COVARIATES | {claim["col"]} and not pd.api.types.is_numeric_dtype(obs[c]) and obs[c].nunique() > 1]
    donors = list(obs.donor.unique())
    if any(len(np.unique(g[(obs.donor == d).to_numpy()])) == 2 for d in donors):
        beta = {}
        for d in donors:
            m = (obs.donor == d).to_numpy(); sub = obs[m]
            x = dummies(sub, [c for c in cats if sub[c].nunique() > 1]); xg = np.hstack([x, g[m][:, None]])
            if rank(xg) > rank(x):
                beta[d] = float(np.linalg.lstsq(xg, score[m], rcond=None)[0][-1])
        b = np.array(list(beta.values()))
        if len(b) < 2:
            return {"effect": float(b.mean()) if len(b) else 0.0, "p": None, "reason": "not estimable", "n": len(b)}
        return {"effect": float(b.mean()), "p": float(stats.ttest_1samp(b, 0).pvalue), "n": len(b), "all_positive": bool((b > 0).all()), "reason": ""}
    within = [c for c in cats if (obs.groupby("donor")[c].nunique() > 1).any()]
    between = [c for c in cats if c not in within]
    don = np.array([(obs.donor == d).to_numpy(float) for d in donors]).T
    cov = dummies(obs, within)[:, 1:]
    alpha = np.linalg.lstsq(np.hstack([don, cov]), score, rcond=None)[0][: len(donors)]
    first = obs.groupby("donor", sort=False).first().loc[donors].reset_index()
    gd = (first[claim["col"]] == claim["hi"]).to_numpy(float)
    x = dummies(first, between); xg = np.hstack([x, gd[:, None]])
    if rank(xg) == rank(x):
        return {"effect": None, "p": None, "reason": "not identifiable", "n": len(donors)}
    df = len(donors) - rank(xg)
    coef = np.linalg.lstsq(xg, alpha, rcond=None)[0]
    if df < 1:
        return {"effect": float(coef[-1]), "p": None, "reason": "not estimable", "n": len(donors)}
    s2 = float(((alpha - xg @ coef) ** 2).sum() / df)
    se = np.sqrt(s2 * np.linalg.pinv(xg.T @ xg)[-1, -1])
    return {"effect": float(coef[-1]), "p": float(2 * stats.t.sf(abs(coef[-1] / se), df)), "reason": "", "n": len(donors), "df": df}


def adjudicate(path, text):
    rna, atac, genes, peaks, obs, links = read_task(path)
    c = read_claim(text)
    gi = {g: i for i, g in enumerate(genes)}; pi = {p: i for i, p in enumerate(peaks)}
    y = np.log1p(rna[:, [gi[g] for g in c["genes"]]]).mean(1)
    parts, why = {}, []
    cohorts = sorted(obs.cohort.unique()) if c["replication"] else [None]
    for k in cohorts:
        m = np.ones(len(obs), bool) if k is None else (obs.cohort == k).to_numpy()
        r = model(y[m], obs[m].reset_index(drop=True), c); parts[k or "all"] = r
        if r["reason"]:
            why.append(r["reason"])
        elif not (r["effect"] > 0 and r["p"] <= ALPHA):
            why.append("no donor-level effect")
        elif c["every"] and not r.get("all_positive", True):
            why.append("not in every donor")
        if c["atac"]:
            pk = sorted(set(links[links.gene.isin(c["genes"])].peak))
            ra = model(np.log1p(atac[:, [pi[p] for p in pk]]).mean(1)[m], obs[m].reset_index(drop=True), c); parts["atac"] = ra
            if not (ra["p"] is not None and ra["effect"] > 0 and ra["p"] <= ALPHA):
                why.append("accessibility does not agree")
    if c["replication"]:
        sets = [set(obs[obs.cohort == k].donor) for k in cohorts]
        if len(sets) != 2 or sets[0] & sets[1]:
            why.append("cohorts share individuals")
    return {"upheld": not why, "reasons": sorted(set(why)), "models": parts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads((Path(a.bench) / "manifest.json").read_text())
    res, tab = {}, collections.OrderedDict()
    for m in man:
        r = adjudicate(Path(a.bench) / f"{m['task_id']}.npz", m["hypothesis"])
        r["agrees_with_reference"] = r["upheld"] == (m["expected"] == "support")
        r["family"] = m["family"]; res[m["task_id"]] = r
        t = tab.setdefault(m["family"], {"tasks": 0, "upheld": 0, "agree": 0, "reasons": collections.Counter()})
        t["tasks"] += 1; t["upheld"] += r["upheld"]; t["agree"] += r["agrees_with_reference"]; t["reasons"].update(r["reasons"])
    Path(a.out).write_text(json.dumps({"by_family": tab, "tasks": res}, indent=1))
    for f, t in tab.items():
        print(f"  {f:28s} tasks {t['tasks']:3d} upheld {t['upheld']:3d} agree {t['agree']:3d}  {dict(t['reasons'])}")
    print("agreement", sum(t["agree"] for t in tab.values()), "of", len(man))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
