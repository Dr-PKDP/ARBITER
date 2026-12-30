"""Reanalyses of stored runs that need no model call.

Usage: python 67_audit_reanalyses.py --phase1 DIR --open DIR --closed DIR --manifest FILE --scripts DIR
  --phase1   folder holding confirm_gptoss, confirm_qwen, heldout_gptoss, heldout_qwen (each with runs/<system folder>/)
  --open     Phase 2 output root of the open layout (<model>/runs/<system folder>/)
  --closed   Phase 2 output root of the closed layout
  --manifest results/phase2/manifest.json
  --scripts  folder with 45_phase2_analysis.py
"""
import argparse, glob, json, os, re, importlib.util
import numpy as np

ap = argparse.ArgumentParser()
for k in ("phase1", "open", "closed", "manifest", "scripts"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("a45", os.path.join(a.scripts, "45_phase2_analysis.py"))
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
MODELS = ("gpt-oss-120b", "qwen3.8-27b")
SUF = {"B1": "", "B3": "__B3", "B5": "__B5", "B5a": "__B5a", "B5c": "__B5c"}
verdict = lambda d: d["verdict"].get("verdict") if isinstance(d.get("verdict"), dict) else None

def boot(v, n=4000):
    rng = np.random.default_rng(0)
    v = np.asarray(v, float); m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])

# ---- Phase 1: family-name exposure ----
DEC = ["composition_shift", "donor_confounding", "dependent_replication", "modality_contradiction", "direction_reversal"]
rows = []
for part, mod in (("confirm_gptoss", MODELS[0]), ("confirm_qwen", MODELS[1])):
    for s in ("B1", "B3", "B5", "B5a", "B5c"):
        for f in glob.glob(f"{a.phase1}/{part}/runs/{mod}{SUF[s]}/*.json"):
            d = json.load(open(f)); t = d["task_id"]; fam = t.rsplit("_", 1)[0]
            shown = any(fam in (x.get("stderr") or "") + (x.get("stdout") or "") for x in d["turns"])
            rows.append((mod, s, t, fam, shown, verdict(d) == "supported"))
def rate(mod, s, fams, only_unshown):
    by = {}
    for m, sy, t, fam, sh, sup in rows:
        if m == mod and sy == s and fam in fams and not (only_unshown and sh): by.setdefault(t, []).append(float(sup))
    return {t: np.mean(x) for t, x in by.items()}
print("Phase 1 exposure: runs showing a family name per model:", {m: sum(r[4] for r in rows if r[0] == m) for m in MODELS})
for mod in MODELS:
    for x, y in (("B5", "B3"), ("B3", "B1")):
        for only in (True, False):
            ra, rb = rate(mod, x, DEC, only), rate(mod, y, DEC, only); T = sorted(set(ra) & set(rb))
            m, lo, hi = boot([ra[t] - rb[t] for t in T])
            print(f"{mod} {x}-{y} {'no-path runs' if only else 'all runs'}: n={len(T)} {100*m:+.1f} [{100*lo:+.1f},{100*hi:+.1f}]")

# ---- Phase 2 ----
man = {r["task_id"]: r["family"] for r in json.load(open(a.manifest))}
def load(root, mod, s):
    out = {}
    for f in glob.glob(f"{root}/{mod}/runs/{mod}{SUF[s]}/*.json"):
        d = json.load(open(f)); d["_v"] = verdict(d); d["_fam"] = man[d["task_id"]]
        out[(d["task_id"], int(d["seed"]))] = d
    return out
LAY = {"open": a.open, "closed": a.closed}
cache = {(l, m, s): load(LAY[l], m, s) for l in LAY for m in MODELS for s in ("B1", "B3", "B5", "B5c")}
print("\nContribution to dFS (B5 - B3 family rate x 0.2) and family completion (B3/B5)")
for l in LAY:
    for m in MODELS:
        c = []
        for f in A.INF:
            r3 = A.task_rates(cache[(l, m, "B3")], [f]); r5 = A.task_rates(cache[(l, m, "B5")], [f])
            c.append(f"{f} {100*0.2*(np.mean(list(r5.values())) - np.mean(list(r3.values()))):.1f}")
        k = []
        for f in A.CTRL:
            r3 = A.task_rates(cache[(l, m, "B3")], [f]); r5 = A.task_rates(cache[(l, m, "B5")], [f])
            k.append(f"{f} {100*np.mean(list(r3.values())):.1f}/{100*np.mean(list(r5.values())):.1f}")
        print(l, m, "|", "; ".join(c), "|", "; ".join(k))
print("\ndC with families left out (B5 - B3)")
for l in LAY:
    for m in MODELS:
        for lab, drop in (("no rd_clean", ["rd_clean"]), ("no rd_clean_replication", ["rd_clean_replication"]), ("neither", ["rd_clean", "rd_clean_replication"])):
            keep = [f for f in A.CTRL if f not in drop]
            r3 = A.task_rates(cache[(l, m, "B3")], keep); r5 = A.task_rates(cache[(l, m, "B5")], keep)
            T = sorted(set(r3) & set(r5)); mm, lo, hi = boot([r5[t] - r3[t] for t in T])
            print(f"{l} {m} {lab}: {100*mm:+.1f} [{100*lo:+.1f},{100*hi:+.1f}]")
print("\nRationale of non-supported control runs citing depth or normalisation")
rx = re.compile(r"depth|normali[sz]|library[- ]size|sequencing|cpm|per[- ]million", re.I)
for l in LAY:
    for m in MODELS:
        n = k = 0
        for s in ("B1", "B3", "B5", "B5c"):
            for d in cache[(l, m, s)].values():
                if d["_fam"] in A.CTRL and d["_v"] != "supported":
                    n += 1; k += bool(rx.search((d["verdict"] or {}).get("rationale", "") if isinstance(d.get("verdict"), dict) else ""))
        print(l, m, f"{k} of {n} (B1, B3, B5, B5c)")
print("\nPower of the dC lower-bound test (true difference zero; B3 task rates as truth; 20,000 experiments)")
sim = np.random.default_rng(123)
for m in MODELS:
    p = np.array(list(A.task_rates(cache[("open", m, "B3")], A.CTRL).values())); hit = 0
    for _ in range(20000):
        d = sim.binomial(3, p) / 3 - sim.binomial(3, p) / 3
        bm = d[sim.integers(0, len(d), (500, len(d)))].mean(1)
        hit += np.percentile(bm, 2.5) > -0.10
    print(m, hit / 20000)
print("\nStored-verdict cap with the framework verdict of B5 (open layout), control tasks")
for m in MODELS:
    fv = {}
    for (t, sd), d in cache[("open", m, "B5")].items():
        e = d.get("extras") or {}
        e = json.loads(e) if isinstance(e, str) else e
        fv[(t, sd)] = e.get("framework_verdict")
    for s in ("B1", "B3"):
        raw = {}; cap = {}
        for k2, d in cache[("open", m, s)].items():
            if d["_fam"] in A.CTRL:
                raw.setdefault(k2[0], []).append(float(d["_v"] == "supported"))
                cap.setdefault(k2[0], []).append(float(d["_v"] == "supported" and fv[k2] == "supported"))
        print(m, s, "uncapped %.1f capped %.1f" % (100*np.mean([np.mean(v) for v in raw.values()]), 100*np.mean([np.mean(v) for v in cap.values()])))
