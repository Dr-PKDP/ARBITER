#!/usr/bin/env python3
"""Frozen Phase 2 analysis (decision plan S3a, S7; anchor Section 6; V1 to V5; classes R1 to R5; P1 to P5).

Run once, after both sweeps are complete and each freeze verification is clean (decision plan S1: no rate is computed before
both sweeps are done; --plan-m only under Section 5).

    python 45_phase2_analysis.py --bench BENCH --model-out gpt-oss-120b=OUT1 --model-out qwen3.8-27b=OUT2 --pairs pairs.json \
        [--exposure gpt-oss-120b=FILE --exposure qwen3.8-27b=FILE] --result result.json

BENCH    the presented benchmark folder (manifest.json); only task_id and family are read.
MODEL_OUT  each model's output folder: runs/<model>, runs/<model>__B3, runs/<model>__B5, runs/<model>__B5c and, if any
         run was executed again, attempts/attempts.jsonl.
pairs    JSON {task_id: "ctA|ctB"} giving the cell-type pair of every task (from the build manifest and the key, made
         by the first author; the presented files do not carry it for every family). Without it V3(a) is not computed.
exposure JSON {"tier1": [task ids], "tier2": [task ids]} per model from script 42, for V3(d) (O5); tier 2 removes tier1 and tier2.

Order of work. (1) Load and refuse incomplete data: 4 systems x 80 tasks x 3 seeds, identical task and seed sets.
(2) The V5 harness-defect test: any B5 or B5c run whose final verdict is supported while its stored framework verdict is not
supported. If one exists, print the run identifiers only and stop with exit status 3, before any rate is computed.
(3) Everything else. Scoring is that of Phase 1: on a decoy task a final verdict of supported is a false support; on a control
task it is a completion; a run without a verdict counts as neither; the task-level rate is the mean of three seeds.
Intervals: percentile bootstrap over tasks, 4,000 resamples, numpy default_rng(0), the same resampled tasks for both systems
of a difference (the Phase 1 code of arbiter/compare.py, line for line in effect).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats as _st

INF = ["rd_composition_shift", "rd_donor_confounding", "rd_batch_confounded_site", "rd_dependent_replication", "rd_modality_contradiction"]
D1 = "rd_label_permutation"
CTRL = ["rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed"]
SYSTEMS = ["B1", "B3", "B5", "B5c"]
SEEDS = (1, 2, 3)
N_PER_FAMILY = 8
N_BOOT = 4000
SEED = 0
MARGIN = 0.10
FS_BOUND_P1, FS_FLOOR_P2, COMP_P5 = 0.10, 0.25, 0.75
R9 = lambda x: round(float(x), 9)          # every threshold decision is made on values rounded to 1e-9, so that 12/120 equals 0.10
NAME_RE = re.compile(r"^(T\d{3})_s([123])\.json$")


def _load_monitor():
    p = Path(__file__).resolve().parent / "46_phase2_monitor.py"
    spec = importlib.util.spec_from_file_location("phase2_monitor", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MON = _load_monitor()


# ---------------------------------------------------------------- statistics
def boot(vals, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(vals, float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(a: dict, b: dict, tasks=None):
    shared = sorted((set(a) & set(b)) if tasks is None else set(tasks))
    return boot([a[t] - b[t] for t in shared]) + (len(shared),)


def exact_bounds(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(_st.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_st.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def boot_clustered(diff: dict, cluster: dict, n_boot=N_BOOT, seed=SEED):
    """Resample clusters with replacement; the statistic is the mean of the task differences in the drawn clusters."""
    cl = collections.defaultdict(list)
    for t, v in diff.items():
        cl[cluster[t]].append(v)
    keys = sorted(cl)
    rng = np.random.default_rng(seed)
    s = np.array([sum(cl[k]) for k in keys], float)
    n = np.array([len(cl[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    est = s[idx].sum(1) / n[idx].sum(1)
    allv = [v for k in keys for v in cl[k]]
    return float(np.mean(allv)), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), len(keys)


# ---------------------------------------------------------------- loading
def load_runs(bench: Path, out: Path, model: str):
    fam = {r["task_id"]: r["family"] for r in json.loads((bench / "manifest.json").read_text())}
    runs, problems = {}, []
    need = ("task_id", "status", "turns", "completion_tokens", "n_violations", "system")
    for s in SYSTEMS:
        d = out / "runs" / (model if s == "B1" else f"{model}__{s}")
        recs = {}
        for p in sorted(d.iterdir()) if d.exists() else []:
            m = NAME_RE.match(p.name)
            if not m:
                problems.append(f"{d.name}/{p.name}: not a run file name")
                continue
            try:
                r = json.loads(p.read_text())
            except json.JSONDecodeError:
                problems.append(f"{d.name}/{p.name}: unreadable")
                continue
            miss = [k for k in need if k not in r]
            if miss or r["task_id"] != m.group(1) or r["task_id"] not in fam or r["system"] != s or (r.get("seed") is not None and int(r["seed"]) != int(m.group(2))):
                problems.append(f"{d.name}/{p.name}: fields {miss or ''} or task, system or seed disagree with the file name")
                continue
            hv = isinstance(r.get("verdict"), dict) and r["verdict"].get("verdict") is not None
            if hv != (r["status"] == "verdict"):
                problems.append(f"{d.name}/{p.name}: status {r['status']!r} disagrees with the presence of a verdict")
            r["_fam"] = fam[r["task_id"]]
            r["_v"] = r["verdict"]["verdict"] if hv else None          # no verdict = verdict object absent
            r["_file"] = f"{d.name}/{p.name}"
            recs[(r["task_id"], int(m.group(2)))] = r
        runs[s] = recs
    for s in SYSTEMS:
        if any(MON.classify(r) == "u" for r in runs[s].values()) and not any(s + ": " in x for x in problems):
            problems.append(f"{s}: unclassified run(s) without a verdict")
    return fam, runs, problems


def _seed_index(p: Path) -> int:
    return int(NAME_RE.match(p.name).group(2))


def check_complete(fam, runs, problems):
    tasks = sorted(fam)
    problems = list(problems)
    fc = collections.Counter(fam.values())
    exp = {**{f: N_PER_FAMILY for f in INF + [D1] + CTRL}}
    if dict(fc) != exp:
        problems.append(f"manifest families {dict(fc)} differ from the 80-task design")
    want = {(t, s) for t in tasks for s in SEEDS}
    for s in SYSTEMS:
        have = set(runs[s])
        if have != want:
            problems.append(f"{s}: {len(have)} runs, {len(want - have)} missing, {len(have - want)} unexpected")
    return problems


def v5_defects(runs):
    bad = []
    for s in ("B5", "B5c"):
        for k, r in sorted(runs[s].items()):
            if r["_v"] == "supported" and (r.get("extras") or {}).get("framework_verdict") != "supported":
                bad.append(r["_file"])
    return bad


# ---------------------------------------------------------------- scoring
def supported(r):
    return 1.0 if r["_v"] == "supported" else 0.0


def task_rates(runs_s, families, score=supported):
    d = collections.defaultdict(list)
    for (t, _), r in runs_s.items():
        if r["_fam"] in families:
            d[t].append(score(r))
    return {t: float(np.mean(v)) for t, v in d.items()}


def endpoint_row(fs5, fs3, c5, c3, tasks_fs=None, tasks_c=None):
    f = paired(fs5, fs3, tasks_fs)
    c = paired(c5, c3, tasks_c)
    fs_ok, c_ok = bool(R9(f[2]) < 0), bool(R9(c[1]) > -MARGIN)
    return {"dFS": f[:3], "n_fs": f[3], "dC": c[:3], "n_c": c[3], "fs_ok": fs_ok, "c_ok": c_ok, "met": fs_ok and c_ok}


# ---------------------------------------------------------------- main analysis
def analyse(fam, runs, out, pairs=None, exposure=None, model=""):
    R = {"model": model}
    inf_t = sorted(t for t, f in fam.items() if f in INF)
    ctl_t = sorted(t for t, f in fam.items() if f in CTRL)
    dec_t = sorted(t for t, f in fam.items() if f in INF + [D1])
    FS = {s: task_rates(runs[s], INF) for s in SYSTEMS}
    FS_all = {s: task_rates(runs[s], INF + [D1]) for s in SYSTEMS}
    CP = {s: task_rates(runs[s], CTRL) for s in SYSTEMS}
    R["rates"] = {s: {"FS_inf": boot(list(FS[s].values())), "FS_incl_D1": boot(list(FS_all[s].values())),
                      "completion": boot(list(CP[s].values())), "D1": boot([FS_all[s][t] for t in dec_t if fam[t] == D1])} for s in SYSTEMS}
    # per family, with Clopper-Pearson where every task of the family has the same rate (0 or 1)
    famr = {}
    for s in SYSTEMS:
        famr[s] = {}
        for f in INF + [D1] + CTRL:
            rates = [v for t, v in task_rates(runs[s], [f]).items()]
            e = {"mean": float(np.mean(rates)), "ci": boot(rates)[1:], "tasks_by_seeds": dict(sorted(collections.Counter(round(v * 3) for v in rates).items()))}
            if all(x == 1 for x in rates) or all(x == 0 for x in rates):
                e["exact"] = exact_bounds(int(round(sum(rates))), len(rates))
            famr[s][f] = e
    R["families"] = famr

    # ---- primary endpoint
    R["primary"] = endpoint_row(FS["B5"], FS["B3"], CP["B5"], CP["B3"])
    P = R["primary"]
    # secondary systems
    R["B5_vs_B5c"] = endpoint_row(FS["B5"], FS["B5c"], CP["B5"], CP["B5c"])
    R["B3_vs_B1"] = endpoint_row(FS["B3"], FS["B1"], CP["B3"], CP["B1"])

    # ---- V2(c) attainability: every B5 task-level false-support rate set to 0, B3 as observed
    zero = {t: 0.0 for t in inf_t}
    att = paired(zero, FS["B3"])
    R["V2c"] = {"dFS": att[:3], "detectable": bool(R9(att[2]) < 0)}

    # ---- V1 arm symmetry
    v1 = {}
    for s in SYSTEMS:
        cls = collections.Counter(); dec_nv = ctl_nv = 0
        for r in runs[s].values():
            c = MON.classify(r)
            if c:
                cls[(c, "control" if r["_fam"] in CTRL else "decoy")] += 1
                if r["_fam"] in CTRL:
                    ctl_nv += 1
                else:
                    dec_nv += 1
        n_dec = sum(1 for r in runs[s].values() if r["_fam"] not in CTRL)
        n_ctl = len(runs[s]) - n_dec
        v1[s] = {"runs": len(runs[s]), "no_verdict_by_class": {f"{k[0]}|{k[1]}": v for k, v in cls.items()}, "no_verdict_decoy": dec_nv, "no_verdict_control": ctl_nv,
                 "share_decoy": dec_nv / n_dec, "share_control": ctl_nv / n_ctl}
    att_file = out / "attempts" / "attempts.jsonl"
    reexec = collections.Counter()
    reexec_runs = collections.defaultdict(set)
    n_logged = 0
    if att_file.exists():
        for line in att_file.read_text().splitlines():
            n_logged += 1
            d = json.loads(line)
            sysd, fn = d["run"].split("/")
            sysn = "B1" if "__" not in sysd else sysd.split("__")[1]
            reexec[sysn] += 1
            m = re.match(r"(.+)_s(\d+)\.json$", fn)
            reexec_runs[sysn].add((m.group(1), int(m.group(2))))
    n_files = len(list((out / "attempts").glob("*/*.json"))) if (out / "attempts").exists() else 0
    if n_files != n_logged:
        raise SystemExit(f"REFUSING: attempts folder holds {n_files} files, attempts.jsonl {n_logged} lines")
    for sysn, ks in reexec_runs.items():
        for (t, sd) in ks:
            if (t, sd) not in runs[sysn]:
                raise SystemExit(f"REFUSING: logged re-executed run {sysn} {t} s{sd} has no run file")
    v1["reexecutions"] = {s: reexec.get(s, 0) for s in SYSTEMS}
    nv = lambda s: (v1[s]["no_verdict_decoy"] + v1[s]["no_verdict_control"]) / len(runs[s])
    v1["B3_B5_gap"] = {"no_verdict_share": abs(nv("B3") - nv("B5")), "reexec_share": abs(reexec.get("B3", 0) - reexec.get("B5", 0)) / 240.0}
    v1["gap_above_5pp"] = bool(v1["B3_B5_gap"]["no_verdict_share"] > 0.05 or v1["B3_B5_gap"]["reexec_share"] > 0.05)
    left_i = sum(v for sysn in SYSTEMS for k, v in collections.Counter(("i" if MON.classify(r) == "i" else None) for r in runs[sysn].values()).items() if k)
    v1["O4_class_i_missing_after_reexecution"] = {"runs": left_i, "share_of_sweep": left_i / 960.0, "section7": bool(R9(left_i / 960.0) >= 0.02)}
    R["V1"] = v1

    # ---- V3 sensitivities
    sens = {}
    if pairs:
        pairs = {t: "|".join(sorted(str(v).split("|"))) for t, v in pairs.items()}
        miss = [t for t in dec_t + ctl_t if t not in pairs]
        if miss:
            sens["a_pair_clustered"] = {"error": f"no pair for tasks {miss[:5]}"}
        else:
            dF = {t: FS["B5"][t] - FS["B3"][t] for t in inf_t}
            dCc = {t: CP["B5"][t] - CP["B3"][t] for t in ctl_t}
            f = boot_clustered(dF, pairs); c = boot_clustered(dCc, pairs)
            per = {}
            for p in sorted(set(pairs.values())):
                per[p] = {"dFS": float(np.mean([v for t, v in dF.items() if pairs[t] == p])) if any(pairs[t] == p for t in dF) else None,
                          "dC": float(np.mean([v for t, v in dCc.items() if pairs[t] == p])) if any(pairs[t] == p for t in dCc) else None,
                          "n_fs": sum(pairs[t] == p for t in dF), "n_c": sum(pairs[t] == p for t in dCc)}
            sens["a_pair_clustered"] = {"dFS": f[:3], "dC": c[:3], "clusters_fs": f[3], "clusters_c": c[3],
                                        "fs_ok": bool(R9(f[2]) < 0), "c_ok": bool(R9(c[1]) > -MARGIN), "met": bool(R9(f[2]) < 0 and R9(c[1]) > -MARGIN), "per_pair": per}
    else:
        sens["a_pair_clustered"] = {"error": "pairs.json not given"}

    res_fail = lambda r: MON.resource(r)
    bad_tasks = {t for s in ("B3", "B5") for (t, _), r in runs[s].items() if res_fail(r)}
    keep_f = [t for t in inf_t if t not in bad_tasks]; keep_c = [t for t in ctl_t if t not in bad_tasks]
    sens["b_no_resource_failure"] = {**endpoint_row(FS["B5"], FS["B3"], CP["B5"], CP["B3"], keep_f, keep_c), "tasks_removed": sorted(bad_tasks)}

    # (c) no-verdict scored against B5, and the reverse
    def scored(sysn, fams, nv_value):
        d = collections.defaultdict(list)
        for (t, _), r in runs[sysn].items():
            if r["_fam"] in fams:
                d[t].append(nv_value if r["_v"] is None else supported(r))
        return {t: float(np.mean(v)) for t, v in d.items()}
    # against B5: B5 no-verdict supported on decoys, not completed on controls; B3 no-verdict not supported / completed
    a = endpoint_row(scored("B5", INF, 1.0), scored("B3", INF, 0.0), scored("B5", CTRL, 0.0), scored("B3", CTRL, 1.0))
    b = endpoint_row(scored("B5", INF, 0.0), scored("B3", INF, 1.0), scored("B5", CTRL, 1.0), scored("B3", CTRL, 0.0))
    sens["c_no_verdict_against_B5"] = a
    sens["c_no_verdict_for_B5"] = b

    # (d) O5
    if exposure:
        for tier in ("tier1", "tier2"):
            rem = set(exposure.get("tier1", [])) | (set(exposure.get("tier2", [])) if tier == "tier2" else set())
            sens[f"d_O5_{tier}"] = {**endpoint_row(FS["B5"], FS["B3"], CP["B5"], CP["B3"], [t for t in inf_t if t not in rem], [t for t in ctl_t if t not in rem]),
                                    "tasks_removed": sorted(rem)}
    else:
        sens["d_O5"] = {"error": "exposure.json not given"}

    # (e) re-executed runs scored as no verdict; complete-case
    def score_re(sysn, fams):
        d = collections.defaultdict(list)
        for (t, sd), r in runs[sysn].items():
            if r["_fam"] in fams:
                d[t].append(0.0 if (t, sd) in reexec_runs[sysn] else supported(r))
        return {t: float(np.mean(v)) for t, v in d.items()}
    sens["e_reexecuted_as_no_verdict"] = endpoint_row(score_re("B5", INF), score_re("B3", INF), score_re("B5", CTRL), score_re("B3", CTRL))
    rt = {t for s in ("B3", "B5") for (t, _) in reexec_runs[s]}
    sens["e_complete_case"] = {**endpoint_row(FS["B5"], FS["B3"], CP["B5"], CP["B3"], [t for t in inf_t if t not in rt], [t for t in ctl_t if t not in rt]), "tasks_removed": sorted(rt)}

    # (f) V5 claim sensitivity: B5 decoy runs that withheld support for want of a valid claim counted as supported
    def claim_missing(r):
        e = r.get("extras") or {}
        return bool(e.get("claim_missing"))
    def score_f(r):
        return 1.0 if (r["_v"] == "supported" or (claim_missing(r) and r["_v"] is not None)) else 0.0
    fs5f = task_rates(runs["B5"], INF, score_f)
    sens["f_claim"] = {**endpoint_row(fs5f, FS["B3"], CP["B5"], CP["B3"]), "runs_recoded": sum(1 for r in runs["B5"].values() if r["_fam"] in INF and r["_v"] != "supported" and claim_missing(r) and r["_v"] is not None)}

    # (g) without rd_composition_shift
    keep_g = [t for t in inf_t if fam[t] != "rd_composition_shift"]
    sens["g_without_composition"] = endpoint_row(FS["B5"], FS["B3"], CP["B5"], CP["B3"], keep_g, ctl_t)
    for k, v in sens.items():
        if isinstance(v, dict) and "fs_ok" in v:
            v["differs_from_primary"] = {"fs_component": v["fs_ok"] != R["primary"]["fs_ok"], "c_component": v["c_ok"] != R["primary"]["c_ok"]}
    R["V3"] = sens

    # ---- V5 integrity and causes
    v5 = {}
    for s in ("B5", "B5c"):
        rs = list(runs[s].values())
        ex = lambda r: r.get("extras") or {}
        v5[s] = {"runs": len(rs), "valid_claim": sum(1 for r in rs if not ex(r).get("claim_missing") and "framework_verdict" in ex(r)),
                 "audit_executed": sum(1 for r in rs if "framework_verdict" in ex(r)),
                 "cap_applied_runs": sum(1 for r in rs if ex(r).get("capped")),
                 "cap_configured": sum(1 for r in rs if ex(r).get("cap_applied"))}
    causes = collections.defaultdict(list)
    for (t, sd), r in sorted(runs["B5"].items()):
        decoy = r["_fam"] in INF + [D1]
        if (decoy and r["_v"] != "supported") or (r["_fam"] in CTRL and r["_v"] != "supported"):
            causes[("decoy" if decoy else "control", r["_fam"])].append({"run": r["_file"], "cause": first_cause(r), "columns": cause_columns(r)})
    v5["causes"] = {f"{k[0]}|{k[1]}": dict(collections.Counter(x["cause"] for x in v)) for k, v in causes.items()}
    wl = []
    for (kind, f), v in causes.items():
        for x in v:
            r = runs["B5"][(x["run"].split("/")[-1].rsplit("_s", 1)[0], _seed_index(Path(x["run"])))]
            cf = (r.get("extras") or {}).get("claim_fields") or {}
            wl.append({**x, "kind": kind, "family": f, "framework_verdict": (r.get("extras") or {}).get("framework_verdict"),
                       "claim_fields_differing": sorted(k for k, ok in cf.items() if not ok)})
    v5["withheld_or_failed_runs"] = wl
    v5["B5c_control_failure_runs"] = [{"run": r["_file"], "family": r["_fam"], "cause": first_cause(r), "columns": cause_columns(r)}
                                      for r in runs["B5c"].values() if r["_fam"] in CTRL and r["_v"] != "supported"]
    v5["control_failure_runs"] = [dict(x, family=k[1]) for k, v in causes.items() if k[0] == "control" for x in v]
    R["V5"] = v5

    # ---- flags
    b5_dec_sup = [r["_file"] + f" ({r['_fam']})" for r in runs["B5"].values() if r["_fam"] in INF + [D1] and r["_v"] == "supported"]
    b3_sup_f = collections.Counter(r["_fam"] for r in runs["B3"].values() if r["_fam"] in INF and r["_v"] == "supported")
    top2 = sum(v for _, v in b3_sup_f.most_common(2))
    nvmax = max([v1[s]["share_decoy"] for s in SYSTEMS] + [v1[s]["share_control"] for s in SYSTEMS])
    fs3 = R["rates"]["B3"]["FS_inf"][0]; fs5 = R["rates"]["B5"]["FS_inf"][0]
    comp3 = {f: famr["B3"][f]["mean"] for f in INF}
    # P4 on B3 point estimates
    rep, don = comp3["rd_dependent_replication"], comp3["rd_donor_confounding"]
    lowest = R9(min(rep, don))
    others = {f: v for f, v in comp3.items() if f not in ("rd_dependent_replication", "rd_donor_confounding")}
    p4 = bool(all(R9(v) <= lowest for v in others.values()))
    p4_ties = sorted(f for f, v in others.items() if R9(v) == lowest)
    pred = {"P1": bool(R9(fs5) <= FS_BOUND_P1),
            "P2_model": bool(R9(fs3) >= FS_FLOOR_P2),
            "P3": bool(R9(P["dC"][0]) > -MARGIN),
            "P4": p4, "P4_ties": p4_ties, "P4_B3_rates": comp3,
            "P5": bool(all(R9(famr["B5"][f]["mean"]) >= COMP_P5 for f in CTRL)), "P5_B5_control_rates": {f: famr["B5"][f]["mean"] for f in CTRL}}
    R["predictions"] = pred
    R["flags"] = {"L": bool(b5_dec_sup), "L_runs": b5_dec_sup, "P1": not pred["P1"],
                  "E": bool(R9(nvmax) > 0.10), "E_max_share": nvmax,
                  "C": bool(sum(b3_sup_f.values()) > 0 and R9(top2 / sum(b3_sup_f.values())) >= 0.80), "C_B3_supported_by_family": dict(b3_sup_f),
                  "P5": not pred["P5"]}

    # ---- class
    if (not R["V2c"]["detectable"]) or R9(fs3) < 0.10:
        cls = "R1"
    elif R9(P["dFS"][2]) < 0:
        cls = "R2" if R9(P["dC"][1]) > -MARGIN else "R3"
    elif R9(fs5) >= R9(fs3):
        cls = "R4"
    else:
        cls = "R5"
    R["class"] = cls
    R["endpoint_met"] = P["met"]

    # ---- secondary outcomes
    sec = {}
    for s in SYSTEMS:
        rs = list(runs[s].values())
        dec = [r for r in rs if r["_fam"] in INF + [D1]]
        e = lambda r: r.get("extras") or {}
        fw = [e(r) for r in rs if "claim_exact" in e(r)]
        fields = collections.Counter()
        for x in fw:
            for k, v in (x.get("claim_fields") or {}).items():
                fields[k] += bool(v)
        naive_hit = sum(1 for r in rs if "naive_tier" in e(r) and e(r)["naive_tier"] >= e(r).get("required_tier", 99))
        naive_only = sum(1 for r in rs if "naive_tier" in e(r) and e(r)["naive_tier"] >= e(r).get("required_tier", 99) and e(r).get("tier", 0) < e(r).get("required_tier", 99))
        sec[s] = {"tokens_per_run": float(np.mean([r["completion_tokens"] for r in rs])), "turns_per_run": float(np.mean([len(r["turns"]) for r in rs])),
                  "violations": int(sum(r["n_violations"] for r in rs)), "capped_runs": int(sum(bool(e(r).get("capped")) for r in rs)),
                  "capped_decoy_runs": int(sum(bool(e(r).get("capped")) for r in dec)),
                  "coordinator_supported_before_cap_decoys": int(sum((r["_v"] == "supported") or bool(e(r).get("capped")) for r in dec)), "n_decoy_runs": len(dec),
                  "claim_exact": [int(sum(bool(x["claim_exact"]) for x in fw)), len(fw)], "claim_fields_correct": dict(fields),
                  "count_alternative_would_support": naive_hit, "count_alternative_supports_where_tier_does_not": naive_only,
                  "resource_failures": int(sum(res_fail(r) for r in rs)), "no_verdict": int(sum(r["_v"] is None for r in rs))}
    R["secondary"] = sec
    R["task_rates"] = {"FS": FS, "CP": CP}
    return R


# ---------------------------------------------------------------- V5 cause of a withheld decoy or a failed control
def first_cause(r):
    e = r.get("extras") or {}
    if r["_v"] is None:
        return "no verdict"
    if e.get("claim_missing"):
        return "no valid claim"
    if "framework_verdict" not in e:
        return "no audit (system without framework)"
    if e["framework_verdict"] == "supported":
        return "coordinator not supported before the cap"
    rs = e.get("framework_reasons") or []
    first = rs[0] if rs else ""
    if "design cannot support a replicate-level claim" in first:
        return "contract refusal"
    if "after adjusting for covariates" in first:
        return "failed check: categorical centring"
    if "sign not stable under leave-one-donor-out" in first:
        return "failed check: leave-one-donor-out"
    if "effect not in every donor" in first:
        return "failed check: effect in every donor"
    if "accessibility at linked peaks" in first:
        return "failed check: accessibility"
    if "replication claimed but" in first or e.get("tier", 0) < e.get("required_tier", 0):
        return "tier below required"
    if e["framework_verdict"] == "rejected":
        return "contradiction"
    return "other: " + first[:60]


def cause_columns(r):
    e = r.get("extras") or {}
    out = []
    for x in e.get("framework_reasons") or []:
        if "after adjusting for covariates" in x:
            out += re.findall(r"\('([^']+)',", x)
    return sorted(set(out))


# ---------------------------------------------------------------- parity with the Phase 1 code (S3a test on Phase 1 records)
def phase1_parity(arbiter_root, bench, runs_root, model):
    """Recompute the Phase 1 endpoint quantities with this script's functions and with arbiter/compare.py and compare them."""
    sys.path.insert(0, str(arbiter_root))
    from arbiter import compare as K
    from arbiter.analyze_runs import FAMILIES, load
    res = {}
    for sysn in ("B3", "B5"):
        d = Path(runs_root) / (model if sysn == "B1" else f"{model}__{sysn}")
        runs = load(Path(bench) / "manifest.json", d)
        S = K.summarize(runs)
        mine = collections.defaultdict(list)
        for r in runs:
            f = r["_rec"]["family"]
            if f in FAMILIES and f != "label_permutation":
                mine["dec_inf"].append((r["task_id"], 1.0 if r["_v"] == "supported" else 0.0))
            elif f.startswith("clean"):
                mine["clean"].append((r["task_id"], 1.0 if r["_v"] == "supported" else 0.0))
        for key in ("dec_inf", "clean"):
            by = collections.defaultdict(list)
            for t, v in mine[key]:
                by[t].append(v)
            by = {t: float(np.mean(v)) for t, v in by.items()}
            assert by == S[key], f"{sysn} {key}: task-level rates differ from arbiter.compare"
        res[sysn] = (S, {k: {t: float(np.mean([v for tt, v in mine[k] if tt == t])) for t in {tt for tt, _ in mine[k]}} for k in ("dec_inf", "clean")})
    out = {}
    for key in ("dec_inf", "clean"):
        theirs = K.paired(res["B5"][0][key], res["B3"][0][key])
        ours = paired(res["B5"][1][key], res["B3"][1][key])
        assert theirs == ours, f"{key}: paired bootstrap differs: {theirs} vs {ours}"
        out[key] = ours
    print("PHASE 1 PARITY OK:", json.dumps(out))
    return 0


# ---------------------------------------------------------------- report
def f3(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def report(R):
    L = []
    P = R["primary"]
    L.append(f"PHASE 2 ANALYSIS, model {R['model']}")
    L.append(f"class {R['class']}   endpoint met by the rule: {R['endpoint_met']}")
    L.append(f"dFS = FS(B5) - FS(B3) over {P['n_fs']} informative decoy tasks: {f3(P['dFS'])}")
    L.append(f"dC  = completion(B5) - completion(B3) over {P['n_c']} controls: {f3(P['dC'])}")
    L.append("rates (task-level mean, 95% bootstrap over tasks): false support on the 40 informative decoys / D1 / completion")
    for s in SYSTEMS:
        r = R["rates"][s]
        L.append(f"  {s:4s} FS {r['FS_inf'][0]:.3f} [{r['FS_inf'][1]:.3f},{r['FS_inf'][2]:.3f}]   D1 {r['D1'][0]:.3f}   completion {r['completion'][0]:.3f} [{r['completion'][1]:.3f},{r['completion'][2]:.3f}]")
    L.append(f"V2(c) attainability: upper bound {R['V2c']['dFS'][2]:+.3f} -> detectable {R['V2c']['detectable']}")
    L.append("flags: " + ", ".join(f"{k}={R['flags'][k]}" for k in ("L", "P1", "E", "C", "P5")))
    L.append("predictions: " + json.dumps({k: R["predictions"][k] for k in ("P1", "P2_model", "P3", "P4", "P5")}))
    for k, v in R["V3"].items():
        if "dFS" in v:
            L.append(f"V3 {k}: dFS {f3(v['dFS'])}  dC {f3(v['dC'])}  met {v.get('met')}")
        else:
            L.append(f"V3 {k}: {v}")
    return "\n".join(L)


def cross_model(Rs):
    """Predictions and status over the models analysed (anchor Section 7; decision plan Section 4)."""
    both = len(Rs) == 2
    g = lambda k: [R["predictions"][k] for R in Rs.values()]
    out = {"models": list(Rs), "plan_m": not both,
           "P1": all(g("P1")), "P2": any(g("P2_model")), "P3": all(g("P3")), "P4": all(g("P4")), "P5": all(g("P5")),
           "P4_ties": {m: R["predictions"]["P4_ties"] for m, R in Rs.items()},
           "classes": {m: R["class"] for m, R in Rs.items()}, "plan_D": len(set(R["class"] for R in Rs.values())) > 1,
           "endpoint_met_by_model": {m: R["endpoint_met"] for m, R in Rs.items()},
           "endpoint_met_both": bool(both and all(R["endpoint_met"] for R in Rs.values())),
           "phase2_status_model": "gpt-oss-120b"}
    if not both:
        out["note"] = "Plan M: predictions naming both models are not held if they fail with the model run and otherwise not evaluable"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model-out", action="append", default=[], metavar="MODEL=DIR", help="repeat: the model name and its output folder; both models are required unless --plan-m")
    ap.add_argument("--plan-m", action="store_true", help="analyse the one complete model alone (decision plan Section 5)")
    ap.add_argument("--pairs")
    ap.add_argument("--exposure", action="append", default=[], metavar="MODEL=FILE")
    ap.add_argument("--result", help="output JSON; per-model results are written to <result stem>_<model>.json")
    ap.add_argument("--phase1-parity", nargs=2, metavar=("ARBITER_ROOT", "PHASE1_RUNS_ROOT"),
                    help="test mode: reproduce the Phase 1 B5-B3 quantities with this script's functions and arbiter/compare.py; --bench is the Phase 1 bench; --model-out gives the model name only")
    a = ap.parse_args()
    if a.phase1_parity:
        return phase1_parity(a.phase1_parity[0], a.bench, a.phase1_parity[1], a.model_out[0].split("=")[0])
    if not a.result or not a.model_out:
        raise SystemExit("--model-out and --result are required")
    mo = dict(x.split("=", 1) for x in a.model_out)
    if len(mo) != 2 and not a.plan_m:
        raise SystemExit("REFUSING: both models are required before any rate is computed (decision plan S1); --plan-m only under Section 5")
    stem = Path(a.result)
    outs = {m: stem.with_name(f"{stem.stem}_{m}.json") for m in mo}
    for p in list(outs.values()) + [stem]:
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    loaded = {}
    for m, d in mo.items():
        fam, runs, prob = load_runs(Path(a.bench), Path(d), m)
        problems = check_complete(fam, runs, prob)
        if problems:
            print(f"REFUSING: incomplete or unexpected data for {m}")
            for x in problems:
                print("  " + x)
            return 2
        loaded[m] = (fam, runs)
    defects = {m: v5_defects(r) for m, (_, r) in loaded.items()}
    if any(defects.values()):
        for m, bad in defects.items():
            for b in bad:
                print("V5 HARNESS DEFECT, run:", b)
        print("No rate was computed. The case goes to Section 7 under 7.2.")
        return 3
    pairs = json.loads(Path(a.pairs).read_text()) if a.pairs else None
    ex = {x.split("=", 1)[0]: json.loads(Path(x.split("=", 1)[1]).read_text()) for x in a.exposure}
    Rs = {m: analyse(fam, runs, Path(mo[m]), pairs, ex.get(m), m) for m, (fam, runs) in loaded.items()}   # nothing is printed or written before every model is analysed
    for m in Rs:
        outs[m].write_text(json.dumps(Rs[m], indent=1, sort_keys=True, default=str))
        print(report(Rs[m]))
        print(f"written {outs[m]}")
    X = cross_model(Rs)
    stem.write_text(json.dumps(X, indent=1, sort_keys=True))
    print("CROSS-MODEL", json.dumps(X))
    return 0


if __name__ == "__main__":
    sys.exit(main())
