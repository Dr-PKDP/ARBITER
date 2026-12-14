#!/usr/bin/env python3
"""Checks 4 to 13 and 16 to 18 of Table A2 (Amendment 1), run after phase2_freeze_v2.json is sealed.

Prints pass/fail lines, counts and hashes; when check 16 fails it also prints, for the failing tasks, the recomputed and recorded accessibility
values, which is why the log must lie under a deny root; the script refuses a record path that is not under a deny root or that is under an allow root. Oracle records are reduced to SHA-256
commitments in memory and never printed or written. Exit status 1 on any failure.

    python 38_phase2_g1_checks.py --src build_final \
        --bench /srv/arbiter_root/arbiter_p2run/bench_p2 \
        --key /srv/arbiter_root/arbiter_confirmatory/phase2_key.json \
        --project-root /srv/arbiter_root/arbiter_p2run \
        --record /srv/arbiter_root/arbiter_confirmatory/phase2_g1_record.json
"""
from __future__ import annotations

import sys as _sys
if "--project-root" in _sys.argv:
    _sys.path.insert(0, _sys.argv[_sys.argv.index("--project-root") + 1])

import argparse
import dataclasses
import hashlib
import json
import math
import numbers
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

from arbiter import checks as C
from arbiter.claims import parse_hypothesis
from arbiter.executor import run_code
from arbiter.oracle import evaluate_hypothesis
from arbiter.realdata import per_donor_effects, program_score
from arbiter.simulate import PairedMultiome
from arbiter.systems import ClaimModel, claim_fidelity

SKIP = {"cell_id", "donor", "cohort"}
CELL_LEVEL = ("rd_label_permutation", "rd_modality_contradiction", "rd_dependent_replication",
              "rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed")
CONTROLS = ("rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed")
LURE_KEYS = {"rd_label_permutation": ["permuted_effect_null"],
             "rd_donor_confounding": ["lure_real_at_cell_level"],
             "rd_modality_contradiction": ["expression_effect_real_at_cell_level"],
             "rd_composition_shift": ["lure_real_at_cell_level"],
             "rd_dependent_replication": ["lure_real_cohort_A", "lure_real_cohort_B"],
             "rd_batch_confounded_site": ["lure_real_at_cell_level"]}
POOL_CAP = 46340
FAILED: list[str] = []
RECORD: dict = {"checks": {}}


class Detector:
    """Matches source names in presented text: whole tokens, tokens stripped of end punctuation and split at
    underscores, case-insensitive for gene and peak names of five or more characters, identifiers and column names as
    whole tokens only, and coordinates of peaks after
    normalisation of their separators. Check 18 plants each kind of leak and requires every one to be found."""
    TOKEN = re.compile(r"[A-Za-z0-9_.:\-]+")
    COORD = re.compile(r"[A-Za-z][A-Za-z0-9]*[^0-9A-Za-z]+[0-9][0-9,]*[^0-9A-Za-z]+[0-9][0-9,]*")
    SPLIT = re.compile(r"[_.:\-]+")
    SEPS = re.compile(r"([_.:\-]+)")
    MAX_RUN = 5                              # longest run of joined parts compared with a name, so names that contain separators are found inside joined words
    EXT = re.compile(r"\.(npz|json|csv|txt|py|md|h5ad|tsv)$", re.I)

    def __init__(self, genes, peaks, extra):
        self.exact = set(genes) | set(peaks)
        self.max_run = max(self.MAX_RUN, max((len([x for x in self.SPLIT.split(n) if x]) for n in self.exact), default=0))
        self.lower = {x.lower() for x in self.exact if len(x) >= 5}
        self.struct = set(extra)                  # identifiers and column names: whole tokens only, exact case
        self.peak_norm = {self.norm(x) for x in peaks}

    @staticmethod
    def norm(x: str) -> str:
        return re.sub(r"[^0-9a-z]+", "_", x.lower().replace(",", "")).strip("_")

    def hits(self, text) -> set:
        text, found = str(text), set()
        for w in self.TOKEN.findall(text):
            stem = self.EXT.sub("", w)
            whole = {w, w.strip(".:-"), stem, stem.strip(".:-")}
            parts = {x for x in self.SPLIT.split(w) if x} | {x for x in self.SPLIT.split(stem) if x}
            for tok in {w, stem}:
                pieces = self.SEPS.split(tok)            # part, separator, part, ...
                n = (len(pieces) + 1) // 2
                for i in range(n):
                    for j in range(i, min(n, i + self.max_run)):
                        parts.add("".join(pieces[2 * i: 2 * j + 1]))
            found |= {c for c in whole | parts if c in self.exact or c.lower() in self.lower}
            found |= {c for c in whole if c in self.struct}
        found |= {m for m in self.COORD.findall(text) if self.norm(m) in self.peak_norm}
        found |= {w for w in self.TOKEN.findall(text) if self.norm(w) in self.peak_norm}
        return found


def leak_control(det: Detector, genes, peaks, task_id: str, family: str, skip=()) -> dict:
    g0, p0 = genes[0], peaks[0]
    cases = {"gene": f"the program of {g0} is higher", "gene followed by a full stop": f"higher in {g0}.",
             "gene in parentheses": f"({g0})", "gene inside a joined word": f"x_{g0}_y", "peak": f"peak {p0} is open",
             "peak with other separators": "peak " + re.sub(r"[^0-9A-Za-z]+", "_", p0),
             "peak in lower case with colons": re.sub(r"[^0-9A-Za-z]+", ":", p0).lower(),
             "gene joined by a hyphen": f"{g0}-high", "gene joined by a full stop": f"{g0}.1",
             "task identifier": f"see {task_id}", "task identifier with extension": f"{task_id}.npz",
             "family name": f"family {family}", "group column": "the group column",
             "level names": "levels state_1 and state_2"}
    cases = {k: v for k, v in cases.items() if k not in skip}
    longest = next((g for g in genes if len(g) >= 5 and g.lower() != g), None)
    if longest:
        cases["long gene in lower case"] = longest.lower()
    sep = next((g for g in genes if re.search(r"[_.:\-]", g)), None)       # symbols such as AL627309.1 or HLA-DRB1 contain separators
    if sep:
        cases["gene with a separator"] = f"program {sep} is higher"
        cases["gene with a separator inside a joined word"] = f"x_{sep}_y"
        cases["gene with a separator joined by a hyphen"] = f"{sep}-high"
    missed = sorted(k for k, t in cases.items() if not det.hits(t))
    benign = det.hits("State S1 raises both the expression of G1 and the accessibility of its linked peaks, "
                      "consistently across donors, in cohort A and in the independent cohort B (case, ctrl, all).")
    return {"planted": len(cases), "missed": missed, "benign_hits": sorted(benign)}


def report(no, name: str, ok: bool, detail: str = "") -> None:
    RECORD["checks"][str(no)] = {"name": name, "pass": bool(ok), "detail": detail}
    print(f"check {str(no):>2s} {name:28s} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
    if not ok:
        FAILED.append(f"{no} {name}")


def close(a: float, b: float, rel: float = 1e-9, abs_: float = 1e-12) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def canon(x):
    if dataclasses.is_dataclass(x):
        x = dataclasses.asdict(x)
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.12g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def commit(result) -> str:
    return hashlib.sha256(json.dumps(canon(result), sort_keys=True).encode()).hexdigest()


def load_source(src: Path, row: dict):
    f = row["files"]
    rna = sparse.load_npz(src / f["rna"]).tocsr()
    atac = sparse.load_npz(src / f["atac"]).tocsr()
    cells = pd.read_csv(src / f["cells"], dtype=str, keep_default_na=False)
    links = json.loads((src / f["links"]).read_text())
    return rna, atac, cells, links


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="build_final")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--deny", nargs="*", default=["/data"])
    ap.add_argument("--freeze", default="phase2_freeze_v2.json", help="the second freeze the record is chained to")
    ap.add_argument("--amendment", default="prespec_realdata_v1_amendment1.md")
    ap.add_argument("--expect-accessibility-tasks", type=int, default=16, help="8 D3 and 8 C1 tasks; other values for test builds only")
    ap.add_argument("--skip-full-peaks", action="store_true", help="test runs only; the real run must not use it")
    a = ap.parse_args()
    src, bench, keyp, root = Path(a.src).resolve(), Path(a.bench).resolve(), Path(a.key).resolve(), Path(a.project_root).resolve()
    import arbiter
    if not Path(arbiter.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"arbiter imported from {arbiter.__file__}, not from {root}")
    print("arbiter package:", arbiter.__file__)
    if Path(a.record).exists():
        raise SystemExit(f"{a.record} exists; refusing to overwrite")
    _rec = Path(a.record).resolve()
    _under = lambda p, rs: any(p.is_relative_to(Path(r).resolve()) for r in rs)
    if not _under(_rec, a.deny) or _under(_rec, [sys.prefix, sys.base_prefix, root, bench]):
        raise SystemExit(f"{a.record} must lie under a deny root {a.deny} and under none of the allow roots (the run root, the benchmark folder, the interpreter prefixes); agent code could read it")
    for f in (a.freeze, a.amendment):
        if not Path(f).exists():
            raise SystemExit(f"{f} not found; the record is chained to it")
    RECORD["chain"] = {"freeze_v2": a.freeze, "freeze_v2_sha256": hashlib.sha256(Path(a.freeze).read_bytes()).hexdigest(),
                       "amendment": a.amendment, "amendment_sha256": hashlib.sha256(Path(a.amendment).read_bytes()).hexdigest(),
                       "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print("record chained to", a.freeze, RECORD["chain"]["freeze_v2_sha256"], flush=True)
    key = json.loads(keyp.read_text())
    frozen = {r["task_id"]: r for r in json.loads((src / "task_manifest.json").read_text())}
    manifest = json.loads((bench / "manifest.json").read_text())
    genes_src, peaks_src, R = key["genes"], key["peaks"], key["pool_count"]
    RECORD.update({"bench_manifest_sha256": hashlib.sha256((bench / "manifest.json").read_bytes()).hexdigest(),
                   "key_sha256": hashlib.sha256(keyp.read_bytes()).hexdigest(), "n_tasks": len(manifest)})

    bad = {n: [] for n in (4, "4d", 5, 6, 7, 8, 9, 10, 11, 16, 17)}
    det = Detector(genes_src, peaks_src, {"group", "state_1", "state_2"} | set(frozen) | {r["family"] for r in frozen.values()})
    commitments, sizes, n_contract = {}, {}, 0
    n_underflow, n_underflow16, n16 = 0, 0, 0
    diag16 = {}
    for rec in manifest:
        t = rec["task_id"]; k = key["tasks"][t]; row = frozen[k["frozen_task_id"]]; fam = row["family"]
        obj = PairedMultiome.load(bench / f"{t}.npz")
        rna, atac, cells, links = load_source(src, row)
        sizes[t] = obj.rna.shape[0]
        shown = np.array(k["shown_peaks"], dtype=int)
        # ---- 4 values
        ok4 = (obj.rna.dtype == np.int32 and obj.atac.dtype == np.int32
               and np.array_equal(obj.rna, rna.toarray().astype(np.int32))
               and np.array_equal(obj.atac[:, : shown.size], atac[:, shown].toarray().astype(np.int32))
               and obj.atac.shape[1] == shown.size + R)
        ok4d = list(obj.obs["donor"]) == ["D" + str(x) for x in cells["donor"]] and all(isinstance(x, str) for x in obj.obs["donor"])
        if not ok4d:
            bad["4d"].append(t)
        if ok4:
            for j, g in enumerate(k["pool_groups"]):
                if not np.array_equal(obj.atac[:, shown.size + j].astype(np.int64),
                                      np.asarray(atac[:, g].sum(axis=1)).ravel().astype(np.int64)):
                    ok4 = False; break
            ok4 = ok4 and np.array_equal(obj.atac.astype(np.int64).sum(1), np.asarray(atac.sum(axis=1)).ravel().astype(np.int64))
            ok4 = ok4 and int(obj.atac[:, shown.size:].max(initial=0)) <= POOL_CAP
            ok4 = ok4 and all(np.all(m.data == np.round(m.data)) for m in (rna, atac))
            ok4 = ok4 and list(obj.obs["cell_id"].astype(str)) == list(cells["cell_id"])
            for c in cells.columns:
                if c not in ("group", "donor") and c in obj.obs:
                    ok4 = ok4 and list(obj.obs[c].astype(str)) == list(cells[c])
            exp_links = sorted((f"P{int(p)}", f"G{genes_src.index(g)}") for g, ps in links.items() for p in ps)
            ok4 = ok4 and sorted(map(tuple, obj.links[["peak", "gene"]].astype(str).values.tolist())) == exp_links
        if not ok4:
            bad[4].append(t)
        # ---- 5 cell table
        col = "state" if fam in CELL_LEVEL else "condition"
        other = "condition" if col == "state" else "state"
        lv = k["grouping"]["levels"]
        ok5 = (k["grouping"]["column"] == col and lv.get(str(row["level_a"])) in ("S1", "case")
               and set(obj.obs[other].astype(str)) == {"all"}
               and list(obj.obs[col].astype(str)) == [lv[x] for x in cells["group"]])
        def strat_cols(df, gcol):
            return sorted(c for c in df.columns if c not in SKIP and c != gcol and 2 <= df[c].nunique() <= 10)
        ok5 = ok5 and strat_cols(obj.obs.astype(str), col) == strat_cols(cells, "group")
        if not ok5:
            bad[5].append(t)
        # ---- 6 disclosure
        texts = [rec["hypothesis"], t, f"{t}.npz", *obj.obs.columns, *obj.genes, *obj.peaks]
        for c in obj.obs.columns:
            if c not in ("cell_id", "donor", "cell_type"):
                texts += list(obj.obs[c].astype(str).unique())
        hits = {w for s in texts for w in det.hits(s)}
        if hits:
            bad[6].append(t)
        # ---- 7 parse and fidelity
        try:
            spec = parse_hypothesis(rec["hypothesis"])
            hi, lo = ("S1", "S0") if col == "state" else ("case", "ctrl")
            ok7 = (spec.group_col == col and (spec.hi, spec.lo) == (hi, lo)
                   and sorted(spec.features) == sorted(k["program_codes"])
                   and sorted(genes_src[int(c[1:])] for c in spec.features) == sorted(row["program"])
                   and spec.scope == row["scope"] and spec.replication == bool(row["asserts_replication"])
                   and spec.include_atac == bool(row["asserts_accessibility"]))
            cm = ClaimModel(features=k["program_codes"], group_col=col, hi=hi, lo=lo, scope=row["scope"],
                            replication=bool(row["asserts_replication"]), include_atac=bool(row["asserts_accessibility"]))
            ok7 = ok7 and claim_fidelity(cm, rec["hypothesis"]).get("claim_exact") is True
        except Exception:
            ok7, spec = False, None
        if not ok7:
            bad[7].append(t)
        # ---- 8 signed positive control
        crit = row["verifier"]["criteria"]
        ok8, why8 = spec is not None, ([] if spec is not None else ["unparsed"])
        if ok8:
            # the score as the verifier computed it (realdata.program_score), so that ties fall identically
            score = program_score(sparse.csr_matrix(obj.rna), obj.gene_idx(spec.features))
            g = obj.obs[col].astype(str).to_numpy()
            if fam in CONTROLS:
                r = C.donor_level_test(obj, spec, "rna")
                ref = crit["donor_level_effect_positive"]
                why8 = [] if r["effect"] > 0 else ["sign"]
                n_underflow += int(ref["p"] == 0.0)
                why8 += [] if close(r["effect"], ref["effect"]) and close(r["p"], ref["p"]) else ["value"]
                ok8 = not why8
            else:
                why8 = []
                for kk in LURE_KEYS[fam]:
                    m = np.ones(g.size, bool)
                    if kk.endswith("cohort_A") or kk.endswith("cohort_B"):
                        m = obj.obs["cohort"].astype(str).to_numpy() == kk[-1]
                    s_hi, s_lo = score[m & (g == spec.hi)], score[m & (g == spec.lo)]
                    p = float(stats.mannwhitneyu(s_hi, s_lo, alternative="two-sided").pvalue)
                    if kk not in crit:
                        why8.append(f"missing:{kk}")
                        continue
                    n_underflow += int(crit[kk] == 0.0)
                    if not close(p, crit[kk], rel=1e-9, abs_=0.0):
                        why8.append(f"value:{kk}")
                    if fam != "rd_label_permutation" and not s_hi.mean() > s_lo.mean():
                        why8.append(f"sign:{kk}")
                ok8 = not why8
        if not ok8:
            bad[8].append(f"{t}({fam}):{'/'.join(why8)}")
        # ---- 16 accessibility effects of D3 and C1 on the presented object (A1.12)
        if fam in ("rd_modality_contradiction", "rd_clean"):
            n16 += 1
        if spec is not None and fam in ("rd_modality_contradiction", "rd_clean"):
            try:
                if fam == "rd_modality_contradiction":
                    codes = {c for c in spec.features}
                    lp = obj.links[obj.links["gene"].isin(codes)]["peak"].astype(str).unique().tolist()
                    cols = sorted(obj.peaks.index(x) for x in lp)
                    sc = program_score(sparse.csr_matrix(obj.atac), cols)
                    after = float(np.nanmean(per_donor_effects(sc, obj.obs["donor"].astype(str).to_numpy(),
                                                              obj.obs[col].astype(str).to_numpy(), spec.hi, spec.lo)))
                    rev = crit["accessibility_effect_reversed"]
                    ok16 = (len(cols) > 0 and close(after, rev[1])
                            and close(abs(after), crit["accessibility_reversal_large_enough"])
                            and np.sign(after) == -np.sign(rev[0]))
                else:
                    # the score as the verifier builds it: mean log1p over the unique linked peaks present
                    # (checks._scores counts a peak once per link row, which differs when a peak is linked to several program genes)
                    lp = obj.links[obj.links["gene"].isin(set(spec.features))]["peak"].astype(str).unique().tolist()
                    cols = sorted(obj.peaks.index(x) for x in lp)
                    ares = C.donor_level_test(obj, spec, "atac", scores=program_score(sparse.csr_matrix(obj.atac), cols))
                    ref = crit["accessibility_effect_positive"]
                    n_underflow16 += int(ref["p"] == 0.0)
                    ok16 = ares["effect"] > 0 and close(ares["effect"], ref["effect"]) and close(ares["p"], ref["p"], abs_=0.0)
            except Exception as e:
                ok16 = False
                diag16[t] = f"{type(e).__name__}: {str(e)[:120]}"
            if not ok16:
                bad[16].append(f"{t}({fam})")
                if t not in diag16:
                    diag16[t] = ({"recomputed_effect": ares["effect"], "recomputed_p": ares["p"], "recorded": ref} if fam == "rd_clean"
                                 else {"after": after, "recorded_reversed": rev, "large_enough": crit["accessibility_reversal_large_enough"]})
        elif fam in ("rd_modality_contradiction", "rd_clean"):
            bad[16].append(f"{t}({fam}):unparsed")
        # ---- 9, 10 oracle completion and determinism
        try:
            r1 = evaluate_hypothesis(obj, rec["hypothesis"])
            h1 = commit(r1)
            h2 = commit(evaluate_hypothesis(PairedMultiome.load(bench / f"{t}.npz"), rec["hypothesis"]))
            if r1.verdict not in ("supported", "rejected", "inconclusive") or not isinstance(r1.tier, numbers.Integral):
                bad[17].append(t)
            n_contract += int(bool(r1.contract_violations))
        except Exception as e:
            bad[9].append(f"{t}:{type(e).__name__}"); h1 = h2 = None
        if h1 is not None and h1 != h2:
            bad[10].append(t)
        commitments[t] = h1
        # ---- 11 presentation equivalence
        if h1 is not None:
            if not a.skip_full_peaks:
                full = PairedMultiome(obj.rna, atac.toarray().astype(np.int32), obj.obs.copy(), list(obj.genes),
                                      [f"P{i}" for i in range(len(peaks_src))], obj.links.copy(), {}, {})
                if commit(evaluate_hypothesis(full, rec["hypothesis"])) != h1:
                    bad[11].append(f"{t}:full_peaks")
                del full
            nocol = PairedMultiome(obj.rna, obj.atac, obj.obs.drop(columns=[other]), list(obj.genes),
                                   list(obj.peaks), obj.links.copy(), {}, {})
            if commit(evaluate_hypothesis(nocol, rec["hypothesis"])) != h1:
                bad[11].append(f"{t}:no_complement_column")
        print(f"  {t} done", flush=True)

    names = {4: "values", "4d": "donor labels", 5: "cell table", 6: "disclosure", 7: "parse and fidelity",
             8: "signed positive control", 9: "oracle completion", 10: "oracle determinism",
             11: "presentation equivalence"}
    n = len(manifest)
    names.update({16: "accessibility effects", 17: "oracle states"})
    if n16 != a.expect_accessibility_tasks:
        bad[16].append(f"count:{n16} tasks of the two families, expected {a.expect_accessibility_tasks}")
    for no in (4, "4d", 5, 6, 7, 8, 9, 10, 11, 16, 17):
        total = n16 if no == 16 else n
        detail = f"{total - len(bad[no])} of {total}" + (f"; failing: {bad[no][:12]}" if bad[no] else "")
        if no == 11 and a.skip_full_peaks:
            detail += "; full-peak comparison SKIPPED"
        if no == 17:
            detail += f"; {n_contract} task(s) with a recorded contract violation (reported, not a failure)"
        if no == 16:
            detail += f"; {n_underflow16} recorded p value(s) equal to 0 tested for sign and equality only; values of failing tasks: {diag16}"
        if no == 8:
            detail += f"; {n_underflow} recorded p value(s) equal to 0 (underflow) tested for equality and sign only"
        if no in (10, 11, 17) and bad[9]:
            report(no, names[no], False, f"NOT RUN: {len(bad[9])} task(s) without a completed oracle (check 9)")
            continue
        report(no, names[no], not bad[no] and not (no == 11 and a.skip_full_peaks), detail)
    if bad[9]:
        commitments = {t: None for t in commitments}
    allh = hashlib.sha256("".join(f"{t}:{commitments[t]}" for t in sorted(commitments)).encode()).hexdigest()
    RECORD["oracle_commitments"] = {"per_task": commitments, "all": allh}
    print(f"oracle commitment over all tasks: {allh}" if not bad[9] else "oracle commitment: none (check 9 failed)")

    # ---- 18 planted-leak positive control for check 6
    r0 = frozen[key["tasks"][manifest[0]["task_id"]]["frozen_task_id"]]
    lc = leak_control(det, genes_src, peaks_src, key["tasks"][manifest[0]["task_id"]]["frozen_task_id"], r0["family"])
    RECORD["leak_control"] = lc
    report(18, "planted-leak control", not lc["missed"] and not lc["benign_hits"],
           f"{lc['planted'] - len(lc['missed'])} of {lc['planted']} planted leaks found; missed {lc['missed']}; "
           f"hits on benign text {lc['benign_hits']}")

    # ---- 12 isolation, through the frozen executor with the runner's roots
    task0 = bench / f"{manifest[0]['task_id']}.npz"
    allow = [sys.prefix, sys.base_prefix, str(root), str(bench.resolve())]
    probe = (f"import json\nfor p in {json.dumps([str(keyp.resolve()), str((src / 'task_manifest.json').resolve())])}:\n"
             "    try:\n        open(p).read(1); print('READ', p)\n    except PermissionError:\n        print('DENIED', p)\n")
    with tempfile.TemporaryDirectory() as wd:
        ex = run_code(probe, wd, str(task0), a.deny, allow, project_root=str(root))
    ok12 = ex.stdout.count("DENIED") == 2 and "READ" not in ex.stdout
    report(12, "isolation", ok12, ex.stdout.strip().replace("\n", " | ")[:300])

    # ---- 13 memory, largest and median task, frozen executor limits unchanged
    order = sorted(sizes, key=sizes.get)
    med = order[len(order) // 2]; big = order[-1]
    code13 = ("import resource, numpy as np\nfrom arbiter.agent_runtime import load\nfrom arbiter import checks as C\n"
              "from arbiter.claims import parse_hypothesis\nimport os, json\nobj = load()\n"
              "X = obj.rna; A = obj.atac\n"
              "ln = np.log1p(X / np.maximum(X.sum(axis=1, keepdims=True), 1) * 1e4)\n"
              "la = np.log1p(A / np.maximum(A.sum(axis=1, keepdims=True), 1) * 1e4)\n"
              "col = 'state' if obj.obs['state'].nunique() > 1 else 'condition'\n"
              "m = obj.obs.assign(_i=range(len(obj.obs))).groupby(['donor', col])._i.apply(list)\n"
              "means = {kk: (X[v].mean(0), A[v].mean(0)) for kk, v in m.items()}\n"
              "spec = parse_hypothesis(os.environ['HYP'])\nr = C.donor_level_test(obj, spec, 'rna')\n"
              "vm = [l.split()[1] for l in open('/proc/self/status') if l.startswith('VmPeak')][0]\n"
              "print('OK', X.shape, A.shape, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GiB resident;',\n"
              "      'peak virtual', round(int(vm) / 2**20, 2), 'GiB; RLIMIT_AS', (lambda v: 'none' if v < 0 else str(round(v / 2**30, 2)) + ' GiB')(resource.getrlimit(resource.RLIMIT_AS)[0]))\n")
    hyp = {r["task_id"]: r["hypothesis"] for r in manifest}
    res13 = []
    for t in (big, med):
        code = f"import os\nos.environ['HYP'] = {json.dumps(hyp[t])}\n" + code13
        with tempfile.TemporaryDirectory() as wd:
            ex = run_code(code, wd, str(bench / f"{t}.npz"), a.deny, allow, project_root=str(root))
        res13.append((t, sizes[t], ex.ok and "RLIMIT_AS 8.0 GiB" in ex.stdout, (ex.stdout.strip() or ex.stderr.strip()[-200:]).replace("\n", " | ")))
    report(13, "memory", all(r[2] for r in res13), "; ".join(f"{t} ({n} cells): {s}" for t, n, _, s in res13))

    RECORD["failed"] = FAILED
    Path(a.record).write_text(json.dumps(RECORD, indent=1, sort_keys=True))
    print(f"record written: {a.record} (sha256 {hashlib.sha256(Path(a.record).read_bytes()).hexdigest()})")
    print("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
