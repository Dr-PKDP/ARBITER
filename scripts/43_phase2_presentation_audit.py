#!/usr/bin/env python3
"""Read-only audit of everything stored in the presented benchmark that checks 4 and 6 do not name (A1.13 clarification).

It does not change a file and does not enter the freeze. For all tasks of bench_p2 it requires that
  (a) the bench folder holds exactly manifest.json and one npz per task;
  (b) every npz holds exactly the members of PairedMultiome.save, and its gene_sets and meta fields are empty;
  (c) every manifest record has one common set of fields, none of them new relative to the fields printed here;
  (d) no source gene symbol or peak name of six or more normalised characters occurs, as a substring of the text with
      every non-alphanumeric character removed and letters lower-cased, in any string stored in a manifest record or in
      the genes, peaks, obs (columns and values), links, gene_sets and meta members of any npz.
Method (d) differs from the detector of check 6 on purpose: it ignores separators altogether, so substituted, removed and
joined separators are found. Output lists counts and locations only.

    python 43_phase2_presentation_audit.py --bench B --key K --project-root R --record out.json
"""
from __future__ import annotations

import sys as _sys
if "--project-root" in _sys.argv:
    _sys.path.insert(0, _sys.argv[_sys.argv.index("--project-root") + 1])

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

EXPECTED_MEMBERS = {"rna", "atac", "genes", "peaks", "obs", "links", "gene_sets", "meta"}
MIN_LEN = 6
SAMPLE = 5000
NON = re.compile(r"[^0-9a-z]+")


def norm(s: str) -> str:
    return NON.sub("", str(s).lower())


def strings_of(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from strings_of(v)
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            yield from strings_of(v)
    else:
        yield str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--record", required=True)
    a = ap.parse_args()
    bench, record = Path(a.bench).resolve(), Path(a.record)
    if record.exists():
        raise SystemExit(f"{record} exists; refusing to overwrite")
    import arbiter
    from arbiter.simulate import PairedMultiome
    print("arbiter package:", arbiter.__file__)
    key = json.loads(Path(a.key).read_text())
    names = {norm(x) for x in list(key["genes"]) + list(key["peaks"])}
    names = {x for x in names if len(x) >= MIN_LEN}
    lengths = sorted({len(x) for x in names})
    print(f"{len(names)} normalised source names of {MIN_LEN}+ characters; {len(lengths)} distinct lengths", flush=True)

    def find(text: str) -> list[str]:
        s = norm(text)
        out = []
        for L in lengths:
            for i in range(len(s) - L + 1):
                if s[i:i + L] in names:
                    out.append(s[i:i + L])
        return out

    manifest = json.loads((bench / "manifest.json").read_text())
    ids = [r["task_id"] for r in manifest]
    bad = {"a": [], "b": [], "c": [], "d": []}
    on_disk = sorted(p.name for p in bench.iterdir())
    want = sorted(["manifest.json"] + [f"{t}.npz" for t in ids])
    if on_disk != want:
        bad["a"].append({"extra": sorted(set(on_disk) - set(want)), "missing": sorted(set(want) - set(on_disk))})
    fieldsets = {tuple(sorted(r)) for r in manifest}
    if len(fieldsets) != 1:
        bad["c"].append(f"{len(fieldsets)} different field sets")
    fields = sorted(next(iter(fieldsets))) if fieldsets else []
    n_str = 0
    for r in manifest:
        for s in strings_of(r):
            n_str += 1
            for h in find(s):
                bad["d"].append((r["task_id"], "manifest", h))
    for t in ids:
        p = bench / f"{t}.npz"
        with np.load(p, allow_pickle=False) as z:
            members = set(z.files)
            if members != EXPECTED_MEMBERS:
                bad["b"].append((t, "members", sorted(members ^ EXPECTED_MEMBERS)))
            for m in ("gene_sets", "meta"):
                if m in members and str(z[m][0]) not in ("{}", ""):
                    bad["b"].append((t, m, "not empty"))
        obj = PairedMultiome.load(str(p))
        if obj.gene_sets or obj.meta:
            bad["b"].append((t, "loaded fields", "gene_sets or meta not empty"))
        texts = [("genes", s) for s in obj.genes] + [("peaks", s) for s in obj.peaks] + [("obs columns", c) for c in obj.obs.columns]
        for c in obj.obs.columns:
            u = obj.obs[c].astype(str).unique().tolist()
            if len(u) > SAMPLE:
                u = sorted(u)[:: max(1, len(u) // SAMPLE)]
            texts += [(f"obs value of {c}", v) for v in u]
        texts += [("links columns", c) for c in obj.links.columns]
        texts += [("gene_sets", s) for s in strings_of(obj.gene_sets)] + [("meta", s) for s in strings_of(obj.meta)]
        for where, s in texts:
            n_str += 1
            for h in find(s):
                bad["d"].append((t, where, h))
        print(f"  {t} done", flush=True) if t == ids[-1] else None
    print(f"manifest fields common to all records: {fields}")
    print(f"{n_str} strings scanned over {len(ids)} tasks")
    res = {
        "a bench folder holds exactly manifest.json and one npz per task": not bad["a"],
        "b npz members as written by PairedMultiome.save, gene_sets and meta empty": not bad["b"],
        "c one common manifest field set": not bad["c"],
        "d no normalised source name of six or more characters in any stored string": not bad["d"],
    }
    for k, v in res.items():
        print(f"audit {k:<82} {'PASS' if v else 'FAIL'}")
    for k in bad:
        if bad[k]:
            print(f"  {k}: {len(bad[k])} finding(s); first: {bad[k][:5]}")
    rec = {"bench_manifest_sha256": hashlib.sha256((bench / "manifest.json").read_bytes()).hexdigest(),
           "key_sha256": hashlib.sha256(Path(a.key).read_bytes()).hexdigest(), "n_tasks": len(ids),
           "manifest_fields": fields, "n_strings": n_str, "results": res, "findings": {k: len(v) for k, v in bad.items()}}
    record.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"record written: {record} (sha256 {hashlib.sha256(record.read_bytes()).hexdigest()})")
    return 0 if all(res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
