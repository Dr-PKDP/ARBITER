"""Pinned, verified model download. Stdlib at module level so it runs in any environment.

Records the full commit SHA and the per-file LFS SHA-256 published by the Hub. Those, not the model
name, are what makes 'the frozen model' a reproducible artefact.
"""
from __future__ import annotations

import fnmatch
import json
import shutil
from pathlib import Path

IGNORE = ["original/*", "metal/*", "*.gguf", "*.onnx", "*.msgpack", "*.h5"]   # duplicate/alternative formats

CANDIDATES = {   # repo, commit prefix verified on the Hub (None = not pre-verified, the commit is recorded in the lock), lock file
    "qwen3.8-27b": {"repo": "Qwen/Qwen3.8-27B", "prefix": "1d4bf0f2ff", "lock": "models.lock.json"},
    "gpt-oss-120b": {"repo": "openai/gpt-oss-120b", "prefix": "b5c939de8f", "lock": "models.lock.json"},
    "glm-4.7-flash": {"repo": "zai-org/GLM-4.7-Flash", "prefix": "7dd20894a6", "lock": "models.lock.json"},
    # additional models are locked in a separate file so the lock recorded in the development freeze is never modified
    "gpt-oss-20b": {"repo": "openai/gpt-oss-20b", "prefix": None, "lock": "models_extra.lock.json"},
    "deepseek-r1-qwen3-8b": {"repo": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "prefix": None, "lock": "models_extra.lock.json"},
}
DEFAULT_MODELS = ["qwen3.8-27b", "gpt-oss-120b", "glm-4.7-flash"]


def keep(name: str, ignore=IGNORE) -> bool:
    return not any(fnmatch.fnmatch(name, pat) for pat in ignore)


def plan_files(siblings: list[dict], ignore=IGNORE) -> dict:
    """siblings: [{'name','size','sha256'}]. Returns the files that will actually be downloaded."""
    return {s["name"]: {"size": s["size"], "sha256": s.get("sha256")} for s in siblings if keep(s["name"], ignore)}


def check_prefix(sha: str, expected_prefix) -> bool:
    if expected_prefix is None:                      # not pre-verified: accepted, and recorded in the lock
        return bool(sha)
    return bool(sha) and sha.startswith(expected_prefix)


def verify_download(local_dir: Path, planned: dict) -> list[str]:
    """Return a list of problems (missing files, wrong sizes). Empty list = complete."""
    problems = []
    for name, meta in planned.items():
        p = Path(local_dir) / name
        if not p.exists():
            problems.append(f"missing {name}")
        elif meta["size"] is not None and p.stat().st_size != meta["size"]:
            problems.append(f"size mismatch {name}: {p.stat().st_size} != {meta['size']}")
    return problems


def total_gb(planned: dict) -> float:
    return sum(m["size"] or 0 for m in planned.values()) / 1e9


def has_space(path: Path, need_bytes: int, margin: float = 1.15) -> bool:
    return shutil.disk_usage(path).free > need_bytes * margin


def update_lock(lock_path: Path, key: str, entry: dict) -> None:
    data = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    data[key] = entry
    lock_path.write_text(json.dumps(data, indent=1, sort_keys=True))


def main(argv=None, root="/srv/arbiter_root/arbiter/models") -> int:
    import argparse
    from huggingface_hub import HfApi, snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--accept-new-commit", action="store_true",
                    help="download even if the Hub commit differs from the one checked on 2026-10-04")
    a = ap.parse_args(argv)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    rc = 0
    for key in a.models:
        c = CANDIDATES[key]; repo, prefix = c["repo"], c["prefix"]
        info = api.model_info(repo, files_metadata=True)
        sibs = []
        for s in info.siblings:
            lfs = s.lfs
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            sibs.append({"name": s.rfilename, "size": s.size, "sha256": sha})
        planned = plan_files(sibs)
        print(f"\n== {key}  {repo}\n   commit {info.sha}\n   {len(planned)} files, {total_gb(planned):.1f} GB "
              f"(excluded duplicates: {len(sibs) - len(planned)} files)")
        if prefix is None:
            print("   (commit not pre-verified; it is recorded in the lock below)")
        if not check_prefix(info.sha, prefix) and not a.accept_new_commit:
            print(f"   !! commit changed since it was checked (expected {prefix}...). Skipping. "
                  f"Re-run with --accept-new-commit after reviewing.")
            rc = 1
            continue
        if not has_space(root, int(total_gb(planned) * 1e9)):
            print("   !! not enough free disk space; skipping"); rc = 1; continue
        if a.dry_run:
            continue
        local = root / key
        snapshot_download(repo_id=repo, revision=info.sha, local_dir=str(local), ignore_patterns=IGNORE, max_workers=8)
        problems = verify_download(local, planned)
        if problems:
            print("   !! INCOMPLETE:", *problems[:10], sep="\n      "); rc = 1; continue
        update_lock(root / c["lock"], key, {"repo": repo, "commit": info.sha, "files": planned})
        print(f"   OK -> {local}  (lock written to {c['lock']})")
    return rc
