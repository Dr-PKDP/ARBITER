"""Software-enforced discovery/validation firewall with a hash-chained audit log.

This is NOT operating-system isolation. It makes leaks detectable and routine access
refusable; it does not stop a process that bypasses the broker and opens files directly.
Agent code must run with filesystem access routed through PathBroker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

GENESIS = "0" * 64


class AccessDenied(PermissionError):
    pass


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def spec_hash(spec: dict) -> str:
    return sha256_text(canonical(spec))


def _entry_hash(prev: str, record: dict) -> str:
    return sha256_text(prev + canonical(record))


class AuditLog:
    """Append-only JSONL log. Each line carries the hash of the previous line."""

    def __init__(self, path: str | os.PathLike, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def append(self, **record) -> dict:
        record = {"ts": self.clock(), **record}
        with open(self.path, "a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)          # safe under parallel agents
            f.seek(0)
            last = GENESIS
            seq = 0
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    last, seq = d["hash"], d["seq"] + 1
            record["seq"] = seq
            entry = {**record, "prev": last, "hash": _entry_hash(last, record)}
            f.write(canonical(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)
        return entry

    def read(self) -> list[dict]:
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out


def verify_log(path: str | os.PathLike) -> tuple[bool, list[str]]:
    """Recompute the chain and check lock-before-read ordering. Returns (ok, issues)."""
    issues: list[str] = []
    entries = AuditLog(path).read()
    prev = GENESIS
    locked: set[str] = set()
    for i, e in enumerate(entries):
        body = {k: v for k, v in e.items() if k not in ("prev", "hash")}
        if e.get("seq") != i:
            issues.append(f"entry {i}: sequence number {e.get('seq')} (deleted or reordered entry)")
        if e.get("prev") != prev:
            issues.append(f"entry {i}: previous-hash mismatch (chain broken)")
        if e.get("hash") != _entry_hash(e.get("prev", ""), body):
            issues.append(f"entry {i}: content hash mismatch (entry altered)")
        prev = e.get("hash", prev)
        if e.get("action") == "lock":
            locked.add(e.get("hyp_id"))
        if e.get("action") == "read" and e.get("zone") == "validation" and e.get("granted"):
            if e.get("hyp_id") not in locked:
                issues.append(f"entry {i}: validation path read for {e.get('hyp_id')} before any lock entry")
    return (not issues, issues)


class PathBroker:
    """All agent file reads go through here."""

    def __init__(self, discovery_root, validation_root, lock_dir, log_path,
                 extra_allowed_roots=(), clock: Callable[[], float] = time.time):
        self.discovery_root = Path(discovery_root).resolve()
        self.validation_root = Path(validation_root).resolve()
        self.lock_dir = Path(lock_dir).resolve()
        self.extra = [Path(p).resolve() for p in extra_allowed_roots]
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.log = AuditLog(log_path, clock)
        self.log.append(action="seal", actor="broker",
                        discovery_root=str(self.discovery_root),
                        validation_root=str(self.validation_root), granted=True)

    # -- locking ------------------------------------------------------------------
    def register_lock(self, hyp_id: str, spec: dict) -> str:
        """Write a lock covering claim, predicted direction, endpoint and analysis spec."""
        required = {"claim", "predicted_direction", "endpoint", "analysis_spec", "transport_rule"}
        missing = required - set(spec)
        if missing:
            raise ValueError(f"lock spec missing {sorted(missing)}")
        full = {"hyp_id": hyp_id, **spec}
        h = spec_hash(full)
        lock_path = self.lock_dir / f"{hyp_id}.lock.json"
        if lock_path.exists():
            raise AccessDenied(f"{hyp_id} is already locked; a lock cannot be rewritten")
        lock_path.write_text(canonical({"hash": h, "spec": full}), encoding="utf-8")
        self.log.append(action="lock", actor="coordinator", hyp_id=hyp_id, lock_hash=h, granted=True)
        return h

    def _lock_valid(self, hyp_id: Optional[str]) -> tuple[bool, str]:
        if not hyp_id:
            return False, "no hypothesis id supplied"
        p = self.lock_dir / f"{hyp_id}.lock.json"
        if not p.exists():
            return False, "no lock file"
        d = json.loads(p.read_text(encoding="utf-8"))
        if spec_hash(d["spec"]) != d["hash"]:
            return False, "lock file does not match its own hash"
        return True, ""

    # -- zones --------------------------------------------------------------------
    @staticmethod
    def _inside(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def zone(self, path) -> str:
        p = Path(os.path.realpath(path))        # resolves symlinks and '..'
        if self._inside(p, self.validation_root):
            return "validation"
        if self._inside(p, self.discovery_root):
            return "discovery"
        if any(self._inside(p, r) for r in self.extra):
            return "other"
        return "outside"

    # -- reads --------------------------------------------------------------------
    def read_bytes(self, path, actor: str, hyp_id: Optional[str] = None) -> bytes:
        z = self.zone(path)
        granted, reason = True, ""
        if z == "validation":
            granted, reason = self._lock_valid(hyp_id)
        elif z == "outside":
            granted, reason = False, "path outside every permitted root"
        self.log.append(action="read", actor=actor, hyp_id=hyp_id, path=str(path),
                        resolved=os.path.realpath(path), zone=z, granted=granted, reason=reason)
        if not granted:
            raise AccessDenied(f"{z} read refused: {reason}")
        return Path(path).read_bytes()

    def read_text(self, path, actor: str, hyp_id: Optional[str] = None) -> str:
        return self.read_bytes(path, actor, hyp_id).decode("utf-8")

    def listdir(self, path, actor: str, hyp_id: Optional[str] = None) -> list[str]:
        z = self.zone(path)
        granted, reason = True, ""
        if z == "validation":
            granted, reason = self._lock_valid(hyp_id)
        elif z == "outside":
            granted, reason = False, "path outside every permitted root"
        self.log.append(action="list", actor=actor, hyp_id=hyp_id, path=str(path),
                        zone=z, granted=granted, reason=reason)
        if not granted:
            raise AccessDenied(f"{z} listing refused: {reason}")
        return sorted(os.listdir(path))


def scan_for_leaks(text: str, markers: list[str]) -> list[str]:
    """Return markers (validation paths, accessions, donor ids) that appear in text.

    Run over discovery prompts, trajectories and logs. Markers are matched literally and
    case-insensitively; regex metacharacters in markers are escaped.
    """
    hits = []
    for m in markers:
        if m and re.search(re.escape(m), text, flags=re.IGNORECASE):
            hits.append(m)
    return hits
