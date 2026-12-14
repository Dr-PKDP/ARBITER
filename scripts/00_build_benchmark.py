#!/usr/bin/env python
"""Build the 60-task synthetic benchmark:  .../envs/bio/bin/python scripts/00_build_benchmark.py /srv/arbiter_root/arbiter/data/bench_synth"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.decoys import build_benchmark
recs = build_benchmark(sys.argv[1], n_per_family=8, n_clean=10, n_clean_condition=10, n_replication=8, n_clean_replication=8, n_clean_weak=8, seed0=1000)
print(f"built {len(recs)} verified tasks in {sys.argv[1]}")
