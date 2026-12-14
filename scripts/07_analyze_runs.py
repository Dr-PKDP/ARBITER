#!/usr/bin/env python
"""Run in the bio env:  .../python scripts/07_analyze_runs.py --bench BENCH_DIR --runs RUNS_DIR [--dump]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.analyze_runs import main
sys.exit(main())
