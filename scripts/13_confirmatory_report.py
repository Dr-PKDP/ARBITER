#!/usr/bin/env python
"""The pre-registered analysis. Run ONCE after both sweeps are complete:
.../python scripts/13_confirmatory_report.py --bench BENCH --runs-root RUNS [--primary-runs-root R1 --second-runs-root R2] --out result.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.confirmatory import main
sys.exit(main())
