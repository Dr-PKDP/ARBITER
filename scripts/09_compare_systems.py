#!/usr/bin/env python
"""Run in the bio env:  .../python scripts/09_compare_systems.py --bench BENCH --runs-root .../runs [--model gpt-oss-120b]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.compare import main
sys.exit(main())
