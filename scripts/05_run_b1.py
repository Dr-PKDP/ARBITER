#!/usr/bin/env python
"""Run in the bio environment:  .../envs/bio/bin/python scripts/05_run_b1.py --bench DIR --out DIR --model NAME [...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.run_b1 import main
sys.exit(main())
