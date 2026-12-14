#!/usr/bin/env python
"""Write:   .../python scripts/10_freeze_manifest.py --bench BENCH --out FILE.json
Verify:  .../python scripts/10_freeze_manifest.py --bench BENCH --verify FILE.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.freeze import main
sys.exit(main())
