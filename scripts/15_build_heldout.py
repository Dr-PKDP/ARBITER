#!/usr/bin/env python
"""Build the held-out benchmark ONCE.  .../envs/bio/bin/python scripts/15_build_heldout.py OUT_DIR [SEED0]
Refuses a non-empty output directory, a seed that overlaps the development or confirmatory seeds, and a sealed
definitions file whose hash differs from the recorded one. Writes HELDOUT_BUILD.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import heldout
out = sys.argv[1]
seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 20262006
info = heldout.build(out, seed0)
print(f"built {info['n_tasks']} verified tasks (seed offset {seed0}, {info['heldout_version']}, "
      f"{info['base_objects_replaced']} base objects replaced)\nsealed definitions sha256: {info['sealed_file_sha256']}\n"
      f"manifest sha256: {info['manifest_sha256']}")
