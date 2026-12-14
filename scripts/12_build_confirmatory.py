#!/usr/bin/env python
"""Build the confirmatory benchmark ONCE.  .../envs/bio/bin/python scripts/12_build_confirmatory.py OUT_DIR [SEED0]
Refuses a non-empty output directory and a seed that overlaps the development seeds. Writes CONFIRMATORY_BUILD.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import confirm
out = sys.argv[1]
seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 20261006
info = confirm.build(out, seed0)
print(f"built {info['n_tasks']} verified tasks (seed offset {seed0}, generator {info['generator_version']}, "
      f"{info['base_objects_replaced']} base objects replaced)\nmanifest sha256: {info['manifest_sha256']}")
