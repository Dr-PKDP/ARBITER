#!/usr/bin/env python
"""Run with the llm environment's python:  .../envs/llm/bin/python scripts/04_download_models.py [--dry-run] [keys...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.model_fetch import main
sys.exit(main())
