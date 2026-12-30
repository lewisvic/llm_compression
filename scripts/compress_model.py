#!/usr/bin/env python
"""CLI wrapper for the compression pipeline (see harness/pipeline.py)."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harness.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
