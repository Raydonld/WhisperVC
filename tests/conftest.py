from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

candidate_str = str(SRC)
if SRC.exists() and candidate_str not in sys.path:
    sys.path.insert(0, candidate_str)
