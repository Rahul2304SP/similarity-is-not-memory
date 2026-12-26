"""Stage A analysis: reads an immutable run folder and writes tables, decision and figures."""

import sys
from pathlib import Path

ANALYSIS_VERSION = "1.1.0"

# One source of constants: the harness config. The harness folder is a sibling of this one.
_HARNESS_DIR = Path(__file__).resolve().parents[2] / "03_harness"
if str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))
