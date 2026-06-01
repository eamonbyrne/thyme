"""Entry point for genome-to-proteome pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve()
SRC_DIR = HERE.parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genome2proteome.cli import main


if __name__ == "__main__":
    main()
