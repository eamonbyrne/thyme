"""Source-tree wrapper for thyme batch tools."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[3]
SRC_DIR = HERE.parent.parent / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from thyme.batch.cli import main


if __name__ == "__main__":
    main()
