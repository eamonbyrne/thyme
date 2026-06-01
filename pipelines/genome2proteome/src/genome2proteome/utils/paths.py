"""Helpers for resolving filesystem locations relative to the project root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

_SENTINELS: Iterable[str] = (".git", "requirements.txt", "setup.cfg")


def _contains_sentinel(directory: Path) -> bool:
    for name in _SENTINELS:
        if (directory / name).exists():
            return True
    return False


def get_project_root() -> Path:
    """Return the absolute path to the repository root.

    The root is inferred by climbing parent directories until a sentinel file
    (e.g. .git, requirements.txt) is found. As a fallback we return the current
    working directory.
    """

    start = Path(__file__).resolve()
    for parent in [start] + list(start.parents):
        if parent.is_dir() and _contains_sentinel(parent):
            return parent
    # No sentinel found; fall back to CWD to avoid surprising crashes.
    return Path(os.getcwd()).resolve()


PROJECT_ROOT = get_project_root()


def resolve_project_path(path: str | os.PathLike[str] | Path) -> Path:
    """Resolve ``path`` relative to the project root unless it is already absolute."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


__all__ = ["get_project_root", "PROJECT_ROOT", "resolve_project_path"]
