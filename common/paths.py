"""Centralized filesystem locations for the repository."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PIPELINES_DIR = PROJECT_ROOT / "pipelines"
EXTERNAL_DIR = PROJECT_ROOT / "external"
LIGANDMPNN_DIR = EXTERNAL_DIR / "LigandMPNN"
PROTEINMPNN_DIR = EXTERNAL_DIR / "ProteinMPNN"

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "PIPELINES_DIR",
    "EXTERNAL_DIR",
    "LIGANDMPNN_DIR",
    "PROTEINMPNN_DIR",
]
