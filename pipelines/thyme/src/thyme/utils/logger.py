"""Logging helpers for the thyme pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def get_logger(name: str = None, level: int = logging.INFO) -> logging.Logger:
    if not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        handler.setFormatter(formatter)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        root_logger.setLevel(level)
    logger = logging.getLogger(name)
    return logger


def configure_run_file_logging(log_path: Path, level: int = logging.INFO) -> Path:
    root_logger = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in list(root_logger.handlers):
        if getattr(handler, "_thyme_run_log", False):
            root_logger.removeHandler(handler)
            handler.close()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    file_handler._thyme_run_log = True  # type: ignore[attr-defined]
    root_logger.addHandler(file_handler)
    root_logger.setLevel(level)
    return log_path


__all__ = ["get_logger", "configure_run_file_logging"]
