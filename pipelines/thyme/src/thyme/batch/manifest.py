"""Manifest generation utilities for thyme batch runs."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

try:
    import yaml  # type: ignore
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("PyYAML is required for thyme batch manifest generation") from exc

from ..utils import sanitize_label


DEFAULT_MANIFEST_COLUMNS = [
    "run_id",
    "target_id",
    "proteome_id",
    "config_id",
    "config_path",
    "status_path",
    "stdout_path",
    "stderr_path",
    "metrics_path",
    "output_base",
    "run_label",
    "external_cache_dir",
]


def _short_hash(payload: object, length: int = 10) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:length]


def _normalize_run_id_component(value: str) -> str:
    """Normalize human-provided IDs for use inside run_id/run_label."""
    normalized = sanitize_label(str(value))
    return normalized.strip("-")


def _seed_label_from_config(config: Dict[str, Any]) -> str:
    target_cfg = config.get("target_protein", {}) if isinstance(config.get("target_protein"), dict) else {}
    ligand_cfg = target_cfg.get("ligandmpnn", {}) if isinstance(target_cfg.get("ligandmpnn"), dict) else {}
    seed_value = ligand_cfg.get("seed", 1)
    if isinstance(seed_value, (list, tuple, set)):
        parts = [sanitize_label(str(value)) for value in seed_value if value not in (None, "")]
    else:
        parts = [sanitize_label(str(seed_value))]
    parts = [part for part in parts if part]
    return sanitize_label(f"seed{'-'.join(parts or ['1'])}")


def _parse_cell(value: str) -> Any:
    if value == "":
        return None
    parsed = yaml.safe_load(value)
    return parsed


def _set_dot_path(payload: Dict[str, Any], path: str, value: Any) -> None:
    cursor = payload
    parts = path.split(".")
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_base_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping config at {config_path}; got {type(data)}")
    return data


def load_override_table(path: Path, id_column: str) -> list[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if id_column not in (reader.fieldnames or []):
            raise ValueError(f"Missing required id column '{id_column}' in {path}")
        rows: list[Dict[str, Any]] = []
        for row in reader:
            row_id = (row.get(id_column) or "").strip()
            if not row_id:
                continue
            overrides: Dict[str, Any] = {}
            for key, raw_value in row.items():
                if key == id_column:
                    continue
                if raw_value is None:
                    continue
                value = raw_value.strip()
                if value == "":
                    continue
                _set_dot_path(overrides, key, _parse_cell(value))
            rows.append({"id": row_id, "overrides": overrides})
        return rows


def build_run_config(
    base_config: Dict[str, Any],
    target_id: str,
    target_overrides: Dict[str, Any],
    proteome_id: str,
    proteome_overrides: Dict[str, Any],
    output_base: Path,
    run_label: str,
    trial_overrides: Optional[Dict[str, Any]] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    config = _deep_merge(base_config, target_overrides)
    config = _deep_merge(config, proteome_overrides)
    if config_overrides:
        config = _deep_merge(config, config_overrides)
    if trial_overrides:
        config = _deep_merge(config, trial_overrides)

    output_cfg = config.setdefault("output", {})
    if not isinstance(output_cfg, dict):
        output_cfg = {}
        config["output"] = output_cfg
    output_cfg["base_dir"] = str(output_base)
    output_cfg["run_label"] = run_label

    proteome_cfg = config.setdefault("proteome", {})
    if not isinstance(proteome_cfg, dict):
        proteome_cfg = {}
        config["proteome"] = proteome_cfg
    proteome_cfg.setdefault("cache_key", sanitize_label(str(proteome_id)))

    return config


def _write_manifest_csv(manifest_path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DEFAULT_MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in DEFAULT_MANIFEST_COLUMNS})


def generate_manifest(
    *,
    base_config_path: Path,
    targets_path: Path,
    proteomes_path: Path,
    batch_root: Path,
    manifest_path: Optional[Path] = None,
    trial_overrides: Optional[Dict[str, Any]] = None,
    config_id: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    target_id_column: str = "target_id",
    proteome_id_column: str = "proteome_id",
) -> tuple[Path, list[Dict[str, Any]]]:
    base_config = load_base_config(base_config_path)
    targets = load_override_table(targets_path, target_id_column)
    proteomes = load_override_table(proteomes_path, proteome_id_column)
    if not targets:
        raise ValueError(f"No rows found in targets table: {targets_path}")
    if not proteomes:
        raise ValueError(f"No rows found in proteomes table: {proteomes_path}")

    batch_root = batch_root.resolve()
    rows_root = batch_root / "rows"
    output_base = batch_root / "pipeline_output"
    cache_root = batch_root / "cache"
    rows_root.mkdir(parents=True, exist_ok=True)
    output_base.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    resolved_config_id = sanitize_label(config_id) if config_id else "cfg_default"
    merged_config_overrides: Dict[str, Any] = {}
    if config_overrides:
        merged_config_overrides = _deep_merge(merged_config_overrides, config_overrides)

    rows: list[Dict[str, Any]] = []
    for target in targets:
        for proteome in proteomes:
            target_id = str(target["id"])
            proteome_id = str(proteome["id"])
            suffix = _short_hash(
                {
                    "target_id": target_id,
                    "proteome_id": proteome_id,
                    "config_id": resolved_config_id,
                    "config_overrides": merged_config_overrides,
                    "trial_overrides": trial_overrides or {},
                },
                length=8,
            )
            cfg_preview = build_run_config(
                base_config=base_config,
                target_id=target_id,
                target_overrides=target["overrides"],
                proteome_id=proteome_id,
                proteome_overrides=proteome["overrides"],
                output_base=output_base,
                run_label="preview",
                trial_overrides=trial_overrides,
                config_overrides=merged_config_overrides,
            )
            target_slug = _normalize_run_id_component(
                cfg_preview.get("target_protein", {}).get("structuredb_id", target_id)
            )
            proteome_slug = _normalize_run_id_component(proteome_id)
            seed_slug = _seed_label_from_config(cfg_preview)
            run_label = sanitize_label(f"{target_slug}__{proteome_slug}__{seed_slug}__{suffix}")
            run_dir = rows_root / run_label
            run_dir.mkdir(parents=True, exist_ok=True)

            cfg = cfg_preview
            cfg.setdefault("output", {})
            cfg["output"]["run_label"] = run_label
            config_path = run_dir / "config.yaml"
            with open(config_path, "w", encoding="utf-8") as handle:
                yaml.safe_dump(cfg, handle, sort_keys=False)

            row = {
                "run_id": run_label,
                "target_id": target_id,
                "proteome_id": proteome_id,
                "config_id": resolved_config_id,
                "config_path": str(config_path),
                "status_path": str(run_dir / "status.json"),
                "stdout_path": str(run_dir / "stdout.log"),
                "stderr_path": str(run_dir / "stderr.log"),
                "metrics_path": str(run_dir / "metrics.csv"),
                "output_base": str(output_base),
                "run_label": run_label,
                "external_cache_dir": str(cache_root),
            }
            rows.append(row)

    output_manifest = manifest_path or (batch_root / "manifest.csv")
    _write_manifest_csv(output_manifest, rows)
    return output_manifest, rows


def load_manifest(manifest_path: Path) -> list[Dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    return rows
