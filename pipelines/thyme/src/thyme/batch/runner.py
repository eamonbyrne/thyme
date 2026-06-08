"""Execution utilities for thyme batch manifests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

from .manifest import load_manifest


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_status(status_path: Path, payload: Dict[str, object]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _read_status(status_path: Path) -> Dict[str, object]:
    if not status_path.exists():
        return {}
    return json.loads(status_path.read_text(encoding="utf-8"))


def _should_skip(row: Dict[str, str], resume: bool, retry_failed: bool) -> bool:
    if not resume:
        return False
    status_path = Path(row["status_path"])
    payload = _read_status(status_path)
    status = payload.get("status")
    metrics_path = Path(row["metrics_path"])
    if status == "succeeded" and metrics_path.exists():
        return True
    if status == "failed" and not retry_failed:
        return True
    return False


def _collect_metrics(row: Dict[str, str]) -> int:
    output_base = Path(row["output_base"])
    run_label = row["run_label"]
    results_root = output_base / "results" / run_label
    metrics_files = sorted(results_root.glob("**/decoded_sequences_metrics.csv"))
    if not metrics_files:
        metrics_files = sorted(results_root.glob("**/decoded_sequence_metrics.csv"))

    metrics_path = Path(row["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if not metrics_files:
        pd.DataFrame().to_csv(metrics_path, index=False)
        return 0

    frames = []
    for path in metrics_files:
        df = pd.read_csv(path)
        df["metrics_file"] = str(path)
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    merged["run_id"] = row["run_id"]
    merged["target_id"] = row["target_id"]
    merged["proteome_id"] = row["proteome_id"]
    merged["config_id"] = row.get("config_id", "cfg_default")
    merged.to_csv(metrics_path, index=False)
    return len(metrics_files)


def _pipeline_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
            .strip()
        )
    except Exception:
        return "unknown"


def _safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def _compute_wandb_metrics(metrics_path: Path) -> Dict[str, Any]:
    if not metrics_path.exists():
        return {
            "top_score": None,
            "mean_topk_score": None,
            "diversity": 0.0,
            "decode_success": 0,
            "num_sequences": 0,
        }
    try:
        df = pd.read_csv(metrics_path)
    except Exception:
        return {
            "top_score": None,
            "mean_topk_score": None,
            "diversity": 0.0,
            "decode_success": 0,
            "num_sequences": 0,
        }

    decoded = df[df.get("sequence_label", "") == "decoded"] if not df.empty else pd.DataFrame()
    num_sequences = int(len(decoded))
    decode_success = int(num_sequences > 0)
    diversity = (
        float(decoded["sequence"].nunique() / num_sequences)
        if num_sequences > 0 and "sequence" in decoded.columns
        else 0.0
    )

    top_score = None
    mean_topk_score = None
    if num_sequences > 0 and "decoding_score" in decoded.columns:
        scores = pd.to_numeric(decoded["decoding_score"], errors="coerce").dropna().sort_values(ascending=False)
        if not scores.empty:
            top_score = float(scores.iloc[0])
            mean_topk_score = float(scores.head(min(5, len(scores))).mean())

    return {
        "top_score": top_score,
        "mean_topk_score": mean_topk_score,
        "diversity": diversity,
        "decode_success": decode_success,
        "num_sequences": num_sequences,
    }


def _wandb_payload_from_config(row: Dict[str, str]) -> Dict[str, Any]:
    config_path = Path(row["config_path"])
    cfg: Dict[str, Any] = {}
    if config_path.exists():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            cfg = {}

    scoring = cfg.get("scoring", {}) if isinstance(cfg.get("scoring"), dict) else {}
    target_cfg = cfg.get("target_protein", {}) if isinstance(cfg.get("target_protein"), dict) else {}
    decode = cfg.get("decoder", {}) if isinstance(cfg.get("decoder"), dict) else {}
    if not decode and isinstance(cfg.get("decode"), dict):
        decode = cfg.get("decode", {})
    ligand_cfg = (
        target_cfg.get("ligandmpnn", {})
        if isinstance(target_cfg.get("ligandmpnn"), dict)
        else {}
    )
    if not ligand_cfg and isinstance(cfg.get("ligandmpnn"), dict):
        ligand_cfg = cfg.get("ligandmpnn", {})
    activity_cfg = (
        target_cfg.get("activity", {})
        if isinstance(target_cfg.get("activity"), dict)
        else {}
    )
    if not activity_cfg and isinstance(cfg.get("activity_matrix"), dict):
        activity_cfg = cfg.get("activity_matrix", {})
    alpha = _safe_float(activity_cfg.get("combine_alpha"))
    derived_activity = alpha if alpha is not None else None
    derived_ligand = (1.0 - alpha) if alpha is not None else None

    return {
        "target_id": row.get("target_id"),
        "proteome_id": row.get("proteome_id"),
        "config_id": row.get("config_id", "cfg_default"),
        "run_id": row.get("run_id"),
        "pipeline_git_sha": _pipeline_git_sha(),
        "ligand_weight": _safe_float(scoring.get("ligand_weight")) if scoring else derived_ligand,
        "activity_weight": _safe_float(scoring.get("activity_weight")) if scoring else derived_activity,
        "temperature": _safe_float(decode.get("temperature"))
        if decode
        else _safe_float(ligand_cfg.get("temperature")),
        "dominance_threshold": _safe_float(decode.get("dominance_threshold")),
        "activity_fraction": _safe_float(scoring.get("activity_weight")) if scoring else derived_activity,
        "ligand_fraction": _safe_float(scoring.get("ligand_weight")) if scoring else derived_ligand,
    }


def _log_wandb(
    *,
    row: Dict[str, str],
    runtime_sec: float,
    process_return_code: int,
    wandb_project: str,
    wandb_entity: Optional[str],
    wandb_group: Optional[str],
    wandb_mode: str,
) -> None:
    try:
        import wandb  # type: ignore
    except ImportError:
        return

    config_payload = _wandb_payload_from_config(row)
    run = wandb.init(
        project=wandb_project,
        entity=wandb_entity,
        group=wandb_group,
        name=row.get("run_id"),
        id=row.get("run_id"),
        config=config_payload,
        reinit=True,
        mode=wandb_mode,
    )
    if run is None:
        return

    metrics_path = Path(row["metrics_path"])
    aggregate = _compute_wandb_metrics(metrics_path)
    aggregate.update(
        {
            "runtime_sec": float(runtime_sec),
            "decode_success": int(aggregate["decode_success"] and process_return_code == 0),
        }
    )
    run.log(aggregate)

    artifact = wandb.Artifact(f"{row.get('run_id')}_artifacts", type="thyme-run")
    for key in ("stdout_path", "stderr_path", "metrics_path", "status_path"):
        path = Path(row[key])
        if path.exists():
            artifact.add_file(str(path))
    results_dir = Path(row["output_base"]) / "results" / row["run_label"]
    if results_dir.exists():
        artifact.add_dir(str(results_dir), name="results")
    run.log_artifact(artifact)
    run.finish()


def _run_one_row(
    row: Dict[str, str],
    run_command_prefix: list[str],
    resume: bool,
    retry_failed: bool,
    wandb_project: Optional[str],
    wandb_entity: Optional[str],
    wandb_group: Optional[str],
    wandb_mode: str,
) -> Dict[str, object]:
    status_path = Path(row["status_path"])
    stdout_path = Path(row["stdout_path"])
    stderr_path = Path(row["stderr_path"])
    metrics_path = Path(row["metrics_path"])

    if _should_skip(row, resume=resume, retry_failed=retry_failed):
        payload = {
            "status": "skipped",
            "run_id": row["run_id"],
            "updated_at": _timestamp(),
            "metrics_path": str(metrics_path),
        }
        _write_status(status_path, payload)
        return payload

    _write_status(
        status_path,
        {
            "status": "running",
            "run_id": row["run_id"],
            "started_at": _timestamp(),
            "metrics_path": str(metrics_path),
        },
    )

    command = [
        *run_command_prefix,
        "--config",
        row["config_path"],
        "--external_save_dirpath",
        row["external_cache_dir"],
    ]

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    start_ts = time.perf_counter()
    with open(stdout_path, "w", encoding="utf-8") as stdout_handle, open(
        stderr_path, "w", encoding="utf-8"
    ) as stderr_handle:
        process = subprocess.run(
            command,
            check=False,
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
        )
    runtime_sec = time.perf_counter() - start_ts

    if process.returncode == 0:
        metrics_files = _collect_metrics(row)
        payload = {
            "status": "succeeded",
            "run_id": row["run_id"],
            "finished_at": _timestamp(),
            "return_code": int(process.returncode),
            "metrics_path": str(metrics_path),
            "metrics_files": metrics_files,
            "runtime_sec": float(runtime_sec),
        }
        _write_status(status_path, payload)
        if wandb_project:
            _log_wandb(
                row=row,
                runtime_sec=runtime_sec,
                process_return_code=process.returncode,
                wandb_project=wandb_project,
                wandb_entity=wandb_entity,
                wandb_group=wandb_group,
                wandb_mode=wandb_mode,
            )
        return payload

    payload = {
        "status": "failed",
        "run_id": row["run_id"],
        "finished_at": _timestamp(),
        "return_code": int(process.returncode),
        "metrics_path": str(metrics_path),
        "runtime_sec": float(runtime_sec),
    }
    _write_status(status_path, payload)
    if wandb_project:
        _log_wandb(
            row=row,
            runtime_sec=runtime_sec,
            process_return_code=process.returncode,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_group=wandb_group,
            wandb_mode=wandb_mode,
        )
    return payload


def run_manifest(
    *,
    manifest_path: Path,
    run_script: Optional[Path] = None,
    max_workers: int = 1,
    resume: bool = False,
    retry_failed: bool = False,
    wandb_project: Optional[str] = None,
    wandb_entity: Optional[str] = None,
    wandb_group: Optional[str] = None,
    wandb_mode: str = "online",
) -> Dict[str, object]:
    rows = load_manifest(manifest_path)
    if not rows:
        return {"total": 0, "succeeded": 0, "failed": 0, "skipped": 0}

    if run_script is not None:
        if not run_script.exists():
            raise FileNotFoundError(f"thyme run script not found: {run_script}")
        run_command_prefix = [sys.executable, str(run_script)]
    else:
        run_command_prefix = [sys.executable, "-m", "thyme.cli"]

    max_workers = max(1, int(max_workers))
    for row in rows:
        if _should_skip(row, resume=resume, retry_failed=retry_failed):
            continue
        _write_status(
            Path(row["status_path"]),
            {
                "status": "queued",
                "run_id": row["run_id"],
                "queued_at": _timestamp(),
                "metrics_path": row["metrics_path"],
            },
        )

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _run_one_row,
                row=row,
                run_command_prefix=run_command_prefix,
                resume=resume,
                retry_failed=retry_failed,
                wandb_project=wandb_project,
                wandb_entity=wandb_entity,
                wandb_group=wandb_group,
                wandb_mode=wandb_mode,
            )
            for row in rows
        ]
        for future in as_completed(futures):
            results.append(future.result())

    summary = {"total": len(results), "succeeded": 0, "failed": 0, "skipped": 0}
    for payload in results:
        status = payload.get("status")
        if status in summary:
            summary[status] += 1
    return summary
