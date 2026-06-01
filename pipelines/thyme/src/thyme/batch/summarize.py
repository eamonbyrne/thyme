"""Summary helpers for thyme batch runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

from .manifest import load_manifest


def _load_final_selection_settings(config_path: Path) -> dict[str, object]:
    payload: dict[str, object] = {}
    if config_path.exists():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except Exception:
            payload = {}

    decoder = payload.get("decoder", {}) if isinstance(payload.get("decoder"), dict) else {}
    final_selection = (
        decoder.get("final_selection", {})
        if isinstance(decoder.get("final_selection"), dict)
        else {}
    )
    funnel = decoder.get("funnel", {}) if isinstance(decoder.get("funnel"), dict) else {}
    legacy_final_selection = (
        funnel.get("final_selection", {})
        if isinstance(funnel.get("final_selection"), dict)
        else {}
    )
    if not final_selection and legacy_final_selection:
        final_selection = legacy_final_selection

    ranking_metric = str(final_selection.get("ranking_metric") or decoder.get("ranking_metric") or "sequence_composite_v1")
    top_sequences_raw = final_selection.get("top_sequences", decoder.get("num_final_seqs_per_start_node", 5))
    try:
        top_sequences = max(1, int(top_sequences_raw))
    except Exception:
        top_sequences = 5
    dedupe_sequences = bool(final_selection.get("dedupe_sequences", True))
    return {
        "ranking_metric": ranking_metric,
        "top_sequences": top_sequences,
        "dedupe_sequences": dedupe_sequences,
    }


def _build_batch_summary_row(row: Dict[str, str]) -> Dict[str, object]:
    output_base = Path(row["output_base"])
    results_root = output_base / "results" / row["run_label"]
    finalists_path = results_root / "output_sequences_metrics" / "finalists.csv"
    config_settings = _load_final_selection_settings(Path(row["config_path"]))
    ranking_metric = str(config_settings["ranking_metric"])
    top_sequences = int(config_settings["top_sequences"])

    ranking_scores = pd.Series(dtype="float64")
    source = "none"
    if finalists_path.exists():
        try:
            finalists_df = pd.read_csv(finalists_path)
        except pd.errors.EmptyDataError:
            finalists_df = pd.DataFrame()
        if not finalists_df.empty and "ranking_score" in finalists_df.columns:
            ranking_scores = pd.to_numeric(finalists_df["ranking_score"], errors="coerce").dropna()
            source = "finalists"

    if ranking_scores.empty:
        metrics_path = Path(row["metrics_path"])
        if metrics_path.exists():
            try:
                metrics_df = pd.read_csv(metrics_path)
            except pd.errors.EmptyDataError:
                metrics_df = pd.DataFrame()
            if not metrics_df.empty and "sequence_label" in metrics_df.columns and "ranking_score" in metrics_df.columns:
                decoded = metrics_df[metrics_df["sequence_label"] == "decoded"].copy()
                decoded["ranking_score"] = pd.to_numeric(decoded["ranking_score"], errors="coerce")
                decoded = decoded[decoded["ranking_score"].notna()].copy()
                decoded.sort_values(by="ranking_score", ascending=False, inplace=True, kind="mergesort")
                if "sequence" in decoded.columns and bool(config_settings["dedupe_sequences"]):
                    decoded = decoded.drop_duplicates(subset=["sequence"], keep="first")
                ranking_scores = decoded["ranking_score"].head(top_sequences)
                source = "metrics"

    mean_score = float(ranking_scores.mean()) if not ranking_scores.empty else None
    std_score = float(ranking_scores.std(ddof=0)) if not ranking_scores.empty else None
    best_score = float(ranking_scores.max()) if not ranking_scores.empty else None
    return {
        "run_id": row["run_id"],
        "target_id": row["target_id"],
        "proteome_id": row["proteome_id"],
        "config_id": row.get("config_id", "cfg_default"),
        "ranking_metric": ranking_metric,
        "top_sequences_requested": top_sequences,
        "top_sequences_found": int(len(ranking_scores)),
        "mean_top_sequences_ranking_score": mean_score,
        "std_top_sequences_ranking_score": std_score,
        "best_ranking_score": best_score,
        "summary_source": source,
    }


def summarize_manifest(
    *,
    manifest_path: Path,
    summary_path: Optional[Path] = None,
    status_summary_path: Optional[Path] = None,
) -> Dict[str, object]:
    rows = load_manifest(manifest_path)
    frames = []
    status_rows = []
    batch_summary_rows = []

    for row in rows:
        status_path = Path(row["status_path"])
        status_payload = {}
        if status_path.exists():
            status_payload = json.loads(status_path.read_text(encoding="utf-8"))
        status_rows.append(
            {
                "run_id": row["run_id"],
                "target_id": row["target_id"],
                "proteome_id": row["proteome_id"],
                "config_id": row.get("config_id", "cfg_default"),
                "status": status_payload.get("status", "unknown"),
                "return_code": status_payload.get("return_code"),
                "metrics_path": row["metrics_path"],
            }
        )
        batch_summary_rows.append(_build_batch_summary_row(row))

        metrics_path = Path(row["metrics_path"])
        if not metrics_path.exists():
            continue
        try:
            df = pd.read_csv(metrics_path)
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        if "run_id" not in df.columns:
            df["run_id"] = row["run_id"]
        if "target_id" not in df.columns:
            df["target_id"] = row["target_id"]
        if "proteome_id" not in df.columns:
            df["proteome_id"] = row["proteome_id"]
        if "config_id" not in df.columns:
            df["config_id"] = row.get("config_id", "cfg_default")
        frames.append(df)

    summary_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    status_df = pd.DataFrame(status_rows)

    resolved_summary_path = summary_path or (manifest_path.parent / "summary_metrics.csv")
    resolved_status_path = status_summary_path or (manifest_path.parent / "summary_status.csv")
    batch_summary_root = Path(rows[0]["output_base"]) / "results" if rows else manifest_path.parent
    batch_summary_path = batch_summary_root / "batch_summary_metrics.csv"
    resolved_summary_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_status_path.parent.mkdir(parents=True, exist_ok=True)
    batch_summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(resolved_summary_path, index=False)
    status_df.to_csv(resolved_status_path, index=False)
    pd.DataFrame(batch_summary_rows).to_csv(batch_summary_path, index=False)

    status_counts = status_df["status"].value_counts().to_dict() if not status_df.empty else {}
    return {
        "summary_path": str(resolved_summary_path),
        "status_summary_path": str(resolved_status_path),
        "batch_summary_path": str(batch_summary_path),
        "rows": int(len(status_df)),
        "metric_rows": int(len(summary_df)),
        "status_counts": status_counts,
    }
