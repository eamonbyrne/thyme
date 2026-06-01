"""Stage 4: compute metrics and optional RMSD."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..config import ThymeConfig
from .run_decoder import _persist_ranked_metrics, _resolve_final_selection_settings
from ..utils import (
    compute_immunogenicity_metrics,
    compute_metrics,
    extract_seed_label,
    fetch_and_prepare_structure,
    sanitize_label,
    structure_metrics,
)

STRUCTURE_METRIC_COLUMNS = [
    "structure_rmsd",
    "structure_pLDDT",
    "structure_tm_score",
    "structure_pae_mean",
    "structure_pae_local",
    "structure_ptm",
    "structure_contact_recovery",
    "structure_active_site_rmsd",
    "structure_interface_rmsd",
    "structure_binding_pocket_rmsd",
    "structure_clashscore",
    "structure_ca_deviation_max",
    "structure_secondary_structure_agreement",
    "structure_radius_of_gyration",
    "structure_exposed_hydrophobics",
    "structure_key_residue_displacement",
    "structure_contact_map_similarity",
    "structure_confidence_weighted_rmsd",
]


def _normalize_decoded_result(entry):
    if isinstance(entry, dict):
        return (
            entry.get("sequence", ""),
            entry.get("score"),
            entry.get("start_node"),
            entry.get("start_pos"),
            entry.get("metadata", {}) if isinstance(entry.get("metadata"), dict) else {},
        )
    if isinstance(entry, (tuple, list)):
        seq = entry[0] if len(entry) > 0 else ""
        score = entry[1] if len(entry) > 1 else None
        start_node = entry[2] if len(entry) > 2 else None
        start_pos = entry[3] if len(entry) > 3 else None
        metadata = entry[4] if len(entry) > 4 and isinstance(entry[4], dict) else {}
        return seq, score, start_node, start_pos, metadata
    return entry, None, None, None, {}


def _persist_metrics_csv(metrics_df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Persist metrics with sequence column last for easier inspection."""
    if "sequence" in metrics_df.columns:
        reordered_columns = [col for col in metrics_df.columns if col != "sequence"] + ["sequence"]
        metrics_df = metrics_df[reordered_columns]
    metrics_df.to_csv(csv_path, index=False)
    return metrics_df


def _load_fasta_headers_by_sequence(fasta_path: Path) -> Dict[str, list[str]]:
    """Load FASTA headers keyed by sequence, preserving order for duplicate sequences."""
    headers_by_sequence: Dict[str, list[str]] = {}
    if not fasta_path.exists():
        return headers_by_sequence

    current_header: Optional[str] = None
    seq_chunks: list[str] = []
    with fasta_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None and seq_chunks:
                    sequence = "".join(seq_chunks)
                    headers_by_sequence.setdefault(sequence, []).append(current_header)
                current_header = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line)

    if current_header is not None and seq_chunks:
        sequence = "".join(seq_chunks)
        headers_by_sequence.setdefault(sequence, []).append(current_header)
    return headers_by_sequence


def _load_decoded_names_by_sequence(raw_csv_path: Path) -> Dict[str, list[str]]:
    """Load decoded sequence names from the raw decoder CSV, preserving row order."""
    names_by_sequence: Dict[str, list[str]] = {}
    if not raw_csv_path.exists():
        return names_by_sequence
    with raw_csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sequence = str(row.get("full_seq") or "")
            sequence_name = str(row.get("sequence_name") or "")
            if sequence and sequence_name:
                names_by_sequence.setdefault(sequence, []).append(sequence_name)
    return names_by_sequence


def _build_immunogenicity_sequence_ids(
    metrics_df_single: pd.DataFrame,
    run_dir: Path,
    structure_id_safe: str,
    seed_folder: str,
) -> list[str]:
    """Build human-readable sequence identifiers for immunogenicity cache filenames."""
    decoded_names_by_sequence = _load_decoded_names_by_sequence(run_dir / "decoded_sequences_raw.csv")
    if not decoded_names_by_sequence:
        decoded_names_by_sequence = _load_fasta_headers_by_sequence(run_dir / "decoded_sequences.fasta")
    decoded_name_index: Dict[str, int] = {}
    sequence_ids: list[str] = []

    for _, row in metrics_df_single.iterrows():
        sequence = row.get("sequence")
        sequence_label = str(row.get("sequence_label") or "").strip().lower()
        seq_index = row.get("seq_index")
        sequence_id: Optional[str] = None

        if isinstance(sequence, str) and sequence and sequence_label == "decoded":
            matching_names = decoded_names_by_sequence.get(sequence, [])
            next_idx = decoded_name_index.get(sequence, 0)
            if next_idx < len(matching_names):
                sequence_id = matching_names[next_idx]
                decoded_name_index[sequence] = next_idx + 1

        if not sequence_id:
            if sequence_label == "wildtype":
                sequence_id = f"{structure_id_safe}_{seed_folder}_wildtype"
            elif sequence_label == "mpnn_reference":
                sequence_id = f"{structure_id_safe}_{seed_folder}_mpnn_reference"
            elif sequence_label == "mpnn_argmax":
                sequence_id = f"{structure_id_safe}_{seed_folder}_mpnn_argmax"
            elif sequence_label == "decoded" and pd.notna(seq_index):
                sequence_id = f"{structure_id_safe}_{seed_folder}_{int(seq_index):03d}"
            elif sequence_label:
                sequence_id = f"{structure_id_safe}_{seed_folder}_{sequence_label}"
            else:
                sequence_id = f"{structure_id_safe}_{seed_folder}_sequence"

        sequence_ids.append(sequence_id)
    return sequence_ids


def _pick_middle_indices(ordered_index: list, count: int) -> list:
    """Pick stable index positions centered on the median rank."""
    if count <= 0 or not ordered_index:
        return []
    if count >= len(ordered_index):
        return list(ordered_index)
    midpoint = (len(ordered_index) - 1) / 2.0
    offsets = sorted(range(len(ordered_index)), key=lambda pos: (abs(pos - midpoint), pos))
    chosen_positions = sorted(offsets[:count])
    return [ordered_index[pos] for pos in chosen_positions]


def _select_structure_metric_rows(metrics_df: pd.DataFrame, structure_cfg) -> pd.DataFrame:
    """Mark rows selected for structure prediction.

    When metrics.structure.selection.enabled is false, this preserves the legacy
    behavior of evaluating every decoded, MPNN-reference, and MPNN-argmax row.
    When enabled, decoded rows are selected by sequence-only rank and optional
    controls are selected by sequence_label.
    """
    selected = pd.Series(False, index=metrics_df.index, dtype=bool)
    reasons = pd.Series("", index=metrics_df.index, dtype=object)
    ranks = pd.Series(np.nan, index=metrics_df.index, dtype=float)
    sequence_labels = metrics_df.get("sequence_label", pd.Series("", index=metrics_df.index)).astype(str).str.lower()

    selection_cfg = getattr(structure_cfg, "selection", None)
    if not getattr(selection_cfg, "enabled", False):
        selected = sequence_labels.isin(["decoded", "mpnn_reference", "mpnn_argmax"])
        reasons.loc[selected] = "legacy_all_decoded_and_mpnn_controls"
        result = metrics_df[selected].copy()
        metrics_df["structure_metrics_selected"] = selected
        metrics_df["structure_metrics_selection_reason"] = reasons
        metrics_df["structure_metrics_rank"] = ranks
        return result

    include_controls = set(getattr(selection_cfg, "include_controls", []) or [])
    if include_controls:
        control_mask = sequence_labels.isin(include_controls)
        selected.loc[control_mask] = True
        reasons.loc[control_mask] = "control"

    decoded = metrics_df[sequence_labels.eq("decoded")].copy()
    if not decoded.empty:
        rank_by = str(getattr(selection_cfg, "rank_by", "ranking_score") or "ranking_score")
        if rank_by not in decoded.columns:
            raise ValueError(
                "metrics.structure.selection.rank_by requested missing column "
                f"'{rank_by}'. Available columns include: {', '.join(metrics_df.columns)}"
            )
        decoded["_structure_rank_score"] = pd.to_numeric(decoded[rank_by], errors="coerce")
        if "decoding_score" in decoded.columns:
            decoded["_structure_decoding_score"] = pd.to_numeric(decoded["decoding_score"], errors="coerce")
        else:
            decoded["_structure_decoding_score"] = np.nan
        decoded = decoded[decoded["_structure_rank_score"].notna()].copy()
        decoded.sort_values(
            by=["_structure_rank_score", "_structure_decoding_score"],
            ascending=[False, False],
            inplace=True,
            kind="mergesort",
        )
        if getattr(selection_cfg, "dedupe_sequences", True) and "sequence" in decoded.columns:
            decoded = decoded.drop_duplicates("sequence", keep="first")
        for rank, idx in enumerate(decoded.index, 1):
            ranks.loc[idx] = float(rank)

        decoded_top_n = int(getattr(selection_cfg, "decoded_top_n", 0) or 0)
        decoded_middle_n = int(getattr(selection_cfg, "decoded_middle_n", 0) or 0)
        decoded_bottom_n = int(getattr(selection_cfg, "decoded_bottom_n", 0) or 0)

        decoded_index = list(decoded.index)
        top_indices = decoded_index[:decoded_top_n]
        bottom_indices = decoded_index[-decoded_bottom_n:] if decoded_bottom_n else []
        reserved = set(top_indices) | set(bottom_indices)
        middle_pool = [idx for idx in decoded_index if idx not in reserved]
        middle_indices = _pick_middle_indices(middle_pool, decoded_middle_n)

        for idx in top_indices:
            selected.loc[idx] = True
            reasons.loc[idx] = "decoded_top"
        for idx in middle_indices:
            selected.loc[idx] = True
            reasons.loc[idx] = "decoded_middle"
        for idx in bottom_indices:
            selected.loc[idx] = True
            reasons.loc[idx] = "decoded_bottom"

    metrics_df["structure_metrics_selected"] = selected
    metrics_df["structure_metrics_selection_reason"] = reasons
    metrics_df["structure_metrics_rank"] = ranks
    return metrics_df[selected].copy()


def _structure_sequence_title(row: pd.Series, fasta_stem: str) -> str:
    sequence_label = str(row.get("sequence_label") or "").strip().lower()
    decoded_idx = int(row["seq_index"]) if pd.notna(row.get("seq_index")) else None
    sequence_name = row.get("sequence_name")
    if isinstance(sequence_name, str) and sequence_name.strip():
        return sanitize_label(sequence_name.strip())
    if sequence_label == "decoded":
        return f"{fasta_stem}_{decoded_idx:03d}" if decoded_idx is not None else fasta_stem
    if sequence_label == "mpnn_reference":
        return f"{fasta_stem}_mpnn_reference"
    if sequence_label == "mpnn_argmax":
        return f"{fasta_stem}_mpnn_argmax"
    if sequence_label == "wildtype":
        return f"{fasta_stem}_wildtype"
    return fasta_stem


def _ensure_structure_metric_columns(metrics_df: pd.DataFrame, *, reset: bool) -> None:
    for metric_name in STRUCTURE_METRIC_COLUMNS:
        if reset or metric_name not in metrics_df.columns:
            metrics_df[metric_name] = np.nan


def _apply_structure_metrics_to_selected_rows(
    *,
    metrics_df_single: pd.DataFrame,
    structure_rows: pd.DataFrame,
    config: ThymeConfig,
    structure_cfg,
    structure_path: Path,
    ligandmpnn_run: int,
    fasta_stem: str,
    structure_metric_cache: Dict[str, Dict[str, Optional[float]]],
) -> None:
    for row_idx, row in structure_rows.iterrows():
        seq = row["sequence"]
        if not seq:
            continue
        sequence_label = str(row.get("sequence_label") or "").strip().lower()
        decoded_idx = (
            int(row["seq_index"])
            if sequence_label == "decoded" and pd.notna(row.get("seq_index"))
            else None
        )
        sequence_title = _structure_sequence_title(row, fasta_stem)
        if seq not in structure_metric_cache:
            structure_metric_cache[seq] = structure_metrics(
                decoded_seq=seq,
                input_structure_path=str(structure_path),
                model=structure_cfg.model,
                boltz_repo=config.metrics.boltz_repo,
                cache_dir=config.metrics.cache_dir,
                use_msa_server=config.metrics.use_msa_server,
                timeout=config.metrics.timeout,
                protenix_model_name=config.metrics.protenix_model_name,
                protenix_cli=config.metrics.protenix_cli,
                protenix_use_default_params=config.metrics.protenix_use_default_params,
                protenix_use_msa=config.metrics.protenix_use_msa,
                protenix_seeds=config.metrics.protenix_seeds,
                ligandmpnn_run=ligandmpnn_run,
                seq_index=decoded_idx,
                sequence_title=sequence_title,
                compute_tm_score=structure_cfg.compute_tm_score,
                tmalign_binary=config.metrics.tmalign_binary,
                reference_chain_id=structure_cfg.reference_chain_id,
                predicted_chain_id=structure_cfg.predicted_chain_id,
                fixed_residues=config.activity_matrix.fixed_residues,
            )
        for metric_name in STRUCTURE_METRIC_COLUMNS:
            metrics_df_single.at[row_idx, metric_name] = structure_metric_cache[seq].get(metric_name)


def _resolve_reference_structure_path(
    *,
    config: ThymeConfig,
    logger,
    structure_path: Path,
) -> Path:
    """Return an existing reference structure path, fetching it if the ctx path is stale."""
    structure_path = Path(structure_path)
    if structure_path.exists():
        return structure_path

    log_warning = getattr(logger, "warning", getattr(logger, "info", None))
    if log_warning is not None:
        log_warning(
            "Reference structure %s does not exist. Attempting to fetch/restore it for structure metrics.",
            structure_path,
        )
    try:
        restored_path = Path(
            fetch_and_prepare_structure(
                structuredb_id=config.ligandmpnn.structuredb_id,
                output_dir=structure_path.parent,
            )
        )
    except Exception as exc:
        raise FileNotFoundError(
            "Reference structure is required for structure metrics and could not be restored: "
            f"{structure_path}"
        ) from exc
    if not restored_path.exists():
        raise FileNotFoundError(
            "Reference structure fetch did not produce an existing file: "
            f"{restored_path}"
        )
    logger.info("Using restored reference structure at %s", restored_path)
    return restored_path


def run_metrics(
    config: ThymeConfig,
    logger,
    all_results: list[tuple[int, list]],
    ligandmpnn_outputs: list[tuple[str, str]],
    results_root: Path,
    proteome_cache_label: str,
    structure_id_safe: Optional[str] = None,
    structure_path: Optional[Path] = None,
    pdb_id_safe: Optional[str] = None,
    pdb_path: Optional[Path] = None,
    prepared_runs: Optional[list[dict]] = None,
) -> pd.DataFrame:
    """Stage: run_metrics.

    Responsibilities:
    - Compute sequence/structure metrics per LigandMPNN seed.
    - Optionally compute structure RMSD and TM-score for decoded sequences and the LigandMPNN output sequence.
    """
    logger.info("=== STAGE 4: COMPUTE METRICS AND SAVE OUTPUTS ===")
    structure_cfg = config.metrics.structure

    if structure_id_safe is None:
        structure_id_safe = pdb_id_safe
    if structure_path is None:
        structure_path = pdb_path
    if structure_id_safe is None:
        raise ValueError("structure_id_safe (or legacy pdb_id_safe) is required for run_metrics.")
    if structure_path is None:
        raise ValueError("structure_path (or legacy pdb_path) is required for run_metrics.")
    structure_path = Path(structure_path)
    if structure_cfg.enabled or structure_cfg.compute_tm_score:
        structure_path = _resolve_reference_structure_path(
            config=config,
            logger=logger,
            structure_path=structure_path,
        )

    logger.info("Organizing metrics per LigandMPNN seed.")
    final_selection_settings = _resolve_final_selection_settings(config.decoder)
    structure_metric_cache: Dict[str, Dict[str, Optional[float]]] = {}
    per_run_metrics: list[pd.DataFrame] = []
    results_by_idx = dict(all_results)
    if prepared_runs is None:
        prepared_runs = []
    prepared_by_idx = {int(entry["idx"]): entry for entry in prepared_runs if isinstance(entry, dict) and "idx" in entry}
    genp_fasta_path = [pair[0] for pair in ligandmpnn_outputs]
    genp_npz_path = [pair[1] for pair in ligandmpnn_outputs]

    for idx, (fasta_path, npz_path) in enumerate(zip(genp_fasta_path, genp_npz_path), 1):
        best_seqs = results_by_idx.get(idx, [])
        npz_parent = Path(npz_path).parent
        seed_label = extract_seed_label(npz_parent, fallback=f"run{idx}")
        seed_folder = sanitize_label(seed_label)
        run_dir = results_root / "output_sequences_metrics" / seed_folder
        run_dir.mkdir(parents=True, exist_ok=True)

        run_all_results = [(1, best_seqs)]
        run_outputs = [(fasta_path, npz_path)]
        prepared = prepared_by_idx.get(idx, {})
        run_scoring_contexts = None
        if (
            prepared.get("scoring_log_probs") is not None
            and prepared.get("scoring_wildtype_seq")
            and prepared.get("scoring_optimal_seq")
        ):
            run_scoring_contexts = [
                {
                    "log_probs": prepared.get("scoring_log_probs"),
                    "decode_log_probs": prepared.get("adjusted_log_probs"),
                    "wildtype_seq": prepared.get("scoring_wildtype_seq"),
                    "optimal_seq": prepared.get("scoring_optimal_seq"),
                }
            ]
        logger.info("Computing metrics for seed '%s'", seed_label)
        metrics_df_single = compute_metrics(
            run_all_results,
            run_outputs,
            run_dir,
            scoring_contexts=run_scoring_contexts,
        )
        metrics_df_single["ligandmpnn_run"] = idx
        metrics_df_single["seed"] = seed_label
        metrics_df_single["results_dir"] = str(run_dir)
        metrics_df_single["reference_length_mode"] = prepared.get(
            "reference_length_mode",
            config.ligandmpnn.reference_length_mode,
        )
        metrics_csv_path = run_dir / "decoded_sequences_metrics.csv"
        metrics_updated = False

        if config.metrics.immunogenicity.enabled:
            immuno_cfg = config.metrics.immunogenicity
            sequence_rows = metrics_df_single[
                metrics_df_single["sequence"].notna() & metrics_df_single["sequence"].astype(str).ne("")
            ].copy()
            sequence_ids = _build_immunogenicity_sequence_ids(
                metrics_df_single=sequence_rows,
                run_dir=run_dir,
                structure_id_safe=structure_id_safe,
                seed_folder=seed_folder,
            )
            logger.info(
                "Computing immunogenicity metrics for seed '%s' (mode=%s)",
                seed_label,
                immuno_cfg.mode,
            )
            immuno_df = compute_immunogenicity_metrics(
                sequences=sequence_rows["sequence"].astype(str).tolist(),
                sequence_ids=sequence_ids,
                mode=immuno_cfg.mode,
                alleles_i=immuno_cfg.alleles_i,
                alleles_ii=immuno_cfg.alleles_ii,
                lengths_i=immuno_cfg.lengths_i,
                lengths_ii=immuno_cfg.lengths_ii,
                strong_ic50_threshold=immuno_cfg.strong_ic50_threshold,
                weak_ic50_threshold=immuno_cfg.weak_ic50_threshold,
                cache_dir=immuno_cfg.cache_dir,
                timeout=immuno_cfg.timeout,
                mhcnuggets_python_binary=immuno_cfg.mhcnuggets_python_binary,
                mhcnuggets_module=immuno_cfg.mhcnuggets_module,
                mhcnuggets_model_weights_path=immuno_cfg.mhcnuggets_model_weights_path,
                mhcnuggets_mhc_path=immuno_cfg.mhcnuggets_mhc_path,
            )
            if not immuno_df.empty:
                metrics_df_single = metrics_df_single.merge(immuno_df, on="sequence", how="left")
                metrics_df_single["input_immunogenicity_burden"] = np.nan
                metrics_df_single["delta_immunogenicity_burden_vs_input"] = np.nan
                metrics_df_single["lower_predicted_immunogenicity_vs_input"] = pd.NA

                input_rows = metrics_df_single[metrics_df_single["sequence_label"] == "wildtype"]
                baseline = np.nan
                if not input_rows.empty:
                    baseline = input_rows["immunogenicity_burden_score"].iloc[0]
                if pd.notna(baseline):
                    metrics_df_single["input_immunogenicity_burden"] = float(baseline)
                    metrics_df_single["delta_immunogenicity_burden_vs_input"] = (
                        metrics_df_single["immunogenicity_burden_score"] - float(baseline)
                    )
                    non_null_delta = metrics_df_single["delta_immunogenicity_burden_vs_input"].notna()
                    metrics_df_single.loc[non_null_delta, "lower_predicted_immunogenicity_vs_input"] = (
                        metrics_df_single.loc[non_null_delta, "delta_immunogenicity_burden_vs_input"] < 0
                    )
                metrics_df_single = _persist_metrics_csv(metrics_df_single, metrics_csv_path)
                logger.info("Updated metrics with immunogenicity columns at %s", metrics_csv_path)
                metrics_updated = True

        metrics_df_single = _persist_ranked_metrics(
            metrics_df_single,
            final_selection_settings["ranking_metric"],
            metrics_csv_path,
        )

        if structure_cfg.enabled or structure_cfg.compute_tm_score:
            metrics_csv_path = run_dir / "decoded_sequences_metrics.csv"
            for metric_name in STRUCTURE_METRIC_COLUMNS:
                metrics_df_single[metric_name] = np.nan
            structure_rows = _select_structure_metric_rows(metrics_df_single, structure_cfg)
            selected_count = int(metrics_df_single["structure_metrics_selected"].sum())
            total_structure_candidates = int(
                metrics_df_single["sequence_label"].astype(str).str.lower().isin(
                    ["decoded", "mpnn_reference", "mpnn_argmax", "wildtype"]
                ).sum()
            )
            logger.info(
                "Selected %d of %d candidate rows for structure metrics for seed '%s'.",
                selected_count,
                total_structure_candidates,
                seed_label,
            )
            for row_idx, row in structure_rows.iterrows():
                seq = row["sequence"]
                if not seq:
                    continue
                sequence_label = str(row.get("sequence_label") or "").strip().lower()
                decoded_idx = int(row["seq_index"]) if pd.notna(row["seq_index"]) else None
                if sequence_label == "decoded":
                    sequence_title = (
                        f"{Path(fasta_path).stem}_{decoded_idx:03d}"
                        if decoded_idx is not None
                        else Path(fasta_path).stem
                    )
                elif sequence_label == "mpnn_reference":
                    sequence_title = f"{Path(fasta_path).stem}_mpnn_reference"
                elif sequence_label == "mpnn_argmax":
                    sequence_title = f"{Path(fasta_path).stem}_mpnn_argmax"
                else:
                    sequence_title = Path(fasta_path).stem
                if seq not in structure_metric_cache:
                    structure_metric_cache[seq] = structure_metrics(
                        decoded_seq=seq,
                        input_structure_path=str(structure_path),
                        model=structure_cfg.model,
                        boltz_repo=config.metrics.boltz_repo,
                        cache_dir=config.metrics.cache_dir,
                        use_msa_server=config.metrics.use_msa_server,
                        timeout=config.metrics.timeout,
                        protenix_model_name=config.metrics.protenix_model_name,
                        protenix_cli=config.metrics.protenix_cli,
                        protenix_use_default_params=config.metrics.protenix_use_default_params,
                        protenix_use_msa=config.metrics.protenix_use_msa,
                        protenix_seeds=config.metrics.protenix_seeds,
                        ligandmpnn_run=idx,
                        seq_index=decoded_idx if sequence_label == "decoded" else None,
                        sequence_title=sequence_title,
                        compute_tm_score=structure_cfg.compute_tm_score,
                        tmalign_binary=config.metrics.tmalign_binary,
                        reference_chain_id=structure_cfg.reference_chain_id,
                        predicted_chain_id=structure_cfg.predicted_chain_id,
                        fixed_residues=config.activity_matrix.fixed_residues,
                    )
                for metric_name in STRUCTURE_METRIC_COLUMNS:
                    metrics_df_single.at[row_idx, metric_name] = structure_metric_cache[seq].get(metric_name)
            metrics_updated = True

        if metrics_updated:
            logger.info("Updated metrics at %s", metrics_csv_path)

        metrics_df_single = _persist_ranked_metrics(
            metrics_df_single,
            final_selection_settings["ranking_metric"],
            metrics_csv_path,
        )

        per_run_metrics.append(metrics_df_single)

    for idx, best_seqs in all_results:
        for i, entry in enumerate(best_seqs, 1):
            seq, score, _start_node, _start_pos, _metadata = _normalize_decoded_result(entry)
            logger.info("Decoded sequence %s for LigandMPNN output #%s: %s with score %s", i, idx, seq, score)

    metrics_df = pd.concat(per_run_metrics, ignore_index=True) if per_run_metrics else pd.DataFrame()
    if not metrics_df.empty and "sequence" in metrics_df.columns:
        reordered_columns = [col for col in metrics_df.columns if col != "sequence"] + ["sequence"]
        metrics_df = metrics_df[reordered_columns]
    return metrics_df
