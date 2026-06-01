"""Stage 3: decode best sequences from the de Bruijn graph."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..config import ThymeConfig
from ..utils import (
    compute_metrics,
    extract_seed_label,
    sanitize_label,
    save_decoded_sequences,
    select_confident_start_nodes_simple,
    viterbi_decode_confidence_guided,
)


SEQUENCE_RANKING_DIRECTIONS = {
    "decoding_score": "desc",
    "sequence_recovery_vs_wildtype": "desc",
    "needle_score_vs_wildtype": "desc",
    "needle_score_norm_vs_wildtype": "desc",
    "needle_identity_vs_wildtype": "desc",
    "needle_similarity_vs_wildtype": "desc",
    "needle_gap_fraction_vs_wildtype": "asc",
    "sequence_entropy_norm": "desc",
    "sequence_longest_homopolymer_run": "asc",
    "sequence_longest_homopolymer_fraction": "asc",
    "sequence_complexity_score": "desc",
    "delta_sequence_entropy_norm_vs_wildtype": "desc",
    "delta_sequence_longest_homopolymer_run_vs_wildtype": "asc",
    "delta_sequence_longest_homopolymer_fraction_vs_wildtype": "asc",
    "delta_sequence_complexity_score_vs_wildtype": "desc",
    "sequence_recovery_vs_mpnn_reference": "desc",
    "sequence_recovery_vs_mpnn_argmax": "desc",
    "highconf_recovery_vs_mpnn_reference_p90": "desc",
    "mean_logprob": "desc",
    "perplexity": "asc",
    "delta_mean_logprob_vs_mpnn_reference": "desc",
    "delta_mean_logprob_vs_mpnn_argmax": "desc",
}


def _build_run_dir(
    *,
    idx: int,
    npz_path: Path,
    results_root: Path,
) -> tuple[Path, str]:
    seed_label = extract_seed_label(npz_path.parent, fallback=f"run{idx}")
    seed_folder = sanitize_label(seed_label)
    run_dir = results_root / "output_sequences_metrics" / seed_folder
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, seed_label


def _build_scoring_context(prepared: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
    if (
        prepared.get("scoring_log_probs") is not None
        and prepared.get("scoring_wildtype_seq")
        and prepared.get("scoring_optimal_seq")
    ):
        return [
            {
                "log_probs": prepared.get("scoring_log_probs"),
                "decode_log_probs": prepared.get("adjusted_log_probs"),
                "wildtype_seq": prepared.get("scoring_wildtype_seq"),
                "optimal_seq": prepared.get("scoring_optimal_seq"),
            }
        ]
    return None


def _normalize_start_nodes(start_nodes: Any) -> list[tuple[str, int]]:
    if not isinstance(start_nodes, list):
        return [(str(start_nodes), 0)]
    if not start_nodes:
        return []
    first = start_nodes[0]
    if isinstance(first, tuple):
        normalized = []
        for node, start_pos in start_nodes:
            normalized.append((str(node), int(start_pos)))
        return normalized
    return [(str(node), 0) for node in start_nodes]


def _write_start_nodes_csv(path: Path, start_nodes: list[tuple[str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "start_node", "start_pos"])
        writer.writeheader()
        for rank, (start_node, start_pos) in enumerate(start_nodes, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "start_node": start_node,
                    "start_pos": int(start_pos),
                }
            )


def _run_decode_pass(
    *,
    graph,
    reverse_graph,
    adjusted_log_probs,
    seq_length: int,
    kmer_counts,
    primary_k: int,
    other_ks,
    other_k_bonus: float,
    count_clip: Optional[int],
    allow_soft_edges: bool,
    soft_edge_penalty: float,
    soft_edge_reentry_bonus: float,
    soft_edge_top_aas: int,
    max_soft_edges_total: int,
    max_consecutive_soft_edges: int,
    soft_edge_requires_existing_target_node: bool,
    soft_min_confidence: float,
    soft_model_margin: float,
    beam_width: int,
    num_final_seqs: int,
    start_nodes: list[tuple[str, int]],
    logger,
) -> list[tuple]:
    results: list[tuple] = []
    for start_node, start_pos in start_nodes:
        logger.info("Decoding from start node: %s (start_pos=%s)", start_node, start_pos)
        decoded = viterbi_decode_confidence_guided(
            graph,
            start_node,
            seq_length,
            adjusted_log_probs,
            reverse_graph=reverse_graph,
            kmer_counts=kmer_counts,
            primary_k=primary_k,
            other_ks=other_ks,
            other_k_bonus=other_k_bonus,
            count_clip=count_clip,
            allow_soft_edges=allow_soft_edges,
            soft_edge_penalty=soft_edge_penalty,
            soft_edge_reentry_bonus=soft_edge_reentry_bonus,
            soft_edge_top_aas=soft_edge_top_aas,
            max_soft_edges_total=max_soft_edges_total,
            max_consecutive_soft_edges=max_consecutive_soft_edges,
            soft_edge_requires_existing_target_node=soft_edge_requires_existing_target_node,
            soft_min_confidence=soft_min_confidence,
            soft_model_margin=soft_model_margin,
            num_final_seqs=num_final_seqs,
            beam_width=beam_width,
            start_pos=start_pos,
        )
        results.extend(decoded)
    return results


def _result_metadata_lookup(results: list[tuple]) -> dict[tuple[str, float, str, int], dict[str, Any]]:
    lookup: dict[tuple[str, float, str, int], dict[str, Any]] = {}
    for entry in results:
        if not isinstance(entry, (tuple, list)) or len(entry) < 4:
            continue
        sequence = str(entry[0])
        score = float(entry[1]) if entry[1] is not None else float("nan")
        start_node = str(entry[2]) if entry[2] is not None else ""
        start_pos = int(entry[3]) if entry[3] is not None else 0
        metadata = entry[4] if len(entry) > 4 and isinstance(entry[4], dict) else None
        if metadata is None:
            continue
        lookup[(sequence, score, start_node, start_pos)] = metadata
    return lookup


def _persist_sequence_metrics(
    *,
    run_results: list[tuple],
    idx: int,
    run_dir: Path,
    fasta_path: Path,
    npz_path: Path,
    scoring_contexts: Optional[list[dict[str, Any]]],
    raw_csv_name: str,
    fasta_name: str,
    metrics_filename: str,
    ranking_metric: str,
) -> pd.DataFrame:
    metrics_df = compute_metrics(
        [(1, run_results)],
        [(fasta_path, npz_path)],
        run_dir,
        scoring_contexts=scoring_contexts,
        raw_csv_name=raw_csv_name,
        fasta_name=fasta_name,
        output_filename=metrics_filename,
    )
    metrics_df["prepared_run_idx"] = idx
    metrics_df["ranking_metric"] = ranking_metric
    metrics_df.to_csv(run_dir / metrics_filename, index=False)
    return metrics_df


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _bool_series(frame: pd.DataFrame, column: str, *, default: bool) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=bool)
    values = frame[column]
    if values.dtype == bool:
        return values.fillna(default)
    return values.fillna(default).astype(bool)


def _sequence_composite_scores(frame: pd.DataFrame) -> pd.Series:
    delta_ref = _numeric_series(frame, "delta_mean_logprob_vs_mpnn_reference").clip(upper=0.0)
    delta_argmax = _numeric_series(frame, "delta_mean_logprob_vs_mpnn_argmax").clip(upper=0.0)
    perplexity = _numeric_series(frame, "perplexity")
    decode_support = pd.concat(
        [
            (delta_ref / 0.35).map(np.exp),
            (delta_argmax / 0.35).map(np.exp),
            (-(perplexity - 1.0).clip(lower=0.0) / 1.5).map(np.exp),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    model_align = pd.concat(
        [
            _numeric_series(frame, "sequence_recovery_vs_mpnn_reference").clip(lower=0.0, upper=1.0),
            _numeric_series(frame, "sequence_recovery_vs_mpnn_argmax").clip(lower=0.0, upper=1.0),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    wildtype = pd.concat(
        [
            _numeric_series(frame, "sequence_recovery_vs_wildtype").clip(lower=0.0, upper=1.0),
            _numeric_series(frame, "needle_score_norm_vs_wildtype").clip(lower=0.0),
            _numeric_series(frame, "needle_identity_vs_wildtype").clip(lower=0.0, upper=1.0),
            _numeric_series(frame, "needle_similarity_vs_wildtype").clip(lower=0.0, upper=1.0),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    keyres = _numeric_series(frame, "highconf_recovery_vs_mpnn_reference_p90")
    keyres = keyres.where(keyres.notna(), _numeric_series(frame, "sequence_recovery_vs_mpnn_reference"))
    homopolymer_vs_wildtype = _numeric_series(
        frame,
        "delta_sequence_longest_homopolymer_fraction_vs_wildtype",
    )
    complexity_delta_vs_wildtype = _numeric_series(
        frame,
        "delta_sequence_complexity_score_vs_wildtype",
    )
    complexity = pd.concat(
        [
            _numeric_series(frame, "sequence_complexity_score").clip(lower=0.0, upper=1.0),
            (-(homopolymer_vs_wildtype.clip(lower=0.0) / 0.03)).map(np.exp),
            ((complexity_delta_vs_wildtype.clip(upper=0.0)) / 0.08).map(np.exp),
        ],
        axis=1,
    ).mean(axis=1, skipna=True).fillna(1.0)
    composite = (
        0.18 * decode_support
        + 0.27 * model_align
        + 0.27 * wildtype
        + 0.15 * keyres
        + 0.13 * complexity
    )
    seq_length_delta = _numeric_series(frame, "seq_length_delta").abs().fillna(0.0)
    expected_seq_length = _numeric_series(frame, "expected_seq_length")
    valid_expected = expected_seq_length.where(expected_seq_length > 0)
    relative_length_delta = (seq_length_delta / valid_expected).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Allow small length deviations up to 5%, then linearly penalize up to the
    # historical max penalty of 0.40 by 20% relative length error.
    length_penalty = ((relative_length_delta - 0.05) / 0.15).clip(lower=0.0, upper=1.0) * 0.40
    keyres_penalty = (keyres < 0.05).fillna(False).astype(float) * 0.10
    homopolymer_penalty = (homopolymer_vs_wildtype.clip(lower=0.0) > 0.05).fillna(False).astype(float) * 0.10
    return composite - length_penalty - keyres_penalty - homopolymer_penalty


def _ranking_scores(frame: pd.DataFrame, ranking_metric: str) -> pd.Series:
    if ranking_metric == "sequence_composite_v1":
        return _sequence_composite_scores(frame)
    if ranking_metric not in SEQUENCE_RANKING_DIRECTIONS:
        raise ValueError(
            "Unsupported sequence ranking metric "
            f"'{ranking_metric}'. Supported values: sequence_composite_v1, "
            f"{', '.join(sorted(SEQUENCE_RANKING_DIRECTIONS))}."
        )
    series = _numeric_series(frame, ranking_metric)
    direction = SEQUENCE_RANKING_DIRECTIONS[ranking_metric]
    return series if direction == "desc" else -series


def _decoded_rows_with_scores(metrics_df: pd.DataFrame, ranking_metric: str) -> pd.DataFrame:
    if "sequence_label" not in metrics_df.columns:
        return metrics_df.iloc[0:0].copy()
    decoded = metrics_df[metrics_df["sequence_label"] == "decoded"].copy()
    if decoded.empty:
        return decoded
    decoded["ranking_score"] = _ranking_scores(decoded, ranking_metric)
    decoded["ranking_metric"] = ranking_metric
    decoded["decoding_score"] = pd.to_numeric(decoded.get("decoding_score"), errors="coerce")
    decoded = decoded[decoded["ranking_score"].notna()].copy()
    decoded.sort_values(
        by=["ranking_score", "decoding_score"],
        ascending=[False, False],
        inplace=True,
        kind="mergesort",
    )
    return decoded


def _persist_ranked_metrics(metrics_df: pd.DataFrame, ranking_metric: str, output_path: Path) -> pd.DataFrame:
    ranked = metrics_df.copy()
    ranked["ranking_score"] = _ranking_scores(ranked, ranking_metric)
    ranked["ranking_metric"] = ranking_metric
    ranked.to_csv(output_path, index=False)
    return ranked


def _results_from_ranked_metrics(
    metrics_df: pd.DataFrame,
    *,
    ranking_metric: str,
    fallback_results: list[tuple],
) -> list[tuple]:
    decoded = _decoded_rows_with_scores(metrics_df, ranking_metric)
    if decoded.empty:
        return fallback_results

    metadata_lookup = _result_metadata_lookup(fallback_results)
    ranked_results: list[tuple] = []
    for _, row in decoded.iterrows():
        sequence = str(row.get("sequence") or "")
        if not sequence:
            continue
        decoding_score = float(row["decoding_score"]) if pd.notna(row.get("decoding_score")) else float("nan")
        start_node = str(row["start_node"]) if pd.notna(row.get("start_node")) else ""
        start_pos = int(row["start_pos"]) if pd.notna(row.get("start_pos")) else 0
        metadata = metadata_lookup.get((sequence, decoding_score, start_node, start_pos))
        if metadata is not None:
            ranked_results.append((sequence, decoding_score, start_node, start_pos, metadata))
        else:
            ranked_results.append((sequence, decoding_score, start_node, start_pos))
    return ranked_results or fallback_results


def _select_top_start_nodes(
    metrics_df: pd.DataFrame,
    *,
    ranking_metric: str,
    top_n: int,
    fallback_start_nodes: list[tuple[str, int]],
    logger,
) -> list[tuple[str, int]]:
    decoded = _decoded_rows_with_scores(metrics_df, ranking_metric)
    selected: list[tuple[str, int]] = []
    seen = set()
    for _, row in decoded.iterrows():
        start_node = row.get("start_node")
        start_pos = row.get("start_pos")
        if not isinstance(start_node, str) or not start_node:
            continue
        start_pos_int = int(start_pos) if pd.notna(start_pos) else 0
        key = (start_node, start_pos_int)
        if key in seen:
            continue
        seen.add(key)
        selected.append(key)
        if len(selected) >= top_n:
            break
    if selected:
        return selected
    logger.warning(
        "No ranked decoded sequences available for start-node refinement; falling back to the first %s explore nodes.",
        top_n,
    )
    return fallback_start_nodes[:top_n]


def _select_finalists(
    metrics_frames: list[pd.DataFrame],
    *,
    ranking_metric: str,
    top_sequences: int,
    dedupe_sequences: bool,
) -> pd.DataFrame:
    if not metrics_frames:
        return pd.DataFrame()
    pooled = pd.concat(metrics_frames, ignore_index=True)
    ranked = _decoded_rows_with_scores(pooled, ranking_metric)
    if ranked.empty:
        return ranked
    if dedupe_sequences and "sequence" in ranked.columns:
        ranked = ranked.drop_duplicates(subset=["sequence"], keep="first")
    finalists = ranked.head(top_sequences).copy()
    finalists["rank"] = range(1, len(finalists) + 1)
    return finalists


def _write_finalists_csv(finalists: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finalists.to_csv(path, index=False)


def _resolve_final_selection_settings(decoder_cfg) -> dict[str, Any]:
    final_cfg = getattr(decoder_cfg, "final_selection", None)
    if final_cfg is not None:
        ranking_metric = str(final_cfg.ranking_metric)
        top_sequences = final_cfg.top_sequences
        dedupe_sequences = bool(final_cfg.dedupe_sequences)
    else:
        ranking_metric = str(decoder_cfg.ranking_metric)
        top_sequences = None
        dedupe_sequences = True

    resolved_top_sequences = (
        int(top_sequences)
        if top_sequences is not None
        else int(decoder_cfg.num_final_seqs_per_start_node)
    )
    return {
        "ranking_metric": ranking_metric,
        "top_sequences": resolved_top_sequences,
        "dedupe_sequences": dedupe_sequences,
    }


def _resolve_funnel_settings(decoder_cfg) -> dict[str, Any]:
    funnel_cfg = decoder_cfg.funnel
    explore_cfg = funnel_cfg.explore
    refine_cfg = funnel_cfg.refine
    final_cfg = decoder_cfg.final_selection
    explore_num_start_nodes = int(explore_cfg.num_start_nodes or decoder_cfg.num_start_nodes)
    refine_top_start_nodes = int(
        refine_cfg.top_start_nodes
        if refine_cfg.top_start_nodes is not None
        else min(explore_num_start_nodes, max(1, decoder_cfg.num_start_nodes))
    )
    refine_num_final_seqs = int(
        refine_cfg.num_final_seqs_per_start_node
        if refine_cfg.num_final_seqs_per_start_node is not None
        else decoder_cfg.num_final_seqs_per_start_node
    )
    refine_beam_width = int(refine_cfg.beam_width if refine_cfg.beam_width is not None else decoder_cfg.beam_width)
    final_top_sequences = int(
        final_cfg.top_sequences if final_cfg.top_sequences is not None else refine_num_final_seqs
    )
    return {
        "explore_num_start_nodes": explore_num_start_nodes,
        "explore_num_final_seqs": int(explore_cfg.num_final_seqs_per_start_node),
        "explore_beam_width": int(explore_cfg.beam_width if explore_cfg.beam_width is not None else decoder_cfg.beam_width),
        "explore_top_k_ann": int(explore_cfg.top_k_ann if explore_cfg.top_k_ann is not None else decoder_cfg.top_k_ann),
        "explore_ranking_metric": str(explore_cfg.ranking_metric),
        "refine_top_start_nodes": refine_top_start_nodes,
        "refine_num_final_seqs": refine_num_final_seqs,
        "refine_beam_width": refine_beam_width,
        "final_top_sequences": final_top_sequences,
        "final_ranking_metric": str(final_cfg.ranking_metric),
        "final_dedupe_sequences": bool(final_cfg.dedupe_sequences),
    }


def _run_single_pass(
    *,
    config: ThymeConfig,
    logger,
    graph,
    reverse_graph,
    prepared_runs: list[dict],
    kmer_counts,
    ann_index,
    node_list,
    ligandmpnn_outputs: list[tuple[Path, Path]],
    results_root: Path,
    proteome_cache_label: str,
    structure_id_safe: str,
) -> list[tuple[int, list]]:
    graph_cfg = config.proteome.graph
    decoder_cfg = config.decoder
    soft_edges_cfg = decoder_cfg.soft_edges
    ranking_metric = str(decoder_cfg.ranking_metric)
    final_selection_settings = _resolve_final_selection_settings(decoder_cfg)
    all_results = []
    ranked_metric_frames: list[pd.DataFrame] = []
    for prepared in prepared_runs:
        idx = prepared["idx"]
        adjusted_log_probs = prepared["adjusted_log_probs"]
        seq_length = int(prepared.get("decode_seq_length") or adjusted_log_probs.shape[0])
        logger.info("=== Decoding for LigandMPNN output #%s ===", idx)
        logger.info("=== Stage 3a: Select best start nodes with Viterbi decoding and ANN index speed-up ===")
        start_nodes = _normalize_start_nodes(
            select_confident_start_nodes_simple(
                graph,
                adjusted_log_probs,
                primary_k=graph_cfg.primary_k,
                num_start_nodes=decoder_cfg.num_start_nodes,
                ann_index=ann_index,
                node_list=node_list,
                top_k_ann=decoder_cfg.top_k_ann,
                export_base_path=results_root / "array_exports" / f"seed{idx}_explore_start_nodes",
                use_residue_features=graph_cfg.ann_use_residue_features,
            )
        )
        logger.info("Selected %s start nodes for decoding: %s", len(start_nodes), start_nodes)
        logger.info("=== Stage 3b: Viterbi decoding to find best full sequences ===")
        results = _run_decode_pass(
            graph=graph,
            reverse_graph=reverse_graph,
            adjusted_log_probs=adjusted_log_probs,
            seq_length=seq_length,
            kmer_counts=kmer_counts,
            primary_k=graph_cfg.primary_k,
            other_ks=graph_cfg.other_ks,
            other_k_bonus=graph_cfg.other_k_bonus,
            count_clip=graph_cfg.count_clip,
            allow_soft_edges=soft_edges_cfg.enabled,
            soft_edge_penalty=soft_edges_cfg.soft_edge_penalty,
            soft_edge_reentry_bonus=soft_edges_cfg.soft_edge_reentry_bonus,
            soft_edge_top_aas=soft_edges_cfg.soft_edge_top_aas,
            max_soft_edges_total=soft_edges_cfg.max_soft_edges_total,
            max_consecutive_soft_edges=soft_edges_cfg.max_consecutive_soft_edges,
            soft_edge_requires_existing_target_node=soft_edges_cfg.soft_edge_requires_existing_target_node,
            soft_min_confidence=soft_edges_cfg.soft_min_confidence,
            soft_model_margin=soft_edges_cfg.soft_model_margin,
            beam_width=decoder_cfg.beam_width,
            num_final_seqs=decoder_cfg.num_final_seqs_per_start_node,
            start_nodes=start_nodes,
            logger=logger,
        )
        fasta_path, npz_path = ligandmpnn_outputs[idx - 1]
        run_dir, seed_label = _build_run_dir(
            idx=idx,
            npz_path=Path(npz_path),
            results_root=results_root,
        )
        scoring_contexts = _build_scoring_context(prepared)
        save_decoded_sequences(
            all_results=[(1, results)],
            ligandmpnn_outputs=[ligandmpnn_outputs[idx - 1]],
            output_dir=run_dir,
            raw_csv_name="prerank_decoded_sequences_raw.csv",
            fasta_name="prerank_decoded_sequences.fasta",
        )
        prerank_metrics = _persist_sequence_metrics(
            run_results=results,
            idx=idx,
            run_dir=run_dir,
            fasta_path=Path(fasta_path),
            npz_path=Path(npz_path),
            scoring_contexts=scoring_contexts,
            raw_csv_name="prerank_decoded_sequences_raw.csv",
            fasta_name="prerank_decoded_sequences.fasta",
            metrics_filename="prerank_sequence_metrics.csv",
            ranking_metric=ranking_metric,
        )
        results = _results_from_ranked_metrics(
            prerank_metrics,
            ranking_metric=ranking_metric,
            fallback_results=results,
        )
        save_decoded_sequences(
            all_results=[(1, results)],
            ligandmpnn_outputs=[ligandmpnn_outputs[idx - 1]],
            output_dir=run_dir,
        )
        final_metrics = _persist_sequence_metrics(
            run_results=results,
            idx=idx,
            run_dir=run_dir,
            fasta_path=Path(fasta_path),
            npz_path=Path(npz_path),
            scoring_contexts=scoring_contexts,
            raw_csv_name="decoded_sequences_raw.csv",
            fasta_name="decoded_sequences.fasta",
            metrics_filename="decoded_sequences_metrics.csv",
            ranking_metric=ranking_metric,
        )
        final_metrics["seed"] = seed_label
        final_metrics["results_dir"] = str(run_dir)
        ranked_metrics = _persist_ranked_metrics(
            final_metrics,
            ranking_metric,
            run_dir / "decoded_sequences_metrics.csv",
        )
        ranked_metric_frames.append(ranked_metrics)
        logger.info(
            "Ranked %s decoded sequences for seed '%s' using metric '%s'.",
            len(results),
            seed_label,
            ranking_metric,
        )
        logger.info("Decoding complete.")
        all_results.append((idx, results))

    finalists = _select_finalists(
        ranked_metric_frames,
        ranking_metric=final_selection_settings["ranking_metric"],
        top_sequences=final_selection_settings["top_sequences"],
        dedupe_sequences=final_selection_settings["dedupe_sequences"],
    )
    _write_finalists_csv(finalists, results_root / "output_sequences_metrics" / "finalists.csv")

    return all_results


def _run_funnel_pass(
    *,
    config: ThymeConfig,
    logger,
    graph,
    reverse_graph,
    prepared_runs: list[dict],
    kmer_counts,
    ann_index,
    node_list,
    ligandmpnn_outputs: list[tuple[Path, Path]],
    results_root: Path,
    proteome_cache_label: str,
    structure_id_safe: str,
) -> list[tuple[int, list]]:
    graph_cfg = config.proteome.graph
    decoder_cfg = config.decoder
    soft_edges_cfg = decoder_cfg.soft_edges
    settings = _resolve_funnel_settings(config.decoder)
    refine_metric_frames: list[pd.DataFrame] = []
    run_outputs_by_idx: dict[int, tuple[Path, Path]] = {
        idx: (Path(fasta_path), Path(npz_path))
        for idx, (fasta_path, npz_path) in enumerate(ligandmpnn_outputs, 1)
    }
    run_dirs: dict[int, Path] = {}
    refine_results_by_idx: dict[int, list[tuple]] = {}

    logger.info("=== STAGE 3: FUNNEL DECODING ===")
    logger.info(
        "Explore pass: %s start nodes, %s final seq/start node, beam=%s, ranking=%s",
        settings["explore_num_start_nodes"],
        settings["explore_num_final_seqs"],
        settings["explore_beam_width"],
        settings["explore_ranking_metric"],
    )
    logger.info(
        "Refine pass: top %s start nodes, %s final seq/start node, beam=%s",
        settings["refine_top_start_nodes"],
        settings["refine_num_final_seqs"],
        settings["refine_beam_width"],
    )
    logger.info(
        "Final selection: top %s sequences, ranking=%s, dedupe=%s",
        settings["final_top_sequences"],
        settings["final_ranking_metric"],
        settings["final_dedupe_sequences"],
    )

    for prepared in prepared_runs:
        idx = int(prepared["idx"])
        fasta_path, npz_path = run_outputs_by_idx[idx]
        run_dir, seed_label = _build_run_dir(
            idx=idx,
            npz_path=npz_path,
            results_root=results_root,
        )
        run_dirs[idx] = run_dir
        adjusted_log_probs = prepared["adjusted_log_probs"]
        seq_length = int(prepared.get("decode_seq_length") or adjusted_log_probs.shape[0])
        scoring_contexts = _build_scoring_context(prepared)

        logger.info("=== Funnel decoding for LigandMPNN output #%s (%s) ===", idx, seed_label)
        explore_start_nodes = _normalize_start_nodes(
            select_confident_start_nodes_simple(
                graph,
                adjusted_log_probs,
                primary_k=graph_cfg.primary_k,
                num_start_nodes=settings["explore_num_start_nodes"],
                ann_index=ann_index,
                node_list=node_list,
                top_k_ann=settings["explore_top_k_ann"],
                export_base_path=results_root / "array_exports" / f"seed{idx}_explore_start_nodes",
                use_residue_features=graph_cfg.ann_use_residue_features,
            )
        )
        logger.info("Explore selected %s start nodes.", len(explore_start_nodes))
        _write_start_nodes_csv(run_dir / "explore_start_nodes.csv", explore_start_nodes)

        explore_results = _run_decode_pass(
            graph=graph,
            reverse_graph=reverse_graph,
            adjusted_log_probs=adjusted_log_probs,
            seq_length=seq_length,
            kmer_counts=kmer_counts,
            primary_k=graph_cfg.primary_k,
            other_ks=graph_cfg.other_ks,
            other_k_bonus=graph_cfg.other_k_bonus,
            count_clip=graph_cfg.count_clip,
            allow_soft_edges=soft_edges_cfg.enabled,
            soft_edge_penalty=soft_edges_cfg.soft_edge_penalty,
            soft_edge_reentry_bonus=soft_edges_cfg.soft_edge_reentry_bonus,
            soft_edge_top_aas=soft_edges_cfg.soft_edge_top_aas,
            max_soft_edges_total=soft_edges_cfg.max_soft_edges_total,
            max_consecutive_soft_edges=soft_edges_cfg.max_consecutive_soft_edges,
            soft_edge_requires_existing_target_node=soft_edges_cfg.soft_edge_requires_existing_target_node,
            soft_min_confidence=soft_edges_cfg.soft_min_confidence,
            soft_model_margin=soft_edges_cfg.soft_model_margin,
            beam_width=settings["explore_beam_width"],
            num_final_seqs=settings["explore_num_final_seqs"],
            start_nodes=explore_start_nodes,
            logger=logger,
        )
        save_decoded_sequences(
            all_results=[(1, explore_results)],
            ligandmpnn_outputs=[(fasta_path, npz_path)],
            output_dir=run_dir,
            raw_csv_name="explore_decoded_sequences_raw.csv",
            fasta_name="explore_decoded_sequences.fasta",
        )
        explore_metrics = _persist_sequence_metrics(
            run_results=explore_results,
            idx=idx,
            run_dir=run_dir,
            fasta_path=fasta_path,
            npz_path=npz_path,
            scoring_contexts=scoring_contexts,
            raw_csv_name="explore_decoded_sequences_raw.csv",
            fasta_name="explore_decoded_sequences.fasta",
            metrics_filename="explore_sequence_metrics.csv",
            ranking_metric=settings["explore_ranking_metric"],
        )
        explore_ranked = _persist_ranked_metrics(
            explore_metrics,
            settings["explore_ranking_metric"],
            run_dir / "explore_sequence_metrics.csv",
        )
        refine_start_nodes = _select_top_start_nodes(
            explore_ranked,
            ranking_metric=settings["explore_ranking_metric"],
            top_n=settings["refine_top_start_nodes"],
            fallback_start_nodes=explore_start_nodes,
            logger=logger,
        )
        logger.info("Refine selected %s start nodes.", len(refine_start_nodes))
        _write_start_nodes_csv(run_dir / "refine_start_nodes.csv", refine_start_nodes)

        refine_results = _run_decode_pass(
            graph=graph,
            reverse_graph=reverse_graph,
            adjusted_log_probs=adjusted_log_probs,
            seq_length=seq_length,
            kmer_counts=kmer_counts,
            primary_k=graph_cfg.primary_k,
            other_ks=graph_cfg.other_ks,
            other_k_bonus=graph_cfg.other_k_bonus,
            count_clip=graph_cfg.count_clip,
            allow_soft_edges=soft_edges_cfg.enabled,
            soft_edge_penalty=soft_edges_cfg.soft_edge_penalty,
            soft_edge_reentry_bonus=soft_edges_cfg.soft_edge_reentry_bonus,
            soft_edge_top_aas=soft_edges_cfg.soft_edge_top_aas,
            max_soft_edges_total=soft_edges_cfg.max_soft_edges_total,
            max_consecutive_soft_edges=soft_edges_cfg.max_consecutive_soft_edges,
            soft_edge_requires_existing_target_node=soft_edges_cfg.soft_edge_requires_existing_target_node,
            soft_min_confidence=soft_edges_cfg.soft_min_confidence,
            soft_model_margin=soft_edges_cfg.soft_model_margin,
            beam_width=settings["refine_beam_width"],
            num_final_seqs=settings["refine_num_final_seqs"],
            start_nodes=refine_start_nodes,
            logger=logger,
        )
        refine_results_by_idx[idx] = refine_results
        save_decoded_sequences(
            all_results=[(1, refine_results)],
            ligandmpnn_outputs=[(fasta_path, npz_path)],
            output_dir=run_dir,
            raw_csv_name="refine_decoded_sequences_raw.csv",
            fasta_name="refine_decoded_sequences.fasta",
        )
        refine_metrics = _persist_sequence_metrics(
            run_results=refine_results,
            idx=idx,
            run_dir=run_dir,
            fasta_path=fasta_path,
            npz_path=npz_path,
            scoring_contexts=scoring_contexts,
            raw_csv_name="refine_decoded_sequences_raw.csv",
            fasta_name="refine_decoded_sequences.fasta",
            metrics_filename="refine_sequence_metrics.csv",
            ranking_metric=settings["final_ranking_metric"],
        )
        refine_metrics["seed"] = seed_label
        refine_metrics["results_dir"] = str(run_dir)
        refine_ranked = _persist_ranked_metrics(
            refine_metrics,
            settings["final_ranking_metric"],
            run_dir / "refine_sequence_metrics.csv",
        )
        refine_metric_frames.append(refine_ranked)

    finalists = _select_finalists(
        refine_metric_frames,
        ranking_metric=settings["final_ranking_metric"],
        top_sequences=settings["final_top_sequences"],
        dedupe_sequences=settings["final_dedupe_sequences"],
    )
    _write_finalists_csv(finalists, results_root / "output_sequences_metrics" / "finalists.csv")

    finalists_by_idx: dict[int, list[tuple]] = {
        idx: [] for idx in run_outputs_by_idx
    }
    if not finalists.empty:
        refine_metadata_by_idx = {
            idx: _result_metadata_lookup(results)
            for idx, results in refine_results_by_idx.items()
        }
        for _, row in finalists.iterrows():
            idx = int(row["prepared_run_idx"])
            sequence = str(row["sequence"])
            decoding_score = float(row["decoding_score"]) if pd.notna(row.get("decoding_score")) else float("nan")
            start_node = str(row["start_node"]) if pd.notna(row.get("start_node")) else ""
            start_pos = int(row["start_pos"]) if pd.notna(row.get("start_pos")) else 0
            metadata = refine_metadata_by_idx.get(idx, {}).get((sequence, decoding_score, start_node, start_pos))
            if metadata is not None:
                finalists_by_idx.setdefault(idx, []).append(
                    (sequence, decoding_score, start_node, start_pos, metadata)
                )
            else:
                finalists_by_idx.setdefault(idx, []).append(
                    (sequence, decoding_score, start_node, start_pos)
                )

    all_results: list[tuple[int, list]] = []
    for idx, (fasta_path, npz_path) in run_outputs_by_idx.items():
        run_dir = run_dirs[idx]
        finalists_for_run = finalists_by_idx.get(idx, [])
        logger.info("Saving %s finalist sequences for LigandMPNN output #%s to %s", len(finalists_for_run), idx, run_dir)
        save_decoded_sequences(
            all_results=[(1, finalists_for_run)],
            ligandmpnn_outputs=[(fasta_path, npz_path)],
            output_dir=run_dir,
        )
        all_results.append((idx, finalists_for_run))

    return all_results


def run_decoder(
    config: ThymeConfig,
    logger,
    graph,
    reverse_graph,
    prepared_runs: list[dict],
    uniprot_seq: str,
    kmer_counts,
    ann_index,
    node_list,
    ligandmpnn_outputs: list[tuple[Path, Path]],
    results_root: Path,
    proteome_cache_label: str,
    structure_id_safe: str,
) -> list[tuple[int, list]]:
    """Stage: run_decoder.

    Responsibilities:
    - Select confident start nodes using the ANN index and log_probs.
    - Run Viterbi decoding across the de Bruijn graph to produce best sequences.
    - Optionally run multi-pass funnel decoding with cheap sequence-metric triage.
    - Save decoded sequences to per-seed result directories.
    """
    del uniprot_seq  # retained for CLI compatibility; stage-3 uses prepared scoring contexts instead
    if config.decoder.funnel and config.decoder.funnel.enabled:
        return _run_funnel_pass(
            config=config,
            logger=logger,
            graph=graph,
            reverse_graph=reverse_graph,
            prepared_runs=prepared_runs,
            kmer_counts=kmer_counts,
            ann_index=ann_index,
            node_list=node_list,
            ligandmpnn_outputs=ligandmpnn_outputs,
            results_root=results_root,
            proteome_cache_label=proteome_cache_label,
            structure_id_safe=structure_id_safe,
        )
    logger.info("=== STAGE 3: DECODE BEST SEQUENCE FOR TARGET PROTEIN FROM PROTEOME ===")
    return _run_single_pass(
        config=config,
        logger=logger,
        graph=graph,
        reverse_graph=reverse_graph,
        prepared_runs=prepared_runs,
        kmer_counts=kmer_counts,
        ann_index=ann_index,
        node_list=node_list,
        ligandmpnn_outputs=ligandmpnn_outputs,
        results_root=results_root,
        proteome_cache_label=proteome_cache_label,
        structure_id_safe=structure_id_safe,
    )
