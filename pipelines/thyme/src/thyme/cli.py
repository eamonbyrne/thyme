"""Command-line orchestration for the thyme pipeline."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

from .config import ThymeConfig
from .utils import (
    DEFAULT_CTX_SNAPSHOT_DIR,
    configure_run_file_logging,
    find_latest_snapshot,
    get_logger,
    hydrate_prepared_runs_from_snapshot,
    hydrate_proteome_graph_from_snapshot,
    initialize_pipeline_context,
    load_ctx_snapshot,
    require_ctx,
    resolve_project_path,
    save_ctx_snapshot,
)
from .stages.prepare_proteome_graph import prepare_proteome_graph
from .stages.prepare_target_protein import prepare_target_protein
from .stages.run_decoder import run_decoder
from .stages.run_metrics import run_metrics


DEFAULT_OUTPUT_BASE = resolve_project_path("data/thyme")


STAGE_NAMES = (
    "prepare_proteome_graph",
    "prepare_target_protein",
    "run_decoder",
    "run_metrics",
)


def _write_run_log_artifacts(
    *,
    config: ThymeConfig,
    log_dir: Path,
    config_path: str | None,
    command_argv: list[str] | None,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    config_yaml_path = log_dir / "config.yaml"
    command_path = log_dir / "command.txt"
    config_yaml_path.write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
    if command_argv:
        command_text = shlex.join(command_argv)
    elif config_path:
        command_text = f"run_pipeline --config {config_path}"
    else:
        command_text = "run_pipeline"
    command_path.write_text(command_text + "\n", encoding="utf-8")


def _parse_stages(stages_arg: str | None) -> list[str]:
    if not stages_arg or stages_arg.strip().lower() == "all":
        return list(STAGE_NAMES)
    stages = [stage.strip() for stage in stages_arg.split(",") if stage.strip()]
    unknown = [stage for stage in stages if stage not in STAGE_NAMES]
    if unknown:
        raise ValueError(f"Unknown stages: {', '.join(unknown)}. Valid stages: {', '.join(STAGE_NAMES)}.")
    return stages


def run_pipeline(
    config: ThymeConfig,
    external_save_dirpath: str | None = None,
    stages: Optional[list[str]] = None,
    loaded_ctx: Optional[Dict[str, object]] = None,
    loaded_snapshot: Optional[Dict[str, object]] = None,
    config_path: str | None = None,
    command_argv: Optional[list[str]] = None,
) -> pd.DataFrame:
    logger = get_logger("thyme")
    stages = stages or list(STAGE_NAMES)


########## STAGE 0: SETUP PATHS, CONTEXT, AND CACHE ############

    ctx = initialize_pipeline_context(
        config=config,
        logger=logger,
        default_output_base=DEFAULT_OUTPUT_BASE,
        external_save_dirpath=external_save_dirpath,
        loaded_ctx=loaded_ctx,
    )
    results_root = ctx["results_root"]
    log_dir = ctx["log_dir"]
    target_proteins_root = ctx["target_proteins_root"]
    target_protein_dir = ctx["target_protein_dir"]
    array_export_dir = ctx["array_export_dir"]
    proteome_source = ctx["proteome_source"]
    proteome_path = ctx["proteome_path"]
    cache_dir = ctx["cache_dir"]
    external_cache_dir = ctx.get("external_cache_dir")
    proteome_cache_label = ctx["proteome_cache_label"]
    pdb_id_safe = ctx["pdb_id_safe"]
    structure_id_safe = ctx["structure_id_safe"]
    target_cache_label = ctx["target_cache_label"]
    k_values = ctx["k_values"]
    proteome_artifact_names = ctx["proteome_artifact_names"]
    configure_run_file_logging(Path(log_dir) / "log.txt")
    _write_run_log_artifacts(
        config=config,
        log_dir=Path(log_dir),
        config_path=config_path,
        command_argv=command_argv,
    )
    logger.info("Run directory: %s", results_root)
    logger.info("Saved run config and command under %s", log_dir)


########## STAGE 1: PREPARE PROTEOME GRAPH ############

    if "prepare_proteome_graph" in stages:
        ctx.update(
            prepare_proteome_graph(
                config=config,
                logger=logger,
                cache_dir=cache_dir,
                external_cache_dir=external_cache_dir,
                proteome_source=proteome_source,
                proteome_path=proteome_path,
                proteome_cache_label=proteome_cache_label,
                k_values=k_values,
                artifact_names=proteome_artifact_names,
            )
        )
        save_ctx_snapshot(ctx, "prepare_proteome_graph", external_save_dirpath, logger)


########### STAGE 2: PREPARE TARGET PROTEIN ############

    if "prepare_target_protein" in stages:
        ctx.update(
            prepare_target_protein(
                config=config,
                logger=logger,
                target_proteins_root=target_proteins_root,
                target_protein_dir=target_protein_dir,
                array_export_dir=array_export_dir,
                pdb_id_safe=pdb_id_safe,
                target_cache_label=target_cache_label,
                structure_id_safe=structure_id_safe,
            )
        )
        save_ctx_snapshot(ctx, "prepare_target_protein", external_save_dirpath, logger)


########### STAGE 3: DECODE BEST SEQUENCE FOR TARGET PROTEIN FROM PROTEOME ############

    if "run_decoder" in stages:
        if loaded_snapshot:
            hydrate_proteome_graph_from_snapshot(ctx, loaded_snapshot, config, logger)
            hydrate_prepared_runs_from_snapshot(ctx, loaded_snapshot, logger)
        require_ctx(
            ctx,
            [
                "graph",
                "reverse_graph",
                "prepared_runs",
                "uniprot_seq",
                "kmer_counts",
                "ann_index",
                "node_list",
                "ligandmpnn_outputs",
                "results_root",
                "proteome_cache_label",
                "structure_id_safe",
            ],
            "run_decoder",
        )
        ctx["all_results"] = run_decoder(
            config=config,
            logger=logger,
            graph=ctx["graph"],
            reverse_graph=ctx["reverse_graph"],
            prepared_runs=ctx["prepared_runs"],
            uniprot_seq=ctx["uniprot_seq"],
            kmer_counts=ctx["kmer_counts"],
            ann_index=ctx["ann_index"],
            node_list=ctx["node_list"],
            ligandmpnn_outputs=ctx["ligandmpnn_outputs"],
            results_root=ctx["results_root"],
            proteome_cache_label=ctx["proteome_cache_label"],
            structure_id_safe=ctx["structure_id_safe"],
        )
        save_ctx_snapshot(ctx, "run_decoder", external_save_dirpath, logger)


########### STAGE 4: METRICS AND OUTPUTS ############

    if "run_metrics" in stages:
        if loaded_snapshot:
            hydrate_prepared_runs_from_snapshot(ctx, loaded_snapshot, logger)
        required_metrics_ctx = [
            "results_root",
            "structure_id_safe",
            "structure_path",
            "all_results",
            "prepared_runs",
            "ligandmpnn_outputs",
            "proteome_cache_label",
        ]
        require_ctx(ctx, required_metrics_ctx, "run_metrics")
        metrics_df = run_metrics(
            config=config,
            logger=logger,
            all_results=ctx.get("all_results", []),
            prepared_runs=ctx.get("prepared_runs", []),
            ligandmpnn_outputs=ctx.get("ligandmpnn_outputs", []),
            results_root=ctx["results_root"],
            proteome_cache_label=ctx.get("proteome_cache_label", ""),
            structure_id_safe=ctx["structure_id_safe"],
            structure_path=ctx["structure_path"],
        )
        ctx["metrics_df"] = metrics_df
        save_ctx_snapshot(ctx, "run_metrics", external_save_dirpath, logger)
        return metrics_df

    return pd.DataFrame()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the thyme pipeline")
    parser.add_argument("--config", required=True, help="Path to thyme config YAML file")
    parser.add_argument(
        "--stages",
        required=False,
        default="all",
        help=(
            "Comma-separated list of pipeline stages to run "
            f"(default: all). Valid stages: {', '.join(STAGE_NAMES)}."
        ),
    )
    parser.add_argument(
        "--load-ctx",
        required=False,
        default=None,
        help="Path to a ctx snapshot JSON file to seed the pipeline and reload cached artifacts.",
    )
    parser.add_argument(
        "--load-latest-ctx",
        action="store_true",
        help=f"Load the most recent ctx snapshot from {DEFAULT_CTX_SNAPSHOT_DIR}.",
    )
    parser.add_argument(
        "--external_save_dirpath",
        required=False,
        default=None,
        help=(
            "Optional path to save/load intermediate files (dummy proteome, k-mer library, de Bruijn graph, "
            "ANN index) to avoid regeneration each time. If not provided, files are saved/loaded locally."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    config = ThymeConfig.from_file(args.config)
    stages = _parse_stages(args.stages)
    loaded_ctx = None
    loaded_snapshot = None
    if args.load_ctx and args.load_latest_ctx:
        raise ValueError("Use only one of --load-ctx or --load-latest-ctx.")
    snapshot_path = None
    if args.load_latest_ctx:
        snapshot_path = find_latest_snapshot(DEFAULT_CTX_SNAPSHOT_DIR)
    elif args.load_ctx:
        snapshot_path = Path(args.load_ctx).expanduser()
    if snapshot_path:
        loaded_ctx, loaded_snapshot = load_ctx_snapshot(snapshot_path)
        if args.external_save_dirpath is None and loaded_snapshot.get("external_save_dirpath"):
            args.external_save_dirpath = loaded_snapshot.get("external_save_dirpath")
    summary = run_pipeline(
        config,
        args.external_save_dirpath,
        stages=stages,
        loaded_ctx=loaded_ctx,
        loaded_snapshot=loaded_snapshot,
        config_path=args.config,
        command_argv=list(argv) if argv is not None else list(__import__("sys").argv),
    )
    print(summary)


if __name__ == "__main__":
    main()
