"""Command-line orchestration for the genome-to-proteome pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from .config import Genome2ProteomeConfig
from .utils import (
    ensure_reference_assets,
    resolve_sample,
    download_sample_variants,
    build_individual_proteome,
    get_logger,
    resolve_project_path,
)


DEFAULT_OUTPUT_BASE = resolve_project_path("data/genome2proteome")


def run_pipeline(config: Genome2ProteomeConfig, external_save_dirpath: str | None = None) -> Dict[str, str]:
    logger = get_logger("genome2proteome")

    output_base = resolve_project_path(config.output.base_dir) if config.output.base_dir else DEFAULT_OUTPUT_BASE
    genomes_root = output_base / "genomes"
    proteomes_root = output_base / "proteomes"
    reference_root = output_base / "reference"

    genomes_root.mkdir(parents=True, exist_ok=True)
    proteomes_root.mkdir(parents=True, exist_ok=True)
    reference_root.mkdir(parents=True, exist_ok=True)

    resolved_external_dir = external_save_dirpath or config.output.external_save_dirpath
    external_root = resolve_project_path(resolved_external_dir) if resolved_external_dir else None
    external_variant_cache = external_root / "phase3_multisample_bcf" if external_root else None

    logger.info("Ensuring reference genome assets are available")
    reference_paths = ensure_reference_assets(
        reference_root=reference_root,
        logger=logger,
        reference=config.reference,
    )

    logger.info("Resolving sample for dataset %s", config.dataset.name)
    sample_info = resolve_sample(
        dataset=config.dataset,
        genomes_root=genomes_root,
        random_seed=config.dataset.random_seed,
        logger=logger,
    )

    logger.info(
        "Preparing per-sample variant data for %s via GRCh38 Phase 3 multi-sample subset",
        sample_info.sample_id,
    )
    logger.debug("Runtime config: threads=%s dry_run=%s", config.runtime.num_threads, config.runtime.dry_run)
    variant_paths = download_sample_variants(
        dataset=config.dataset,
        sample_info=sample_info,
        genomes_root=genomes_root,
        runtime=config.runtime,
        regions_path=reference_paths.get("cds_regions"),
        external_cache_dir=external_variant_cache,
        logger=logger,
    )
    logger.debug("Variant inputs prepared: %s", [str(p) for p in variant_paths])

    logger.info("Building individualized proteome for %s", sample_info.sample_id)
    fasta_path = build_individual_proteome(
        sample_info=sample_info,
        variant_paths=variant_paths,
        reference_paths=reference_paths,
        output_dir=proteomes_root,
        external_dir=external_root,
        runtime=config.runtime,
        annotation=config.annotation,
        logger=logger,
    )

    summary = {
        "sample_id": sample_info.sample_id,
        "dataset": config.dataset.name,
        "proteome_fasta": str(fasta_path),
        "genome_variants": json.dumps([str(p) for p in variant_paths]),
        "reference_assets": json.dumps({k: str(v) for k, v in reference_paths.items()}),
    }
    logger.info("Genome-to-proteome pipeline complete for %s", sample_info.sample_id)
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert IGSR genomes into individual proteomes")
    parser.add_argument("--config", required=True, help="Path to genome2proteome config (YAML/JSON)")
    parser.add_argument(
        "--external_save_dirpath",
        required=False,
        default=None,
        help="Optional external directory for saving proteome FASTA outputs",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = Genome2ProteomeConfig.from_file(args.config)
    summary = run_pipeline(cfg, external_save_dirpath=args.external_save_dirpath)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
