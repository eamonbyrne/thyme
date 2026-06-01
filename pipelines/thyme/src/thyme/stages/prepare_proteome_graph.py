"""Stage 1: prepare proteome graph and ANN index."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Optional

from ..config import ThymeConfig
from ..utils import (
    build_ann_index,
    build_debruijn_graph,
    build_reverse_debruijn_graph,
    external_cache_path,
    fetch_consensus_proteome,
    generate_and_save_kmers,
    graphfilter_artifact_filenames,
    make_dummy_proteome,
    mirror_to_external,
    load_or_generate_kmer_counts,
    normalize_graphfilter_ks,
    sync_from_external,
)


def prepare_proteome_graph(
    config: ThymeConfig,
    logger,
    cache_dir: Path,
    external_cache_dir: Optional[Path],
    proteome_source: str,
    proteome_path: Optional[Path],
    proteome_cache_label: str,
    k_values: list[int],
    artifact_names: Dict[str, str],
) -> Dict[str, object]:
    """Stage: prepare_proteome_graph.

    Responsibilities:
    - Resolve or generate a proteome FASTA based on the configured source.
    - Generate k-mer counts for the configured graph-filter ks and persist them to CSV/pickle caches.
    - Build a de Bruijn graph for the primary k and persist to cache.
    - Build or load a reverse graph plus ANN index and node list.
    """

    requested_ks = normalize_graphfilter_ks(
        config.proteome.graph.primary_k,
        config.proteome.graph.other_ks,
    )
    graph_artifacts = graphfilter_artifact_filenames(int(config.proteome.graph.primary_k))
    artifact_names = dict(artifact_names or {})

    dummy_name = str(artifact_names.get("dummy_proteome", "dummy_proteome.fasta"))
    reference_name = str(artifact_names.get("reference_proteome", "reference_proteome.fasta"))
    genome_name = str(artifact_names.get("genome_proteome", "genome2proteome_proteome.fasta"))
    kmer_library_name = str(artifact_names.get("kmer_library", "kmer_library.pkl"))
    proteome_kmers_name = str(artifact_names.get("proteome_kmers_csv", "kmers_proteome_all.csv"))
    debruijn_name = str(artifact_names.get("debruijn_graph", graph_artifacts["debruijn_graph"]))
    reverse_debruijn_name = str(
        artifact_names.get("reverse_debruijn_graph", graph_artifacts["reverse_debruijn_graph"])
    )
    ann_npz_name = str(artifact_names.get("ann_index_npz", graph_artifacts["ann_index_npz"]))
    ann_bin_name = str(artifact_names.get("ann_index_bin", graph_artifacts["ann_index_bin"]))
    ann_nodes_name = str(artifact_names.get("ann_node_list", graph_artifacts["ann_node_list"]))

    cached_dummy_proteome_path = cache_dir / dummy_name
    cached_reference_proteome_path = cache_dir / reference_name
    cached_genome_proteome_path = cache_dir / genome_name
    kmer_library_path = cache_dir / kmer_library_name
    proteome_kmers_csv_path = cache_dir / proteome_kmers_name
    debruijn_graph_path = cache_dir / debruijn_name
    reverse_debruijn_graph_path = cache_dir / reverse_debruijn_name
    ann_index_path = cache_dir / ann_npz_name
    ann_index_bin_path = cache_dir / ann_bin_name
    ann_node_list_path = cache_dir / ann_nodes_name

    cached_dummy_proteome_path_external = external_cache_path(external_cache_dir, dummy_name)
    cached_reference_proteome_path_external = external_cache_path(external_cache_dir, reference_name)
    cached_genome_proteome_path_external = external_cache_path(external_cache_dir, genome_name)
    kmer_library_path_external = external_cache_path(external_cache_dir, kmer_library_name)
    proteome_kmers_csv_path_external = external_cache_path(external_cache_dir, proteome_kmers_name)
    debruijn_graph_path_external = external_cache_path(external_cache_dir, debruijn_name)
    reverse_debruijn_graph_path_external = external_cache_path(external_cache_dir, reverse_debruijn_name)
    ann_index_path_external = external_cache_path(external_cache_dir, ann_npz_name)
    ann_index_bin_path_external = external_cache_path(external_cache_dir, ann_bin_name)
    ann_node_list_path_external = external_cache_path(external_cache_dir, ann_nodes_name)

    logger.info("=== STAGE 1: PREPARE PROTEOME FOR K-MER DECODING ===")
    logger.info("Proteome source: %s", proteome_source)
    if proteome_source == "dummy":
        logger.info("=== Stage 1a: Fetch consensus proteome and generate dummy proteome ===")
        consensusP_path = fetch_consensus_proteome()
        proteome_path = Path(
            make_dummy_proteome(
                input_path=consensusP_path,
                output_path=cached_dummy_proteome_path,
                mutation_rate=config.proteome.dummy_mutation_rate,
                seed=config.proteome.dummy_seed,
            )
        ).resolve()
        mirror_to_external(
            cached_dummy_proteome_path,
            cached_dummy_proteome_path_external,
            "dummy proteome",
            logger,
        )
    elif proteome_source == "reference":
        logger.info("=== Stage 1a: Load unmutated consensus reference proteome ===")
        sync_from_external(
            cached_reference_proteome_path,
            cached_reference_proteome_path_external,
            "reference proteome",
            logger,
        )
        if not cached_reference_proteome_path.exists():
            consensusP_path = Path(fetch_consensus_proteome()).expanduser().resolve()
            shutil.copy2(consensusP_path, cached_reference_proteome_path)
        mirror_to_external(
            cached_reference_proteome_path,
            cached_reference_proteome_path_external,
            "reference proteome",
            logger,
        )
        proteome_path = cached_reference_proteome_path.resolve()
    elif proteome_source == "genome":
        logger.info("=== Stage 1a: Build proteome from genome via genome2proteome ===")
        sync_from_external(
            cached_genome_proteome_path,
            cached_genome_proteome_path_external,
            "genome2proteome output",
            logger,
        )
        if not cached_genome_proteome_path.exists():
            g2p_data = dict(config.proteome.genome2proteome or {})
            try:
                from pipelines.genome2proteome.src.genome2proteome.cli import (
                    run_pipeline as run_genome2proteome_pipeline,
                )
                from pipelines.genome2proteome.src.genome2proteome.config import Genome2ProteomeConfig
            except ImportError:  # pragma: no cover - fallback for alternate package layouts
                from genome2proteome.cli import run_pipeline as run_genome2proteome_pipeline  # type: ignore
                from genome2proteome.config import Genome2ProteomeConfig  # type: ignore

            g2p_cfg = Genome2ProteomeConfig.from_dict(g2p_data)
            g2p_external_dir = str((external_cache_dir / "genome2proteome")) if external_cache_dir else None
            summary = run_genome2proteome_pipeline(g2p_cfg, external_save_dirpath=g2p_external_dir)
            generated_proteome_path = Path(summary["proteome_fasta"]).expanduser().resolve()
            if not generated_proteome_path.exists():
                raise FileNotFoundError(
                    "genome2proteome did not produce an output FASTA at "
                    f"{generated_proteome_path}"
                )
            shutil.copy2(generated_proteome_path, cached_genome_proteome_path)
        mirror_to_external(
            cached_genome_proteome_path,
            cached_genome_proteome_path_external,
            "genome2proteome output",
            logger,
        )
        proteome_path = cached_genome_proteome_path.resolve()
    elif proteome_source == "fasta":
        logger.info("=== Stage 1a: Load pre-made proteome from config ===")
        assert proteome_path is not None
        logger.info("Using pre-made proteome at %s", proteome_path)
    else:  # pragma: no cover - ProteomeConfig validates source values
        raise ValueError(f"Unsupported proteome source: {proteome_source}")

    if proteome_path is None:
        raise ValueError("Failed to resolve proteome_path during Stage 1a.")

    logger.info("=== Stage 1b: Generate proteome k-mers for ks=%s ===", requested_ks)
    sync_from_external(kmer_library_path, kmer_library_path_external, "k-mer library", logger)
    sync_from_external(proteome_kmers_csv_path, proteome_kmers_csv_path_external, "k-mer CSV", logger)
    kmer_counts = load_or_generate_kmer_counts(
        fasta_path=proteome_path,
        output_csv=proteome_kmers_csv_path,
        requested_ks=requested_ks,
        logger=logger,
        pickle_path=kmer_library_path,
    )
    mirror_to_external(kmer_library_path, kmer_library_path_external, "k-mer library", logger)
    mirror_to_external(proteome_kmers_csv_path, proteome_kmers_csv_path_external, "k-mer CSV", logger)
    logger.info("Generated/loaded kmer counts for ks: %s", list(kmer_counts.keys()))

    logger.info("=== Stage 1c: Build de Bruijn graph and ANN index ===")
    sync_from_external(debruijn_graph_path, debruijn_graph_path_external, "de Bruijn graph", logger)
    primary_k = int(config.proteome.graph.primary_k)
    logger.info("Using proteome.graph.count_clip=%s for de Bruijn graph scoring.", config.proteome.graph.count_clip)
    if primary_k not in kmer_counts:
        raise ValueError(
            f"Missing primary_k={primary_k} counts in kmer dictionary keys={sorted(kmer_counts.keys())}."
        )
    graph = build_debruijn_graph(
        primary_kmers=kmer_counts[primary_k],
        lambda_edge=config.proteome.graph.lambda_edge,
        external_pickle_path=debruijn_graph_path,
        count_clip=config.proteome.graph.count_clip,
    )
    mirror_to_external(debruijn_graph_path, debruijn_graph_path_external, "de Bruijn graph", logger)
    logger.info("Graph built.")

    sync_from_external(
        reverse_debruijn_graph_path,
        reverse_debruijn_graph_path_external,
        "reverse de Bruijn graph",
        logger,
    )
    reverse_graph = build_reverse_debruijn_graph(
        graph=graph,
        external_pickle_path=reverse_debruijn_graph_path,
    )
    mirror_to_external(
        reverse_debruijn_graph_path,
        reverse_debruijn_graph_path_external,
        "reverse de Bruijn graph",
        logger,
    )
    logger.info("Reverse graph built.")

    logger.info("Building ANN index for start node selection...")
    sync_from_external(ann_index_path, ann_index_path_external, "ANN index (.npz)", logger)
    sync_from_external(ann_index_bin_path, ann_index_bin_path_external, "ANN index (.bin)", logger)
    sync_from_external(ann_node_list_path, ann_node_list_path_external, "ANN node list", logger)
    ann_index_path_abs = ann_index_path.resolve()
    ann_index_bin_path_abs = ann_index_bin_path.resolve()
    ann_node_list_path_abs = ann_node_list_path.resolve()
    logger.info("Checking if ANN index exists at: %s", ann_index_path_abs)
    logger.info("Checking if ANN index (.bin) exists at: %s", ann_index_bin_path_abs)
    logger.info("Checking if node list exists at: %s", ann_node_list_path_abs)
    ann_index_cache_path = ann_index_path_abs if ann_index_path_abs.exists() else ann_index_bin_path_abs
    if ann_index_cache_path.exists() and ann_node_list_path_abs.exists():
        logger.info("ANN index and node list found. Loading existing index and node list.")
        ann_index, node_list = build_ann_index(
            graph=graph,
            primary_k=primary_k,
            external_index_path=str(ann_index_cache_path),
            external_node_list_path=str(ann_node_list_path_abs),
            rebuild=False,
            use_residue_features=config.proteome.graph.ann_use_residue_features,
        )
    else:
        logger.info("ANN index or node list not found. Rebuilding index.")
        ann_index, node_list = build_ann_index(
            graph=graph,
            primary_k=primary_k,
            external_index_path=str(ann_index_path_abs),
            external_node_list_path=str(ann_node_list_path_abs),
            rebuild=True,
            use_residue_features=config.proteome.graph.ann_use_residue_features,
        )
    mirror_to_external(ann_index_path, ann_index_path_external, "ANN index (.npz)", logger)
    mirror_to_external(ann_index_bin_path, ann_index_bin_path_external, "ANN index (.bin)", logger)
    mirror_to_external(ann_node_list_path, ann_node_list_path_external, "ANN node list", logger)
    logger.info("ANN index built with %s nodes.", len(node_list))

    return {
        "kmer_counts": kmer_counts,
        "graph": graph,
        "reverse_graph": reverse_graph,
        "ann_index": ann_index,
        "node_list": node_list,
        "proteome_path": proteome_path,
        "proteome_cache_label": proteome_cache_label,
        "proteome_artifact_names": artifact_names,
        "graphfilter_primary_k": config.proteome.graph.primary_k,
        "graphfilter_requested_ks": requested_ks,
    }
