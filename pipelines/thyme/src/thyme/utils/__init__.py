"""Utility helpers for thyme."""

from .kmer_generator import generate_and_save_kmers
from .logger import configure_run_file_logging, get_logger
from .protein_structure_handler import fetch_and_prepare_structure
from .proteome_fetcher import fetch_consensus_proteome, make_dummy_proteome
from .run_deBruijnDP import (
    build_debruijn_graph,
    build_reverse_debruijn_graph,
    build_ann_index,
    select_confident_start_nodes_simple,
    viterbi_decode_confidence_guided,
)
from .run_ligandmpnn import run_ligandmpnn
from .save_decoded_outputs import save_decoded_sequences
from .metrics import (
    probability_distance,
    sequence_alignment,
    compute_metrics,
    compute_immunogenicity_metrics,
    structure_rmsd,
    structure_metrics,
)
from .paths import resolve_project_path, get_project_root
from .cli_helpers import (
    sanitize_label,
    extract_seed_label,
    sync_from_external,
    mirror_to_external,
    external_cache_path,
    normalize_graphfilter_ks,
    graphfilter_artifact_filenames,
    load_or_generate_kmer_counts,
    DEFAULT_CTX_SNAPSHOT_DIR,
    initialize_pipeline_context,
    require_ctx,
    save_ctx_snapshot,
    load_ctx_snapshot,
    find_latest_snapshot,
    hydrate_proteome_graph_from_snapshot,
    hydrate_prepared_runs_from_snapshot,
)
from .alignment import build_alignment_snapshot
from .gap_fill import expand_log_probs_to_uniprot, normalize_log_probs_shape
from .fixed_residue_overrides import apply_fixed_residue_overrides
from .pdb_to_uniprot_variant_matrix import (
    get_uniprot_from_pdb,
    fetch_uniprot_sequence,
    fetch_variants_from_proteins,
    activity_score_from_description,
    clinical_score_from_variant_record,
    collect_descriptive_text,
    build_activity_matrix,
    fetch_build_protein_activity_matrix,
    get_pdb_to_uniprot_residue_map,
)
from .alignment import build_alignment_snapshot
from .gap_fill import expand_log_probs_to_uniprot, normalize_log_probs_shape
from .fixed_residue_overrides import apply_fixed_residue_overrides
from .pdb_to_uniprot_variant_matrix import (
    get_uniprot_from_pdb,
    fetch_uniprot_sequence,
    fetch_variants_from_proteins,
    activity_score_from_description,
    clinical_score_from_variant_record,
    collect_descriptive_text,
    build_activity_matrix,
    fetch_build_protein_activity_matrix,
    get_pdb_to_uniprot_residue_map,
)

__all__ = [
    "generate_and_save_kmers",
    "configure_run_file_logging",
    "get_logger",
    "fetch_and_prepare_structure",
    "fetch_consensus_proteome",
    "make_dummy_proteome",
    "build_debruijn_graph",
    "build_reverse_debruijn_graph",
    "build_ann_index",
    "select_confident_start_nodes_simple",
    "viterbi_decode_confidence_guided",
    "run_ligandmpnn",
    "save_decoded_sequences",
    "probability_distance",
    "sequence_alignment",
    "compute_metrics",
    "compute_immunogenicity_metrics",
    "structure_rmsd",
    "structure_metrics",
    "resolve_project_path",
    "get_project_root",
    "sanitize_label",
    "extract_seed_label",
    "sync_from_external",
    "mirror_to_external",
    "external_cache_path",
    "normalize_graphfilter_ks",
    "graphfilter_artifact_filenames",
    "load_or_generate_kmer_counts",
    "DEFAULT_CTX_SNAPSHOT_DIR",
    "initialize_pipeline_context",
    "require_ctx",
    "save_ctx_snapshot",
    "load_ctx_snapshot",
    "find_latest_snapshot",
    "hydrate_proteome_graph_from_snapshot",
    "hydrate_prepared_runs_from_snapshot",
    "build_alignment_snapshot",
    "expand_log_probs_to_uniprot",
    "normalize_log_probs_shape",
    "apply_fixed_residue_overrides",
    "get_uniprot_from_pdb",
    "fetch_uniprot_sequence",
    "fetch_variants_from_proteins",
    "activity_score_from_description",
    "clinical_score_from_variant_record",
    "collect_descriptive_text",
    "build_activity_matrix", 
    "fetch_build_protein_activity_matrix",
    "get_pdb_to_uniprot_residue_map",
    ]
