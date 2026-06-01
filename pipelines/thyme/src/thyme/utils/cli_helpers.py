"""Helper functions for the thyme CLI."""

from __future__ import annotations

import json
import hashlib
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import ThymeConfig
from .kmer_generator import generate_and_save_kmers
from .paths import resolve_project_path
from .run_deBruijnDP import build_ann_index, build_debruijn_graph, build_reverse_debruijn_graph


def sanitize_label(value: str) -> str:
    """Normalize labels for filesystem-safe directory and file names."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)


def _short_hash(payload: object, length: int = 12) -> str:
    """Build a short stable hash from a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:length]


def _normalize_seed_values(seed_value: object) -> list[str]:
    if isinstance(seed_value, (list, tuple, set)):
        raw_values = list(seed_value)
    else:
        raw_values = [seed_value]
    normalized = [sanitize_label(str(value)) for value in raw_values if value not in (None, "")]
    return [value for value in normalized if value] or ["seed"]


def _build_seed_run_label(seed_value: object) -> str:
    seed_values = _normalize_seed_values(seed_value)
    return sanitize_label(f"seed{'-'.join(seed_values)}")


def _build_proteome_run_label(
    config: ThymeConfig,
    proteome_source: str,
    proteome_path: Optional[Path],
    proteome_cache_label: str,
) -> str:
    if config.proteome.cache_key:
        return sanitize_label(str(config.proteome.cache_key))
    if proteome_source == "fasta" and proteome_path is not None:
        return sanitize_label(proteome_path.stem)
    if proteome_source == "reference":
        return "reference_proteome"
    if proteome_source == "dummy":
        return sanitize_label(f"dummy_seed{int(config.proteome.dummy_seed)}")
    if proteome_source == "genome":
        g2p_data = config.proteome.genome2proteome or {}
        dataset_data = g2p_data.get("dataset", {}) if isinstance(g2p_data, dict) else {}
        sample_id = dataset_data.get("sample_id") if isinstance(dataset_data, dict) else None
        if sample_id:
            return sanitize_label(str(sample_id))
        return "genome2proteome"
    return sanitize_label(proteome_cache_label)


def _build_run_id(
    config: ThymeConfig,
    *,
    proteome_source: str,
    proteome_path: Optional[Path],
    proteome_cache_label: str,
) -> str:
    configured_label = config.output.run_label
    if configured_label:
        return sanitize_label(str(configured_label))

    target_slug = sanitize_label(str(config.target_protein.structuredb_id))
    proteome_slug = _build_proteome_run_label(config, proteome_source, proteome_path, proteome_cache_label)
    seed_slug = _build_seed_run_label(config.target_protein.ligandmpnn.seed)
    suffix = _short_hash(
        {
            "target_protein": target_slug,
            "proteome": proteome_slug,
            "seed": _normalize_seed_values(config.target_protein.ligandmpnn.seed),
            "temperature": config.target_protein.ligandmpnn.temperature,
            "model_type": config.target_protein.ligandmpnn.model_type,
            "chains_to_design": config.target_protein.ligandmpnn.chains_to_design,
            "parse_these_chains_only": config.target_protein.ligandmpnn.parse_these_chains_only,
        },
        length=8,
    )
    return sanitize_label(f"{target_slug}__{proteome_slug}__{seed_slug}__{suffix}")


def _resolve_k_values(config: ThymeConfig) -> list[int]:
    other_ks = config.proteome.graph.other_ks
    if other_ks is None:
        other_ks = []
    if not isinstance(other_ks, (list, tuple)):
        other_ks = [other_ks]
    ks = {int(config.proteome.graph.primary_k)}
    ks.update(int(value) for value in other_ks)
    return sorted(ks)


def _build_proteome_cache_label(
    config: ThymeConfig,
    proteome_source: str,
    proteome_path: Optional[Path],
) -> str:
    configured_key = config.proteome.cache_key
    if configured_key:
        return sanitize_label(str(configured_key))

    if proteome_source == "dummy":
        payload = {
            "source": "dummy",
            "seed": int(config.proteome.dummy_seed),
            "mutation_rate": float(config.proteome.dummy_mutation_rate),
        }
        return sanitize_label(f"dummy_{_short_hash(payload)}")

    if proteome_source == "reference":
        return "reference_proteome"

    if proteome_source == "fasta":
        assert proteome_path is not None
        payload = {"source": "fasta", "path": str(proteome_path)}
        return sanitize_label(f"{proteome_path.stem}_{_short_hash(payload)}")

    if proteome_source == "genome":
        g2p_data = config.proteome.genome2proteome or {}
        dataset_data = g2p_data.get("dataset", {}) if isinstance(g2p_data, dict) else {}
        sample_id = dataset_data.get("sample_id") if isinstance(dataset_data, dict) else None
        if sample_id:
            return sanitize_label(f"genome2proteome_{sample_id}")
        return sanitize_label(f"genome2proteome_{_short_hash(g2p_data)}")

    raise ValueError(f"Unsupported proteome source: {proteome_source}")


def _build_target_cache_label(config: ThymeConfig) -> str:
    structuredb_id = str(config.target_protein.structuredb_id)
    ligand_cfg = config.target_protein.ligandmpnn
    activity_cfg = config.target_protein.activity
    ligand_payload = {
        "structuredb_id": structuredb_id,
        "model_type": ligand_cfg.model_type,
        "seed": ligand_cfg.seed,
        "temperature": ligand_cfg.temperature,
        "file_ending": ligand_cfg.file_ending,
        "chains_to_design": ligand_cfg.chains_to_design,
        "parse_these_chains_only": ligand_cfg.parse_these_chains_only,
        "batch_size": ligand_cfg.batch_size,
        "number_of_batches": ligand_cfg.number_of_batches,
        "additional_args": ligand_cfg.additional_args,
        "gap_fill_mode": ligand_cfg.gap_fill_mode,
        "gap_fill_value": ligand_cfg.gap_fill_value,
        "reference_length_mode": ligand_cfg.reference_length_mode,
    }
    activity_payload = {
        "variants_enabled": activity_cfg.variants_enabled,
        "variants_source": activity_cfg.variants_source,
        "combine_alpha": activity_cfg.combine_alpha,
        "combine_eps": activity_cfg.combine_eps,
        "fixed_residues": activity_cfg.fixed_residues,
        "fixed_residue_score": activity_cfg.fixed_residue_score,
    }
    payload = {"ligandmpnn": ligand_payload, "activity_matrix": activity_payload}
    structure_id_safe = sanitize_label(structuredb_id)
    return sanitize_label(f"{structure_id_safe}_{_short_hash(payload)}")


def extract_seed_label(run_dir: Path, fallback: str) -> str:
    """Extract the seed label from a LigandMPNN run directory name."""
    match = re.search(r"_seed(?P<seed>[^_]+)", run_dir.name)
    if match:
        return match.group("seed")
    return fallback


def sync_from_external(
    local_path: Path,
    external_path: Optional[Path],
    label: str,
    logger,
) -> None:
    """Copy cached data from the external cache directory into the local cache."""
    if external_path and external_path.exists() and not local_path.exists():
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(external_path, local_path)
        logger.info(
            "Copied existing %s from external cache to local path %s",
            label,
            local_path,
        )


def mirror_to_external(
    local_path: Path,
    external_path: Optional[Path],
    label: str,
    logger,
) -> None:
    """Copy cached data from the local cache directory into the external cache."""
    if external_path and local_path.exists():
        external_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, external_path)
        logger.info("Copied %s to external cache at %s", label, external_path)


def external_cache_path(external_cache_dir: Optional[Path], filename: str) -> Optional[Path]:
    """Build a cache path under the external cache directory, if configured."""
    if external_cache_dir is None:
        return None
    return external_cache_dir / filename


def normalize_graphfilter_ks(primary_k: int, other_ks: object) -> list[int]:
    """Return ordered, unique k values for graph filtering."""
    if isinstance(other_ks, str):
        raw_values = [part.strip() for part in other_ks.split(",") if part.strip()]
    elif other_ks is None:
        raw_values = []
    elif isinstance(other_ks, (list, tuple, set)):
        raw_values = list(other_ks)
    else:
        raw_values = [other_ks]

    normalized: list[int] = []
    seen: set[int] = set()
    for value in [primary_k, *raw_values]:
        try:
            k = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid k-mer length: {value!r}") from exc
        if k < 1:
            raise ValueError(f"k-mer lengths must be positive integers; got {k}")
        if k not in seen:
            normalized.append(k)
            seen.add(k)
    return normalized


def graphfilter_artifact_filenames(primary_k: int) -> Dict[str, str]:
    """Return k-specific filenames for graph and ANN cache artifacts."""
    suffix = f"_k{primary_k}"
    return {
        "debruijn_graph": f"debruijn_graph{suffix}.tsv",
        "reverse_debruijn_graph": f"reverse_debruijn_graph{suffix}.tsv",
        "ann_index_npz": f"ann_index{suffix}.npz",
        "ann_index_bin": f"ann_index{suffix}.bin",
        "ann_node_list": f"ann_node_list{suffix}.pkl",
    }


def _missing_requested_kmer_ks(kmer_counts: Dict[int, Dict[str, int]], requested_ks: list[int]) -> list[int]:
    return [k for k in requested_ks if k not in kmer_counts or not kmer_counts.get(k)]


def load_or_generate_kmer_counts(
    fasta_path: Path,
    output_csv: Path,
    requested_ks: list[int],
    logger,
    pickle_path: Optional[Path] = None,
) -> Dict[int, Dict[str, int]]:
    """Load cached proteome k-mers, regenerating if requested ks are missing."""
    kmer_counts = generate_and_save_kmers(
        fasta_path=fasta_path,
        output_csv=output_csv,
        ks=requested_ks,
        external_pickle_path=pickle_path,
    )
    missing_ks = _missing_requested_kmer_ks(kmer_counts, requested_ks)
    if not missing_ks:
        return kmer_counts

    logger.info(
        "Cached k-mer artifacts are missing requested ks %s. Regenerating from FASTA.",
        missing_ks,
    )
    for path, label in ((pickle_path, "k-mer pickle"), (output_csv, "k-mer CSV")):
        if path is not None and path.exists():
            path.unlink()
            logger.info("Removed stale %s at %s", label, path)

    kmer_counts = generate_and_save_kmers(
        fasta_path=fasta_path,
        output_csv=output_csv,
        ks=requested_ks,
        external_pickle_path=pickle_path,
    )
    missing_ks = [k for k in requested_ks if k not in kmer_counts]
    if missing_ks:
        raise ValueError(
            f"Unable to generate requested k-mer counts for ks={missing_ks} from {fasta_path}"
        )

    empty_ks = [k for k in requested_ks if not kmer_counts.get(k)]
    if empty_ks:
        logger.warning(
            "Generated k-mer counts for ks %s are empty after regeneration.",
            empty_ks,
        )
    return kmer_counts


DEFAULT_CTX_SNAPSHOT_DIR = resolve_project_path("data/thyme/results")


def initialize_pipeline_context(
    config: ThymeConfig,
    logger,
    default_output_base: Path,
    external_save_dirpath: str | None = None,
    loaded_ctx: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    output_base = resolve_project_path(config.output.base_dir) if config.output.base_dir else default_output_base
    proteomes_root = output_base / "proteomes"
    target_proteins_root = output_base / "target_proteins"

    proteome_source = config.proteome.source
    proteome_path: Optional[Path] = None

    if proteome_source == "fasta":
        assert config.proteome.proteome_fasta_path is not None
        proteome_path = Path(config.proteome.proteome_fasta_path).expanduser()
        if not proteome_path.exists():
            raise FileNotFoundError(
                f"Configured proteome.proteome_fasta_path does not exist: {proteome_path}"
            )
        proteome_path = proteome_path.resolve()
    elif proteome_source not in {"dummy", "reference", "genome"}:  # pragma: no cover - ProteomeConfig validates source values
        raise ValueError(f"Unsupported proteome source: {proteome_source}")

    proteome_cache_label = _build_proteome_cache_label(config, proteome_source, proteome_path)
    run_id = _build_run_id(
        config,
        proteome_source=proteome_source,
        proteome_path=proteome_path,
        proteome_cache_label=proteome_cache_label,
    )
    results_root = output_base / "results" / run_id
    output_sequences_metrics_dir = results_root / "output_sequences_metrics"
    array_export_dir = results_root / "array_exports"
    ctx_snapshot_dir = results_root / "ctx_snapshots"
    log_dir = results_root / "log"

    proteomes_root.mkdir(parents=True, exist_ok=True)
    target_proteins_root.mkdir(parents=True, exist_ok=True)
    output_sequences_metrics_dir.mkdir(parents=True, exist_ok=True)
    array_export_dir.mkdir(parents=True, exist_ok=True)
    ctx_snapshot_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    structure_id_safe = sanitize_label(str(config.target_protein.structuredb_id))
    pdb_id_safe = structure_id_safe
    target_cache_label = _build_target_cache_label(config)
    target_protein_dir = target_proteins_root / target_cache_label
    target_protein_dir.mkdir(parents=True, exist_ok=True)
    proteome_local_dir = proteomes_root / proteome_cache_label
    proteome_local_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = proteome_local_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    external_cache_dir: Optional[Path] = None
    if external_save_dirpath:
        external_cache_dir = Path(external_save_dirpath) / proteome_cache_label
        external_cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("External cache directory: %s", external_cache_dir)
    else:
        logger.info("Using local proteome cache directory: %s", cache_dir)

    k_values = _resolve_k_values(config)
    kmer_signature = _short_hash({"ks": k_values})
    graph_signature = _short_hash(
        {
            "primary_k": int(config.proteome.graph.primary_k),
            "lambda_edge": float(config.proteome.graph.lambda_edge),
            "count_clip": config.proteome.graph.count_clip,
            "ann_use_residue_features": bool(config.proteome.graph.ann_use_residue_features),
            "ks": k_values,
        }
    )
    proteome_artifact_names = {
        "dummy_proteome": (
            f"dummy_proteome_seed{int(config.proteome.dummy_seed)}_"
            f"mr{str(config.proteome.dummy_mutation_rate).replace('.', 'p')}.fasta"
        ),
        "reference_proteome": "reference_proteome.fasta",
        "genome_proteome": "genome2proteome_proteome.fasta",
        "kmer_library": f"kmer_library_{kmer_signature}.pkl",
        "proteome_kmers_csv": f"kmers_proteome_all_{kmer_signature}.csv",
        "debruijn_graph": f"debruijn_graph_{graph_signature}.tsv",
        "reverse_debruijn_graph": f"reverse_debruijn_graph_{graph_signature}.tsv",
        "ann_index_npz": f"ann_index_{graph_signature}.npz",
        "ann_index_bin": f"ann_index_{graph_signature}.bin",
        "ann_node_list": f"ann_node_list_{graph_signature}.pkl",
    }

    ctx: Dict[str, object] = {
        "output_base": output_base,
        "run_id": run_id,
        "run_label": run_id,
        "proteome_cache_label": proteome_cache_label,
        "pdb_id_safe": pdb_id_safe,
        "target_cache_label": target_cache_label,
        "structure_id_safe": structure_id_safe,
        "results_root": results_root,
        "output_sequences_metrics_dir": output_sequences_metrics_dir,
        "ctx_snapshot_dir": ctx_snapshot_dir,
        "log_dir": log_dir,
        "target_proteins_root": target_proteins_root,
        "target_protein_dir": target_protein_dir,
        "array_export_dir": array_export_dir,
        "proteome_source": proteome_source,
        "proteome_path": proteome_path,
        "cache_dir": cache_dir,
        "external_cache_dir": external_cache_dir,
        "k_values": k_values,
        "graph_signature": graph_signature,
        "kmer_signature": kmer_signature,
        "proteome_artifact_names": proteome_artifact_names,
    }
    if loaded_ctx:
        ctx.update(loaded_ctx)
        path_keys = (
            "output_base",
            "results_root",
            "output_sequences_metrics_dir",
            "ctx_snapshot_dir",
            "log_dir",
            "target_proteins_root",
            "target_protein_dir",
            "array_export_dir",
            "cache_dir",
            "external_cache_dir",
            "proteome_path",
        )
        for key in path_keys:
            value = ctx.get(key)
            if isinstance(value, str):
                ctx[key] = Path(value)

    ctx.setdefault("k_values", k_values)
    ctx.setdefault("proteome_artifact_names", proteome_artifact_names)
    ctx.setdefault("target_cache_label", target_cache_label)
    ctx.setdefault("target_protein_dir", target_protein_dir)
    ctx.setdefault("array_export_dir", array_export_dir)
    ctx.setdefault("output_sequences_metrics_dir", output_sequences_metrics_dir)
    ctx.setdefault("ctx_snapshot_dir", ctx_snapshot_dir)
    ctx.setdefault("log_dir", log_dir)
    ctx.setdefault("pdb_id_safe", pdb_id_safe)
    ctx.setdefault("structure_id_safe", structure_id_safe)
    ctx.setdefault("run_id", run_id)
    ctx.setdefault("run_label", run_id)

    return ctx


def require_ctx(ctx: Dict[str, object], keys: list[str], stage: str) -> None:
    missing = [key for key in keys if key not in ctx]
    if missing:
        raise ValueError(
            f"Stage '{stage}' requires missing context keys: {', '.join(missing)}. "
            "Make sure prerequisite stages have run."
        )


def _to_jsonable(value: object) -> object | None:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(val) for key, val in value.items()}
    return None


def _build_snapshot_payload(
    ctx: Dict[str, object],
    stage_name: str,
    external_save_dirpath: str | None,
) -> Dict[str, object]:
    snapshot_ctx: Dict[str, object] = {}
    skip_keys = {
        "graph",
        "reverse_graph",
        "ann_index",
        "node_list",
        "kmer_counts",
        "prepared_runs",
    }
    for key, value in ctx.items():
        if key in skip_keys:
            continue
        converted = _to_jsonable(value)
        if converted is not None:
            snapshot_ctx[key] = converted

    artifacts: Dict[str, Dict[str, Optional[str]]] = {}
    cache_dir = ctx.get("cache_dir")
    external_cache_dir = ctx.get("external_cache_dir")
    artifact_names = ctx.get("proteome_artifact_names", {})
    if isinstance(cache_dir, Path):
        if not isinstance(artifact_names, dict):
            artifact_names = {}
        primary_k = ctx.get("graphfilter_primary_k")
        if not isinstance(primary_k, int):
            graph = ctx.get("graph")
            if isinstance(graph, dict) and graph:
                first_node = next(iter(graph))
                if isinstance(first_node, str):
                    primary_k = len(first_node) + 1
        graph_artifacts = (
            graphfilter_artifact_filenames(primary_k)
            if isinstance(primary_k, int)
            else {
                "debruijn_graph": "debruijn_graph.tsv",
                "reverse_debruijn_graph": "reverse_debruijn_graph.tsv",
                "ann_index_npz": "ann_index.npz",
                "ann_index_bin": "ann_index.bin",
                "ann_node_list": "ann_node_list.pkl",
            }
        )

        def artifact_filename(name: str, default: str) -> str:
            value = artifact_names.get(name)
            if value:
                return str(value)
            if name in graph_artifacts:
                return str(graph_artifacts[name])
            return default

        def add_artifact(name: str, filename: str) -> None:
            local_path = cache_dir / filename
            external_path = external_cache_path(external_cache_dir, filename)
            artifacts[name] = {
                "local": str(local_path),
                "external": str(external_path) if external_path else None,
            }

        add_artifact("ann_index_npz", artifact_filename("ann_index_npz", "ann_index.npz"))
        ann_index_bin_name = artifact_filename("ann_index_bin", "ann_index.bin")
        ann_index_bin_local = cache_dir / ann_index_bin_name
        ann_index_bin_external = external_cache_path(external_cache_dir, ann_index_bin_name)
        artifacts["ann_index_bin"] = {
            "local": str(ann_index_bin_local),
            "external": str(ann_index_bin_external) if ann_index_bin_external else None,
        }
        add_artifact("ann_node_list", artifact_filename("ann_node_list", "ann_node_list.pkl"))
        add_artifact("debruijn_graph", artifact_filename("debruijn_graph", "debruijn_graph.tsv"))
        add_artifact(
            "reverse_debruijn_graph",
            artifact_filename("reverse_debruijn_graph", "reverse_debruijn_graph.tsv"),
        )
        add_artifact("kmer_library", artifact_filename("kmer_library", "kmer_library.pkl"))
        add_artifact(
            "proteome_kmers_csv",
            artifact_filename("proteome_kmers_csv", "kmers_proteome_all.csv"),
        )

    prepared_runs_meta = []
    prepared_runs = ctx.get("prepared_runs")
    array_export_dir = ctx.get("array_export_dir")
    structure_id_safe = ctx.get("structure_id_safe")
    if isinstance(prepared_runs, list) and isinstance(array_export_dir, Path):
        for entry in prepared_runs:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("idx")
            if idx is None:
                continue
            adjusted_path_raw = entry.get("adjusted_log_probs_path")
            if adjusted_path_raw:
                adjusted_path = Path(str(adjusted_path_raw))
            else:
                adjusted_path = None
                if isinstance(structure_id_safe, str):
                    candidate = array_export_dir / (
                        f"{structure_id_safe}_ligandmpnn_output_{idx}_adjusted_log_probs.npy"
                    )
                    if candidate.exists():
                        adjusted_path = candidate
                if adjusted_path is None:
                    adjusted_path = array_export_dir / f"ligandmpnn_output_{idx}_adjusted_log_probs.npy"
            prepared_runs_meta.append(
                {
                    "idx": idx,
                    "adjusted_log_probs_path": str(adjusted_path),
                    "scoring_log_probs_path": str(entry.get("scoring_log_probs_path") or ""),
                    "scoring_wildtype_seq": entry.get("scoring_wildtype_seq"),
                    "scoring_optimal_seq": entry.get("scoring_optimal_seq"),
                    "decode_seq_length": entry.get("decode_seq_length"),
                    "reference_length_mode": entry.get("reference_length_mode"),
                }
            )

    return {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": stage_name,
        "external_save_dirpath": external_save_dirpath,
        "ctx": snapshot_ctx,
        "artifacts": artifacts,
        "prepared_runs": prepared_runs_meta,
    }


def save_ctx_snapshot(
    ctx: Dict[str, object],
    stage_name: str,
    external_save_dirpath: str | None,
    logger,
) -> Path:
    snapshot_dir = ctx.get("ctx_snapshot_dir")
    if isinstance(snapshot_dir, Path):
        snapshot_root = snapshot_dir
    else:
        snapshot_root = DEFAULT_CTX_SNAPSHOT_DIR
    snapshot_root.mkdir(parents=True, exist_ok=True)
    date_stamp = datetime.now().strftime("%Y%m%d")
    snapshot_name = f"ctx_{date_stamp}_{_short_hash({'stage': stage_name, 'ctx': ctx.get('run_id'), 'ts': datetime.now().isoformat()}, length=8)}.json"
    snapshot_path = snapshot_root / snapshot_name
    payload = _build_snapshot_payload(ctx, stage_name, external_save_dirpath)
    snapshot_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    logger.info("Saved ctx snapshot for stage '%s' at %s", stage_name, snapshot_path)
    return snapshot_path


def load_ctx_snapshot(snapshot_path: Path) -> tuple[Dict[str, object], Dict[str, object]]:
    snapshot = json.loads(snapshot_path.read_text())
    raw_ctx = snapshot.get("ctx", {})
    loaded_ctx: Dict[str, object] = {}
    path_keys = {
        "output_base",
        "cache_dir",
        "external_cache_dir",
        "results_root",
        "output_sequences_metrics_dir",
        "ctx_snapshot_dir",
        "log_dir",
        "target_proteins_root",
        "target_protein_dir",
        "array_export_dir",
        "proteome_path",
        "structure_path",
        "pdb_path",
    }
    for key, value in raw_ctx.items():
        if key == "ligandmpnn_outputs" and isinstance(value, list):
            converted_outputs = []
            for pair in value:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    fasta_path = Path(pair[0]) if pair[0] else None
                    npz_path = Path(pair[1]) if pair[1] else None
                    converted_outputs.append((fasta_path, npz_path))
                else:
                    converted_outputs.append(pair)
            loaded_ctx[key] = converted_outputs
            continue
        if key == "pdb_id_safe":
            loaded_ctx["structure_id_safe"] = value
            continue
        if key in path_keys and value is not None:
            normalized_key = "structure_path" if key == "pdb_path" else key
            loaded_ctx[normalized_key] = Path(value)
        else:
            loaded_ctx[key] = value
    return loaded_ctx, snapshot


def find_latest_snapshot(snapshot_dir: Path) -> Path:
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"Snapshot directory does not exist: {snapshot_dir}")
    candidates = list(snapshot_dir.glob("**/ctx_snapshots/ctx_*.json"))
    if not candidates:
        candidates = list(snapshot_dir.glob("ctx_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No ctx snapshots found in {snapshot_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _select_artifact_path(entry: Dict[str, Optional[str]]) -> Optional[Path]:
    local = entry.get("local")
    external = entry.get("external")
    if local and Path(local).exists():
        return Path(local)
    if external and Path(external).exists():
        return Path(external)
    if local:
        return Path(local)
    if external:
        return Path(external)
    return None


def hydrate_proteome_graph_from_snapshot(
    ctx: Dict[str, object],
    snapshot: Dict[str, object],
    config: ThymeConfig,
    logger,
) -> None:
    artifacts = snapshot.get("artifacts", {}) if snapshot else {}
    cache_dir = ctx.get("cache_dir")
    external_cache_dir = ctx.get("external_cache_dir")
    requested_ks = normalize_graphfilter_ks(
        config.proteome.graph.primary_k,
        config.proteome.graph.other_ks,
    )
    graph_artifacts = graphfilter_artifact_filenames(config.proteome.graph.primary_k)
    artifact_names = ctx.get("proteome_artifact_names", {})
    if not isinstance(artifact_names, dict):
        artifact_names = {}

    def artifact_filename(name: str, default: str) -> str:
        value = artifact_names.get(name)
        if value:
            return str(value)
        if name in graph_artifacts:
            return str(graph_artifacts[name])
        return default

    if "kmer_counts" not in ctx:
        proteome_path = ctx.get("proteome_path")
        if proteome_path is None:
            raise ValueError("Cannot hydrate kmer_counts: proteome_path missing from ctx.")
        if isinstance(cache_dir, Path):
            kmer_library_name = artifact_filename("kmer_library", "kmer_library.pkl")
            proteome_kmers_name = artifact_filename("proteome_kmers_csv", "kmers_proteome_all.csv")
            kmer_library_path = cache_dir / kmer_library_name
            proteome_kmers_path = cache_dir / proteome_kmers_name
            sync_from_external(
                kmer_library_path,
                external_cache_path(external_cache_dir, kmer_library_name),
                "k-mer library",
                logger,
            )
            sync_from_external(
                proteome_kmers_path,
                external_cache_path(external_cache_dir, proteome_kmers_name),
                "k-mer CSV",
                logger,
            )
        else:
            kmer_library_entry = artifacts.get("kmer_library", {})
            proteome_kmers_entry = artifacts.get("proteome_kmers_csv", {})
            kmer_library_path = _select_artifact_path(kmer_library_entry)
            proteome_kmers_path = _select_artifact_path(proteome_kmers_entry)
            if proteome_kmers_path is None:
                raise ValueError("Cannot hydrate kmer_counts: missing kmers_proteome_all.csv path.")
        ctx["kmer_counts"] = load_or_generate_kmer_counts(
            fasta_path=Path(proteome_path),
            output_csv=proteome_kmers_path,
            requested_ks=requested_ks,
            logger=logger,
            pickle_path=kmer_library_path,
        )

    if "graph" not in ctx:
        if isinstance(cache_dir, Path):
            graph_name = artifact_filename("debruijn_graph", graph_artifacts["debruijn_graph"])
            graph_path = cache_dir / graph_name
            sync_from_external(
                graph_path,
                external_cache_path(external_cache_dir, graph_name),
                "de Bruijn graph",
                logger,
            )
        else:
            graph_entry = artifacts.get("debruijn_graph", {})
            graph_path = _select_artifact_path(graph_entry)
        kmer_counts = ctx.get("kmer_counts")
        if kmer_counts is None:
            raise ValueError("Cannot hydrate graph: kmer_counts missing from ctx.")
        primary_k = int(config.proteome.graph.primary_k)
        if primary_k not in kmer_counts:
            raise ValueError(f"Cannot hydrate graph: missing primary_k={primary_k} in kmer_counts.")
        ctx["graph"] = build_debruijn_graph(
            primary_kmers=kmer_counts[primary_k],
            lambda_edge=config.proteome.graph.lambda_edge,
            external_pickle_path=graph_path,
            count_clip=config.proteome.graph.count_clip,
        )

    if "reverse_graph" not in ctx:
        if isinstance(cache_dir, Path):
            reverse_graph_name = artifact_filename(
                "reverse_debruijn_graph",
                graph_artifacts["reverse_debruijn_graph"],
            )
            reverse_graph_path = cache_dir / reverse_graph_name
            sync_from_external(
                reverse_graph_path,
                external_cache_path(external_cache_dir, reverse_graph_name),
                "reverse de Bruijn graph",
                logger,
            )
        else:
            reverse_graph_entry = artifacts.get("reverse_debruijn_graph", {})
            reverse_graph_path = _select_artifact_path(reverse_graph_entry)
        graph = ctx.get("graph")
        if graph is None:
            raise ValueError("Cannot hydrate reverse graph: graph missing from ctx.")
        ctx["reverse_graph"] = build_reverse_debruijn_graph(
            graph=graph,
            external_pickle_path=reverse_graph_path,
        )

    if "ann_index" not in ctx or "node_list" not in ctx:
        if isinstance(cache_dir, Path):
            ann_npz_name = artifact_filename("ann_index_npz", graph_artifacts["ann_index_npz"])
            ann_bin_name = artifact_filename("ann_index_bin", graph_artifacts["ann_index_bin"])
            ann_node_name = artifact_filename("ann_node_list", graph_artifacts["ann_node_list"])
            ann_npz_path = cache_dir / ann_npz_name
            ann_bin_path = cache_dir / ann_bin_name
            ann_node_path = cache_dir / ann_node_name
            sync_from_external(
                ann_npz_path,
                external_cache_path(external_cache_dir, ann_npz_name),
                "ANN index (.npz)",
                logger,
            )
            sync_from_external(
                ann_bin_path,
                external_cache_path(external_cache_dir, ann_bin_name),
                "ANN index (.bin)",
                logger,
            )
            sync_from_external(
                ann_node_path,
                external_cache_path(external_cache_dir, ann_node_name),
                "ANN node list",
                logger,
            )
        else:
            ann_npz_entry = artifacts.get("ann_index_npz", {})
            ann_bin_entry = artifacts.get("ann_index_bin", {})
            ann_node_entry = artifacts.get("ann_node_list", {})
            ann_npz_path = _select_artifact_path(ann_npz_entry)
            ann_bin_path = _select_artifact_path(ann_bin_entry)
            ann_node_path = _select_artifact_path(ann_node_entry)
        ann_index_path = ann_npz_path if ann_npz_path and ann_npz_path.exists() else ann_bin_path
        if ann_index_path is None and ann_npz_path is not None:
            ann_index_path = ann_npz_path
        graph = ctx.get("graph")
        if graph is None:
            raise ValueError("Cannot hydrate ANN index: graph missing from ctx.")
        ann_index, node_list = build_ann_index(
            graph=graph,
            primary_k=config.proteome.graph.primary_k,
            external_index_path=str(ann_index_path) if ann_index_path else None,
            external_node_list_path=str(ann_node_path) if ann_node_path else None,
            rebuild=False,
            use_residue_features=config.proteome.graph.ann_use_residue_features,
        )
        ctx["ann_index"] = ann_index
        ctx["node_list"] = node_list


def hydrate_prepared_runs_from_snapshot(
    ctx: Dict[str, object],
    snapshot: Dict[str, object],
    logger,
) -> None:
    if "prepared_runs" in ctx:
        return
    prepared_meta = snapshot.get("prepared_runs", []) if snapshot else []
    if not prepared_meta:
        return

    prepared_runs = []
    for entry in prepared_meta:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("idx")
        adjusted_path = entry.get("adjusted_log_probs_path")
        if idx is None or not adjusted_path:
            continue
        adjusted_path = Path(adjusted_path)
        if not adjusted_path.exists():
            raise FileNotFoundError(f"Adjusted log_probs file missing: {adjusted_path}")
        adjusted_log_probs = np.load(adjusted_path)
        scoring_log_probs = None
        scoring_path = entry.get("scoring_log_probs_path")
        if scoring_path:
            scoring_path = Path(scoring_path)
            if not scoring_path.exists():
                raise FileNotFoundError(f"Scoring log_probs file missing: {scoring_path}")
            scoring_log_probs = np.load(scoring_path)
        prepared_runs.append(
            {
                "idx": idx,
                "adjusted_log_probs": adjusted_log_probs,
                "adjusted_log_probs_path": adjusted_path,
                "scoring_log_probs": scoring_log_probs,
                "scoring_log_probs_path": scoring_path,
                "scoring_wildtype_seq": entry.get("scoring_wildtype_seq"),
                "scoring_optimal_seq": entry.get("scoring_optimal_seq"),
                "decode_seq_length": entry.get("decode_seq_length"),
                "reference_length_mode": entry.get("reference_length_mode"),
            }
        )

    if prepared_runs:
        structure_id_safe = ctx.get("structure_id_safe", "unknown")
        logger.info(
            "Hydrated %d prepared runs from snapshot for structure_id_safe=%s.",
            len(prepared_runs),
            structure_id_safe,
        )
        ctx["prepared_runs"] = prepared_runs
