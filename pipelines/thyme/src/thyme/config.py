"""Configuration objects for the thyme pipeline."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

try:
    import yaml  # type: ignore

    _YAML_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    _YAML_AVAILABLE = False


def _as_dict(value: Any, *, section: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{section} section must be a mapping in thyme config.")
    return dict(value)


def _merge_dicts(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    merged.update(overlay)
    return merged


@dataclass
class StructurePredictionConfig:
    """Configuration for structure prediction backends."""

    model: Optional[str] = None
    cache_dir: Optional[str] = None
    use_msa_server: Optional[bool] = None
    protenix_model_name: Optional[str] = None
    protenix_cli: Optional[str] = None
    protenix_use_default_params: Optional[bool] = None
    protenix_use_msa: Optional[bool] = None
    protenix_seeds: Optional[str] = None


@dataclass
class LigandMPNNConfig:
    """Configuration for running LigandMPNN."""

    structuredb_id: str
    model_type: str = "protein_mpnn"
    seed: Any = 1
    temperature: Any = 0.05
    file_ending: Optional[str] = None
    chains_to_design: Optional[Any] = None
    parse_these_chains_only: Optional[Any] = None
    batch_size: int = 1
    number_of_batches: int = 1
    python_binary: str = "python"
    out_folder: Optional[str] = None
    additional_args: Optional[Dict[str, Any]] = None
    gap_fill_mode: str = "uniform"
    gap_fill_value: Optional[float] = None
    reference_length_mode: str = "uniprot"

    def __post_init__(self) -> None:
        mode = str(self.reference_length_mode).strip().lower()
        allowed_modes = {"structure", "uniprot"}
        if mode not in allowed_modes:
            raise ValueError(
                "target_protein.ligandmpnn.reference_length_mode must be one of "
                f"{', '.join(sorted(allowed_modes))}; got '{self.reference_length_mode}'."
            )
        object.__setattr__(self, "reference_length_mode", mode)

    @property
    def pdb_id(self) -> str:
        return self.structuredb_id

    @pdb_id.setter
    def pdb_id(self, value: str) -> None:
        self.structuredb_id = value


@dataclass
class ActivityMatrixConfig:
    """Configuration for activity-matrix post-processing."""

    variants_enabled: bool = True
    enabled: Optional[bool] = None
    variants_source: str = "alphamissense"
    fixed_residues: Optional[Any] = None
    fixed_residue_score: float = 0.95
    combine_alpha: float = 0.5
    combine_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.enabled is not None:
            self.variants_enabled = bool(self.enabled)
        source = str(self.variants_source).strip().lower()
        allowed = {"alphamissense", "ebi_proteins_variation"}
        if source not in allowed:
            raise ValueError(
                f"target_protein.activity.variants_source must be one of {sorted(allowed)}; "
                f"got '{self.variants_source}'"
            )
        self.variants_source = source

    @property
    def enabled_alias(self) -> bool:
        return bool(self.variants_enabled)


@dataclass
class ProteomeGraphConfig:
    """Stage-1 graph construction settings under proteome.graph."""

    primary_k: int = 9
    other_ks: Any = field(default_factory=lambda: [10, 11])
    other_k_bonus: float = 0.2
    lambda_edge: float = 0.1
    count_clip: Optional[int] = None
    ann_use_residue_features: bool = True

    def __post_init__(self) -> None:
        if self.count_clip is None:
            pass
        else:
            try:
                count_clip = int(self.count_clip)
            except (TypeError, ValueError) as exc:
                raise ValueError("proteome.graph.count_clip must be a positive integer or null.") from exc
            if count_clip <= 0:
                raise ValueError("proteome.graph.count_clip must be a positive integer or null.")
            object.__setattr__(self, "count_clip", count_clip)

        ann_flag = self.ann_use_residue_features
        if isinstance(ann_flag, str):
            normalized = ann_flag.strip().lower()
            if normalized in {"true", "1", "yes", "y", "on"}:
                ann_flag = True
            elif normalized in {"false", "0", "no", "n", "off"}:
                ann_flag = False
            else:
                raise ValueError(
                    "proteome.graph.ann_use_residue_features must be a boolean. "
                    f"Got '{self.ann_use_residue_features}'."
                )
        else:
            ann_flag = bool(ann_flag)
        object.__setattr__(self, "ann_use_residue_features", ann_flag)

    @property
    def penalty(self) -> float:
        return self.other_k_bonus

    @property
    def graph_penalty(self) -> float:
        return self.other_k_bonus

    @property
    def graph_lambda_edge(self) -> float:
        return self.lambda_edge


@dataclass
class DecoderSoftEdgesConfig:
    """Optional soft-edge decoding settings."""

    enabled: bool = False
    soft_edge_penalty: float = 1.5
    soft_edge_reentry_bonus: float = 0.15
    soft_edge_top_aas: int = 3
    max_soft_edges_total: int = 2
    max_consecutive_soft_edges: int = 1
    soft_edge_requires_existing_target_node: bool = True
    soft_min_confidence: float = 0.30
    soft_model_margin: float = 0.10

    def __post_init__(self) -> None:
        bounded_prob_fields = {
            "soft_min_confidence": self.soft_min_confidence,
            "soft_model_margin": self.soft_model_margin,
        }
        for field_name, value in bounded_prob_fields.items():
            value = float(value)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"decoder.soft_edges.{field_name} must be between 0 and 1; got '{value}'.")
            object.__setattr__(self, field_name, value)

        nonnegative_int_fields = {
            "soft_edge_top_aas": self.soft_edge_top_aas,
            "max_soft_edges_total": self.max_soft_edges_total,
            "max_consecutive_soft_edges": self.max_consecutive_soft_edges,
        }
        for field_name, value in nonnegative_int_fields.items():
            value = int(value)
            if value < 0:
                raise ValueError(f"decoder.soft_edges.{field_name} must be >= 0; got '{value}'.")
            object.__setattr__(self, field_name, value)

        nonnegative_float_fields = {
            "soft_edge_penalty": self.soft_edge_penalty,
            "soft_edge_reentry_bonus": self.soft_edge_reentry_bonus,
        }
        for field_name, value in nonnegative_float_fields.items():
            value = float(value)
            if value < 0.0:
                raise ValueError(f"decoder.soft_edges.{field_name} must be >= 0; got '{value}'.")
            object.__setattr__(self, field_name, value)


@dataclass
class DecoderConfig:
    """Stage-3 decoding settings."""

    num_final_seqs_per_start_node: int = 5
    beam_width: int = 10
    num_start_nodes: int = 5
    top_k_ann: int = 100
    ranking_metric: str = "sequence_composite_v1"
    final_selection: Optional["DecoderFunnelFinalSelectionConfig"] = None
    soft_edges: Optional["DecoderSoftEdgesConfig"] = None
    funnel: Optional["DecoderFunnelConfig"] = None

    def __post_init__(self) -> None:
        if isinstance(self.soft_edges, dict):
            self.soft_edges = DecoderSoftEdgesConfig(**self.soft_edges)
        if self.soft_edges is None:
            self.soft_edges = DecoderSoftEdgesConfig()
        if isinstance(self.funnel, dict):
            self.funnel = DecoderFunnelConfig(**self.funnel)
        if isinstance(self.final_selection, dict):
            self.final_selection = DecoderFunnelFinalSelectionConfig(**self.final_selection)
        if self.final_selection is None:
            legacy_final_selection = getattr(self.funnel, "final_selection", None) if self.funnel is not None else None
            if legacy_final_selection is not None:
                self.final_selection = legacy_final_selection
            else:
                self.final_selection = DecoderFunnelFinalSelectionConfig()

    @property
    def num_final_seqs(self) -> int:
        return self.num_final_seqs_per_start_node

    @property
    def allow_soft_edges(self) -> bool:
        return bool(self.soft_edges.enabled)

    @property
    def soft_edge_penalty(self) -> float:
        return float(self.soft_edges.soft_edge_penalty)

    @property
    def soft_edge_reentry_bonus(self) -> float:
        return float(self.soft_edges.soft_edge_reentry_bonus)

    @property
    def soft_edge_top_aas(self) -> int:
        return int(self.soft_edges.soft_edge_top_aas)

    @property
    def max_soft_edges_total(self) -> int:
        return int(self.soft_edges.max_soft_edges_total)

    @property
    def max_consecutive_soft_edges(self) -> int:
        return int(self.soft_edges.max_consecutive_soft_edges)

    @property
    def soft_edge_requires_existing_target_node(self) -> bool:
        return bool(self.soft_edges.soft_edge_requires_existing_target_node)

    @property
    def soft_min_confidence(self) -> float:
        return float(self.soft_edges.soft_min_confidence)

    @property
    def soft_model_margin(self) -> float:
        return float(self.soft_edges.soft_model_margin)


@dataclass
class GraphFilterConfig:
    """Backward-compatible combined view of graph and decoder settings."""

    primary_k: int = 9
    other_ks: Any = field(default_factory=lambda: [10, 11])
    other_k_bonus: float = 0.2
    lambda_edge: float = 0.1
    count_clip: Optional[int] = 10
    ann_use_residue_features: bool = True
    allow_soft_edges: bool = False
    soft_edge_penalty: float = 1.5
    soft_edge_reentry_bonus: float = 0.15
    soft_edge_top_aas: int = 3
    max_soft_edges_total: int = 2
    max_consecutive_soft_edges: int = 1
    soft_edge_requires_existing_target_node: bool = True
    soft_min_confidence: float = 0.30
    soft_model_margin: float = 0.10
    num_final_seqs_per_start_node: int = 5
    beam_width: int = 10
    num_start_nodes: int = 5
    top_k_ann: int = 100

    @property
    def penalty(self) -> float:
        return self.other_k_bonus

    @property
    def num_final_seqs(self) -> int:
        return self.num_final_seqs_per_start_node


@dataclass
class DecoderFunnelExploreConfig:
    """Explore-pass funnel decoding settings."""

    num_start_nodes: Optional[int] = None
    num_final_seqs_per_start_node: int = 1
    beam_width: Optional[int] = None
    top_k_ann: Optional[int] = None
    ranking_metric: str = "sequence_composite_v1"

    @property
    def num_final_seqs(self) -> int:
        return self.num_final_seqs_per_start_node


@dataclass
class DecoderFunnelRefineConfig:
    """Refine-pass funnel decoding settings."""

    top_start_nodes: Optional[int] = None
    num_final_seqs_per_start_node: Optional[int] = None
    beam_width: Optional[int] = None

    @property
    def num_final_seqs(self) -> Optional[int]:
        return self.num_final_seqs_per_start_node


@dataclass
class DecoderFunnelFinalSelectionConfig:
    """Global finalist selection settings for decoded-sequence selection."""

    top_sequences: Optional[int] = None
    ranking_metric: str = "sequence_composite_v1"
    dedupe_sequences: bool = True


@dataclass
class DecoderFunnelConfig:
    """Optional multi-pass funnel decoding configuration."""

    enabled: bool = False
    explore: DecoderFunnelExploreConfig = field(default_factory=DecoderFunnelExploreConfig)
    refine: DecoderFunnelRefineConfig = field(default_factory=DecoderFunnelRefineConfig)
    final_selection: DecoderFunnelFinalSelectionConfig = field(default_factory=DecoderFunnelFinalSelectionConfig)

    def __post_init__(self) -> None:
        if isinstance(self.explore, dict):
            if (
                "num_final_seqs_per_start_node" not in self.explore
                and "num_final_seqs" in self.explore
            ):
                self.explore = dict(self.explore)
                self.explore["num_final_seqs_per_start_node"] = self.explore.pop("num_final_seqs")
            self.explore = DecoderFunnelExploreConfig(**self.explore)
        if isinstance(self.refine, dict):
            if (
                "num_final_seqs_per_start_node" not in self.refine
                and "num_final_seqs" in self.refine
            ):
                self.refine = dict(self.refine)
                self.refine["num_final_seqs_per_start_node"] = self.refine.pop("num_final_seqs")
            self.refine = DecoderFunnelRefineConfig(**self.refine)
        if isinstance(self.final_selection, dict):
            self.final_selection = DecoderFunnelFinalSelectionConfig(**self.final_selection)


@dataclass
class StructureMetricsSelectionConfig:
    """Subset selection for optional structure metrics."""

    enabled: bool = False
    rank_by: str = "ranking_score"
    dedupe_sequences: bool = True
    decoded_top_n: int = 3
    decoded_middle_n: int = 0
    decoded_bottom_n: int = 0
    include_controls: Any = field(default_factory=lambda: ["mpnn_reference", "mpnn_argmax"])

    @staticmethod
    def _normalize_nonnegative_int(value: Any, field_name: str) -> int:
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metrics.structure.selection.{field_name} must be a non-negative integer.") from exc
        if normalized < 0:
            raise ValueError(f"metrics.structure.selection.{field_name} must be a non-negative integer.")
        return normalized

    @staticmethod
    def _normalize_controls(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw_values = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set)):
            raw_values = [str(part).strip() for part in value if part not in (None, "")]
        else:
            raw_values = [str(value).strip()]
        return [part.lower() for part in raw_values if part]

    def __post_init__(self) -> None:
        self.rank_by = str(self.rank_by or "ranking_score").strip()
        self.decoded_top_n = self._normalize_nonnegative_int(self.decoded_top_n, "decoded_top_n")
        self.decoded_middle_n = self._normalize_nonnegative_int(self.decoded_middle_n, "decoded_middle_n")
        self.decoded_bottom_n = self._normalize_nonnegative_int(self.decoded_bottom_n, "decoded_bottom_n")
        self.include_controls = self._normalize_controls(self.include_controls)


@dataclass
class StructureMetricsConfig:
    """High-level structure-metric settings under metrics.structure."""

    enabled: bool = False
    compute_tm_score: bool = False
    model: str = "protenix"
    reference_chain_id: Optional[str] = None
    predicted_chain_id: Optional[str] = None
    selection: Optional["StructureMetricsSelectionConfig"] = None

    def __post_init__(self) -> None:
        if isinstance(self.selection, dict):
            self.selection = StructureMetricsSelectionConfig(**self.selection)
        if self.selection is None:
            self.selection = StructureMetricsSelectionConfig()


@dataclass
class MetricsConfig:
    """Options controlling post-decoding structural evaluation."""

    compute_structure_rmsd: bool = False
    compute_structure_tm_score: bool = False
    structure_model: str = "protenix"
    structure_reference_chain_id: Optional[str] = None
    structure_predicted_chain_id: Optional[str] = None
    structure: Optional["StructureMetricsConfig"] = None
    tmalign_binary: str = "TM-align"
    boltz_repo: Optional[str] = None
    cache_dir: Optional[str] = "data/structure_predictions"
    use_msa_server: bool = True
    timeout: int = 12 * 60 * 60
    protenix_model_name: str = "protenix_base_default_v1.0.0"
    protenix_cli: str = "protenix"
    protenix_use_default_params: bool = True
    protenix_use_msa: Optional[bool] = None
    protenix_seeds: Optional[str] = None
    immunogenicity: "ImmunogenicityConfig" = field(default_factory=lambda: ImmunogenicityConfig())
    structure_prediction: Optional["StructurePredictionConfig"] = None

    def __post_init__(self) -> None:
        if isinstance(self.immunogenicity, dict):
            self.immunogenicity = ImmunogenicityConfig(**self.immunogenicity)
        if isinstance(self.structure, dict):
            self.structure = StructureMetricsConfig(**self.structure)
        if isinstance(self.structure_prediction, dict):
            self.structure_prediction = StructurePredictionConfig(**self.structure_prediction)

        if self.structure_prediction:
            if self.structure_prediction.model:
                self.structure_model = self.structure_prediction.model
            if self.structure_prediction.cache_dir:
                self.cache_dir = self.structure_prediction.cache_dir
            if self.structure_prediction.use_msa_server is not None:
                self.use_msa_server = self.structure_prediction.use_msa_server
            if self.structure_prediction.protenix_model_name:
                self.protenix_model_name = self.structure_prediction.protenix_model_name
            if self.structure_prediction.protenix_cli:
                self.protenix_cli = self.structure_prediction.protenix_cli
            if self.structure_prediction.protenix_use_default_params is not None:
                self.protenix_use_default_params = self.structure_prediction.protenix_use_default_params
            if self.structure_prediction.protenix_use_msa is not None:
                self.protenix_use_msa = self.structure_prediction.protenix_use_msa
            if self.structure_prediction.protenix_seeds is not None:
                self.protenix_seeds = self.structure_prediction.protenix_seeds

        if self.structure is None:
            self.structure = StructureMetricsConfig(
                enabled=self.compute_structure_rmsd,
                compute_tm_score=self.compute_structure_tm_score,
                model=self.structure_model,
                reference_chain_id=self.structure_reference_chain_id,
                predicted_chain_id=self.structure_predicted_chain_id,
            )
        else:
            self.compute_structure_rmsd = self.structure.enabled
            self.compute_structure_tm_score = self.structure.compute_tm_score
            self.structure_model = self.structure.model
            self.structure_reference_chain_id = self.structure.reference_chain_id
            self.structure_predicted_chain_id = self.structure.predicted_chain_id


@dataclass
class ImmunogenicityConfig:
    """Options controlling MHC-binding based immunogenicity metrics."""

    enabled: bool = False
    mode: str = "both"
    alleles_i: Any = field(default_factory=list)
    alleles_ii: Any = field(default_factory=list)
    lengths_i: Any = field(default_factory=lambda: [8, 9, 10, 11])
    lengths_ii: Any = field(default_factory=lambda: [15])
    strong_ic50_threshold: float = 50.0
    weak_ic50_threshold: float = 500.0
    cache_dir: Optional[str] = "data/immunogenicity_predictions"
    timeout: int = 60 * 60
    mhcnuggets_python_binary: str = "python"
    mhcnuggets_module: str = "mhcnuggets.src.predict"
    mhcnuggets_model_weights_path: Optional[str] = None
    mhcnuggets_mhc_path: Optional[str] = None

    @staticmethod
    def _normalize_list(value: Any, cast_type):
        if value is None:
            return []
        if isinstance(value, str):
            parts = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, (list, tuple, set)):
            parts = [item for item in value if item not in (None, "")]
        else:
            parts = [value]
        normalized = []
        for part in parts:
            try:
                normalized.append(cast_type(part))
            except (TypeError, ValueError):
                continue
        return normalized

    def __post_init__(self) -> None:
        alias_map = {
            "intracellular": "mhc-i",
            "extracellular": "mhc-ii",
        }
        self.mode = alias_map.get(str(self.mode).strip().lower(), str(self.mode).strip().lower())
        if self.mode not in {"mhc-i", "mhc-ii", "both"}:
            raise ValueError(
                f"metrics.immunogenicity.mode must be one of: mhc-i, mhc-ii, both. Got '{self.mode}'."
            )
        self.alleles_i = self._normalize_list(self.alleles_i, str)
        self.alleles_ii = self._normalize_list(self.alleles_ii, str)
        self.lengths_i = self._normalize_list(self.lengths_i, int)
        self.lengths_ii = self._normalize_list(self.lengths_ii, int)


@dataclass
class OutputConfig:
    """Output paths for the thyme pipeline."""

    base_dir: Optional[str] = None
    run_label: Optional[str] = None


@dataclass
class ProteomeConfig:
    """Configuration for selecting and resolving the proteome source."""

    source: str = "dummy"
    cache_key: Optional[str] = None
    dummy_seed: int = 0
    dummy_mutation_rate: float = 0.001
    proteome_fasta_path: Optional[str] = None
    genome2proteome: Optional[Dict[str, Any]] = None
    graph: ProteomeGraphConfig = field(default_factory=ProteomeGraphConfig)

    def __post_init__(self) -> None:
        if isinstance(self.graph, dict):
            self.graph = ProteomeGraphConfig(**self.graph)

        source = str(self.source).strip().lower()
        allowed_sources = {"dummy", "reference", "fasta", "genome"}
        if source not in allowed_sources:
            raise ValueError(
                f"proteome.source must be one of {', '.join(sorted(allowed_sources))}; got '{self.source}'."
            )
        object.__setattr__(self, "source", source)

        if source == "fasta" and not self.proteome_fasta_path:
            raise ValueError("proteome.proteome_fasta_path must be provided when proteome.source is 'fasta'.")

        if source == "genome":
            if not isinstance(self.genome2proteome, dict):
                raise ValueError(
                    "proteome.genome2proteome must be provided as a mapping when proteome.source is 'genome'."
                )
            try:
                from pipelines.genome2proteome.src.genome2proteome.config import Genome2ProteomeConfig
            except ImportError:  # pragma: no cover - fallback for alternate package layouts
                from genome2proteome.config import Genome2ProteomeConfig  # type: ignore

            Genome2ProteomeConfig.from_dict(self.genome2proteome)


@dataclass
class TargetProteinConfig:
    """Stage-2 target protein configuration."""

    structuredb_id: Optional[str] = None
    ligandmpnn: Any = None
    activity: Any = field(default_factory=dict)

    def __post_init__(self) -> None:
        ligand_payload = (
            {}
            if self.ligandmpnn is None
            else _as_dict(self.ligandmpnn, section="target_protein.ligandmpnn")
        )
        resolved_structure_id = (
            self.structuredb_id
            or ligand_payload.get("structuredb_id")
            or ligand_payload.get("pdb_id")
        )
        if not resolved_structure_id:
            raise KeyError("Missing 'target_protein.structuredb_id' section in thyme config")

        if "structuredb_id" not in ligand_payload:
            if "pdb_id" in ligand_payload:
                ligand_payload["structuredb_id"] = ligand_payload.pop("pdb_id")
            else:
                ligand_payload["structuredb_id"] = resolved_structure_id

        ligand_cfg = (
            self.ligandmpnn
            if isinstance(self.ligandmpnn, LigandMPNNConfig)
            else LigandMPNNConfig(**ligand_payload)
        )
        activity_cfg = (
            self.activity
            if isinstance(self.activity, ActivityMatrixConfig)
            else ActivityMatrixConfig(**_as_dict(self.activity, section="target_protein.activity"))
        )

        object.__setattr__(self, "structuredb_id", str(resolved_structure_id))
        object.__setattr__(self, "ligandmpnn", ligand_cfg)
        object.__setattr__(self, "activity", activity_cfg)

    @property
    def activity_matrix(self) -> ActivityMatrixConfig:
        return self.activity


@dataclass
class ThymeConfig:
    """Top-level staged configuration for the thyme pipeline."""

    target_protein: TargetProteinConfig
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    proteome: ProteomeConfig = field(default_factory=ProteomeConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    @property
    def ligandmpnn(self) -> LigandMPNNConfig:
        return self.target_protein.ligandmpnn

    @property
    def activity_matrix(self) -> ActivityMatrixConfig:
        return self.target_protein.activity

    @property
    def graphfilter(self) -> GraphFilterConfig:
        return GraphFilterConfig(
            primary_k=self.proteome.graph.primary_k,
            other_ks=self.proteome.graph.other_ks,
            other_k_bonus=self.proteome.graph.other_k_bonus,
            lambda_edge=self.proteome.graph.lambda_edge,
            count_clip=self.proteome.graph.count_clip,
            ann_use_residue_features=self.proteome.graph.ann_use_residue_features,
            allow_soft_edges=self.decoder.allow_soft_edges,
            soft_edge_penalty=self.decoder.soft_edge_penalty,
            soft_edge_reentry_bonus=self.decoder.soft_edge_reentry_bonus,
            soft_edge_top_aas=self.decoder.soft_edge_top_aas,
            max_soft_edges_total=self.decoder.max_soft_edges_total,
            max_consecutive_soft_edges=self.decoder.max_consecutive_soft_edges,
            soft_edge_requires_existing_target_node=self.decoder.soft_edge_requires_existing_target_node,
            soft_min_confidence=self.decoder.soft_min_confidence,
            soft_model_margin=self.decoder.soft_model_margin,
            num_final_seqs_per_start_node=self.decoder.num_final_seqs_per_start_node,
            beam_width=self.decoder.beam_width,
            num_start_nodes=self.decoder.num_start_nodes,
            top_k_ann=self.decoder.top_k_ann,
        )

    @property
    def proteome_dummy(self) -> bool:
        return self.proteome.source == "dummy"

    @property
    def proteome_filepath(self) -> Optional[str]:
        return self.proteome.proteome_fasta_path

    @staticmethod
    def _load_dict(path: str | os.PathLike[str]) -> Dict[str, Any]:
        path_str = os.fspath(path)
        with open(path_str, "r", encoding="utf-8") as handle:
            if path_str.endswith(".json"):
                return json.load(handle)
            if path_str.endswith((".yaml", ".yml")):
                if not _YAML_AVAILABLE:
                    raise ImportError("PyYAML is required to load YAML configuration files")
                return yaml.safe_load(handle)
            raise ValueError(f"Unsupported config extension: {os.path.splitext(path_str)[1]}")

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "ThymeConfig":
        data = cls._load_dict(path)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ThymeConfig":
        logger = logging.getLogger(__name__)
        payload = dict(data or {})

        target_protein_data = _as_dict(payload.get("target_protein"), section="target_protein")
        legacy_ligandmpnn = _as_dict(payload.get("ligandmpnn"), section="ligandmpnn")
        nested_ligandmpnn = _as_dict(target_protein_data.get("ligandmpnn"), section="target_protein.ligandmpnn")
        ligandmpnn_data = _merge_dicts(legacy_ligandmpnn, nested_ligandmpnn)

        legacy_activity = _as_dict(payload.get("activity_matrix"), section="activity_matrix")
        nested_activity = _as_dict(
            target_protein_data.get("activity") or target_protein_data.get("activity_matrix"),
            section="target_protein.activity",
        )
        activity_data = _merge_dicts(legacy_activity, nested_activity)

        legacy_fixed = ligandmpnn_data.get("fixed_residues")
        if legacy_fixed and not activity_data.get("fixed_residues"):
            activity_data["fixed_residues"] = legacy_fixed
            logger.warning(
                "Using legacy ligandmpnn.fixed_residues for target_protein.activity.fixed_residues; "
                "please migrate config."
            )
        ligandmpnn_data.pop("fixed_residues", None)

        target_protein_payload = dict(target_protein_data)
        target_protein_payload["ligandmpnn"] = ligandmpnn_data
        target_protein_payload["activity"] = activity_data

        if "structuredb_id" not in target_protein_payload:
            structuredb_id = ligandmpnn_data.get("structuredb_id") or ligandmpnn_data.get("pdb_id")
            if structuredb_id:
                target_protein_payload["structuredb_id"] = structuredb_id

        if "proteome_dummy" in payload:
            legacy_proteome_source = "dummy" if bool(payload["proteome_dummy"]) else "fasta"
        elif "proteome_type" in payload:
            legacy_type = str(payload["proteome_type"]).strip().lower()
            legacy_proteome_source = "fasta" if legacy_type in {"pre-made", "premade", "fasta"} else "dummy"
        else:
            legacy_proteome_source = None

        proteome_data = payload.get("proteome")
        if proteome_data is None:
            proteome_source = legacy_proteome_source or "dummy"
            proteome_payload = {
                "source": proteome_source,
                "proteome_fasta_path": payload.get("proteome_fasta_path") or payload.get("proteome_filepath"),
                "genome2proteome": payload.get("genome2proteome"),
            }
        else:
            proteome_payload = _as_dict(proteome_data, section="proteome")
            if legacy_proteome_source and "source" not in proteome_payload:
                proteome_payload["source"] = legacy_proteome_source
            if "proteome_fasta_path" not in proteome_payload:
                legacy_fasta_path = payload.get("proteome_fasta_path") or payload.get("proteome_filepath")
                if legacy_fasta_path:
                    proteome_payload["proteome_fasta_path"] = legacy_fasta_path
            if "genome2proteome" not in proteome_payload and payload.get("genome2proteome") is not None:
                proteome_payload["genome2proteome"] = payload.get("genome2proteome")

        nested_graph = _as_dict(proteome_payload.get("graph"), section="proteome.graph")
        legacy_graphfilter = _as_dict(payload.get("graphfilter"), section="graphfilter")
        legacy_soft_edge_keys = (
            "allow_soft_edges",
            "soft_edge_penalty",
            "soft_edge_reentry_bonus",
            "soft_edge_top_aas",
            "max_soft_edges_total",
            "max_consecutive_soft_edges",
            "soft_edge_requires_existing_target_node",
            "soft_min_confidence",
            "soft_model_margin",
        )
        legacy_graph_settings = {
            key: legacy_graphfilter[key]
            for key in (
                "primary_k",
                "other_ks",
                "penalty",
                "other_k_bonus",
                "lambda_edge",
                "graph_penalty",
                "graph_lambda_edge",
                "count_clip",
            )
            if key in legacy_graphfilter
        }
        graph_payload = _merge_dicts(legacy_graph_settings, nested_graph)
        if "other_k_bonus" not in graph_payload:
            if "graph_penalty" in graph_payload:
                graph_payload["other_k_bonus"] = graph_payload.pop("graph_penalty")
            elif "penalty" in graph_payload:
                graph_payload["other_k_bonus"] = graph_payload.pop("penalty")
        else:
            graph_payload.pop("graph_penalty", None)
            graph_payload.pop("penalty", None)
        if "lambda_edge" not in graph_payload and "graph_lambda_edge" in graph_payload:
            graph_payload["lambda_edge"] = graph_payload.pop("graph_lambda_edge")
        else:
            graph_payload.pop("graph_lambda_edge", None)
        legacy_graph_soft_settings = {
            key: nested_graph[key]
            for key in legacy_soft_edge_keys
            if key in nested_graph
        }
        for key in legacy_soft_edge_keys:
            graph_payload.pop(key, None)
        proteome_payload["graph"] = graph_payload

        decoder_payload = _merge_dicts(
            {
                key: legacy_graphfilter[key]
                for key in (
                    "num_final_seqs",
                    "num_final_seqs_per_start_node",
                    "beam_width",
                    "num_start_nodes",
                    "top_k_ann",
                    *legacy_soft_edge_keys,
                )
                if key in legacy_graphfilter
            },
            _merge_dicts(
                _as_dict(payload.get("decode"), section="decode"),
                _as_dict(payload.get("decoder"), section="decoder"),
            ),
        )
        nested_soft_edges = _as_dict(decoder_payload.get("soft_edges"), section="decoder.soft_edges")
        flat_decoder_soft_edges = {
            key: decoder_payload[key]
            for key in legacy_soft_edge_keys
            if key in decoder_payload
        }
        soft_edges_payload = _merge_dicts(flat_decoder_soft_edges, nested_soft_edges)
        for key, value in legacy_graph_soft_settings.items():
            soft_edges_payload.setdefault(key, value)
        if "allow_soft_edges" in soft_edges_payload and "enabled" not in soft_edges_payload:
            soft_edges_payload["enabled"] = soft_edges_payload.pop("allow_soft_edges")
        else:
            soft_edges_payload.pop("allow_soft_edges", None)
        for key in legacy_soft_edge_keys:
            decoder_payload.pop(key, None)
        if soft_edges_payload:
            decoder_payload["soft_edges"] = soft_edges_payload
        if "num_final_seqs_per_start_node" not in decoder_payload and "num_final_seqs" in decoder_payload:
            decoder_payload["num_final_seqs_per_start_node"] = decoder_payload.pop("num_final_seqs")
        else:
            decoder_payload.pop("num_final_seqs", None)

        return cls(
            target_protein=TargetProteinConfig(**target_protein_payload),
            decoder=DecoderConfig(**decoder_payload),
            output=OutputConfig(**_as_dict(payload.get("output"), section="output")),
            proteome=ProteomeConfig(**proteome_payload),
            metrics=MetricsConfig(**_as_dict(payload.get("metrics"), section="metrics")),
        )


__all__ = [
    "ThymeConfig",
    "LigandMPNNConfig",
    "ActivityMatrixConfig",
    "ProteomeGraphConfig",
    "DecoderConfig",
    "DecoderSoftEdgesConfig",
    "DecoderFunnelConfig",
    "DecoderFunnelExploreConfig",
    "DecoderFunnelRefineConfig",
    "DecoderFunnelFinalSelectionConfig",
    "GraphFilterConfig",
    "StructureMetricsSelectionConfig",
    "StructureMetricsConfig",
    "MetricsConfig",
    "ImmunogenicityConfig",
    "OutputConfig",
    "StructurePredictionConfig",
    "ProteomeConfig",
    "TargetProteinConfig",
]
