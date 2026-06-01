"""Configuration objects for the genome-to-proteome pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List

from .utils.paths import resolve_project_path

try:
    import yaml  # type: ignore
    _YAML_AVAILABLE = True
except ImportError:  # pragma: no cover
    _YAML_AVAILABLE = False


@dataclass
class DatasetConfig:
    """Parameters that describe the upstream genome dataset."""

    name: str = "igsr-1000g"
    sample_id: Optional[str] = None
    random_seed: Optional[int] = None
    use_exome_only: bool = False


def _default_reference_cache_dir() -> str:
    return str(resolve_project_path("data/genome2proteome/reference"))


def _default_output_base_dir() -> str:
    return str(resolve_project_path("data/genome2proteome"))


@dataclass
class ReferenceConfig:
    """Reference genome and annotation assets."""

    build: str = "GRCh38"
    gencode_release: str = "v39"


@dataclass
class OutputConfig:
    """Destination options for generated genomes/proteomes."""

    base_dir: str = field(default_factory=_default_output_base_dir)
    external_save_dirpath: Optional[str] = None


@dataclass
class RuntimeConfig:
    """Execution-time knobs for the pipeline."""

    num_threads: int = 8
    dry_run: bool = False


@dataclass
class AnnotationConfig:
    """Controls the variant consequence annotation backend."""

    tool: str = "bcftools_csq"  # or "vep"
    bcftools_csq_opts: Optional[List[str]] = None


@dataclass
class Genome2ProteomeConfig:
    """Top-level configuration for genome-to-proteome conversion."""

    dataset: DatasetConfig
    reference: ReferenceConfig
    output: OutputConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    annotation: AnnotationConfig = field(default_factory=AnnotationConfig)

    @staticmethod
    def _load_dict(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as handle:
            if path.endswith(".json"):
                return json.load(handle)
            if path.endswith((".yaml", ".yml")):
                if not _YAML_AVAILABLE:
                    raise ImportError("PyYAML is required to load YAML configs")
                return yaml.safe_load(handle)
            raise ValueError(f"Unsupported config file extension: {Path(path).suffix}")

    @classmethod
    def from_file(cls, path: str) -> "Genome2ProteomeConfig":
        data = cls._load_dict(path)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Genome2ProteomeConfig":
        return cls(
            dataset=DatasetConfig(**data.get("dataset", {})),
            reference=ReferenceConfig(**data.get("reference", {})),
            output=OutputConfig(**data.get("output", {})),
            runtime=RuntimeConfig(**data.get("runtime", {})),
            annotation=AnnotationConfig(**data.get("annotation", {})),
        )


__all__ = [
    "Genome2ProteomeConfig",
    "DatasetConfig",
    "ReferenceConfig",
    "OutputConfig",
    "RuntimeConfig",
    "AnnotationConfig",
]
