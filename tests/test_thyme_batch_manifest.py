from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "pipelines" / "thyme" / "src"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

if "hnswlib" not in sys.modules:
    sys.modules["hnswlib"] = types.SimpleNamespace(Index=object)
if "plotly" not in sys.modules:
    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")
    plotly_module.graph_objects = graph_objects_module
    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module

from thyme.batch.manifest import generate_manifest
from thyme.config import ThymeConfig
from thyme.utils.cli_helpers import initialize_pipeline_context


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


def test_generate_manifest_cartesian_and_override_precedence(tmp_path: Path):
    base_config_path = tmp_path / "base.yaml"
    targets_path = tmp_path / "targets.csv"
    proteomes_path = tmp_path / "proteomes.csv"
    batch_root = tmp_path / "batch"

    base_config_path.write_text(
        yaml.safe_dump(
            {
                "target_protein": {"structuredb_id": "BASE", "ligandmpnn": {}, "activity": {"combine_alpha": 0.5}},
                "proteome": {"source": "reference", "graph": {"other_k_bonus": 0.1}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with open(targets_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["target_id", "target_protein.structuredb_id", "proteome.graph.other_k_bonus"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "target_id": "T1",
                "target_protein.structuredb_id": "3HG5",
                "proteome.graph.other_k_bonus": "0.2",
            }
        )
        writer.writerow(
            {
                "target_id": "T2",
                "target_protein.structuredb_id": "4OO8",
                "proteome.graph.other_k_bonus": "0.25",
            }
        )

    with open(
        proteomes_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "proteome_id",
                "proteome.source",
                "proteome.proteome_fasta_path",
                "proteome.graph.other_k_bonus",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "proteome_id": "P1",
                "proteome.source": "fasta",
                "proteome.proteome_fasta_path": "/tmp/fake1.fasta",
                "proteome.graph.other_k_bonus": "0.4",
            }
        )
        writer.writerow(
            {
                "proteome_id": "P2",
                "proteome.source": "reference",
                "proteome.graph.other_k_bonus": "0.45",
            }
        )

    manifest_path, rows = generate_manifest(
        base_config_path=base_config_path,
        targets_path=targets_path,
        proteomes_path=proteomes_path,
        batch_root=batch_root,
    )

    assert manifest_path.exists()
    assert len(rows) == 4

    row = rows[0]
    cfg = yaml.safe_load(Path(row["config_path"]).read_text(encoding="utf-8"))
    assert cfg["output"]["run_label"] == row["run_label"]
    assert Path(cfg["output"]["base_dir"]) == Path(row["output_base"])
    assert cfg["proteome"]["graph"]["other_k_bonus"] in (0.4, 0.45)
    assert cfg["proteome"]["cache_key"] in {"P1", "P2"}
    assert row["config_id"] == "cfg_default"
    assert row["run_id"].startswith("3HG5__")
    assert "__seed1__" in row["run_id"]


def test_initialize_context_deterministic_cache_and_artifact_signatures(tmp_path: Path):
    cfg_a = ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "3HG5", "ligandmpnn": {}, "activity": {"combine_alpha": 0.5}},
            "proteome": {
                "source": "dummy",
                "dummy_seed": 1,
                "dummy_mutation_rate": 0.001,
                "graph": {"primary_k": 9, "lambda_edge": 0.1},
            },
            "output": {"base_dir": str(tmp_path / "out")},
        }
    )
    ctx_a1 = initialize_pipeline_context(cfg_a, _Logger(), tmp_path / "default")
    ctx_a2 = initialize_pipeline_context(cfg_a, _Logger(), tmp_path / "default")
    assert ctx_a1["proteome_cache_label"] == ctx_a2["proteome_cache_label"]
    assert ctx_a1["run_id"] == ctx_a2["run_id"]
    assert Path(ctx_a1["results_root"]).name == ctx_a1["run_id"]
    assert Path(ctx_a1["array_export_dir"]).parent == Path(ctx_a1["results_root"])
    assert "debruijn_graph_" in ctx_a1["proteome_artifact_names"]["debruijn_graph"]

    cfg_b = ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "3HG5", "ligandmpnn": {}},
            "proteome": {
                "source": "dummy",
                "dummy_seed": 1,
                "dummy_mutation_rate": 0.001,
                "graph": {"primary_k": 9, "lambda_edge": 0.3},
            },
            "output": {"base_dir": str(tmp_path / "out")},
        }
    )
    ctx_b = initialize_pipeline_context(cfg_b, _Logger(), tmp_path / "default")
    assert (
        ctx_a1["proteome_artifact_names"]["debruijn_graph"]
        != ctx_b["proteome_artifact_names"]["debruijn_graph"]
    )
