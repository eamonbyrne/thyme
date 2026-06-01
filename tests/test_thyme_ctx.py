from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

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

from thyme.config import ThymeConfig
from thyme.utils import cli_helpers as helpers


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def debug(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


def test_save_and_load_ctx_snapshot(tmp_path: Path, monkeypatch):
    snapshots_dir = tmp_path / "snapshots"
    monkeypatch.setattr(helpers, "DEFAULT_CTX_SNAPSHOT_DIR", snapshots_dir)

    cache_dir = tmp_path / "cache"
    array_dir = tmp_path / "arrays"
    cache_dir.mkdir()
    array_dir.mkdir()

    adjusted_path = array_dir / "1ABC_ligandmpnn_output_1_adjusted_log_probs.npy"
    np.save(adjusted_path, np.zeros((2, 3), dtype=float))

    ctx = {
        "cache_dir": cache_dir,
        "external_cache_dir": None,
        "array_export_dir": array_dir,
        "structure_id_safe": "1ABC",
        "prepared_runs": [{"idx": 1, "adjusted_log_probs": np.zeros((2, 3), dtype=float)}],
        "ligandmpnn_outputs": [(str(tmp_path / "seq.fa"), str(tmp_path / "log_probs.npz"))],
        "proteome_path": tmp_path / "proteome.fasta",
    }

    snapshot_path = helpers.save_ctx_snapshot(ctx, "run_decoder", None, _Logger())
    assert snapshot_path.exists()

    loaded_ctx, snapshot = helpers.load_ctx_snapshot(snapshot_path)
    assert snapshot["stage"] == "run_decoder"
    assert snapshot["prepared_runs"][0]["adjusted_log_probs_path"] == str(adjusted_path)
    assert isinstance(loaded_ctx["cache_dir"], Path)
    assert isinstance(loaded_ctx["ligandmpnn_outputs"][0][0], Path)


def test_find_latest_snapshot(tmp_path: Path):
    first = tmp_path / "ctx_20250101_aaaa1111.json"
    second = tmp_path / "ctx_20250102_bbbb2222.json"
    first.write_text("{}", encoding="utf-8")
    second.write_text("{}", encoding="utf-8")
    os.utime(first, (1, 1))
    os.utime(second, (2, 2))

    latest = helpers.find_latest_snapshot(tmp_path)
    assert latest == second


def test_hydrate_prepared_runs_from_snapshot(tmp_path: Path):
    adjusted_path = tmp_path / "1ABC_ligandmpnn_output_2_adjusted_log_probs.npy"
    arr = np.ones((4, 5), dtype=float)
    np.save(adjusted_path, arr)

    snapshot = {
        "prepared_runs": [
            {"idx": 2, "adjusted_log_probs_path": str(adjusted_path)},
        ]
    }
    ctx = {}
    helpers.hydrate_prepared_runs_from_snapshot(ctx, snapshot, _Logger())

    assert "prepared_runs" in ctx
    assert ctx["prepared_runs"][0]["idx"] == 2
    assert np.allclose(ctx["prepared_runs"][0]["adjusted_log_probs"], arr)


def test_hydrate_proteome_graph_from_snapshot(tmp_path: Path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    kmer_library = cache_dir / "kmer_library.pkl"
    proteome_csv = cache_dir / "kmers_proteome_all.csv"
    debruijn_graph = cache_dir / "debruijn_graph.tsv"
    ann_index = cache_dir / "ann_index.npz"
    ann_node_list = cache_dir / "ann_node_list.pkl"
    for path in (kmer_library, proteome_csv, debruijn_graph, ann_index, ann_node_list):
        path.write_text("stub", encoding="utf-8")

    snapshot = {
        "artifacts": {
            "kmer_library": {"local": str(kmer_library), "external": None},
            "proteome_kmers_csv": {"local": str(proteome_csv), "external": None},
            "debruijn_graph": {"local": str(debruijn_graph), "external": None},
            "ann_index_npz": {"local": str(ann_index), "external": None},
            "ann_node_list": {"local": str(ann_node_list), "external": None},
        }
    }

    called = {}

    def fake_generate_and_save_kmers(*_args, **_kwargs):
        called["kmer_args"] = _kwargs
        return {9: {"AAAAAAAAA": 1}, 10: {}, 11: {}}

    def fake_build_debruijn_graph(primary_kmers, lambda_edge, external_pickle_path, count_clip=None):
        called["graph_args"] = {
            "primary_kmers": primary_kmers,
            "lambda_edge": lambda_edge,
            "external_pickle_path": external_pickle_path,
            "count_clip": count_clip,
        }
        return {"AAAAAAA": {}}

    def fake_build_ann_index(
        graph,
        primary_k,
        external_index_path=None,
        external_node_list_path=None,
        rebuild=False,
        **_kwargs,
    ):
        called["ann_args"] = {
            "graph": graph,
            "primary_k": primary_k,
            "external_index_path": external_index_path,
            "external_node_list_path": external_node_list_path,
            "rebuild": rebuild,
        }
        return "ANN", ["AAAAAAA"]

    monkeypatch.setattr(helpers, "load_or_generate_kmer_counts", fake_generate_and_save_kmers)
    monkeypatch.setattr(helpers, "build_debruijn_graph", fake_build_debruijn_graph)
    monkeypatch.setattr(helpers, "build_ann_index", fake_build_ann_index)

    ctx = {"proteome_path": tmp_path / "proteome.fasta"}
    cfg = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"structuredb_id": "1ABC"},
            "graphfilter": {"count_clip": 7},
        }
    )

    helpers.hydrate_proteome_graph_from_snapshot(ctx, snapshot, cfg, _Logger())

    assert "kmer_counts" in ctx
    assert "graph" in ctx
    assert "ann_index" in ctx
    assert "node_list" in ctx
    assert called["ann_args"]["rebuild"] is False
    assert called["graph_args"]["count_clip"] == 7
