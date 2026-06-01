from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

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

from thyme import cli as thyme_cli
from thyme.config import ThymeConfig
import importlib

stage1 = importlib.import_module("thyme.stages.prepare_proteome_graph")
stage2 = importlib.import_module("thyme.stages.prepare_target_protein")
stage3 = importlib.import_module("thyme.stages.run_decoder")
stage4 = importlib.import_module("thyme.stages.run_metrics")


def test_thyme_run_pipeline_smoke(monkeypatch, tmp_path: Path):
    """Smoke test for the Thyme pipeline CLI."""
    def fake_logger(_name):
        class Logger:
            def info(self, *_args, **_kwargs):
                pass

            def debug(self, *_args, **_kwargs):
                pass

            def warning(self, *_args, **_kwargs):
                pass

        return Logger()

    def fake_resolve_project_path(path: str | Path):
        return tmp_path / Path(path)

    def fake_fetch_consensus_proteome():
        consensus = tmp_path / "consensus.fasta"
        consensus.write_text(">consensus\nACD\n", encoding="utf-8")
        return str(consensus)

    def fake_make_dummy_proteome(input_path, output_path, mutation_rate=0.001, seed=0):
        output = Path(output_path)
        output.write_text(">dummy\nACD\n", encoding="utf-8")
        return str(output)

    def fake_generate_and_save_kmers(*_args, **_kwargs):
        return {9: {"AAAAAAAAA": 1}, 10: {}, 11: {}}

    def fake_build_debruijn_graph(*_args, **_kwargs):
        return {"AAAAAAA": {"AAAAAAA": 0.0}}

    def fake_build_ann_index(*_args, **_kwargs):
        return object(), ["AAAAAAA"]

    def fake_select_confident_start_nodes_simple(*_args, **_kwargs):
        return [("AAAAAAA", 0)]

    def fake_viterbi_decode_confidence_guided(*_args, **_kwargs):
        return [("ACD", 1.0, "AAAAAAA", 0)]

    def fake_fetch_and_prepare_structure(*_args, **_kwargs):
        structure_path = tmp_path / "pdbs" / "1ABC.pdb"
        structure_path.parent.mkdir(parents=True, exist_ok=True)
        structure_path.write_text("", encoding="utf-8")
        return structure_path

    def fake_run_ligandmpnn(*_args, **_kwargs):
        fasta_path = tmp_path / "ligandmpnn.fasta"
        fasta_path.write_text(">seq\nACD\n", encoding="utf-8")
        log_probs = np.zeros((3, 20), dtype=float)
        npz_path = tmp_path / "ligandmpnn.npz"
        np.savez(npz_path, log_probs=log_probs)
        return [(str(fasta_path), str(npz_path))]

    def fake_fetch_build_protein_activity_matrix(*_args, **_kwargs):
        return None, {"sequence": "ACD", "uniprot_accession": "P12345"}

    def fake_get_structure_to_uniprot_residue_map(*_args, **_kwargs):
        return [(1, 1), (2, 2), (3, 3)], "A"

    def fake_expand_log_probs_to_uniprot(*_args, **_kwargs):
        return _kwargs["log_probs"]

    def fake_normalize_log_probs_shape(log_probs, **_kwargs):
        return log_probs

    def fake_save_decoded_sequences(*_args, **_kwargs):
        return None

    def fake_compute_metrics(*_args, **_kwargs):
        return pd.DataFrame([
            {"sequence_label": "decoded", "sequence": "ACD"}
        ])

    monkeypatch.setattr(thyme_cli, "get_logger", fake_logger)
    monkeypatch.setattr(thyme_cli, "resolve_project_path", fake_resolve_project_path)
    monkeypatch.setattr(thyme_cli, "save_ctx_snapshot", lambda *_args, **_kwargs: None)

    monkeypatch.setattr(stage1, "fetch_consensus_proteome", fake_fetch_consensus_proteome)
    monkeypatch.setattr(stage1, "make_dummy_proteome", fake_make_dummy_proteome)
    monkeypatch.setattr(stage1, "generate_and_save_kmers", fake_generate_and_save_kmers)
    monkeypatch.setattr(stage1, "build_debruijn_graph", fake_build_debruijn_graph)
    monkeypatch.setattr(stage1, "build_ann_index", fake_build_ann_index)
    monkeypatch.setattr(stage1, "sync_from_external", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stage1, "mirror_to_external", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stage1, "external_cache_path", lambda *_args, **_kwargs: None)

    monkeypatch.setattr(stage2, "fetch_and_prepare_structure", fake_fetch_and_prepare_structure)
    monkeypatch.setattr(stage2, "run_ligandmpnn", fake_run_ligandmpnn)
    monkeypatch.setattr(stage2, "fetch_build_protein_activity_matrix", fake_fetch_build_protein_activity_matrix)
    monkeypatch.setattr(stage2, "get_structure_to_uniprot_residue_map", fake_get_structure_to_uniprot_residue_map)
    monkeypatch.setattr(stage2, "expand_log_probs_to_uniprot", fake_expand_log_probs_to_uniprot)
    monkeypatch.setattr(stage2, "normalize_log_probs_shape", fake_normalize_log_probs_shape)
    monkeypatch.setattr(stage2, "load_pdb_residue_identities", lambda *_args, **_kwargs: {})

    monkeypatch.setattr(stage3, "select_confident_start_nodes_simple", fake_select_confident_start_nodes_simple)
    monkeypatch.setattr(stage3, "viterbi_decode_confidence_guided", fake_viterbi_decode_confidence_guided)
    monkeypatch.setattr(stage3, "save_decoded_sequences", fake_save_decoded_sequences)
    monkeypatch.setattr(stage3, "extract_seed_label", lambda *_args, **_kwargs: "seed1")
    monkeypatch.setattr(stage3, "sanitize_label", lambda label: label)

    monkeypatch.setattr(stage4, "compute_metrics", fake_compute_metrics)

    cfg = ThymeConfig.from_dict({
        "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
        "proteome": {"graph": {}},
    })

    thyme_cli.DEFAULT_OUTPUT_BASE = tmp_path / "data" / "thyme"
    result = thyme_cli.run_pipeline(cfg)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert "sequence_label" in result.columns
    assert "sequence" in result.columns
    run_dirs = list((tmp_path / "data" / "thyme" / "results").iterdir())
    assert len(run_dirs) == 1
    log_dir = run_dirs[0] / "log"
    assert (log_dir / "config.yaml").exists()
    assert (log_dir / "command.txt").exists()
    assert (log_dir / "log.txt").exists()


def test_prepare_proteome_graph_uses_bin_ann_cache_without_rebuild(monkeypatch, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    proteome_path = tmp_path / "proteome.fasta"
    proteome_path.write_text(">p\nACD\n", encoding="utf-8")

    ann_bin = cache_dir / "ann_index_test.bin"
    ann_nodes = cache_dir / "ann_nodes_test.pkl"
    ann_bin.write_text("bin", encoding="utf-8")
    ann_nodes.write_text("nodes", encoding="utf-8")

    called = {}

    def fake_load_or_generate_kmer_counts(**_kwargs):
        return {9: {"AAAAAAAAA": 1}, 10: {}, 11: {}}

    def fake_build_debruijn_graph(*_args, **_kwargs):
        return {"AAAAAAA": {"AAAAAAA": 0.0}}

    def fake_build_reverse_debruijn_graph(*_args, **_kwargs):
        return {"AAAAAAA": {"AAAAAAA": 0.0}}

    def fake_build_ann_index(
        graph,
        primary_k,
        external_index_path=None,
        external_node_list_path=None,
        rebuild=False,
        **_kwargs,
    ):
        called["graph"] = graph
        called["primary_k"] = primary_k
        called["external_index_path"] = external_index_path
        called["external_node_list_path"] = external_node_list_path
        called["rebuild"] = rebuild
        return object(), ["AAAAAAA"]

    monkeypatch.setattr(stage1, "sync_from_external", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stage1, "mirror_to_external", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stage1, "load_or_generate_kmer_counts", fake_load_or_generate_kmer_counts)
    monkeypatch.setattr(stage1, "build_debruijn_graph", fake_build_debruijn_graph)
    monkeypatch.setattr(stage1, "build_reverse_debruijn_graph", fake_build_reverse_debruijn_graph)
    monkeypatch.setattr(stage1, "build_ann_index", fake_build_ann_index)

    cfg = ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {"source": "fasta", "proteome_fasta_path": str(proteome_path), "graph": {}},
        }
    )

    artifact_names = {
        "ann_index_npz": "ann_index_test.npz",
        "ann_index_bin": "ann_index_test.bin",
        "ann_node_list": "ann_nodes_test.pkl",
    }
    stage1.prepare_proteome_graph(
        config=cfg,
        logger=type("Logger", (), {"info": lambda *a, **k: None})(),
        cache_dir=cache_dir,
        external_cache_dir=None,
        proteome_source="fasta",
        proteome_path=proteome_path,
        proteome_cache_label="cache",
        k_values=[9, 10, 11],
        artifact_names=artifact_names,
    )

    assert called["rebuild"] is False
    assert called["external_index_path"] == str(ann_bin.resolve())
