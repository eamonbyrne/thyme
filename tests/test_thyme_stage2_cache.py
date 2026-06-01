from __future__ import annotations

import sys
import types
import importlib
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
stage2 = importlib.import_module("thyme.stages.prepare_target_protein")


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


def test_prepare_target_protein_reuses_cached_ligandmpnn_and_recomputes_alpha(monkeypatch, tmp_path: Path):
    cfg = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"pdb_id": "1ABC", "seed": 1, "temperature": 0.2},
            "activity_matrix": {"combine_alpha": 0.5},
            "graphfilter": {},
            "output": {"base_dir": str(tmp_path)},
        }
    )
    logger = _Logger()
    target_root = tmp_path / "target_proteins"
    target_dir = target_root / "target_label"
    array_dir = tmp_path / "array_exports" / "target_label"
    target_root.mkdir(parents=True, exist_ok=True)
    array_dir.mkdir(parents=True, exist_ok=True)

    pdb_path = target_dir / "1ABC.pdb"
    run_calls = {"count": 0}

    def fake_fetch_and_prepare_structure(*_args, **_kwargs):
        pdb_path.parent.mkdir(parents=True, exist_ok=True)
        pdb_path.write_text("", encoding="utf-8")
        return pdb_path

    def fake_run_ligandmpnn(*_args, **kwargs):
        run_calls["count"] += 1
        out_dir = Path(kwargs["output_dir"]) / "1ABC_seed1_temp0.2"
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = out_dir / "sampled_sequences.fasta"
        fasta_path.write_text(">seq\nACD\n", encoding="utf-8")
        npz_path = out_dir / "log_probs.npz"
        np.savez(npz_path, log_probs=np.zeros((3, 20), dtype=float))
        return [(fasta_path, npz_path)]

    def fake_fetch_build_protein_activity_matrix(*_args, **_kwargs):
        mat = np.full((3, 20), 0.5, dtype=float)
        meta = {"sequence": "ACD", "uniprot_accession": "P12345"}
        return mat, meta

    monkeypatch.setattr(stage2, "fetch_and_prepare_structure", fake_fetch_and_prepare_structure)
    monkeypatch.setattr(stage2, "run_ligandmpnn", fake_run_ligandmpnn)
    monkeypatch.setattr(stage2, "fetch_build_protein_activity_matrix", fake_fetch_build_protein_activity_matrix)
    monkeypatch.setattr(stage2, "get_pdb_to_uniprot_residue_map", lambda *_args, **_kwargs: ([(1, 1), (2, 2), (3, 3)], "A"))
    monkeypatch.setattr(stage2, "expand_log_probs_to_uniprot", lambda **kwargs: kwargs["log_probs"])
    monkeypatch.setattr(stage2, "normalize_log_probs_shape", lambda log_probs, **_kwargs: log_probs)
    monkeypatch.setattr(stage2, "load_pdb_residue_identities", lambda *_args, **_kwargs: {})

    out_a = stage2.prepare_target_protein(
        config=cfg,
        logger=logger,
        target_proteins_root=target_root,
        target_protein_dir=target_dir,
        array_export_dir=array_dir,
        pdb_id_safe="1ABC",
        target_cache_label="target_label",
    )
    assert run_calls["count"] == 1
    adjusted_a = Path(out_a["prepared_runs"][0]["adjusted_log_probs_path"])
    assert adjusted_a.name.endswith("a0p5_e1em06.npy")

    cfg_b = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"pdb_id": "1ABC", "seed": 1, "temperature": 0.2},
            "activity_matrix": {"combine_alpha": 0.8},
            "graphfilter": {},
            "output": {"base_dir": str(tmp_path)},
        }
    )
    out_b = stage2.prepare_target_protein(
        config=cfg_b,
        logger=logger,
        target_proteins_root=target_root,
        target_protein_dir=target_dir,
        array_export_dir=array_dir,
        pdb_id_safe="1ABC",
        target_cache_label="target_label",
    )
    assert run_calls["count"] == 1
    adjusted_b = Path(out_b["prepared_runs"][0]["adjusted_log_probs_path"])
    assert adjusted_b.name.endswith("a0p8_e1em06.npy")
    assert adjusted_a.exists()
    assert adjusted_b.exists()
