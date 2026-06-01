from __future__ import annotations

import sys
import types
import importlib
from pathlib import Path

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

from thyme.config import ThymeConfig
stage4 = importlib.import_module("thyme.stages.run_metrics")


class _Logger:
    def info(self, *_args, **_kwargs):
        pass


def test_run_metrics_adds_immunogenicity_deltas(monkeypatch, tmp_path: Path):
    """run_metrics should merge immunogenicity columns and compute decoded-vs-input deltas."""

    def fake_compute_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {
                    "ligandmpnn_run": 1,
                    "sequence_label": "wildtype",
                    "seq_index": None,
                    "sequence": "AAAACCCC",
                    "seq_length": 8,
                    "decoding_score": None,
                    "sequence_recovery_vs_wildtype": 1.0,
                    "sequence_recovery_vs_mpnn_reference": 1.0,
                    "sequence_recovery_vs_mpnn_argmax": 1.0,
                    "highconf_recovery_vs_mpnn_reference_p90": 1.0,
                    "mean_logprob": -0.1,
                    "perplexity": 1.1,
                    "delta_mean_logprob_vs_mpnn_reference": 0.0,
                    "delta_mean_logprob_vs_mpnn_argmax": 0.0,
                },
                {
                    "ligandmpnn_run": 1,
                    "sequence_label": "decoded",
                    "seq_index": 1,
                    "sequence": "AAAAGGGG",
                    "seq_length": 8,
                    "decoding_score": 0.9,
                    "sequence_recovery_vs_wildtype": 0.5,
                    "sequence_recovery_vs_mpnn_reference": 0.5,
                    "sequence_recovery_vs_mpnn_argmax": 0.5,
                    "highconf_recovery_vs_mpnn_reference_p90": 0.7,
                    "mean_logprob": -0.4,
                    "perplexity": 1.5,
                    "delta_mean_logprob_vs_mpnn_reference": -0.3,
                    "delta_mean_logprob_vs_mpnn_argmax": -0.3,
                },
            ]
        )

    def fake_compute_immunogenicity_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {"sequence": "AAAACCCC", "immunogenicity_burden_score": 0.5},
                {"sequence": "AAAAGGGG", "immunogenicity_burden_score": 0.2},
            ]
        )

    monkeypatch.setattr(stage4, "compute_metrics", fake_compute_metrics)
    monkeypatch.setattr(stage4, "compute_immunogenicity_metrics", fake_compute_immunogenicity_metrics)

    cfg = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"pdb_id": "1ABC"},
            "graphfilter": {},
            "metrics": {"immunogenicity": {"enabled": True}},
        }
    )

    fake_fasta = tmp_path / "ligandmpnn.fasta"
    fake_npz_dir = tmp_path / "seed123"
    fake_npz_dir.mkdir(parents=True, exist_ok=True)
    fake_npz = fake_npz_dir / "ligandmpnn.npz"
    fake_pdb = tmp_path / "input.pdb"
    fake_fasta.write_text(">wt\nAAAACCCC\n", encoding="utf-8")
    fake_npz.write_bytes(b"")
    fake_pdb.write_text("HEADER    TEST\n", encoding="utf-8")

    out_df = stage4.run_metrics(
        config=cfg,
        logger=_Logger(),
        all_results=[(1, [])],
        ligandmpnn_outputs=[(str(fake_fasta), str(fake_npz))],
        results_root=tmp_path / "results",
        proteome_cache_label="dummy",
        pdb_id_safe="1abc",
        pdb_path=fake_pdb,
    )

    decoded = out_df[out_df["sequence_label"] == "decoded"].iloc[0]
    assert decoded["delta_immunogenicity_burden_vs_input"] == 0.2 - 0.5
    assert bool(decoded["lower_predicted_immunogenicity_vs_input"]) is True

    csv_files = list((tmp_path / "results").rglob("decoded_sequences_metrics.csv"))
    assert csv_files, "Expected updated metrics CSV to be written"
    csv_df = pd.read_csv(csv_files[0])
    assert "delta_immunogenicity_burden_vs_input" in csv_df.columns


def test_run_metrics_persists_immunogenicity_before_structure_metrics(monkeypatch, tmp_path: Path):
    """The metrics CSV should already include immunogenicity columns before structure prediction runs."""

    def fake_compute_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {
                    "sequence_label": "wildtype",
                    "seq_index": None,
                    "sequence": "AAAACCCC",
                },
                {
                    "sequence_label": "decoded",
                    "seq_index": 1,
                    "sequence": "AAAAGGGG",
                },
            ]
        )

    def fake_compute_immunogenicity_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {"sequence": "AAAACCCC", "immunogenicity_burden_score": 0.5},
                {"sequence": "AAAAGGGG", "immunogenicity_burden_score": 0.2},
            ]
        )

    persisted_snapshots: list[pd.DataFrame] = []

    def fake_structure_metrics(**_kwargs):
        csv_files = list((tmp_path / "results").rglob("decoded_sequences_metrics.csv"))
        assert csv_files, "Expected immunogenicity write before structure metrics ran"
        persisted_snapshots.append(pd.read_csv(csv_files[0]))
        return {
            "structure_rmsd": 1.0,
            "structure_pLDDT": None,
            "structure_tm_score": None,
            "structure_pae_mean": None,
            "structure_pae_local": None,
            "structure_ptm": None,
            "structure_contact_recovery": None,
            "structure_active_site_rmsd": None,
            "structure_interface_rmsd": None,
            "structure_binding_pocket_rmsd": None,
            "structure_clashscore": None,
            "structure_ca_deviation_max": None,
            "structure_secondary_structure_agreement": None,
            "structure_radius_of_gyration": None,
            "structure_exposed_hydrophobics": None,
            "structure_key_residue_displacement": None,
            "structure_contact_map_similarity": None,
            "structure_confidence_weighted_rmsd": None,
        }

    monkeypatch.setattr(stage4, "compute_metrics", fake_compute_metrics)
    monkeypatch.setattr(stage4, "compute_immunogenicity_metrics", fake_compute_immunogenicity_metrics)
    monkeypatch.setattr(stage4, "structure_metrics", fake_structure_metrics)

    cfg = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"pdb_id": "1ABC"},
            "graphfilter": {},
            "metrics": {
                "immunogenicity": {"enabled": True},
                "structure": {"enabled": True},
            },
        }
    )

    fake_fasta = tmp_path / "ligandmpnn.fasta"
    fake_npz_dir = tmp_path / "seed123"
    fake_npz_dir.mkdir(parents=True, exist_ok=True)
    fake_npz = fake_npz_dir / "ligandmpnn.npz"
    fake_pdb = tmp_path / "input.pdb"
    fake_fasta.write_text(">wt\nAAAACCCC\n", encoding="utf-8")
    fake_npz.write_bytes(b"")
    fake_pdb.write_text("HEADER    TEST\n", encoding="utf-8")

    stage4.run_metrics(
        config=cfg,
        logger=_Logger(),
        all_results=[(1, [("AAAAGGGG", 1.0, "start", 0)])],
        ligandmpnn_outputs=[(str(fake_fasta), str(fake_npz))],
        results_root=tmp_path / "results",
        proteome_cache_label="dummy",
        pdb_id_safe="1abc",
        pdb_path=fake_pdb,
    )

    assert persisted_snapshots, "Expected fake structure metrics to capture a pre-structure CSV snapshot"
    persisted = persisted_snapshots[0]
    assert "delta_immunogenicity_burden_vs_input" in persisted.columns
    assert "input_immunogenicity_burden" in persisted.columns
    assert "structure_rmsd" not in persisted.columns
