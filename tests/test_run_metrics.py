from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.thyme.src.thyme.config import ThymeConfig


stage = importlib.import_module("pipelines.thyme.src.thyme.stages.run_metrics")


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


def test_run_metrics_adds_structure_plddt_for_decoded_rows(monkeypatch, tmp_path: Path):
    fasta_path = tmp_path / "ligandmpnn.fasta"
    fasta_path.write_text(">wt\nACD\n>opt\nACD\n", encoding="utf-8")

    npz_path = tmp_path / "ligandmpnn.npz"
    np.savez(npz_path, log_probs=np.zeros((3, 20), dtype=float))

    structure_path = tmp_path / "ref.pdb"
    structure_path.write_text("END\n", encoding="utf-8")

    def fake_compute_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {"sequence_label": "wildtype", "seq_index": np.nan, "sequence": "ACD"},
                {"sequence_label": "decoded", "seq_index": 1, "sequence": "ACD"},
            ]
        )

    def fake_structure_metrics(**_kwargs):
        return {
            "structure_rmsd": 1.23,
            "structure_pLDDT": 88.8,
            "structure_pae_mean": 1.1,
            "structure_pae_local": 0.9,
            "structure_ptm": 0.85,
            "structure_contact_recovery": 0.75,
            "structure_active_site_rmsd": 0.4,
            "structure_interface_rmsd": None,
            "structure_binding_pocket_rmsd": 0.4,
            "structure_clashscore": 0.0,
            "structure_ca_deviation_max": 0.7,
            "structure_secondary_structure_agreement": 1.0,
            "structure_radius_of_gyration": 12.0,
            "structure_exposed_hydrophobics": 0.2,
            "structure_key_residue_displacement": 0.3,
            "structure_contact_map_similarity": 0.6,
            "structure_confidence_weighted_rmsd": 1.0,
            "structure_tm_score": None,
        }

    monkeypatch.setattr(stage, "compute_metrics", fake_compute_metrics)
    monkeypatch.setattr(stage, "structure_metrics", fake_structure_metrics)

    config = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"structuredb_id": "1ABC"},
            "graphfilter": {},
            "metrics": {"structure": {"enabled": True}},
        }
    )

    metrics_df = stage.run_metrics(
        config=config,
        logger=_Logger(),
        all_results=[(1, [("ACD", 1.0, "start", 0)])],
        ligandmpnn_outputs=[(str(fasta_path), str(npz_path))],
        results_root=tmp_path / "results",
        proteome_cache_label="dummy_proteome",
        structure_id_safe="1ABC",
        structure_path=structure_path,
    )

    wildtype_row = metrics_df.loc[metrics_df["sequence_label"] == "wildtype"].iloc[0]
    decoded_row = metrics_df.loc[metrics_df["sequence_label"] == "decoded"].iloc[0]

    assert pd.isna(wildtype_row["structure_pLDDT"])
    assert decoded_row["structure_rmsd"] == 1.23
    assert decoded_row["structure_pLDDT"] == 88.8
    assert decoded_row["structure_ptm"] == 0.85
    assert decoded_row["structure_binding_pocket_rmsd"] == 0.4

    metrics_csv = tmp_path / "results" / "output_sequences_metrics" / "run1" / "decoded_sequences_metrics.csv"
    persisted = pd.read_csv(metrics_csv)
    assert "structure_pLDDT" in persisted.columns
    assert "structure_contact_recovery" in persisted.columns
    assert "structure_confidence_weighted_rmsd" in persisted.columns
    assert persisted.loc[persisted["sequence_label"] == "decoded", "structure_pLDDT"].iloc[0] == 88.8


def test_run_metrics_structure_selection_limits_predicted_rows(monkeypatch, tmp_path: Path):
    fasta_path = tmp_path / "ligandmpnn.fasta"
    fasta_path.write_text(">wt\nAAAA\n>opt\nAAAA\n", encoding="utf-8")

    npz_path = tmp_path / "ligandmpnn.npz"
    np.savez(npz_path, log_probs=np.zeros((4, 20), dtype=float))

    structure_path = tmp_path / "ref.pdb"
    structure_path.write_text("END\n", encoding="utf-8")

    def fake_compute_metrics(*_args, **_kwargs):
        return pd.DataFrame(
            [
                {"sequence_label": "wildtype", "seq_index": np.nan, "sequence": "AAAA", "decoding_score": np.nan},
                {"sequence_label": "mpnn_reference", "seq_index": np.nan, "sequence": "RRRR", "decoding_score": np.nan},
                {"sequence_label": "decoded", "seq_index": 1, "sequence": "SEQ1", "decoding_score": 0.1},
                {"sequence_label": "decoded", "seq_index": 2, "sequence": "SEQ2", "decoding_score": 0.4},
                {"sequence_label": "decoded", "seq_index": 3, "sequence": "SEQ3", "decoding_score": 0.3},
                {"sequence_label": "decoded", "seq_index": 4, "sequence": "SEQ4", "decoding_score": 0.2},
            ]
        )

    calls = []

    def fake_structure_metrics(**kwargs):
        calls.append(kwargs["decoded_seq"])
        return {
            metric_name: None
            for metric_name in stage.STRUCTURE_METRIC_COLUMNS
        } | {"structure_pLDDT": 75.0}

    monkeypatch.setattr(stage, "compute_metrics", fake_compute_metrics)
    monkeypatch.setattr(stage, "structure_metrics", fake_structure_metrics)

    config = ThymeConfig.from_dict(
        {
            "ligandmpnn": {"structuredb_id": "1ABC"},
            "graphfilter": {},
            "decoder": {"final_selection": {"ranking_metric": "decoding_score"}},
            "metrics": {
                "structure": {
                    "enabled": True,
                    "selection": {
                        "enabled": True,
                        "rank_by": "ranking_score",
                        "decoded_top_n": 1,
                        "decoded_middle_n": 1,
                        "decoded_bottom_n": 1,
                        "include_controls": ["mpnn_reference"],
                    },
                }
            },
        }
    )

    metrics_df = stage.run_metrics(
        config=config,
        logger=_Logger(),
        all_results=[(1, [])],
        ligandmpnn_outputs=[(str(fasta_path), str(npz_path))],
        results_root=tmp_path / "results",
        proteome_cache_label="dummy_proteome",
        structure_id_safe="1ABC",
        structure_path=structure_path,
    )

    assert set(calls) == {"RRRR", "SEQ2", "SEQ3", "SEQ1"}
    selected = metrics_df[metrics_df["structure_metrics_selected"]]
    assert set(selected["structure_metrics_selection_reason"]) == {
        "control",
        "decoded_top",
        "decoded_middle",
        "decoded_bottom",
    }
    unselected = metrics_df[~metrics_df["structure_metrics_selected"]]
    assert unselected["structure_pLDDT"].isna().all()

