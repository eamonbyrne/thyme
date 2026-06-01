from __future__ import annotations

import sys
import types
import importlib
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

from thyme.config import ThymeConfig
from thyme.utils.run_deBruijnDP import build_debruijn_graph

stage3 = importlib.import_module("thyme.stages.run_decoder")


class _Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


def test_build_debruijn_graph_count_clip_limits_edge_score():
    unclipped = build_debruijn_graph({"AAAA": 100}, lambda_edge=1.0, count_clip=None)
    clipped = build_debruijn_graph({"AAAA": 100}, lambda_edge=1.0, count_clip=5)

    assert unclipped["AAA"]["AAA"] > clipped["AAA"]["AAA"]
    assert np.isclose(clipped["AAA"]["AAA"], np.log(6.0))


def test_run_decoder_uses_new_decoder_and_graph_params(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_select_confident_start_nodes_simple(*_args, **_kwargs):
        return [("AAAAAAAA", 0)]

    def fake_viterbi_decode_confidence_guided(*_args, **kwargs):
        captured.update(kwargs)
        return [("ACDEFGHIK", 1.0, "AAAAAAAA", 0)]

    monkeypatch.setattr(stage3, "select_confident_start_nodes_simple", fake_select_confident_start_nodes_simple)
    monkeypatch.setattr(stage3, "viterbi_decode_confidence_guided", fake_viterbi_decode_confidence_guided)
    monkeypatch.setattr(stage3, "save_decoded_sequences", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        stage3,
        "compute_metrics",
        lambda *_args, **_kwargs: pd.DataFrame(
            [
                {"sequence_label": "wildtype", "sequence": "WT", "decoding_score": np.nan},
                {
                    "sequence_label": "decoded",
                    "sequence": "ACDEFGHIK",
                    "decoding_score": 1.0,
                    "needle_score_norm_vs_wildtype": 1.0,
                    "sequence_recovery_vs_wildtype": 1.0,
                    "needle_identity_vs_wildtype": 1.0,
                    "needle_similarity_vs_wildtype": 1.0,
                    "sequence_recovery_vs_mpnn_reference": 1.0,
                    "sequence_recovery_vs_mpnn_argmax": 1.0,
                    "highconf_recovery_vs_mpnn_reference_p90": 1.0,
                    "delta_mean_logprob_vs_mpnn_reference": -0.05,
                    "delta_mean_logprob_vs_mpnn_argmax": -0.04,
                    "perplexity": 1.1,
                },
            ]
        ),
    )
    monkeypatch.setattr(stage3, "extract_seed_label", lambda *_args, **_kwargs: "seed1")
    monkeypatch.setattr(stage3, "sanitize_label", lambda label: label)

    cfg = ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {"graph": {"other_k_bonus": 0.35, "count_clip": 9}},
            "decoder": {"num_final_seqs_per_start_node": 13, "beam_width": 7, "num_start_nodes": 2},
        }
    )

    ligandmpnn_outputs = [(tmp_path / "ligandmpnn.fasta", tmp_path / "ligandmpnn.npz")]
    stage3.run_decoder(
        config=cfg,
        logger=_Logger(),
        graph={"AAAAAAAA": {"AAAAAAAB": 0.5}},
        reverse_graph={"AAAAAAAB": {"AAAAAAAA": 0.5}},
        prepared_runs=[{"idx": 1, "adjusted_log_probs": np.zeros((9, 21), dtype=float), "decode_seq_length": 9}],
        uniprot_seq="ACDEFGHIK",
        kmer_counts={9: {"AAAAAAAAA": 1}},
        ann_index=object(),
        node_list=["AAAAAAAA"],
        ligandmpnn_outputs=ligandmpnn_outputs,
        results_root=tmp_path / "results",
        proteome_cache_label="proteome",
        structure_id_safe="1ABC",
    )

    assert captured["other_k_bonus"] == 0.35
    assert captured["count_clip"] == 9
    assert captured["num_final_seqs"] == 13
    assert captured["beam_width"] == 7


def test_run_decoder_funnel_decoding_reduces_to_ranked_finalists(monkeypatch, tmp_path: Path):
    decode_calls = []
    save_calls = []

    def fake_select_confident_start_nodes_simple(*_args, **_kwargs):
        return [("NODE_A", 0), ("NODE_B", 1), ("NODE_C", 2)]

    def fake_viterbi_decode_confidence_guided(*_args, **kwargs):
        start_node = _args[1]
        start_pos = kwargs["start_pos"]
        num_final_seqs = kwargs["num_final_seqs"]
        decode_calls.append((start_node, start_pos, num_final_seqs))
        if num_final_seqs == 1:
            return [(f"{start_node}_explore", 1.0, start_node, start_pos)]
        return [
            (f"{start_node}_refine_best", 2.0, start_node, start_pos),
            (f"{start_node}_refine_alt", 1.5, start_node, start_pos),
        ]

    def fake_save_decoded_sequences(*_args, **kwargs):
        save_calls.append(
            (
                kwargs.get("raw_csv_name", "decoded_sequences_raw.csv"),
                kwargs.get("fasta_name", "decoded_sequences.fasta"),
                list(kwargs["all_results"][0][1]),
            )
        )
        return None

    def fake_compute_metrics(all_results, ligandmpnn_outputs, output_dir, **kwargs):
        del ligandmpnn_outputs, output_dir
        output_name = kwargs["output_filename"]
        rows = [
            {"sequence_label": "wildtype", "sequence": "WT", "sequence_name": "wt", "decoding_score": np.nan},
            {"sequence_label": "mpnn_reference", "sequence": "REF", "sequence_name": "ref", "decoding_score": np.nan},
            {"sequence_label": "mpnn_argmax", "sequence": "ARG", "sequence_name": "arg", "decoding_score": np.nan},
        ]
        decoded = all_results[0][1]
        for i, (sequence, score, start_node, start_pos) in enumerate(decoded, 1):
            if output_name == "explore_sequence_metrics.csv":
                ranking = {"NODE_A": 0.20, "NODE_B": 0.90, "NODE_C": 0.10}[start_node]
            else:
                ranking = 0.95 if sequence.endswith("_best") else 0.40
            rows.append(
                {
                    "sequence_label": "decoded",
                    "sequence": sequence,
                    "sequence_name": f"{sequence}_{i}",
                    "seq_index": i,
                    "start_node": start_node,
                    "start_pos": start_pos,
                    "decoding_score": score,
                    "needle_score_norm_vs_wildtype": ranking,
                    "sequence_recovery_vs_wildtype": ranking,
                    "needle_identity_vs_wildtype": ranking,
                    "needle_similarity_vs_wildtype": ranking,
                    "sequence_recovery_vs_mpnn_reference": ranking,
                    "sequence_recovery_vs_mpnn_argmax": ranking,
                    "highconf_recovery_vs_mpnn_reference_p90": ranking,
                    "delta_mean_logprob_vs_mpnn_reference": -0.05,
                    "delta_mean_logprob_vs_mpnn_argmax": -0.04,
                    "perplexity": 1.1,
                    "length_matches_reference": True,
                }
            )
        return pd.DataFrame(rows)

    monkeypatch.setattr(stage3, "select_confident_start_nodes_simple", fake_select_confident_start_nodes_simple)
    monkeypatch.setattr(stage3, "viterbi_decode_confidence_guided", fake_viterbi_decode_confidence_guided)
    monkeypatch.setattr(stage3, "save_decoded_sequences", fake_save_decoded_sequences)
    monkeypatch.setattr(stage3, "compute_metrics", fake_compute_metrics)
    monkeypatch.setattr(stage3, "extract_seed_label", lambda *_args, **_kwargs: "seed1")
    monkeypatch.setattr(stage3, "sanitize_label", lambda label: label)

    cfg = ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {"graph": {"other_k_bonus": 0.35, "count_clip": 9}},
            "decoder": {
                "beam_width": 7,
                "num_start_nodes": 2,
                "num_final_seqs_per_start_node": 5,
                "funnel": {
                    "enabled": True,
                    "explore": {
                        "num_start_nodes": 3,
                        "num_final_seqs_per_start_node": 1,
                        "beam_width": 4,
                        "top_k_ann": 50,
                        "ranking_metric": "needle_score_norm_vs_wildtype",
                    },
                    "refine": {
                        "top_start_nodes": 1,
                        "num_final_seqs_per_start_node": 2,
                        "beam_width": 6,
                    },
                    "final_selection": {
                        "top_sequences": 1,
                        "ranking_metric": "needle_score_norm_vs_wildtype",
                        "dedupe_sequences": True,
                    },
                },
            },
        }
    )

    ligandmpnn_outputs = [(tmp_path / "ligandmpnn.fasta", tmp_path / "ligandmpnn.npz")]
    all_results = stage3.run_decoder(
        config=cfg,
        logger=_Logger(),
        graph={"NODE_A": {"NODE_A": 0.5}, "NODE_B": {"NODE_B": 0.5}, "NODE_C": {"NODE_C": 0.5}},
        reverse_graph={"NODE_A": {"NODE_A": 0.5}, "NODE_B": {"NODE_B": 0.5}, "NODE_C": {"NODE_C": 0.5}},
        prepared_runs=[{"idx": 1, "adjusted_log_probs": np.zeros((9, 21), dtype=float), "decode_seq_length": 9}],
        uniprot_seq="ACDEFGHIK",
        kmer_counts={9: {"AAAAAAAAA": 1}},
        ann_index=object(),
        node_list=["NODE_A", "NODE_B", "NODE_C"],
        ligandmpnn_outputs=ligandmpnn_outputs,
        results_root=tmp_path / "results",
        proteome_cache_label="proteome",
        structure_id_safe="1ABC",
    )

    assert any(call[0] == "explore_decoded_sequences_raw.csv" for call in save_calls)
    assert any(call[0] == "refine_decoded_sequences_raw.csv" for call in save_calls)
    assert any(call[0] == "decoded_sequences_raw.csv" for call in save_calls)
    assert ("NODE_A", 0, 1) in decode_calls
    assert ("NODE_B", 1, 1) in decode_calls
    assert ("NODE_C", 2, 1) in decode_calls
    assert ("NODE_B", 1, 2) in decode_calls
    assert all_results == [(1, [("NODE_B_refine_best", 2.0, "NODE_B", 1)])]
    finalists_csv = tmp_path / "results" / "output_sequences_metrics" / "finalists.csv"
    finalists = pd.read_csv(finalists_csv)
    assert list(finalists["sequence"]) == ["NODE_B_refine_best"]


def test_sequence_composite_length_penalty_uses_relative_thresholds():
    frame = pd.DataFrame(
        [
            {
                "delta_mean_logprob_vs_mpnn_reference": -0.05,
                "delta_mean_logprob_vs_mpnn_argmax": -0.04,
                "perplexity": 1.1,
                "sequence_recovery_vs_mpnn_reference": 0.9,
                "sequence_recovery_vs_mpnn_argmax": 0.9,
                "sequence_recovery_vs_wildtype": 0.9,
                "needle_score_norm_vs_wildtype": 0.9,
                "needle_identity_vs_wildtype": 0.9,
                "needle_similarity_vs_wildtype": 0.9,
                "highconf_recovery_vs_mpnn_reference_p90": 0.9,
                "seq_length_delta": 0,
                "expected_seq_length": 100,
            },
            {
                "delta_mean_logprob_vs_mpnn_reference": -0.05,
                "delta_mean_logprob_vs_mpnn_argmax": -0.04,
                "perplexity": 1.1,
                "sequence_recovery_vs_mpnn_reference": 0.9,
                "sequence_recovery_vs_mpnn_argmax": 0.9,
                "sequence_recovery_vs_wildtype": 0.9,
                "needle_score_norm_vs_wildtype": 0.9,
                "needle_identity_vs_wildtype": 0.9,
                "needle_similarity_vs_wildtype": 0.9,
                "highconf_recovery_vs_mpnn_reference_p90": 0.9,
                "seq_length_delta": 5,
                "expected_seq_length": 100,
            },
            {
                "delta_mean_logprob_vs_mpnn_reference": -0.05,
                "delta_mean_logprob_vs_mpnn_argmax": -0.04,
                "perplexity": 1.1,
                "sequence_recovery_vs_mpnn_reference": 0.9,
                "sequence_recovery_vs_mpnn_argmax": 0.9,
                "sequence_recovery_vs_wildtype": 0.9,
                "needle_score_norm_vs_wildtype": 0.9,
                "needle_identity_vs_wildtype": 0.9,
                "needle_similarity_vs_wildtype": 0.9,
                "highconf_recovery_vs_mpnn_reference_p90": 0.9,
                "seq_length_delta": -10,
                "expected_seq_length": 100,
            },
        ]
    )

    scores = stage3._sequence_composite_scores(frame)
    assert scores.iloc[0] == scores.iloc[1]
    assert scores.iloc[1] > scores.iloc[2]

    penalties = scores.iloc[0] - scores
    assert penalties.iloc[0] == 0.0
    assert penalties.iloc[1] == 0.0
    assert penalties.iloc[2] > 0.0
