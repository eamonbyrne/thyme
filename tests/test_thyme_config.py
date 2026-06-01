from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "pipelines"
    / "thyme"
    / "src"
    / "thyme"
    / "config.py"
)


def load_config_module():
    """Dynamically load the thyme config module."""
    spec = importlib.util.spec_from_file_location("thyme_config", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def minimal_config_dict():
    return {
        "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
        "proteome": {"graph": {}},
    }


def test_thyme_config_from_dict_accepts_defaults():
    """Test that ThymeConfig can be created from a dict with minimal fields, and that defaults are applied."""
    mod = load_config_module()
    cfg = mod.ThymeConfig.from_dict(minimal_config_dict())
    assert cfg.target_protein.structuredb_id == "1ABC"
    assert cfg.target_protein.ligandmpnn.structuredb_id == "1ABC"
    assert cfg.proteome.graph.primary_k == 9
    assert cfg.decoder.top_k_ann == 100
    assert cfg.proteome.source == "dummy"
    assert cfg.proteome.dummy_seed == 0
    assert cfg.target_protein.activity.combine_alpha == 0.5
    assert cfg.target_protein.ligandmpnn.reference_length_mode == "uniprot"
    assert cfg.output.run_label is None


def test_thyme_legacy_fixed_residues_mapped():
    """Test that legacy ligandmpnn.fixed_residues are mapped to activity_matrix.fixed_residues with a warning."""
    mod = load_config_module()
    data = {"ligandmpnn": {"structuredb_id": "1ABC", "fixed_residues": ["A23", "B45"]}}
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.target_protein.activity.fixed_residues == ["A23", "B45"]


def test_thyme_requires_proteome_fasta_path_for_fasta_source():
    """Test that a ValueError is raised if proteome.source is fasta but proteome_fasta_path is missing."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["proteome"] = {"source": "fasta"}
    try:
        mod.ThymeConfig.from_dict(data)
    except ValueError as exc:
        assert "proteome_fasta_path" in str(exc)
    else:
        raise AssertionError("Expected ValueError when proteome_fasta_path is missing")


def test_thyme_requires_genome2proteome_for_genome_source():
    """Test that a ValueError is raised if proteome.source is genome but genome2proteome is missing."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["proteome"] = {"source": "genome"}
    try:
        mod.ThymeConfig.from_dict(data)
    except ValueError as exc:
        assert "genome2proteome" in str(exc)
    else:
        raise AssertionError("Expected ValueError when genome2proteome is missing")


def test_thyme_legacy_proteome_type_premade_maps_to_fasta():
    """Test that legacy proteome_type pre-made maps to proteome.source=fasta."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["proteome_type"] = "pre-made"
    data["proteome_filepath"] = "data/proteomes/example.fa"
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.proteome_dummy is False
    assert cfg.proteome_filepath == "data/proteomes/example.fa"


def test_thyme_immunogenicity_config_normalizes_lists():
    """Immunogenicity config should accept comma-delimited list fields and normalize values."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["metrics"] = {
        "immunogenicity": {
            "enabled": True,
            "mode": "both",
            "alleles_i": "HLA-A02:01,HLA-B07:02",
            "lengths_i": "8,9,10",
        }
    }
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.metrics.immunogenicity.enabled is True
    assert cfg.metrics.immunogenicity.alleles_i == ["HLA-A02:01", "HLA-B07:02"]
    assert cfg.metrics.immunogenicity.lengths_i == [8, 9, 10]
    assert cfg.proteome.source == "dummy"


def test_thyme_flat_structure_model_is_not_overridden_by_defaults():
    """Legacy flat metrics.structure_model should remain active when no nested override is provided."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["metrics"] = {"structure_model": "boltz2"}
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.metrics.structure_model == "boltz2"
    assert cfg.metrics.structure.model == "boltz2"


def test_thyme_nested_structure_model_overrides_flat_value():
    """Nested metrics.structure.model should take precedence when explicitly provided."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["metrics"] = {
        "structure_model": "protenix",
        "structure": {"model": "boltz2"},
    }
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.metrics.structure_model == "boltz2"
    assert cfg.metrics.structure.model == "boltz2"


def test_thyme_nested_structure_enabled_maps_to_legacy_flag():
    mod = load_config_module()
    data = minimal_config_dict()
    data["metrics"] = {"structure": {"enabled": True, "compute_tm_score": True, "reference_chain_id": "A"}}
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.metrics.structure.enabled is True
    assert cfg.metrics.compute_structure_rmsd is True
    assert cfg.metrics.compute_structure_tm_score is True
    assert cfg.metrics.structure_reference_chain_id == "A"


def test_thyme_structure_selection_config_normalizes_values():
    mod = load_config_module()
    data = minimal_config_dict()
    data["metrics"] = {
        "structure": {
            "enabled": True,
                "selection": {
                    "enabled": True,
                    "decoded_top_n": "2",
                    "decoded_middle_n": 1,
                "decoded_bottom_n": 0,
                "include_controls": "mpnn_reference,wildtype",
            },
        }
    }
    cfg = mod.ThymeConfig.from_dict(data)
    selection = cfg.metrics.structure.selection
    assert selection.enabled is True
    assert selection.decoded_top_n == 2
    assert selection.decoded_middle_n == 1
    assert selection.decoded_bottom_n == 0
    assert selection.include_controls == ["mpnn_reference", "wildtype"]


def test_thyme_legacy_proteome_dummy_false_maps_to_fasta():
    """Test that legacy proteome_dummy=false maps to proteome.source=fasta."""
    mod = load_config_module()
    data = minimal_config_dict()
    data["proteome_dummy"] = False
    data["proteome_filepath"] = "data/proteomes/example.fa"
    cfg = mod.ThymeConfig.from_dict(data)
    assert cfg.proteome.source == "fasta"
    assert cfg.proteome.proteome_fasta_path == "data/proteomes/example.fa"


def test_thyme_legacy_top_level_sections_map_to_stage_layout():
    mod = load_config_module()
    cfg = mod.ThymeConfig.from_dict(
        {
            "ligandmpnn": {"pdb_id": "1ABC", "temperature": 0.2},
            "activity_matrix": {"combine_alpha": 0.7},
            "graphfilter": {
                "primary_k": 8,
                "other_ks": [9],
                "penalty": 0.4,
                "lambda_edge": 0.3,
                "count_clip": 12,
                "num_final_seqs": 7,
                "beam_width": 20,
                "top_k_ann": 50,
            },
        }
    )
    assert cfg.target_protein.structuredb_id == "1ABC"
    assert cfg.target_protein.ligandmpnn.temperature == 0.2
    assert cfg.target_protein.activity.combine_alpha == 0.7
    assert cfg.proteome.graph.primary_k == 8
    assert cfg.proteome.graph.other_k_bonus == 0.4
    assert cfg.proteome.graph.lambda_edge == 0.3
    assert cfg.proteome.graph.count_clip == 12
    assert cfg.proteome.graph.graph_penalty == 0.4
    assert cfg.proteome.graph.graph_lambda_edge == 0.3
    assert cfg.decoder.num_final_seqs_per_start_node == 7
    assert cfg.decoder.num_final_seqs == 7
    assert cfg.decoder.beam_width == 20
    assert cfg.decoder.top_k_ann == 50


def test_thyme_accepts_canonical_graph_and_decoder_names():
    mod = load_config_module()
    cfg = mod.ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {
                "graph": {
                    "other_k_bonus": 0.25,
                    "lambda_edge": 0.15,
                    "count_clip": 9,
                }
            },
            "decoder": {"num_final_seqs_per_start_node": 11},
        }
    )
    assert cfg.proteome.graph.other_k_bonus == 0.25
    assert cfg.proteome.graph.lambda_edge == 0.15
    assert cfg.proteome.graph.count_clip == 9
    assert cfg.decoder.num_final_seqs_per_start_node == 11


def test_thyme_rejects_invalid_count_clip():
    mod = load_config_module()
    data = minimal_config_dict()
    data["proteome"]["graph"]["count_clip"] = 0
    try:
        mod.ThymeConfig.from_dict(data)
    except ValueError as exc:
        assert "count_clip" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-positive count_clip")


def test_thyme_accepts_funnel_decoder_config():
    mod = load_config_module()
    cfg = mod.ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {"graph": {}},
            "decoder": {
                "funnel": {
                    "enabled": True,
                    "explore": {
                        "num_start_nodes": 50,
                        "num_final_seqs_per_start_node": 1,
                        "beam_width": 6,
                        "top_k_ann": 75,
                        "ranking_metric": "needle_score_norm_vs_wildtype",
                    },
                    "refine": {
                        "top_start_nodes": 8,
                        "num_final_seqs_per_start_node": 12,
                        "beam_width": 20,
                    },
                    "final_selection": {
                        "top_sequences": 4,
                        "ranking_metric": "sequence_composite_v1",
                        "dedupe_sequences": True,
                    },
                }
            },
        }
    )
    assert cfg.decoder.funnel is not None
    assert cfg.decoder.funnel.enabled is True
    assert cfg.decoder.funnel.explore.num_start_nodes == 50
    assert cfg.decoder.funnel.explore.num_final_seqs_per_start_node == 1
    assert cfg.decoder.funnel.explore.ranking_metric == "needle_score_norm_vs_wildtype"
    assert cfg.decoder.funnel.refine.top_start_nodes == 8
    assert cfg.decoder.funnel.refine.num_final_seqs_per_start_node == 12
    assert cfg.decoder.funnel.final_selection.top_sequences == 4


def test_thyme_accepts_legacy_funnel_num_final_seqs_alias():
    mod = load_config_module()
    cfg = mod.ThymeConfig.from_dict(
        {
            "target_protein": {"structuredb_id": "1ABC", "ligandmpnn": {}},
            "proteome": {"graph": {}},
            "decoder": {
                "funnel": {
                    "enabled": True,
                    "explore": {"num_final_seqs": 2},
                    "refine": {"num_final_seqs": 7},
                }
            },
        }
    )
    assert cfg.decoder.funnel is not None
    assert cfg.decoder.funnel.explore.num_final_seqs_per_start_node == 2
    assert cfg.decoder.funnel.refine.num_final_seqs_per_start_node == 7
