import json
import subprocess
from pathlib import Path
import sys
import types

import numpy as np
import pytest

if "hnswlib" not in sys.modules:
    sys.modules["hnswlib"] = types.SimpleNamespace(Index=object)
if "plotly" not in sys.modules:
    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")
    plotly_module.graph_objects = graph_objects_module
    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module

from pipelines.thyme.src.thyme.utils import metrics
from pipelines.thyme.src.thyme.utils import boltz


def _write_ca_only_pdb(path: Path, coords, bfactor: float = 20.0) -> None:
    """Write a minimal PDB file containing only CA atoms for the given coordinates."""
    lines = []
    for i, (x, y, z) in enumerate(coords, 1):
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           C"
        )
    lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_multichain_ca_pdb(path: Path, chains) -> None:
    """Write a minimal multi-chain CA-only PDB with explicit residue names."""
    aa3 = {"A": "ALA", "C": "CYS", "D": "ASP", "G": "GLY"}
    lines = []
    atom_serial = 1
    for chain_id, residues in chains:
        for resseq, (aa, (x, y, z)) in enumerate(residues, 1):
            lines.append(
                f"ATOM  {atom_serial:5d}  CA  {aa3[aa]:>3} {chain_id}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
            )
            atom_serial += 1
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_format_query_name():
    """Test formatting of stable prediction query names."""
    assert metrics._format_query_name(ligandmpnn_run=1, seq_index=2, fallback="fallback") == "1_2" # if both provided, format as "1_2"
    assert metrics._format_query_name(None, 2, "fallback") == "fallback" # if ligandmpnn_run is None, use fallback
    assert metrics._format_query_name(1, None, "fallback") == "fallback" # if seq_index is None, use fallback


def test_needle_like_alignment_summary_rewards_conservative_substitutions():
    """Needle-like similarity should exceed strict identity for conservative replacements."""
    summary = metrics.needle_like_alignment_summary("ACD", "ACE")

    assert summary["identity"] == pytest.approx(2 / 3)
    assert summary["similarity"] == pytest.approx(1.0)
    assert summary["gap_fraction"] == pytest.approx(0.0)
    assert summary["normalized_score"] < 1.0


def test_needle_like_alignment_summary_normalizes_unsupported_residues_to_x():
    """Unsupported residues should not crash metric computation."""
    summary = metrics.needle_like_alignment_summary("ACU", "ACD")

    assert summary["identity"] == pytest.approx(2 / 3)
    assert summary["gap_fraction"] == pytest.approx(0.0)
    assert np.isfinite(summary["score"])
    assert np.isfinite(summary["normalized_score"])


def test_compute_ca_rmsd_zero(tmp_path: Path):
    """Test that RMSD computation returns zero for identical structures."""
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    ref = tmp_path / "ref.pdb"
    pred = tmp_path / "pred.pdb"
    _write_ca_only_pdb(ref, coords)
    _write_ca_only_pdb(pred, coords)

    rmsd = metrics._compute_ca_rmsd(pred, ref)
    assert rmsd == pytest.approx(0.0) # if structures are identical, RMSD should be approximately 0.0


def test_compute_ca_rmsd_auto_selects_matching_chain(tmp_path: Path):
    """Pick the best-matching chain pair before superposition rather than using raw atom order."""
    ref = tmp_path / "ref_multichain.pdb"
    pred = tmp_path / "pred_single_chain.pdb"

    _write_multichain_ca_pdb(
        ref,
        [
            ("B", [("G", (10.0, 0.0, 0.0)), ("G", (11.0, 0.0, 0.0)), ("G", (12.0, 0.0, 0.0))]),
            ("A", [("A", (0.0, 0.0, 0.0)), ("C", (1.0, 0.0, 0.0)), ("D", (2.0, 0.0, 0.0))]),
        ],
    )
    _write_multichain_ca_pdb(
        pred,
        [("A", [("A", (0.0, 0.0, 0.0)), ("C", (1.0, 0.0, 0.0)), ("D", (2.0, 0.0, 0.0))])],
    )

    rmsd = metrics._compute_ca_rmsd(pred, ref, target_sequence="ACD")
    assert rmsd == pytest.approx(0.0)


def test_structure_metrics_reports_tm_score(monkeypatch, tmp_path: Path):
    """Expose TM-align output alongside RMSD when the binary is available."""
    decoded_seq = "AC"
    ref_path = tmp_path / "ref.pdb"
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    _write_ca_only_pdb(ref_path, coords)

    def fake_predict_with_protenix(**kwargs):
        job_dir = kwargs["cache_root"] / "protenix_runs" / kwargs["protein_id"] / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        pred_path = job_dir / f"{kwargs['protein_id']}.pdb"
        _write_ca_only_pdb(pred_path, coords, bfactor=87.5)
        return pred_path

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=(
                "TM-score= 0.45678 (if normalized by length of Chain_1, i.e., Query)\n"
                "TM-score= 0.56789 (if normalized by length of Chain_2, i.e., Reference)\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(metrics, "_predict_with_protenix", fake_predict_with_protenix)
    monkeypatch.setattr(metrics, "_resolve_tmalign_binary", lambda _binary: "/usr/local/bin/TM-align")
    monkeypatch.setattr(metrics.subprocess, "run", fake_run)
    monkeypatch.setattr(
        metrics,
        "_extract_backend_confidence_metrics",
        lambda **_kwargs: {
            "structure_pae_mean": 1.2,
            "structure_pae_local": 0.8,
            "structure_ptm": 0.91,
        },
    )

    result = metrics.structure_metrics(
        decoded_seq=decoded_seq,
        input_structure_path=str(ref_path),
        model="protenix",
        cache_dir=tmp_path,
        use_msa_server=False,
        timeout=10,
        compute_tm_score=True,
    )
    assert result["structure_rmsd"] == pytest.approx(0.0)
    assert result["structure_pLDDT"] == pytest.approx(87.5)
    assert result["structure_pae_mean"] == pytest.approx(1.2)
    assert result["structure_pae_local"] == pytest.approx(0.8)
    assert result["structure_ptm"] == pytest.approx(0.91)
    assert result["structure_tm_score"] == pytest.approx(0.56789)
    assert result["structure_radius_of_gyration"] == pytest.approx(0.5)
    assert result["structure_confidence_weighted_rmsd"] == pytest.approx(0.0)


def test_structure_metrics_cache_is_backend_specific(monkeypatch, tmp_path: Path):
    """Reuse cached predictions only within the same backend."""
    decoded_seq = "AC"
    ref_path = tmp_path / "ref.pdb"
    _write_ca_only_pdb(ref_path, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])

    calls = {"protenix": 0, "boltz2": 0}

    def fake_predict_with_protenix(**kwargs):
        calls["protenix"] += 1
        job_dir = kwargs["cache_root"] / "protenix_runs" / kwargs["protein_id"] / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        pred_path = job_dir / f"{kwargs['protein_id']}.cif"
        pred_path.write_text("protenix", encoding="utf-8")
        return pred_path

    def fake_predict_with_boltz(**kwargs):
        calls["boltz2"] += 1
        job_dir = kwargs["cache_root"] / "boltz_runs" / kwargs["protein_id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        pred_path = job_dir / f"{kwargs['protein_id']}.cif"
        pred_path.write_text("boltz2", encoding="utf-8")
        return pred_path

    def fake_compute_structure_comparison_metrics(**kwargs):
        result = metrics._empty_structure_metrics()
        result["structure_rmsd"] = 0.0
        result["structure_pLDDT"] = 1.0
        return result

    monkeypatch.setattr(metrics, "_predict_with_protenix", fake_predict_with_protenix)
    monkeypatch.setattr(metrics, "_predict_with_boltz", fake_predict_with_boltz)
    monkeypatch.setattr(metrics, "_compute_structure_comparison_metrics", fake_compute_structure_comparison_metrics)

    first = metrics.structure_metrics(
        decoded_seq=decoded_seq,
        input_structure_path=str(ref_path),
        model="protenix",
        cache_dir=tmp_path,
        use_msa_server=False,
        timeout=10,
        sequence_title="shared_sequence",
    )
    second = metrics.structure_metrics(
        decoded_seq=decoded_seq,
        input_structure_path=str(ref_path),
        model="boltz2",
        cache_dir=tmp_path,
        use_msa_server=False,
        timeout=10,
        sequence_title="shared_sequence",
    )
    third = metrics.structure_metrics(
        decoded_seq=decoded_seq,
        input_structure_path=str(ref_path),
        model="protenix",
        cache_dir=tmp_path,
        use_msa_server=False,
        timeout=10,
        sequence_title="shared_sequence",
    )

    assert first["structure_rmsd"] == pytest.approx(0.0)
    assert second["structure_rmsd"] == pytest.approx(0.0)
    assert third["structure_rmsd"] == pytest.approx(0.0)
    assert calls == {"protenix": 1, "boltz2": 1}
    assert (tmp_path / "protenix_shared_sequence_b1fb3bec.cif").exists()
    assert (tmp_path / "boltz2_shared_sequence_b1fb3bec.cif").exists()


def test_resolve_tmalign_binary_accepts_tmalign_alias(tmp_path: Path, monkeypatch):
    """Resolve Zhang Lab's default binary name when config still says TM-align."""
    tmalign_path = tmp_path / "TMalign"
    tmalign_path.write_text("#!/bin/sh\n", encoding="utf-8")
    tmalign_path.chmod(0o755)

    original_cwd = Path.cwd()
    monkeypatch.chdir(tmp_path)
    try:
        resolved = metrics._resolve_tmalign_binary("TM-align")
    finally:
        monkeypatch.chdir(original_cwd)

    assert resolved == str(tmalign_path)


def test_resolve_tmalign_binary_accepts_explicit_path_alias(tmp_path: Path):
    """Resolve a sibling TMalign binary when an explicit TM-align path is configured."""
    tool_dir = tmp_path / "bin"
    tool_dir.mkdir()
    tmalign_path = tool_dir / "TMalign"
    tmalign_path.write_text("#!/bin/sh\n", encoding="utf-8")
    tmalign_path.chmod(0o755)

    resolved = metrics._resolve_tmalign_binary(str(tool_dir / "TM-align"))
    assert resolved == str(tmalign_path)


def test_locate_protenix_cif_prefers_highest_plddt(tmp_path: Path):
    """Select the Protenix sample whose summary JSON reports the highest pLDDT."""
    output_root = tmp_path / "output"
    predictions_dir = output_root / "decoded_foo" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    low_cif = predictions_dir / "decoded_foo_sample_0.cif"
    high_cif = predictions_dir / "decoded_foo_sample_1.cif"
    low_cif.write_text("data_low", encoding="utf-8")
    high_cif.write_text("data_high", encoding="utf-8")

    (predictions_dir / "decoded_foo_summary_confidence_sample_0.json").write_text(
        json.dumps({"plddt": 75.8554}),
        encoding="utf-8",
    )
    (predictions_dir / "decoded_foo_summary_confidence_sample_1.json").write_text(
        json.dumps({"plddt": 91.25}),
        encoding="utf-8",
    )

    chosen = metrics._locate_protenix_cif(output_root, "decoded_foo")
    assert chosen == high_cif


def test_extract_backend_confidence_metrics_prefers_selected_protenix_sample(tmp_path: Path):
    """Use the confidence JSON that matches the chosen Protenix sample, not the first summary in the run."""
    protein_id = "decoded_foo"
    output_root = tmp_path / "protenix_runs" / protein_id / "output"
    predictions_dir = output_root / protein_id / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    low_cif = predictions_dir / f"{protein_id}_sample_0.cif"
    high_cif = predictions_dir / f"{protein_id}_sample_1.cif"
    low_cif.write_text("data_low", encoding="utf-8")
    high_cif.write_text("data_high", encoding="utf-8")

    (predictions_dir / f"{protein_id}_summary_confidence_sample_0.json").write_text(
        json.dumps({"plddt": 70.0, "ptm": 0.150041028857231}),
        encoding="utf-8",
    )
    (predictions_dir / f"{protein_id}_summary_confidence_sample_1.json").write_text(
        json.dumps({"plddt": 92.0, "ptm": 0.873}),
        encoding="utf-8",
    )

    cached_prediction = tmp_path / f"{protein_id}.cif"
    cached_prediction.write_text("cached", encoding="utf-8")

    result = metrics._extract_backend_confidence_metrics(
        cache_root=tmp_path,
        protein_id=protein_id,
        predicted_path=cached_prediction,
        model_key="protenix",
        local_indices=[],
    )

    assert result["structure_ptm"] == pytest.approx(0.873)


def test_extract_backend_confidence_metrics_prefers_boltz_model_confidence_sidecar(tmp_path: Path):
    """Use the exact Boltz confidence and PAE sidecars for the chosen model."""
    protein_id = "3hg5_genp_002_077f28ff"
    predictions_dir = (
        tmp_path
        / "boltz_runs"
        / protein_id
        / f"boltz_results_{protein_id}"
        / "predictions"
        / protein_id
    )
    predictions_dir.mkdir(parents=True, exist_ok=True)

    structure_path = predictions_dir / f"{protein_id}_model_0.cif"
    structure_path.write_text("data", encoding="utf-8")
    (predictions_dir / f"confidence_{protein_id}_model_0.json").write_text(
        json.dumps({"ptm": 0.642}),
        encoding="utf-8",
    )
    (predictions_dir / f"confidence_{protein_id}_model_1.json").write_text(
        json.dumps({"ptm": 0.150041028857231}),
        encoding="utf-8",
    )
    np.savez(
        predictions_dir / f"pae_{protein_id}_model_0.npz",
        pae=np.asarray(
            [
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 3.0],
                [2.0, 3.0, 0.0],
            ],
            dtype=float,
        ),
    )

    cached_prediction = tmp_path / f"{protein_id}.cif"
    cached_prediction.write_text("cached", encoding="utf-8")

    result = metrics._extract_backend_confidence_metrics(
        cache_root=tmp_path,
        protein_id=protein_id,
        predicted_path=cached_prediction,
        model_key="boltz2",
        local_indices=[0, 2],
    )

    assert result["structure_ptm"] == pytest.approx(0.642)
    assert result["structure_pae_mean"] == pytest.approx(12.0 / 9.0)
    assert result["structure_pae_local"] == pytest.approx(1.0)


def test_locate_boltz_pdb_finds_prediction_under_boltz_results_dir(tmp_path: Path):
    """Locate Boltz outputs under boltz_results_<protein_id>/predictions."""
    protein_id = "decoded_foo"
    job_dir = tmp_path / "boltz_runs" / protein_id
    predictions_dir = job_dir / f"boltz_results_{protein_id}" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    pred_path = predictions_dir / "model_0.cif"
    pred_path.write_text("data_pred", encoding="utf-8")

    chosen = boltz._locate_boltz_pdb(job_dir, None, protein_id, tmp_path)
    assert chosen == pred_path


def test_summarize_binding_rows():
    """Summarizes strong/weak binders and best rank from generic prediction rows."""
    rows = [
        {"peptide": "SIINFEKL", "ic50": 20.0, "rank": 0.2},
        {"peptide": "NLVPMVATV", "ic50": 200.0, "rank": 1.2},
        {"peptide": "GILGFVFTL", "ic50": 900.0, "rank": 3.5},
    ]
    summary = metrics._summarize_binding_rows(
        rows,
        strong_ic50_threshold=50.0,
        weak_ic50_threshold=500.0,
    )
    assert summary["strong_binders"] == pytest.approx(1.0)
    assert summary["weak_binders"] == pytest.approx(1.0)
    assert summary["best_rank"] == pytest.approx(0.2)
    assert summary["total_epitopes"] == pytest.approx(3.0)


def test_compute_immunogenicity_metrics_uses_cache(monkeypatch, tmp_path: Path):
    """Runs immunogenicity scoring twice and verifies cached second run avoids re-execution."""
    calls = []

    def fake_run_mhcnuggets_for_allele(**_kwargs):
        calls.append(_kwargs)
        return [{"peptide": "SIINFEKL", "ic50": 20.0, "rank": 0.2, "allele": _kwargs["allele"]}]

    monkeypatch.setattr(metrics, "_run_mhcnuggets_for_allele", fake_run_mhcnuggets_for_allele)

    first = metrics.compute_immunogenicity_metrics(
        sequences=["AAAAAAAK", "BBBBBBBK"],
        mode="mhc-i",
        alleles_i=["HLA-A02:01"],
        lengths_i=[8],
        cache_dir=str(tmp_path),
        strong_ic50_threshold=50.0,
        weak_ic50_threshold=500.0,
    )
    second = metrics.compute_immunogenicity_metrics(
        sequences=["AAAAAAAK", "BBBBBBBK"],
        mode="mhc-i",
        alleles_i=["HLA-A02:01"],
        lengths_i=[8],
        cache_dir=str(tmp_path),
        strong_ic50_threshold=50.0,
        weak_ic50_threshold=500.0,
    )

    assert len(calls) == 2
    assert not first.empty
    assert not second.empty
    assert "immunogenicity_burden_score" in first.columns


def test_compute_metrics_reports_reference_argmax_and_sequence_scores(tmp_path: Path):
    fasta_path = tmp_path / "ligandmpnn.fasta"
    fasta_path.write_text(">wildtype\nACD\n>reference\nAAA\n", encoding="utf-8")
    output_dir = tmp_path / "results"
    output_dir.mkdir()
    decoded_name = metrics._build_prediction_id("ACE", sequence_title="ligandmpnn_001")
    (output_dir / "decoded_sequences.fasta").write_text(
        f">{decoded_name}\nACE\n",
        encoding="utf-8",
    )

    probs = np.full((3, 20), 0.001, dtype=float)
    probs[0, 0] = 0.981  # A
    probs[1, 1] = 0.981  # C
    probs[2, 2] = 0.981  # D
    npz_path = tmp_path / "ligandmpnn.npz"
    np.savez(npz_path, log_probs=np.log(probs))

    metrics_df = metrics.compute_metrics(
        all_results=[(1, [("ACE", 0.5, "start", 0)])],
        ligandmpnn_outputs=[(fasta_path, npz_path)],
        output_dir=output_dir,
    )

    assert metrics_df["sequence_label"].tolist() == [
        "wildtype",
        "mpnn_reference",
        "mpnn_argmax",
        "decoded",
    ]

    argmax_row = metrics_df.loc[metrics_df["sequence_label"] == "mpnn_argmax"].iloc[0]
    assert argmax_row["sequence"] == "ACD"
    assert argmax_row["sequence_name"] == metrics._build_prediction_id(
        "ACD",
        sequence_title="ligandmpnn_mpnn_argmax",
    )
    assert argmax_row["sequence_recovery_vs_mpnn_argmax"] == pytest.approx(1.0)
    assert argmax_row["sequence_recovery_vs_mpnn_reference"] == pytest.approx(1 / 3)
    assert argmax_row["highconf_recovery_vs_mpnn_reference_p90"] == pytest.approx(1 / 3)

    reference_row = metrics_df.loc[metrics_df["sequence_label"] == "mpnn_reference"].iloc[0]
    assert reference_row["sequence_name"] == metrics._build_prediction_id(
        "AAA",
        sequence_title="ligandmpnn_mpnn_reference",
    )

    decoded_row = metrics_df.loc[metrics_df["sequence_label"] == "decoded"].iloc[0]
    assert decoded_row["sequence_name"] == decoded_name
    assert decoded_row["start_node"] == "start"
    assert decoded_row["start_pos"] == 0
    assert decoded_row["sequence_recovery_vs_wildtype"] == pytest.approx(2 / 3)
    assert decoded_row["needle_identity_vs_wildtype"] == pytest.approx(2 / 3)
    assert decoded_row["needle_similarity_vs_wildtype"] == pytest.approx(1.0)
    assert decoded_row["needle_gap_fraction_vs_wildtype"] == pytest.approx(0.0)
    assert 0.0 < decoded_row["needle_score_norm_vs_wildtype"] < 1.0
    assert decoded_row["sequence_recovery_vs_mpnn_reference"] == pytest.approx(1 / 3)
    assert decoded_row["sequence_recovery_vs_mpnn_argmax"] == pytest.approx(2 / 3)
    assert decoded_row["highconf_recovery_vs_mpnn_reference_p90"] == pytest.approx(1 / 3)
    assert decoded_row["mean_logprob"] == pytest.approx(
        (np.log(0.981) + np.log(0.981) + np.log(0.001)) / 3
    )
    assert decoded_row["perplexity"] == pytest.approx(np.exp(-decoded_row["mean_logprob"]))
    assert decoded_row["delta_mean_logprob_vs_mpnn_reference"] == pytest.approx(
        decoded_row["mean_logprob"]
        - metrics_df.loc[metrics_df["sequence_label"] == "mpnn_reference", "mean_logprob"].iloc[0]
    )
    assert decoded_row["delta_mean_logprob_vs_mpnn_argmax"] == pytest.approx(
        decoded_row["mean_logprob"] - argmax_row["mean_logprob"]
    )

    wildtype_row = metrics_df.loc[metrics_df["sequence_label"] == "wildtype"].iloc[0]
    assert wildtype_row["needle_identity_vs_wildtype"] == pytest.approx(1.0)
    assert wildtype_row["needle_similarity_vs_wildtype"] == pytest.approx(1.0)
    assert wildtype_row["needle_gap_fraction_vs_wildtype"] == pytest.approx(0.0)
    assert wildtype_row["needle_score_norm_vs_wildtype"] == pytest.approx(1.0)
