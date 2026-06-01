from pathlib import Path

import numpy as np

from pipelines.thyme.src.thyme.utils.save_decoded_outputs import (
    _build_prediction_id,
    save_decoded_sequences,
)


def test_save_decoded_sequences_uses_hashed_prediction_ids(tmp_path: Path):
    output_dir = tmp_path / "results"
    ligandmpnn_fasta = tmp_path / "3hg5_genp.fasta"
    ligandmpnn_npz = tmp_path / "3hg5_genp.npz"
    ligandmpnn_fasta.write_text(">wildtype\nACD\n>reference\nAAA\n", encoding="utf-8")
    probs = np.full((3, 20), 0.001, dtype=float)
    probs[0, 0] = 0.981  # A
    probs[1, 1] = 0.981  # C
    probs[2, 2] = 0.981  # D
    np.savez(ligandmpnn_npz, log_probs=np.log(probs))

    csv_path, fasta_path = save_decoded_sequences(
        all_results=[(1, [("ACD", 1.0, "start", 0)])],
        ligandmpnn_outputs=[(ligandmpnn_fasta, ligandmpnn_npz)],
        output_dir=output_dir,
    )

    assert csv_path.name == "decoded_sequences_raw.csv"

    fasta_lines = fasta_path.read_text(encoding="utf-8").splitlines()
    assert fasta_lines[0] == f">{_build_prediction_id('ACD', sequence_title='3hg5_genp_wildtype')}"
    assert fasta_lines[1] == "ACD"
    assert fasta_lines[2] == f">{_build_prediction_id('AAA', sequence_title='3hg5_genp_mpnn_reference')}"
    assert fasta_lines[3] == "AAA"
    assert fasta_lines[4] == f">{_build_prediction_id('ACD', sequence_title='3hg5_genp_mpnn_argmax')}"
    assert fasta_lines[5] == "ACD"
    assert fasta_lines[6] == f">{_build_prediction_id('ACD', sequence_title='3hg5_genp_001')}"
    assert fasta_lines[7] == "ACD"


def test_save_decoded_sequences_supports_custom_filenames(tmp_path: Path):
    output_dir = tmp_path / "results"
    ligandmpnn_fasta = tmp_path / "seed.fasta"
    ligandmpnn_npz = tmp_path / "seed.npz"
    ligandmpnn_fasta.write_text(">wildtype\nACD\n>reference\nAAA\n", encoding="utf-8")
    np.savez(ligandmpnn_npz, log_probs=np.zeros((3, 20), dtype=float))

    csv_path, fasta_path = save_decoded_sequences(
        all_results=[(1, [("ACD", 1.0, "start", 0)])],
        ligandmpnn_outputs=[(ligandmpnn_fasta, ligandmpnn_npz)],
        output_dir=output_dir,
        raw_csv_name="explore_decoded_sequences_raw.csv",
        fasta_name="explore_decoded_sequences.fasta",
    )

    assert csv_path.name == "explore_decoded_sequences_raw.csv"
    assert fasta_path.name == "explore_decoded_sequences.fasta"
