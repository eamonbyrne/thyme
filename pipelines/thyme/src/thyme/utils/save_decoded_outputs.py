from pathlib import Path
import logging
import hashlib
import re
import csv

import numpy as np
logger = logging.getLogger(__name__)


def _build_prediction_id(decoded_seq: str, sequence_title: str | None = None) -> str:
    """Build the same readable, stable identifier used for structure predictions."""
    seq_hash = hashlib.sha1(decoded_seq.encode("utf-8")).hexdigest()[:8]
    if not sequence_title:
        return f"decoded_{seq_hash}"
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", sequence_title).strip("._-")
    if not safe_title:
        return f"decoded_{seq_hash}"
    return f"{safe_title[:80]}_{seq_hash}"


def _read_fasta_records(path: Path) -> list[str]:
    records: list[str] = []
    current: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    records.append("".join(current))
                    current = []
                continue
            current.append(line)
    if current:
        records.append("".join(current))
    return records


def _mpnn_argmax_sequence(log_probs: np.ndarray) -> str:
    if log_probs.ndim == 3 and log_probs.shape[0] == 1:
        log_probs = log_probs.squeeze(0)
    if log_probs.ndim != 2:
        raise ValueError(f"Expected 2D log_probs array, got shape {log_probs.shape}")
    alphabet = "ACDEFGHIKLMNPQRSTVWY" if log_probs.shape[1] == 20 else "ACDEFGHIKLMNPQRSTVWYX"
    return "".join(alphabet[int(np.argmax(log_probs[i]))] for i in range(log_probs.shape[0]))


def _normalize_decoded_result(entry):
    if isinstance(entry, dict):
        return (
            entry.get("sequence", ""),
            entry.get("score"),
            entry.get("start_node"),
            entry.get("start_pos"),
            entry.get("metadata", {}) if isinstance(entry.get("metadata"), dict) else {},
        )
    if isinstance(entry, (tuple, list)):
        seq = entry[0] if len(entry) > 0 else ""
        score = entry[1] if len(entry) > 1 else None
        start_node = entry[2] if len(entry) > 2 else None
        start_pos = entry[3] if len(entry) > 3 else None
        metadata = entry[4] if len(entry) > 4 and isinstance(entry[4], dict) else {}
        return seq, score, start_node, start_pos, metadata
    return entry, None, None, None, {}

def save_decoded_sequences(
    all_results,
    ligandmpnn_outputs,
    output_dir,
    *,
    raw_csv_name: str = "decoded_sequences_raw.csv",
    fasta_name: str = "decoded_sequences.fasta",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / raw_csv_name
    fasta_path = output_dir / fasta_name

    # Prepare CSV rows
    csv_rows = []
    # Prepare FASTA entries
    fasta_entries = []

    for idx, best_seqs in all_results:
        # Retrieve metadata from ligandmpnn_outputs if possible
        # Attempt to parse structuredb_id, seed, temp from ligandmpnn_outputs[idx-1] if available
        # ligandmpnn_outputs elements are tuples (fasta_path, npz_path)
        # We only have paths, so try to extract from fasta filename or npz filename
        fasta_file = ligandmpnn_outputs[idx-1][0]
        fasta_basename = Path(fasta_file).stem  # without extension

        # Attempt to parse structuredb_id, seed, temp from fasta_basename if it contains them
        # Otherwise, just use fasta_basename as is
        # We'll use fasta_basename as the prefix for headers
        prefix = fasta_basename

        ligandmpnn_records = _read_fasta_records(Path(fasta_file))
        if len(ligandmpnn_records) >= 2:
            wildtype_seq, mpnn_reference_seq = ligandmpnn_records[0], ligandmpnn_records[1]
        elif len(ligandmpnn_records) == 1:
            wildtype_seq = mpnn_reference_seq = ligandmpnn_records[0]
        else:
            wildtype_seq = mpnn_reference_seq = None

        npz_path = Path(ligandmpnn_outputs[idx - 1][1])
        mpnn_argmax_seq = None
        if npz_path.exists():
            with np.load(npz_path) as payload:
                log_probs = payload["log_probs"]
            mpnn_argmax_seq = _mpnn_argmax_sequence(log_probs)

        for label, seq in (
            ("wildtype", wildtype_seq),
            ("mpnn_reference", mpnn_reference_seq),
            ("mpnn_argmax", mpnn_argmax_seq),
        ):
            if not seq:
                continue
            header = f">{_build_prediction_id(seq, sequence_title=f'{prefix}_{label}')}"
            fasta_entries.append((header, seq))

        for i, entry in enumerate(best_seqs, 1):
            seq, score, start_node, start_pos, metadata = _normalize_decoded_result(entry)
            sequence_name = _build_prediction_id(seq, sequence_title=f"{prefix}_{i:03d}")
            csv_rows.append({
                "idx": idx,
                "i": i,
                "sequence_name": sequence_name,
                "start_node": start_node,
                "start_pos": start_pos,
                "full_seq": seq,
                "score": score,
                "num_soft_edges": int(metadata.get("num_soft_edges", 0) or 0),
                "soft_edge_positions": ";".join(
                    str(pos) for pos in metadata.get("soft_edge_positions", [])
                ),
                "synthetic_primary_kmers": ";".join(
                    str(kmer) for kmer in metadata.get("synthetic_primary_kmers", [])
                ),
            })
            header = f">{sequence_name}"
            fasta_entries.append((header, seq))

    # Write CSV
    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = [
            "idx",
            "i",
            "sequence_name",
            "start_node",
            "start_pos",
            "score",
            "full_seq",
            "num_soft_edges",
            "soft_edge_positions",
            "synthetic_primary_kmers",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    # Write FASTA
    with open(fasta_path, "w") as fastafile:
        for header, seq in fasta_entries:
            fastafile.write(f"{header}\n")
            fastafile.write(f"{seq}\n")

    logger.info(f"Saved decoded sequences summary CSV to: {csv_path}")
    logger.info(f"Saved decoded sequences FASTA to: {fasta_path}")
    return csv_path, fasta_path
