import json
import csv
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select, Superimposer
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from common.paths import PROJECT_ROOT
from .boltz import _locate_boltz_pdb, _predict_with_boltz
from .fixed_residue_overrides import parse_fixed_residue_tokens
from .protenix import _load_protenix_plddt, _locate_protenix_cif, _predict_with_protenix

logger = logging.getLogger(__name__)


def _resolve_python_binary(value: str) -> str:
    """Resolve repo-relative interpreter paths to absolute paths."""
    if not value:
        return value
    if os.path.sep in value or (os.path.altsep and os.path.altsep in value):
        path = Path(value)
        if not path.is_absolute():
            # Use an absolute path without dereferencing symlinks so venv entrypoints
            # keep their environment semantics instead of collapsing to the base Python.
            return os.path.abspath(os.fspath(PROJECT_ROOT / path))
    return value


def _create_identity_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = 0.0
    aligner.extend_gap_score = 0.0
    return aligner


_IDENTITY_ALIGNER = _create_identity_aligner()
_BLOSUM62 = substitution_matrices.load("BLOSUM62")
_BLOSUM62_ALPHABET = frozenset(str(_BLOSUM62.alphabet))
_REPORTED_NEEDLE_NORMALIZATIONS: set[Tuple[str, ...]] = set()


def _create_structure_aligner() -> Align.PairwiseAligner:
    """Create a global aligner with mild penalties to stabilize residue mapping."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    return aligner


_STRUCTURE_ALIGNER = _create_structure_aligner()


def _create_needle_like_aligner() -> Align.PairwiseAligner:
    """Approximate EMBOSS needle defaults for protein sequences."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = _BLOSUM62
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    return aligner


_NEEDLE_ALIGNER = _create_needle_like_aligner()


@dataclass
class _StructureChain:
    """Protein chain metadata used for structure-to-structure correspondence."""

    model_id: Any
    chain_id: str
    residues: List[Any]
    sequence: str


@dataclass
class _AlignedResiduePair:
    """Aligned residue pair metadata after matching selected structure chains."""

    ref_index: int
    pred_index: int
    ref_residue: Any
    pred_residue: Any


_HYDROPHOBIC_AAS = frozenset({"A", "C", "F", "I", "L", "M", "V", "W", "Y"})


def _alignment_score(seq_a: str, seq_b: str) -> float:
    if not seq_a and not seq_b:
        return 0.0
    # Using PairwiseAligner.score avoids materializing astronomically many optimal paths
    # (which can overflow Biopython's internal counters when sequences are repetitive).
    return _IDENTITY_ALIGNER.score(seq_a, seq_b)


def _percent_identity_value(seq_a: str, seq_b: str) -> float:
    if not seq_a and not seq_b:
        return 0.0
    score = _alignment_score(seq_a, seq_b)
    denom = max(len(seq_a), len(seq_b), 1)
    return score / denom


def positional_identity(seq_a: str, seq_b: str) -> float:
    """Compute strict positional identity over the longer sequence length."""
    if not seq_a and not seq_b:
        return 0.0
    matches = sum(aa == bb for aa, bb in zip(seq_a, seq_b))
    return matches / max(len(seq_a), len(seq_b), 1)


def _structure_alignment_score(seq_a: str, seq_b: str) -> float:
    """Score sequence correspondence for structural residue mapping."""
    if not seq_a or not seq_b:
        return float("-inf")
    return float(_STRUCTURE_ALIGNER.score(seq_a, seq_b))


def _align_sequence_pair(seq_a: str, seq_b: str) -> Tuple[str, str, float]:
    """Return aligned sequences and score for a single best global alignment."""
    return _align_sequence_pair_with_aligner(seq_a, seq_b, _STRUCTURE_ALIGNER)


def _align_sequence_pair_with_aligner(
    seq_a: str,
    seq_b: str,
    aligner: Align.PairwiseAligner,
) -> Tuple[str, str, float]:
    """Return aligned sequences and score for a single best pairwise alignment."""
    if not seq_a and not seq_b:
        return "", "", 0.0
    if not seq_a:
        return "-" * len(seq_b), seq_b, float(aligner.score(seq_a, seq_b))
    if not seq_b:
        return seq_a, "-" * len(seq_a), float(aligner.score(seq_a, seq_b))

    alignments = aligner.align(seq_a, seq_b)
    try:
        alignment = next(iter(alignments))
    except StopIteration:
        return "", "", 0.0
    except OverflowError:
        # Biopython's Alignments truthiness/length path can overflow when there are
        # astronomically many equally optimal alignments for long repetitive proteins.
        # In that case, avoid enumerating paths and fall back to a gap-free surrogate
        # alignment so metric generation can proceed.
        logger.warning(
            "Pairwise alignment path count overflow for sequences of lengths %s and %s; "
            "falling back to positional surrogate alignment.",
            len(seq_a),
            len(seq_b),
        )
        score = float(aligner.score(seq_a, seq_b))
        if len(seq_a) < len(seq_b):
            aligned_a = seq_a + ("-" * (len(seq_b) - len(seq_a)))
            aligned_b = seq_b
        elif len(seq_b) < len(seq_a):
            aligned_a = seq_a
            aligned_b = seq_b + ("-" * (len(seq_a) - len(seq_b)))
        else:
            aligned_a = seq_a
            aligned_b = seq_b
        return aligned_a, aligned_b, score

    coordinates = getattr(alignment, "coordinates", None)
    if coordinates is None or len(coordinates) != 2 or coordinates.shape[1] == 0:
        return "", "", 0.0

    aligned_a: List[str] = []
    aligned_b: List[str] = []
    i, j = int(coordinates[0][0]), int(coordinates[1][0])
    for step in range(1, coordinates.shape[1]):
        next_i = int(coordinates[0][step])
        next_j = int(coordinates[1][step])
        while i < next_i and j < next_j:
            aligned_a.append(seq_a[i])
            aligned_b.append(seq_b[j])
            i += 1
            j += 1
        while i < next_i:
            aligned_a.append(seq_a[i])
            aligned_b.append("-")
            i += 1
        while j < next_j:
            aligned_a.append("-")
            aligned_b.append(seq_b[j])
            j += 1

    return "".join(aligned_a), "".join(aligned_b), float(alignment.score)


def _normalize_sequence_for_needle(seq: str) -> str:
    """Map unsupported substitution-matrix residues to X for robust scoring."""
    if not seq:
        return seq

    normalized_chars: List[str] = []
    unsupported: set[str] = set()
    for aa in seq.upper():
        if aa in _BLOSUM62_ALPHABET:
            normalized_chars.append(aa)
        else:
            normalized_chars.append("X")
            unsupported.add(aa)

    if unsupported:
        unsupported_key = tuple(sorted(unsupported))
        if unsupported_key not in _REPORTED_NEEDLE_NORMALIZATIONS:
            _REPORTED_NEEDLE_NORMALIZATIONS.add(unsupported_key)
            logger.warning(
                "Needle-like sequence metric encountered unsupported residues %s; treating them as 'X'.",
                ", ".join(unsupported_key),
            )
    return "".join(normalized_chars)


def needle_like_alignment_summary(seq_a: str, seq_b: str) -> Dict[str, float]:
    """Summarize a BLOSUM62 global alignment with affine gap penalties."""
    seq_a_norm = _normalize_sequence_for_needle(seq_a)
    seq_b_norm = _normalize_sequence_for_needle(seq_b)
    aligned_a, aligned_b, score = _align_sequence_pair_with_aligner(seq_a_norm, seq_b_norm, _NEEDLE_ALIGNER)
    alignment_length = max(len(aligned_a), 1)
    identical = 0
    similar = 0
    gaps = 0

    for aa, bb in zip(aligned_a, aligned_b):
        if aa == "-" or bb == "-":
            gaps += 1
            continue
        if aa == bb:
            identical += 1
            similar += 1
            continue
        try:
            if float(_BLOSUM62[aa, bb]) > 0.0:
                similar += 1
        except Exception:
            # Unknown residues should not count as conservative substitutions.
            continue

    self_score = float(_NEEDLE_ALIGNER.score(seq_b_norm, seq_b_norm)) if seq_b_norm else 0.0
    normalized_score = score / self_score if self_score else 0.0
    return {
        "score": float(score),
        "normalized_score": float(normalized_score),
        "identity": identical / alignment_length,
        "similarity": similar / alignment_length,
        "gap_fraction": gaps / alignment_length,
        "alignment_length": float(alignment_length),
    }


def probability_distance(
    sequence: str,
    optimal_seq: str,
    log_probs: np.ndarray,
) -> float:
    """Compute the summed probability ratio of `sequence` relative to the optimal sequence."""
    probs = np.exp(log_probs)
    alphabet = "ACDEFGHIKLMNPQRSTVWYX"
    aa_to_idx = {aa: i for i, aa in enumerate(alphabet)}

    def seq_total_prob(seq: str) -> float:
        indices = [aa_to_idx.get(aa, -1) for aa in seq]
        total = 0.0
        for i, idx in enumerate(indices):
            if idx == -1 or i >= probs.shape[0]:
                continue
            total += probs[i, idx]
        return total

    total_optimal = seq_total_prob(optimal_seq)
    total_sequence = seq_total_prob(sequence)
    return total_sequence / total_optimal if total_optimal > 0 else 0.0


def _log_prob_alphabet(log_probs: np.ndarray) -> str:
    if log_probs.ndim != 2:
        raise ValueError(f"Expected 2D log_probs array, got shape {log_probs.shape}")
    if log_probs.shape[1] == 20:
        return "ACDEFGHIKLMNPQRSTVWY"
    if log_probs.shape[1] == 21:
        return "ACDEFGHIKLMNPQRSTVWYX"
    raise ValueError(f"Unsupported amino-acid dimension in log_probs: {log_probs.shape[1]}")


def sequence_mean_logprob(sequence: str, log_probs: np.ndarray) -> float:
    """Average per-position log probability of a sequence under the provided logits."""
    if not sequence or log_probs.ndim != 2:
        return float("nan")

    alphabet = _log_prob_alphabet(log_probs)
    aa_to_idx = {aa: i for i, aa in enumerate(alphabet)}
    overlap = min(len(sequence), log_probs.shape[0])
    if overlap <= 0:
        return float("nan")

    selected: List[float] = []
    for i in range(overlap):
        aa_idx = aa_to_idx.get(sequence[i])
        if aa_idx is None:
            continue
        selected.append(float(log_probs[i, aa_idx]))
    if not selected:
        return float("nan")
    return float(np.mean(selected))


def sequence_perplexity(sequence: str, log_probs: np.ndarray) -> float:
    """Perplexity induced by the average per-position log probability."""
    mean_logprob = sequence_mean_logprob(sequence, log_probs)
    if np.isnan(mean_logprob):
        return float("nan")
    return float(np.exp(-mean_logprob))


def sequence_shannon_entropy_normalized(
    sequence: str,
    *,
    alphabet: str = "ACDEFGHIKLMNPQRSTVWYX",
) -> float:
    """Normalized Shannon entropy over amino-acid composition."""
    if not sequence:
        return float("nan")
    sequence = sequence.upper()
    length = len(sequence)
    if length <= 0:
        return float("nan")
    counts = pd.Series(list(sequence)).value_counts()
    probs = counts.to_numpy(dtype=float) / float(length)
    entropy = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0
    max_entropy = float(np.log(max(len(alphabet), 1)))
    if max_entropy <= 0.0:
        return 0.0
    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


def longest_homopolymer_run_length(sequence: str) -> float:
    """Length of the longest contiguous run of one residue."""
    if not sequence:
        return float("nan")
    longest = 1
    current = 1
    prev = sequence[0]
    for aa in sequence[1:]:
        if aa == prev:
            current += 1
            if current > longest:
                longest = current
        else:
            prev = aa
            current = 1
    return float(longest)


def longest_homopolymer_run_fraction(sequence: str) -> float:
    """Longest homopolymer run as a fraction of sequence length."""
    if not sequence:
        return float("nan")
    longest = longest_homopolymer_run_length(sequence)
    return float(longest / max(len(sequence), 1)) if pd.notna(longest) else float("nan")


def sequence_complexity_score(sequence: str) -> float:
    """Compact sequence-complexity score that penalizes long homopolymer runs."""
    if not sequence:
        return float("nan")
    entropy_norm = sequence_shannon_entropy_normalized(sequence)
    homopolymer_fraction = longest_homopolymer_run_fraction(sequence)
    if pd.isna(entropy_norm) or pd.isna(homopolymer_fraction):
        return float("nan")
    return float(np.clip(0.70 * entropy_norm + 0.30 * (1.0 - homopolymer_fraction), 0.0, 1.0))


def mpnn_argmax_sequence(log_probs: np.ndarray) -> str:
    """Build the per-position argmax sequence implied by LigandMPNN log-probabilities."""
    alphabet = _log_prob_alphabet(log_probs)
    return "".join(alphabet[int(np.argmax(log_probs[i]))] for i in range(log_probs.shape[0]))


def sequence_alignment(
    wildtype_seq: str,
    optimal_seq: str,
    decoded_seqs: List[str],
) -> Dict[str, Any]:
    """
    Align decoded sequences to wildtype and optimal using globalxx (identity) alignment.
    Compute alignment scores and percent identities.

    Args:
        wildtype_seq: Reference wildtype sequence.
        optimal_seq: Sequence with highest probability.
        decoded_seqs: List of decoded amino acid sequences.

    Returns:
        Dictionary with alignment scores and percent identities for each decoded sequence.
    """
    results = []
    for i, dec_seq in enumerate(decoded_seqs):
        score_wt = _alignment_score(wildtype_seq, dec_seq)
        pct_id_wt = _percent_identity_value(wildtype_seq, dec_seq)
        score_opt = _alignment_score(optimal_seq, dec_seq)
        pct_id_opt = _percent_identity_value(optimal_seq, dec_seq)
        results.append({
            "decoded_seq": dec_seq,
            "wildtype": {"score": score_wt, "percent_identity": pct_id_wt},
            "optimal": {"score": score_opt, "percent_identity": pct_id_opt},
        })
    return {"alignments": results}


def percent_identity(seq_a: str, seq_b: str) -> float:
    """Compute percent identity between two sequences using a simple global alignment."""
    if seq_a == seq_b:
        return 1.0 if seq_a else 0.0
    return _percent_identity_value(seq_a, seq_b)


def optimal_sequence_from_log_probs(
    log_probs: np.ndarray,
    alphabet: str = "ACDEFGHIKLMNPQRSTVWYX",
) -> str:
    """Return the per-position argmax sequence for a log-probability tensor."""
    if not isinstance(log_probs, np.ndarray) or log_probs.ndim != 2 or log_probs.shape[0] == 0:
        return ""
    aa_count = min(log_probs.shape[1], len(alphabet))
    aa_alphabet = alphabet[:aa_count]
    best_indices = np.argmax(log_probs[:, :aa_count], axis=1)
    return "".join(aa_alphabet[int(idx)] for idx in best_indices)


def key_residue_match(
    sequence: str,
    optimal_probs: np.ndarray,
    threshold: float = 0.75,
    alphabet: str = "ACDEFGHIKLMNPQRSTVWYX",
) -> float:
    """
    At positions where the maximum probability is >= threshold, count matches between
    decoded and optimal residues.

    Args:
        sequence: Decoded amino acid sequence.
        optimal_probs: np.ndarray of shape (L, A), probabilities at each position.
        threshold: Probability threshold for "key" residue. Any position with max prob >= threshold is considered.
        alphabet: Amino acid alphabet order.

    Returns:
        Proportion of key residue positions where `sequence` matches the highest-probability residue.
    """
    if len(sequence) != optimal_probs.shape[0]:
        logger.warning(
            f"Sequence length ({len(sequence)}) differs from probability length ({optimal_probs.shape[0]})"
        )
    dominant_positions = []
    dominant_aas = []
    for i in range(optimal_probs.shape[0]):
        max_prob = np.max(optimal_probs[i])
        if max_prob >= threshold:
            aa_idx = np.argmax(optimal_probs[i])
            aa = alphabet[aa_idx]
            dominant_positions.append(i)
            dominant_aas.append(aa)
    n = len(dominant_positions)
    if n == 0:
        return 0.0
    match_optimal = sum(
        sequence[i] == aa
        for i, aa in zip(dominant_positions, dominant_aas)
        if i < len(sequence)
    )
    return match_optimal / n


def high_confidence_recovery(
    sequence: str,
    reference_sequence: str,
    probs: np.ndarray,
    threshold: float = 0.9,
) -> float:
    """Recovery against a reference sequence at positions where the model is highly confident."""
    if probs.ndim != 2:
        return float("nan")
    confident_positions = [i for i in range(probs.shape[0]) if float(np.max(probs[i])) >= threshold]
    if not confident_positions:
        return 0.0
    matches = 0
    for i in confident_positions:
        if i < len(sequence) and i < len(reference_sequence) and sequence[i] == reference_sequence[i]:
            matches += 1
    return matches / len(confident_positions)


def _safe_float(token: Any) -> Optional[float]:
    """Parse a numeric token safely."""
    try:
        return float(str(token).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None


def _sanitize_cache_label(value: Any) -> str:
    """Normalize a sequence identifier for use in cache filenames."""
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    if not label:
        return "sequence"
    return label[:80]


def _immunogenicity_cache_key(
    *,
    backend: str,
    class_label: str,
    sequence: str,
    context: Dict[str, Any],
) -> str:
    """Build the stable cache key for one sequence and immunogenicity context."""
    key_payload = {
        "backend": backend,
        "class_label": class_label,
        "sequence": sequence,
        "context": context,
    }
    return hashlib.sha1(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _cache_path_for_immunogenicity(
    cache_root: Path,
    *,
    backend: str,
    class_label: str,
    sequence: str,
    context: Dict[str, Any],
    sequence_label: Optional[str] = None,
) -> Path:
    """Build a stable cache file path for one sequence and immunogenicity context."""
    key = _immunogenicity_cache_key(
        backend=backend,
        class_label=class_label,
        sequence=sequence,
        context=context,
    )
    if sequence_label:
        return cache_root / f"{backend}_{class_label}_{_sanitize_cache_label(sequence_label)}_{key}.json"
    return cache_root / f"{backend}_{class_label}_{key}.json"


def _find_existing_immunogenicity_cache_path(
    cache_root: Path,
    *,
    backend: str,
    class_label: str,
    sequence: str,
    context: Dict[str, Any],
    sequence_label: Optional[str] = None,
) -> Path:
    """Find an existing cache file for a sequence, including legacy hash-only filenames."""
    preferred_path = _cache_path_for_immunogenicity(
        cache_root=cache_root,
        backend=backend,
        class_label=class_label,
        sequence=sequence,
        context=context,
        sequence_label=sequence_label,
    )
    if preferred_path.exists():
        return preferred_path

    key = _immunogenicity_cache_key(
        backend=backend,
        class_label=class_label,
        sequence=sequence,
        context=context,
    )
    legacy_path = cache_root / f"{backend}_{class_label}_{key}.json"
    if legacy_path.exists():
        return legacy_path

    matches = sorted(cache_root.glob(f"{backend}_{class_label}_*_{key}.json"))
    if matches:
        return matches[0]
    return preferred_path


def _make_overlapping_peptides(sequence: str, lengths: List[int]) -> List[str]:
    """Generate unique overlapping peptides for the requested lengths."""
    seen: set[str] = set()
    peptides: List[str] = []
    for length in sorted({int(x) for x in lengths if int(x) > 0}):
        if len(sequence) < length:
            continue
        for start in range(0, len(sequence) - length + 1):
            peptide = sequence[start:start + length]
            if peptide not in seen:
                seen.add(peptide)
                peptides.append(peptide)
    return peptides


def _write_peptides_file(peptides: List[str], output_path: Path) -> None:
    """Write one peptide per line for MHCnuggets input."""
    output_path.write_text("\n".join(peptides) + "\n", encoding="utf-8")


def _summarize_subprocess_stderr(stderr: bytes | str | None) -> str:
    """Return a concise error summary from subprocess stderr."""
    if stderr is None:
        return ""
    text = stderr.decode("utf-8", errors="ignore") if isinstance(stderr, bytes) else str(stderr)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for line in reversed(lines):
        if "Traceback" in line:
            continue
        return line
    return lines[-1]


def _is_mhcnuggets_rank_failure(stderr: bytes | str | None) -> bool:
    """Detect known MHCnuggets failures in human proteome rank generation."""
    if stderr is None:
        return False
    text = stderr.decode("utf-8", errors="ignore") if isinstance(stderr, bytes) else str(stderr)
    has_key_error = "KeyError" in text
    rank_context = any(
        marker in text
        for marker in (
            "get_ranks(",
            "human_proteome_rank",
            "pos_pickle['downsampled']",
        )
    )
    return has_key_error and rank_context


def _parse_mhcnuggets_prediction(
    output_csv: Path,
    rank_csv: Path,
    allele: str,
) -> List[Dict[str, Any]]:
    """Parse MHCnuggets prediction + rank outputs."""
    if not output_csv.exists():
        return []

    try:
        pred_df = pd.read_csv(output_csv)
    except Exception:
        return []

    rank_map: Dict[str, float] = {}
    rank_csv_candidates = [rank_csv]
    if rank_csv.name.endswith(".csv"):
        rank_csv_candidates.append(rank_csv.with_name(rank_csv.name.replace(".csv", "..csv")))

    existing_rank_csv = next((path for path in rank_csv_candidates if path.exists()), None)
    if existing_rank_csv is not None:
        try:
            rank_df = pd.read_csv(existing_rank_csv)
            for _, row in rank_df.iterrows():
                peptide = str(row.get("peptide", "")).strip()
                rank = _safe_float(row.get("human_proteome_rank"))
                if peptide and rank is not None:
                    rank_map[peptide] = rank
        except Exception:
            rank_map = {}

    rows: List[Dict[str, Any]] = []
    for _, row in pred_df.iterrows():
        peptide = str(row.get("peptide", "")).strip()
        ic50 = _safe_float(row.get("ic50"))
        if not peptide or ic50 is None:
            continue
        rows.append(
            {
                "peptide": peptide,
                "ic50": float(ic50),
                "rank": rank_map.get(peptide, np.nan),
                "allele": allele,
            }
        )
    return rows


def _summarize_binding_rows(
    rows: List[Dict[str, Any]],
    *,
    strong_ic50_threshold: float,
    weak_ic50_threshold: float,
) -> Dict[str, Any]:
    """Summarize binder counts and best rank from binding prediction rows."""
    if not rows:
        return {
            "strong_binders": np.nan,
            "weak_binders": np.nan,
            "best_rank": np.nan,
            "total_epitopes": np.nan,
        }

    strong = sum(float(row["ic50"]) <= strong_ic50_threshold for row in rows if row.get("ic50") is not None)
    weak = sum(
        strong_ic50_threshold < float(row["ic50"]) <= weak_ic50_threshold
        for row in rows
        if row.get("ic50") is not None
    )
    ranks = [float(row["rank"]) for row in rows if row.get("rank") is not None and pd.notna(row.get("rank"))]

    return {
        "strong_binders": float(strong),
        "weak_binders": float(weak),
        "best_rank": float(min(ranks)) if ranks else np.nan,
        "total_epitopes": float(len(rows)),
    }


def _run_mhcnuggets_for_allele(
    *,
    peptides: List[str],
    allele: str,
    mhc_class: str,
    cache_root: Path,
    python_binary: str,
    module: str,
    timeout: int,
    model_weights_path: Optional[str],
    mhc_path: Optional[str],
    run_tag: str,
) -> List[Dict[str, Any]]:
    """Run MHCnuggets for one allele and parse outputs."""
    job_dir = cache_root / "mhcnuggets_runs" / run_tag / allele.replace("*", "_").replace(":", "_")
    job_dir.mkdir(parents=True, exist_ok=True)
    peptides_path = job_dir / "peptides.txt"
    _write_peptides_file(peptides, peptides_path)

    output_csv = job_dir / "predictions.csv"
    rank_csv = job_dir / "predictions_ranks.csv"
    python_exe = _resolve_python_binary(python_binary)

    def _build_cmd(*, enable_rank_output: bool) -> List[str]:
        cmd = [
            python_exe,
            "-m",
            module,
            "--class",
            mhc_class,
            "--peptides",
            str(peptides_path),
            "--allele",
            allele,
            "--output",
            str(output_csv),
        ]
        if enable_rank_output:
            cmd.extend(["--rank_output", "True"])
        if model_weights_path:
            cmd.extend(["--model_weights_path", str(model_weights_path)])
        if mhc_path:
            cmd.extend(["--mhc_path", str(mhc_path)])
        return cmd

    env = os.environ.copy()
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    try:
        logger.info(
            "Running MHCnuggets for allele %s (%s) on %s peptides",
            allele,
            mhc_class,
            len(peptides),
        )
        started = time.perf_counter()
        result = subprocess.run(
            _build_cmd(enable_rank_output=True),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=env,
        )
        logger.info(
            "Finished MHCnuggets for allele %s (%s) in %.1fs",
            allele,
            mhc_class,
            time.perf_counter() - started,
        )
        if result.stderr:
            logger.debug("MHCnuggets stderr for %s (%s):\n%s", allele, mhc_class, result.stderr.decode("utf-8", "ignore"))
    except FileNotFoundError:
        logger.warning("Could not run MHCnuggets; python binary '%s' not found.", python_binary)
        return []
    except subprocess.TimeoutExpired:
        logger.warning("MHCnuggets timed out for %s (%s) after %s seconds.", allele, mhc_class, timeout)
        return []
    except subprocess.CalledProcessError as exc:
        if _is_mhcnuggets_rank_failure(exc.stderr):
            logger.warning(
                "MHCnuggets rank generation failed for %s (%s); retrying without ranks. Summary: %s",
                allele,
                mhc_class,
                _summarize_subprocess_stderr(exc.stderr),
            )
            logger.debug(
                "Full MHCnuggets stderr for %s (%s) rank failure:\n%s",
                allele,
                mhc_class,
                exc.stderr.decode("utf-8", errors="ignore"),
            )
            for stale_path in (output_csv, rank_csv, rank_csv.with_name(rank_csv.name.replace(".csv", "..csv"))):
                if stale_path.exists():
                    stale_path.unlink()
            try:
                result = subprocess.run(
                    _build_cmd(enable_rank_output=False),
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    env=env,
                )
                logger.info(
                    "Finished MHCnuggets for allele %s (%s) without ranks in %.1fs",
                    allele,
                    mhc_class,
                    time.perf_counter() - started,
                )
                if result.stderr:
                    logger.debug(
                        "MHCnuggets stderr for %s (%s) without ranks:\n%s",
                        allele,
                        mhc_class,
                        result.stderr.decode("utf-8", "ignore"),
                    )
                return _parse_mhcnuggets_prediction(output_csv=output_csv, rank_csv=rank_csv, allele=allele)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "MHCnuggets timed out for %s (%s) after retrying without ranks for %s seconds.",
                    allele,
                    mhc_class,
                    timeout,
                )
                return []
            except subprocess.CalledProcessError as retry_exc:
                logger.warning(
                    "MHCnuggets retry without ranks failed for %s (%s): %s",
                    allele,
                    mhc_class,
                    _summarize_subprocess_stderr(retry_exc.stderr),
                )
                logger.debug(
                    "Full MHCnuggets stderr for %s (%s) retry failure:\n%s",
                    allele,
                    mhc_class,
                    retry_exc.stderr.decode("utf-8", errors="ignore"),
                )
                return []
        logger.warning(
            "MHCnuggets failed for %s (%s): %s",
            allele,
            mhc_class,
            _summarize_subprocess_stderr(exc.stderr),
        )
        logger.debug(
            "Full MHCnuggets stderr for %s (%s):\n%s",
            allele,
            mhc_class,
            exc.stderr.decode("utf-8", errors="ignore"),
        )
        return []

    return _parse_mhcnuggets_prediction(output_csv=output_csv, rank_csv=rank_csv, allele=allele)


def _run_class_mhcnuggets(
    *,
    sequences_by_identity: Dict[str, str],
    sequence_labels_by_identity: Optional[Dict[str, str]],
    class_label: str,
    alleles: List[str],
    lengths: List[int],
    strong_ic50_threshold: float,
    weak_ic50_threshold: float,
    cache_root: Path,
    timeout: int,
    mhcnuggets_python_binary: str,
    mhcnuggets_module: str,
    mhcnuggets_model_weights_path: Optional[str],
    mhcnuggets_mhc_path: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """Run class I/II MHCnuggets predictions and summarize per sequence."""
    results: Dict[str, Dict[str, Any]] = {}
    if not alleles:
        logger.warning("No alleles were provided for %s; immunogenicity metrics will be NaN.", class_label)
        return {
            identity: {
                "strong_binders": np.nan,
                "weak_binders": np.nan,
                "best_rank": np.nan,
                "total_epitopes": np.nan,
            }
            for identity in sequences_by_identity
        }

    mhc_class = "I" if class_label == "mhc_i" else "II"
    logger.info(
        "Starting %s immunogenicity scoring for %s sequence(s) across %s allele(s)",
        class_label,
        len(sequences_by_identity),
        len(alleles),
    )
    context = {
        "alleles": sorted(alleles),
        "lengths": sorted(lengths),
        "strong_ic50_threshold": strong_ic50_threshold,
        "weak_ic50_threshold": weak_ic50_threshold,
        "mhcnuggets_module": mhcnuggets_module,
        "mhcnuggets_model_weights_path": mhcnuggets_model_weights_path,
        "mhcnuggets_mhc_path": mhcnuggets_mhc_path,
    }

    total_sequences = len(sequences_by_identity)
    for seq_idx, (identity, sequence) in enumerate(sequences_by_identity.items(), start=1):
        sequence_label = None if sequence_labels_by_identity is None else sequence_labels_by_identity.get(identity)
        preferred_cache_path = _cache_path_for_immunogenicity(
            cache_root=cache_root,
            backend="mhcnuggets",
            class_label=class_label,
            sequence=sequence,
            context=context,
            sequence_label=sequence_label,
        )
        cache_path = _find_existing_immunogenicity_cache_path(
            cache_root=cache_root,
            backend="mhcnuggets",
            class_label=class_label,
            sequence=sequence,
            context=context,
            sequence_label=sequence_label,
        )
        if cache_path.exists():
            try:
                results[identity] = json.loads(cache_path.read_text(encoding="utf-8"))
                if cache_path != preferred_cache_path and not preferred_cache_path.exists():
                    shutil.copy2(cache_path, preferred_cache_path)
                logger.info(
                    "Using cached %s immunogenicity result for %s (%s/%s)",
                    class_label,
                    identity,
                    seq_idx,
                    total_sequences,
                )
                continue
            except json.JSONDecodeError:
                logger.warning("Invalid immunogenicity cache file at %s; recomputing.", cache_path)

        peptides = _make_overlapping_peptides(sequence, lengths)
        logger.info(
            "Scoring %s sequence %s (%s/%s): length=%s, peptides=%s, alleles=%s",
            class_label,
            identity,
            seq_idx,
            total_sequences,
            len(sequence),
            len(peptides),
            len(alleles),
        )
        aggregated_rows: List[Dict[str, Any]] = []
        for allele in alleles:
            run_rows = _run_mhcnuggets_for_allele(
                peptides=peptides,
                allele=str(allele),
                mhc_class=mhc_class,
                cache_root=cache_root,
                python_binary=mhcnuggets_python_binary,
                module=mhcnuggets_module,
                timeout=timeout,
                model_weights_path=mhcnuggets_model_weights_path,
                mhc_path=mhcnuggets_mhc_path,
                run_tag=f"{class_label}_{identity}",
            )
            aggregated_rows.extend(run_rows)

        summary = _summarize_binding_rows(
            aggregated_rows,
            strong_ic50_threshold=strong_ic50_threshold,
            weak_ic50_threshold=weak_ic50_threshold,
        )
        results[identity] = summary
        preferred_cache_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(
            "Finished %s sequence %s: strong=%s weak=%s best_rank=%s total_epitopes=%s",
            class_label,
            identity,
            summary["strong_binders"],
            summary["weak_binders"],
            summary["best_rank"],
            summary["total_epitopes"],
        )

    return results


def _combine_burden(i_strong: Any, i_weak: Any, ii_strong: Any, ii_weak: Any, sequence_len: int) -> Dict[str, Any]:
    """Compute class-specific and combined burden scores."""
    burden_i = (
        float((2 * float(i_strong) + float(i_weak)) / max(sequence_len, 1))
        if pd.notna(i_strong) and pd.notna(i_weak)
        else np.nan
    )
    burden_ii = (
        float((2 * float(ii_strong) + float(ii_weak)) / max(sequence_len, 1))
        if pd.notna(ii_strong) and pd.notna(ii_weak)
        else np.nan
    )
    if pd.notna(burden_i) and pd.notna(burden_ii):
        burden_total = float(burden_i + burden_ii)
    elif pd.notna(burden_i):
        burden_total = float(burden_i)
    elif pd.notna(burden_ii):
        burden_total = float(burden_ii)
    else:
        burden_total = np.nan
    return {
        "i": burden_i,
        "ii": burden_ii,
        "total": burden_total,
    }


def compute_immunogenicity_metrics(
    sequences: List[str],
    *,
    sequence_ids: Optional[List[Optional[str]]] = None,
    mode: str = "both",
    alleles_i: Optional[List[str]] = None,
    alleles_ii: Optional[List[str]] = None,
    lengths_i: Optional[List[int]] = None,
    lengths_ii: Optional[List[int]] = None,
    strong_ic50_threshold: float = 50.0,
    weak_ic50_threshold: float = 500.0,
    cache_dir: Optional[str] = "data/immunogenicity_predictions",
    timeout: int = 60 * 60,
    mhcnuggets_python_binary: str = "python",
    mhcnuggets_module: str = "mhcnuggets.src.predict",
    mhcnuggets_model_weights_path: Optional[str] = None,
    mhcnuggets_mhc_path: Optional[str] = None,
) -> pd.DataFrame:
    """Compute MHC-I/MHC-II immunogenicity summaries using MHCnuggets."""
    normalized_sequence_ids = list(sequence_ids or [])
    if len(normalized_sequence_ids) < len(sequences):
        normalized_sequence_ids.extend([None] * (len(sequences) - len(normalized_sequence_ids)))
    elif len(normalized_sequence_ids) > len(sequences):
        normalized_sequence_ids = normalized_sequence_ids[:len(sequences)]

    sequences_by_identity: Dict[str, str] = {}
    sequence_labels_by_identity: Dict[str, str] = {}
    sequence_to_identity: Dict[str, str] = {}
    for idx, seq in enumerate(sequences):
        if not isinstance(seq, str) or not seq:
            continue
        label = normalized_sequence_ids[idx]
        if seq in sequence_to_identity:
            identity = sequence_to_identity[seq]
            if label and not sequence_labels_by_identity.get(identity):
                sequence_labels_by_identity[identity] = str(label)
            continue
        identity = f"input_{len(sequences_by_identity) + 1}"
        sequences_by_identity[identity] = seq
        sequence_to_identity[seq] = identity
        sequence_labels_by_identity[identity] = str(label) if label else identity

    if not sequences_by_identity:
        return pd.DataFrame(columns=["sequence"])

    alias_map = {
        "intracellular": "mhc-i",
        "extracellular": "mhc-ii",
    }
    run_mode = alias_map.get(str(mode).strip().lower(), str(mode).strip().lower())
    if run_mode not in {"mhc-i", "mhc-ii", "both"}:
        raise ValueError(
            f"Invalid immunogenicity mode '{mode}'. Expected one of: mhc-i, mhc-ii, both."
        )

    cache_root = Path(cache_dir or "data/immunogenicity_predictions")
    cache_root.mkdir(parents=True, exist_ok=True)

    class_i_results: Dict[str, Dict[str, Any]] = {}
    class_ii_results: Dict[str, Dict[str, Any]] = {}

    if run_mode in {"mhc-i", "both"}:
        class_i_results = _run_class_mhcnuggets(
            sequences_by_identity=sequences_by_identity,
            sequence_labels_by_identity=sequence_labels_by_identity,
            class_label="mhc_i",
            alleles=alleles_i or [],
            lengths=lengths_i or [],
            strong_ic50_threshold=strong_ic50_threshold,
            weak_ic50_threshold=weak_ic50_threshold,
            cache_root=cache_root,
            timeout=timeout,
            mhcnuggets_python_binary=mhcnuggets_python_binary,
            mhcnuggets_module=mhcnuggets_module,
            mhcnuggets_model_weights_path=mhcnuggets_model_weights_path,
            mhcnuggets_mhc_path=mhcnuggets_mhc_path,
        )

    if run_mode in {"mhc-ii", "both"}:
        class_ii_results = _run_class_mhcnuggets(
            sequences_by_identity=sequences_by_identity,
            sequence_labels_by_identity=sequence_labels_by_identity,
            class_label="mhc_ii",
            alleles=alleles_ii or [],
            lengths=lengths_ii or [],
            strong_ic50_threshold=strong_ic50_threshold,
            weak_ic50_threshold=weak_ic50_threshold,
            cache_root=cache_root,
            timeout=timeout,
            mhcnuggets_python_binary=mhcnuggets_python_binary,
            mhcnuggets_module=mhcnuggets_module,
            mhcnuggets_model_weights_path=mhcnuggets_model_weights_path,
            mhcnuggets_mhc_path=mhcnuggets_mhc_path,
        )

    rows: List[Dict[str, Any]] = []
    for identity, sequence in sequences_by_identity.items():
        class_i = class_i_results.get(identity, {})
        class_ii = class_ii_results.get(identity, {})
        sequence_len = max(len(sequence), 1)

        i_strong = class_i.get("strong_binders", np.nan)
        i_weak = class_i.get("weak_binders", np.nan)
        ii_strong = class_ii.get("strong_binders", np.nan)
        ii_weak = class_ii.get("weak_binders", np.nan)
        primary_burden = _combine_burden(i_strong, i_weak, ii_strong, ii_weak, sequence_len)

        rows.append(
            {
                "sequence": sequence,
                "mhc_i_strong_binders": i_strong,
                "mhc_i_weak_binders": i_weak,
                "mhc_i_best_rank": class_i.get("best_rank", np.nan),
                "mhc_i_total_epitopes": class_i.get("total_epitopes", np.nan),
                "mhc_ii_strong_binders": ii_strong,
                "mhc_ii_weak_binders": ii_weak,
                "mhc_ii_best_rank": class_ii.get("best_rank", np.nan),
                "mhc_ii_total_epitopes": class_ii.get("total_epitopes", np.nan),
                "immunogenicity_burden_i": primary_burden["i"],
                "immunogenicity_burden_ii": primary_burden["ii"],
                "immunogenicity_burden_score": primary_burden["total"],
            }
        )

    return pd.DataFrame(rows)


def structure_rmsd(
    decoded_seq: str,
    input_structure_path: str,
    model: str = "protenix",
    *,
    boltz_repo: Optional[str] = None,
    cache_dir: Optional[str] = "data/structure_predictions",
    use_msa_server: bool = True,
    timeout: int = 12 * 60 * 60,
    protenix_model_name: Optional[str] = None,
    protenix_cli: str = "protenix",
    protenix_use_default_params: bool = True,
    protenix_use_msa: Optional[bool] = None,
    protenix_seeds: Optional[str] = None,
    ligandmpnn_run: Optional[int] = None,
    seq_index: Optional[int] = None,
    sequence_title: Optional[str] = None,
    reference_chain_id: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
) -> Optional[float]:
    """
    Predict a structure for `decoded_seq` and compute the sequence-mapped Cα RMSD
    against `input_structure_path`.

    Currently implemented backends:
    - ``protenix`` (default) via the ``protenix pred`` CLI.
    - ``boltz2`` via the Boltz CLI::
        boltz predict <YAML_INPUT> --use_msa_server

    The function caches predictions under ``cache_dir`` so repeated calls for the same sequence
    avoid redundant structure predictions.

    Args:
        decoded_seq: Amino-acid sequence to predict.
        input_structure_path: Path to the reference PDB structure.
        model: Structure prediction backend. Supported: ``"protenix"`` (default) or ``"boltz2"``.
        boltz_repo: Location of the Boltz repository clone.
        cache_dir: Directory used to cache prediction inputs and outputs.
        use_msa_server: Whether to pass ``--use_msa_server`` when invoking predictors.
        timeout: Maximum seconds to wait for the prediction process.
        protenix_model_name: Protenix model name to request (e.g., ``protenix_base_default_v1.0.0``).
        protenix_cli: Path or name of the ``protenix`` CLI.
        protenix_use_default_params: Whether to enable Protenix default params for the model.
        protenix_use_msa: Whether to enable Protenix MSA features (defaults to ``use_msa_server`` if unset).
        protenix_seeds: Optional comma-separated seeds string (e.g., ``"101,102"``).
        ligandmpnn_run: Optional LigandMPNN run index for prediction naming.
        seq_index: Optional decoded sequence index for prediction naming.
        sequence_title: Optional decoded FASTA title used to make cached structure filenames readable.
        reference_chain_id: Optional reference chain identifier to force during atom pairing.
        predicted_chain_id: Optional predicted chain identifier to force during atom pairing.

    Returns:
        The CA RMSD in Å if both structures can be aligned, otherwise ``None``.
    """
    metrics_result = structure_metrics(
        decoded_seq=decoded_seq,
        input_structure_path=input_structure_path,
        model=model,
        boltz_repo=boltz_repo,
        cache_dir=cache_dir,
        use_msa_server=use_msa_server,
        timeout=timeout,
        protenix_model_name=protenix_model_name,
        protenix_cli=protenix_cli,
        protenix_use_default_params=protenix_use_default_params,
        protenix_use_msa=protenix_use_msa,
        protenix_seeds=protenix_seeds,
        ligandmpnn_run=ligandmpnn_run,
        seq_index=seq_index,
        sequence_title=sequence_title,
        reference_chain_id=reference_chain_id,
        predicted_chain_id=predicted_chain_id,
    )
    return metrics_result["structure_rmsd"]


def structure_metrics(
    decoded_seq: str,
    input_structure_path: str,
    model: str = "protenix",
    *,
    boltz_repo: Optional[str] = None,
    cache_dir: Optional[str] = "data/structure_predictions",
    use_msa_server: bool = True,
    timeout: int = 12 * 60 * 60,
    protenix_model_name: Optional[str] = None,
    protenix_cli: str = "protenix",
    protenix_use_default_params: bool = True,
    protenix_use_msa: Optional[bool] = None,
    protenix_seeds: Optional[str] = None,
    ligandmpnn_run: Optional[int] = None,
    seq_index: Optional[int] = None,
    sequence_title: Optional[str] = None,
    compute_tm_score: bool = False,
    tmalign_binary: str = "TM-align",
    reference_chain_id: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
    fixed_residues: object = None,
) -> Dict[str, Optional[float]]:
    """
    Predict a structure for `decoded_seq`, then compute one or more structure comparison metrics.

    Returns a dictionary with a bundle of structural assessment metrics for the predicted model.
    """

    ref_path = Path(input_structure_path)
    if not ref_path.exists():
        logger.error("Reference structure %s does not exist", input_structure_path)
        return _empty_structure_metrics()

    if not decoded_seq:
        logger.warning("Received empty sequence for structure_rmsd; skipping.")
        return _empty_structure_metrics()

    model_key = model.lower()
    if model_key == "boltz":
        model_key = "boltz2"
    if model_key.startswith("protenix"):
        if model_key != "protenix" and not protenix_model_name:
            protenix_model_name = model
        model_key = "protenix"
    if model_key not in {"boltz2", "protenix"}:
        raise ValueError(
            "Unsupported structure model "
            f"'{model}'. Supported: 'protenix', 'boltz2'."
        )

    cache_root = Path(cache_dir or "data/structure_predictions")
    cache_root.mkdir(parents=True, exist_ok=True)

    protein_id = _build_prediction_id(decoded_seq, sequence_title=sequence_title, model_key=model_key)
    query_name = _format_query_name(ligandmpnn_run, seq_index, protein_id)
    cached_prediction = _find_cached_prediction(cache_root, protein_id)

    if not cached_prediction:
        if model_key == "boltz2":
            predicted_path = _predict_with_boltz(
                decoded_seq=decoded_seq,
                cache_root=cache_root,
                protein_id=protein_id,
                repo_location=boltz_repo,
                use_msa_server=use_msa_server,
                timeout=timeout,
            )
        else:
            predicted_path = _predict_with_protenix(
                decoded_seq=decoded_seq,
                cache_root=cache_root,
                protein_id=protein_id,
                query_name=query_name,
                model_name=protenix_model_name,
                cli_name=protenix_cli,
                use_default_params=protenix_use_default_params,
                use_msa=protenix_use_msa if protenix_use_msa is not None else use_msa_server,
                seeds=protenix_seeds,
                timeout=timeout,
            )

        if not predicted_path:
            return _empty_structure_metrics()

        prediction_cache = cache_root / f"{protein_id}{predicted_path.suffix}"
        shutil.copy2(predicted_path, prediction_cache)
        cached_prediction = prediction_cache
    return _compute_structure_comparison_metrics(
        predicted_path=cached_prediction,
        reference_path=ref_path,
        decoded_seq=decoded_seq,
        cache_root=cache_root,
        protein_id=protein_id,
        model_key=model_key,
        compute_tm_score=compute_tm_score,
        tmalign_binary=tmalign_binary,
        reference_chain_id=reference_chain_id,
        predicted_chain_id=predicted_chain_id,
        fixed_residues=fixed_residues,
    )


def _empty_structure_metrics() -> Dict[str, Optional[float]]:
    """Return the full structure-metric schema populated with nulls."""
    return {
        "structure_rmsd": None,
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


def _compute_structure_comparison_metrics(
    predicted_path: Path,
    reference_path: Path,
    *,
    decoded_seq: str,
    cache_root: Path,
    protein_id: str,
    model_key: str,
    compute_tm_score: bool,
    tmalign_binary: str,
    reference_chain_id: Optional[str],
    predicted_chain_id: Optional[str],
    fixed_residues: object,
) -> Dict[str, Optional[float]]:
    """Compute the full structure-metric bundle from aligned reference/predicted chains."""
    metrics_result = _empty_structure_metrics()

    try:
        ref_structure = _load_structure(reference_path, label="ref")
        pred_structure = _load_structure(predicted_path, label="pred")
    except Exception as exc:  # pragma: no cover - parsing errors depend on input data
        logger.error("Failed to parse structure files for comparison metrics: %s", exc)
        return metrics_result

    ref_chain, pred_chain = _select_chain_pair(
        ref_structure,
        pred_structure,
        target_sequence=decoded_seq,
        reference_chain_id=reference_chain_id,
        predicted_chain_id=predicted_chain_id,
    )
    if ref_chain is None or pred_chain is None:
        logger.warning("Missing protein chains in structures; cannot compute structure comparison metrics.")
        return metrics_result

    aligned_pairs = _collect_aligned_residue_pairs(ref_chain, pred_chain)
    ref_atoms = [pair.ref_residue["CA"] for pair in aligned_pairs if "CA" in pair.ref_residue]
    pred_atoms = [pair.pred_residue["CA"] for pair in aligned_pairs if "CA" in pair.pred_residue]
    if not ref_atoms or not pred_atoms:
        logger.warning("Missing aligned CA atoms in structures; cannot compute structure comparison metrics.")
        return metrics_result

    sup = Superimposer()
    sup.set_atoms(ref_atoms, pred_atoms)
    rotation, translation = sup.rotran
    per_residue_distances = _compute_aligned_residue_distances(aligned_pairs, rotation, translation)
    fixed_residue_set = _parse_fixed_residue_set(fixed_residues, ref_chain.chain_id)
    fixed_pair_indices = [
        idx
        for idx, pair in enumerate(aligned_pairs)
        if int(pair.ref_residue.id[1]) in fixed_residue_set
    ]

    backend_confidence = _extract_backend_confidence_metrics(
        cache_root=cache_root,
        protein_id=protein_id,
        predicted_path=predicted_path,
        model_key=model_key,
        local_indices=[aligned_pairs[idx].pred_index for idx in fixed_pair_indices],
    )

    metrics_result["structure_rmsd"] = float(sup.rms)
    metrics_result["structure_pLDDT"] = _extract_structure_plddt(
        predicted_path,
        model_key=model_key,
        target_sequence=decoded_seq,
        predicted_chain_id=predicted_chain_id,
    )
    metrics_result["structure_pae_mean"] = backend_confidence.get("structure_pae_mean")
    metrics_result["structure_pae_local"] = backend_confidence.get("structure_pae_local")
    metrics_result["structure_ptm"] = backend_confidence.get("structure_ptm")
    metrics_result["structure_contact_recovery"] = _compute_contact_recovery(
        aligned_pairs,
        rotation,
        translation,
    )
    metrics_result["structure_contact_map_similarity"] = _compute_contact_map_similarity(
        aligned_pairs,
        rotation,
        translation,
    )
    metrics_result["structure_active_site_rmsd"] = _compute_subset_rmsd(
        aligned_pairs,
        rotation,
        translation,
        fixed_pair_indices,
    )
    metrics_result["structure_binding_pocket_rmsd"] = metrics_result["structure_active_site_rmsd"]
    metrics_result["structure_interface_rmsd"] = _compute_interface_rmsd(
        ref_structure,
        pred_structure,
        ref_chain,
        pred_chain,
        aligned_pairs,
        rotation,
        translation,
    )
    metrics_result["structure_clashscore"] = _compute_clashscore(pred_chain)
    metrics_result["structure_ca_deviation_max"] = _safe_max(per_residue_distances)
    metrics_result["structure_secondary_structure_agreement"] = _compute_secondary_structure_agreement(
        ref_chain,
        pred_chain,
        aligned_pairs,
    )
    metrics_result["structure_radius_of_gyration"] = _compute_radius_of_gyration(
        pred_chain,
        rotation,
        translation,
    )
    metrics_result["structure_exposed_hydrophobics"] = _compute_exposed_hydrophobics(
        pred_chain,
        rotation,
        translation,
    )
    metrics_result["structure_key_residue_displacement"] = _safe_mean(
        [per_residue_distances[idx] for idx in fixed_pair_indices]
    )
    metrics_result["structure_confidence_weighted_rmsd"] = _compute_confidence_weighted_rmsd(
        aligned_pairs,
        per_residue_distances,
    )

    if compute_tm_score:
        metrics_result["structure_tm_score"] = _compute_tm_align_score(
            predicted_path,
            reference_path,
            target_sequence=decoded_seq,
            tmalign_binary=tmalign_binary,
            reference_chain_id=reference_chain_id,
            predicted_chain_id=predicted_chain_id,
        )

    return metrics_result


def _format_query_name(
    ligandmpnn_run: Optional[int],
    seq_index: Optional[int],
    fallback: str,
) -> str:
    """Return a stable prediction query name, preferring run/index when provided."""
    if ligandmpnn_run is None or seq_index is None:
        return fallback
    return f"{ligandmpnn_run}_{seq_index}"


def _build_prediction_id(
    decoded_seq: str,
    sequence_title: Optional[str] = None,
    model_key: Optional[str] = None,
) -> str:
    """Build a readable, stable identifier for cached structure predictions."""
    seq_hash = hashlib.sha1(decoded_seq.encode("utf-8")).hexdigest()[:8]
    model_prefix = ""
    if model_key:
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_key).strip("._-")
        if safe_model:
            model_prefix = f"{safe_model}_"
    if not sequence_title:
        return f"{model_prefix}decoded_{seq_hash}"
    safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", sequence_title).strip("._-")
    if not safe_title:
        return f"{model_prefix}decoded_{seq_hash}"
    return f"{model_prefix}{safe_title[:80]}_{seq_hash}"


def _find_cached_prediction(cache_root: Path, protein_id: str) -> Optional[Path]:
    """Locate an existing cached structure prediction for the given protein id."""
    candidates: List[Path] = []
    for suffix in (".cif", ".mmcif", ".pdb"):
        candidate = cache_root / f"{protein_id}{suffix}"
        if candidate.exists():
            candidates.append(candidate)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _residue_to_aa(residue: Any) -> Optional[str]:
    """Convert a protein residue to a one-letter amino-acid code."""
    if "CA" not in residue or not is_aa(residue, standard=False):
        return None
    try:
        aa = seq1(residue.get_resname()).upper()
    except Exception:
        return None
    return aa if len(aa) == 1 else None


def _collect_structure_chains(structure: Any) -> List[_StructureChain]:
    """Collect protein chains with CA-bearing residues and derived sequence strings."""
    chains: List[_StructureChain] = []
    for model in structure:
        for chain in model:
            residues: List[Any] = []
            seq_chars: List[str] = []
            for residue in chain:
                aa = _residue_to_aa(residue)
                if aa is None:
                    continue
                residues.append(residue)
                seq_chars.append(aa)
            if residues:
                chains.append(
                    _StructureChain(
                        model_id=model.id,
                        chain_id=str(chain.id),
                        residues=residues,
                        sequence="".join(seq_chars),
                    )
                )
    return chains


def _select_best_chain(
    chains: Sequence[_StructureChain],
    *,
    preferred_chain_id: Optional[str],
    target_sequence: Optional[str],
    label: str,
) -> Optional[_StructureChain]:
    """Choose the requested chain or infer the best chain from sequence similarity."""
    candidates = list(chains)
    if preferred_chain_id:
        preferred = [chain for chain in candidates if chain.chain_id == preferred_chain_id]
        if preferred:
            candidates = preferred
        else:
            logger.warning(
                "Requested %s chain '%s' not found; falling back to auto-selection.",
                label,
                preferred_chain_id,
            )

    if not candidates:
        return None

    if not target_sequence:
        return max(candidates, key=lambda chain: len(chain.residues))

    return max(
        candidates,
        key=lambda chain: (
            _structure_alignment_score(target_sequence, chain.sequence),
            len(chain.residues),
        ),
    )


def _select_chain_pair(
    ref_structure: Any,
    pred_structure: Any,
    *,
    target_sequence: Optional[str] = None,
    reference_chain_id: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
) -> Tuple[Optional[_StructureChain], Optional[_StructureChain]]:
    """Choose the reference/predicted chain pair used for sequence-mapped comparisons."""
    ref_chains = _collect_structure_chains(ref_structure)
    pred_chains = _collect_structure_chains(pred_structure)

    if not ref_chains or not pred_chains:
        return None, None

    if target_sequence:
        ref_chain = _select_best_chain(
            ref_chains,
            preferred_chain_id=reference_chain_id,
            target_sequence=target_sequence,
            label="reference",
        )
        pred_chain = _select_best_chain(
            pred_chains,
            preferred_chain_id=predicted_chain_id,
            target_sequence=target_sequence,
            label="predicted",
        )
        return ref_chain, pred_chain

    ref_candidates = [
        chain for chain in ref_chains if reference_chain_id is None or chain.chain_id == reference_chain_id
    ] or ref_chains
    pred_candidates = [
        chain for chain in pred_chains if predicted_chain_id is None or chain.chain_id == predicted_chain_id
    ] or pred_chains

    best_pair: Optional[Tuple[_StructureChain, _StructureChain]] = None
    best_key: Optional[Tuple[float, int]] = None
    for ref_chain in ref_candidates:
        for pred_chain in pred_candidates:
            key = (
                _structure_alignment_score(ref_chain.sequence, pred_chain.sequence),
                min(len(ref_chain.residues), len(pred_chain.residues)),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_pair = (ref_chain, pred_chain)
    return best_pair if best_pair is not None else (None, None)


def _collect_aligned_ca_atoms(
    reference_chain: _StructureChain,
    predicted_chain: _StructureChain,
) -> Tuple[List[Any], List[Any]]:
    """Collect matched CA atoms after aligning the selected chain sequences."""
    pairs = _collect_aligned_residue_pairs(reference_chain, predicted_chain)
    return (
        [pair.ref_residue["CA"] for pair in pairs if "CA" in pair.ref_residue],
        [pair.pred_residue["CA"] for pair in pairs if "CA" in pair.pred_residue],
    )


def _collect_aligned_residue_pairs(
    reference_chain: _StructureChain,
    predicted_chain: _StructureChain,
) -> List[_AlignedResiduePair]:
    """Collect matched residue pairs after aligning the selected chain sequences."""
    aligned_ref, aligned_pred, _score = _align_sequence_pair(reference_chain.sequence, predicted_chain.sequence)

    pairs: List[_AlignedResiduePair] = []
    ref_idx = 0
    pred_idx = 0
    for ref_res, pred_res in zip(aligned_ref, aligned_pred):
        ref_residue = None
        pred_residue = None
        if ref_res != "-":
            ref_residue = reference_chain.residues[ref_idx]
            ref_idx += 1
        if pred_res != "-":
            pred_residue = predicted_chain.residues[pred_idx]
            pred_idx += 1
        if ref_residue is None or pred_residue is None:
            continue
        if "CA" not in ref_residue or "CA" not in pred_residue:
            continue
        pairs.append(
            _AlignedResiduePair(
                ref_index=ref_idx - 1,
                pred_index=pred_idx - 1,
                ref_residue=ref_residue,
                pred_residue=pred_residue,
            )
        )
    return pairs


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return None
    return float(np.mean(finite_values))


def _safe_max(values: Sequence[float]) -> Optional[float]:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return None
    return float(max(finite_values))


def _transform_coords(coords: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Apply the Superimposer rigid transform to coordinate rows."""
    return np.dot(coords, rotation) + translation


def _residue_ca_coord(residue: Any) -> np.ndarray:
    return np.asarray(residue["CA"].get_coord(), dtype=float)


def _compute_aligned_residue_distances(
    aligned_pairs: Sequence[_AlignedResiduePair],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> List[float]:
    """Return per-residue CA distances after applying the fitted rigid transform."""
    distances: List[float] = []
    for pair in aligned_pairs:
        ref_coord = _residue_ca_coord(pair.ref_residue)
        pred_coord = _transform_coords(_residue_ca_coord(pair.pred_residue)[None, :], rotation, translation)[0]
        distances.append(float(np.linalg.norm(ref_coord - pred_coord)))
    return distances


def _parse_fixed_residue_set(fixed_residues: object, reference_chain_id: str) -> set[int]:
    """Parse configured fixed residues for the selected reference chain."""
    if not fixed_residues:
        return set()
    parsed, _invalid = parse_fixed_residue_tokens(fixed_residues)
    return {
        int(position)
        for chain_id, position, _token in parsed
        if str(chain_id) == str(reference_chain_id)
    }


def _compute_subset_rmsd(
    aligned_pairs: Sequence[_AlignedResiduePair],
    rotation: np.ndarray,
    translation: np.ndarray,
    subset_indices: Sequence[int],
) -> Optional[float]:
    """Return RMSD over a selected subset of aligned residue pairs."""
    if not subset_indices:
        return None
    squared_distances: List[float] = []
    for idx in subset_indices:
        if idx < 0 or idx >= len(aligned_pairs):
            continue
        pair = aligned_pairs[idx]
        ref_coord = _residue_ca_coord(pair.ref_residue)
        pred_coord = _transform_coords(_residue_ca_coord(pair.pred_residue)[None, :], rotation, translation)[0]
        squared_distances.append(float(np.sum((ref_coord - pred_coord) ** 2)))
    if not squared_distances:
        return None
    return float(np.sqrt(np.mean(squared_distances)))


def _build_contact_set(
    coords: np.ndarray,
    *,
    cutoff: float = 8.0,
    min_sequence_gap: int = 3,
) -> set[tuple[int, int]]:
    """Build a residue contact set from CA coordinates."""
    if coords.shape[0] < 2:
        return set()
    diff = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=2))
    contacts: set[tuple[int, int]] = set()
    for i in range(coords.shape[0]):
        for j in range(i + 1, coords.shape[0]):
            if j - i < min_sequence_gap:
                continue
            if np.isfinite(distances[i, j]) and distances[i, j] <= cutoff:
                contacts.add((i, j))
    return contacts


def _compute_contact_recovery(
    aligned_pairs: Sequence[_AlignedResiduePair],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Optional[float]:
    """Compute the fraction of reference contacts preserved in the predicted structure."""
    if len(aligned_pairs) < 2:
        return None
    ref_coords = np.asarray([_residue_ca_coord(pair.ref_residue) for pair in aligned_pairs], dtype=float)
    pred_coords = np.asarray([_residue_ca_coord(pair.pred_residue) for pair in aligned_pairs], dtype=float)
    pred_coords = _transform_coords(pred_coords, rotation, translation)
    ref_contacts = _build_contact_set(ref_coords)
    if not ref_contacts:
        return None
    pred_contacts = _build_contact_set(pred_coords)
    return float(len(ref_contacts & pred_contacts) / len(ref_contacts))


def _compute_contact_map_similarity(
    aligned_pairs: Sequence[_AlignedResiduePair],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Optional[float]:
    """Compute contact-map Jaccard similarity over aligned residues."""
    if len(aligned_pairs) < 2:
        return None
    ref_coords = np.asarray([_residue_ca_coord(pair.ref_residue) for pair in aligned_pairs], dtype=float)
    pred_coords = np.asarray([_residue_ca_coord(pair.pred_residue) for pair in aligned_pairs], dtype=float)
    pred_coords = _transform_coords(pred_coords, rotation, translation)
    ref_contacts = _build_contact_set(ref_coords)
    pred_contacts = _build_contact_set(pred_coords)
    union = ref_contacts | pred_contacts
    if not union:
        return None
    return float(len(ref_contacts & pred_contacts) / len(union))


def _compute_interface_rmsd(
    ref_structure: Any,
    pred_structure: Any,
    ref_chain: _StructureChain,
    pred_chain: _StructureChain,
    aligned_pairs: Sequence[_AlignedResiduePair],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Optional[float]:
    """Compute RMSD over residues that contact another chain in the reference structure."""
    other_ref_atoms: List[np.ndarray] = []
    other_pred_chain_count = 0
    for model in ref_structure:
        if model.id != ref_chain.model_id:
            continue
        for chain in model:
            if str(chain.id) == ref_chain.chain_id:
                continue
            residues = [residue for residue in chain if _residue_to_aa(residue) is not None and "CA" in residue]
            other_ref_atoms.extend(_residue_ca_coord(residue) for residue in residues)
    for model in pred_structure:
        if model.id != pred_chain.model_id:
            continue
        for chain in model:
            if str(chain.id) != pred_chain.chain_id and any(_residue_to_aa(residue) is not None for residue in chain):
                other_pred_chain_count += 1
    if not other_ref_atoms or other_pred_chain_count == 0:
        return None

    other_ref_coords = np.asarray(other_ref_atoms, dtype=float)
    interface_indices: List[int] = []
    for idx, pair in enumerate(aligned_pairs):
        ref_coord = _residue_ca_coord(pair.ref_residue)
        if np.any(np.linalg.norm(other_ref_coords - ref_coord, axis=1) <= 8.0):
            interface_indices.append(idx)
    return _compute_subset_rmsd(aligned_pairs, rotation, translation, interface_indices)


def _is_heavy_atom(atom: Any) -> bool:
    element = (getattr(atom, "element", "") or atom.get_name()[:1]).strip().upper()
    return bool(element) and element != "H"


def _compute_clashscore(pred_chain: _StructureChain) -> Optional[float]:
    """Compute a simple heavy-atom clash score per 1000 atoms within the selected chain."""
    atom_entries: List[tuple[Any, np.ndarray]] = []
    for residue in pred_chain.residues:
        for atom in residue.get_atoms():
            if _is_heavy_atom(atom):
                atom_entries.append((residue, np.asarray(atom.get_coord(), dtype=float)))
    if len(atom_entries) < 2:
        return None

    clashes = 0
    for idx, (residue_a, coord_a) in enumerate(atom_entries):
        for residue_b, coord_b in atom_entries[idx + 1 :]:
            if residue_a is residue_b:
                continue
            if int(residue_a.id[1]) == int(residue_b.id[1]):
                continue
            if abs(int(residue_a.id[1]) - int(residue_b.id[1])) <= 1:
                continue
            if float(np.linalg.norm(coord_a - coord_b)) < 2.0:
                clashes += 1
    if not atom_entries:
        return None
    return float(1000.0 * clashes / len(atom_entries))


def _approximate_secondary_structure(chain: _StructureChain) -> List[Optional[str]]:
    """Approximate per-residue secondary structure from CA-geometry heuristics."""
    coords = np.asarray([_residue_ca_coord(residue) for residue in chain.residues], dtype=float)
    assignments: List[Optional[str]] = [None] * len(chain.residues)
    for idx in range(len(chain.residues)):
        if idx + 3 < len(chain.residues):
            d3 = float(np.linalg.norm(coords[idx] - coords[idx + 3]))
            if 4.7 <= d3 <= 6.2:
                assignments[idx] = "H"
                continue
        if idx + 2 < len(chain.residues):
            d2 = float(np.linalg.norm(coords[idx] - coords[idx + 2]))
            if 6.0 <= d2 <= 7.6:
                assignments[idx] = "E"
                continue
        assignments[idx] = "C"
    return assignments


def _compute_secondary_structure_agreement(
    ref_chain: _StructureChain,
    pred_chain: _StructureChain,
    aligned_pairs: Sequence[_AlignedResiduePair],
) -> Optional[float]:
    """Compare coarse helix/sheet/coil assignments over aligned residues."""
    ref_ss = _approximate_secondary_structure(ref_chain)
    pred_ss = _approximate_secondary_structure(pred_chain)
    comparisons: List[float] = []
    for pair in aligned_pairs:
        if pair.ref_index >= len(ref_ss) or pair.pred_index >= len(pred_ss):
            continue
        ref_label = ref_ss[pair.ref_index]
        pred_label = pred_ss[pair.pred_index]
        if ref_label is None or pred_label is None:
            continue
        comparisons.append(1.0 if ref_label == pred_label else 0.0)
    return _safe_mean(comparisons)


def _compute_radius_of_gyration(
    pred_chain: _StructureChain,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Optional[float]:
    """Compute radius of gyration for the transformed predicted chain CA trace."""
    if not pred_chain.residues:
        return None
    coords = np.asarray([_residue_ca_coord(residue) for residue in pred_chain.residues], dtype=float)
    coords = _transform_coords(coords, rotation, translation)
    centroid = np.mean(coords, axis=0)
    return float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))


def _compute_exposed_hydrophobics(
    pred_chain: _StructureChain,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Optional[float]:
    """Approximate exposed hydrophobic fraction using low local CA packing density."""
    if not pred_chain.residues:
        return None
    coords = np.asarray([_residue_ca_coord(residue) for residue in pred_chain.residues], dtype=float)
    coords = _transform_coords(coords, rotation, translation)
    aas = [_residue_to_aa(residue) for residue in pred_chain.residues]
    hydrophobic_indices = [idx for idx, aa in enumerate(aas) if aa in _HYDROPHOBIC_AAS]
    if not hydrophobic_indices:
        return None

    exposed = 0
    for idx in hydrophobic_indices:
        distances = np.linalg.norm(coords - coords[idx], axis=1)
        neighbor_count = int(np.sum((distances <= 10.0) & (distances > 0.0)))
        if neighbor_count < 8:
            exposed += 1
    return float(exposed / len(hydrophobic_indices))


def _compute_confidence_weighted_rmsd(
    aligned_pairs: Sequence[_AlignedResiduePair],
    per_residue_distances: Sequence[float],
) -> Optional[float]:
    """Compute RMSD weighted by predicted per-residue confidence when available."""
    weighted_terms: List[float] = []
    weights: List[float] = []
    for pair, distance in zip(aligned_pairs, per_residue_distances):
        try:
            bfactor = float(pair.pred_residue["CA"].get_bfactor())
        except (TypeError, ValueError):
            continue
        if not np.isfinite(bfactor):
            continue
        weight = float(np.clip(bfactor, 0.0, 100.0) / 100.0)
        if weight <= 0.0:
            continue
        weights.append(weight)
        weighted_terms.append(weight * (float(distance) ** 2))
    if not weights or sum(weights) <= 0:
        return None
    return float(np.sqrt(sum(weighted_terms) / sum(weights)))


def _candidate_confidence_roots(cache_root: Path, protein_id: str, predicted_path: Path) -> List[Path]:
    """Collect plausible directories containing predictor confidence sidecars."""
    roots: List[Path] = []
    for root in (
        predicted_path.parent,
        predicted_path.parent.parent,
        cache_root / "boltz_runs" / protein_id,
        cache_root / "protenix_runs" / protein_id / "output",
        cache_root / "protenix_runs" / protein_id,
    ):
        if root.exists() and root not in roots:
            roots.append(root)
    return roots


def _coerce_numeric_matrix(value: Any) -> Optional[np.ndarray]:
    """Convert a nested numeric payload into a finite 2D array if possible."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or array.size == 0:
        return None
    if not np.isfinite(array).any():
        return None
    return array


def _recursive_find_numeric(payload: Any, target_keys: set[str]) -> List[float]:
    """Collect numeric values from nested mappings for the requested keys."""
    matches: List[float] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = str(key).lower()
            if key_str in target_keys and isinstance(value, (int, float)):
                matches.append(float(value))
            matches.extend(_recursive_find_numeric(value, target_keys))
    elif isinstance(payload, list):
        for item in payload:
            matches.extend(_recursive_find_numeric(item, target_keys))
    return matches


def _recursive_find_matrix(payload: Any, target_keys: set[str]) -> Optional[np.ndarray]:
    """Locate the first 2D numeric matrix under any of the requested keys."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = str(key).lower()
            if key_str in target_keys:
                array = _coerce_numeric_matrix(value)
                if array is not None:
                    return array
            array = _recursive_find_matrix(value, target_keys)
            if array is not None:
                return array
    elif isinstance(payload, list):
        for item in payload:
            array = _recursive_find_matrix(item, target_keys)
            if array is not None:
                return array
    return None


def _load_confidence_payloads(search_roots: Sequence[Path]) -> List[dict]:
    """Load nearby JSON payloads that may contain predictor confidence summaries."""
    payloads: List[dict] = []
    seen_paths: set[Path] = set()
    for root in search_roots:
        candidate_paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
        for path in candidate_paths:
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                payloads.append(payload)
    return payloads


def _resolve_backend_prediction_path(
    *,
    cache_root: Path,
    protein_id: str,
    predicted_path: Path,
    model_key: str,
) -> Path:
    """Recover the backend-native structure path so confidence sidecars can be matched reliably."""
    if predicted_path.parent != cache_root:
        return predicted_path

    if model_key == "boltz2":
        job_dir = cache_root / "boltz_runs" / protein_id
        return _locate_boltz_pdb(job_dir=job_dir, repo_path=None, protein_id=protein_id, cache_root=cache_root) or predicted_path

    if model_key == "protenix":
        output_root = cache_root / "protenix_runs" / protein_id / "output"
        return _locate_protenix_cif(output_root, protein_id) or predicted_path

    return predicted_path


def _tokenize_identifier(value: str) -> set[str]:
    """Split an identifier into lowercase alphanumeric tokens."""
    return {token for token in re.split(r"[^a-z0-9]+", value.lower()) if token}


def _extract_index_token(stem: str, label: str) -> Optional[str]:
    """Return a numeric token for identifiers like ``sample_1`` or ``rank-001``."""
    match = re.search(rf"(?:^|[_-]){re.escape(label)}[_-]?(\d+)(?:$|[_-])", stem.lower())
    return match.group(1) if match else None


def _confidence_json_match_score(
    *,
    json_path: Path,
    predicted_path: Path,
    protein_id: str,
    model_key: str,
) -> int:
    """Score how likely a JSON sidecar belongs to the selected predicted structure."""
    json_stem = json_path.stem.lower()
    predicted_stem = predicted_path.stem.lower()
    json_tokens = _tokenize_identifier(json_stem)
    predicted_tokens = _tokenize_identifier(predicted_stem)
    protein_tokens = _tokenize_identifier(protein_id)

    score = 0
    if json_path.parent == predicted_path.parent:
        score += 100
    if json_stem == predicted_stem:
        score += 200
    elif predicted_stem in json_stem:
        score += 120

    score += 10 * len(json_tokens & predicted_tokens)
    score += 6 * len(json_tokens & protein_tokens)

    for label in ("sample", "rank", "model"):
        predicted_index = _extract_index_token(predicted_stem, label)
        if predicted_index and label in json_tokens and predicted_index in json_tokens:
            score += 25

    if model_key == "protenix" and {"summary", "confidence"} <= json_tokens:
        score += 15

    return score


def _sidecar_match_score(
    *,
    sidecar_path: Path,
    predicted_path: Path,
    protein_id: str,
    model_key: str,
) -> int:
    """Score how likely an auxiliary sidecar belongs to the selected predicted structure."""
    sidecar_stem = sidecar_path.stem.lower()
    predicted_stem = predicted_path.stem.lower()
    sidecar_tokens = _tokenize_identifier(sidecar_stem)
    predicted_tokens = _tokenize_identifier(predicted_stem)
    protein_tokens = _tokenize_identifier(protein_id)

    score = 0
    if sidecar_path.parent == predicted_path.parent:
        score += 100
    if sidecar_stem == predicted_stem:
        score += 200
    elif predicted_stem in sidecar_stem:
        score += 120

    score += 10 * len(sidecar_tokens & predicted_tokens)
    score += 6 * len(sidecar_tokens & protein_tokens)

    for label in ("sample", "rank", "model"):
        predicted_index = _extract_index_token(predicted_stem, label)
        if predicted_index and label in sidecar_tokens and predicted_index in sidecar_tokens:
            score += 25

    if model_key == "protenix" and {"summary", "confidence"} <= sidecar_tokens:
        score += 15
    if "pae" in sidecar_tokens:
        score += 20

    return score


def _preferred_confidence_json_paths(predicted_path: Path, model_key: str) -> List[Path]:
    """Return exact confidence sidecars that some backends emit for a chosen structure."""
    preferred_paths: List[Path] = []

    if model_key == "boltz2":
        confidence_path = predicted_path.with_name(f"confidence_{predicted_path.stem}.json")
        if confidence_path.exists():
            preferred_paths.append(confidence_path)

    if model_key == "protenix":
        stem = predicted_path.stem
        sample_marker = "_sample_"
        if sample_marker in stem:
            prefix, sample_suffix = stem.rsplit(sample_marker, 1)
            summary_path = predicted_path.with_name(f"{prefix}_summary_confidence_sample_{sample_suffix}.json")
            if summary_path.exists():
                preferred_paths.append(summary_path)

    return preferred_paths


def _preferred_pae_npz_paths(predicted_path: Path, model_key: str) -> List[Path]:
    """Return exact PAE sidecars that some backends emit for a chosen structure."""
    preferred_paths: List[Path] = []

    if model_key == "boltz2":
        pae_path = predicted_path.with_name(f"pae_{predicted_path.stem}.npz")
        if pae_path.exists():
            preferred_paths.append(pae_path)

    return preferred_paths


def _load_ranked_confidence_payloads(
    *,
    search_roots: Sequence[Path],
    predicted_path: Path,
    protein_id: str,
    model_key: str,
) -> Tuple[List[dict], List[dict]]:
    """Load matched confidence JSON payloads first, with a broad fallback for older layouts."""
    candidate_paths: List[Path] = []
    seen_paths: set[Path] = set()
    for path in _preferred_confidence_json_paths(predicted_path, model_key):
        if path in seen_paths:
            continue
        seen_paths.add(path)
        candidate_paths.append(path)
    for root in search_roots:
        for path in sorted(root.rglob("*.json")):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            candidate_paths.append(path)

    prioritized_paths: List[Path] = []
    fallback_paths: List[Path] = []
    scored_paths = sorted(
        (
            (
                _sidecar_match_score(
                    sidecar_path=path,
                    predicted_path=predicted_path,
                    protein_id=protein_id,
                    model_key=model_key,
                ),
                path,
            )
            for path in candidate_paths
        ),
        key=lambda item: (-item[0], str(item[1])),
    )
    for score, path in scored_paths:
        if score > 0:
            prioritized_paths.append(path)
        else:
            fallback_paths.append(path)

    return _load_confidence_payloads(prioritized_paths), _load_confidence_payloads(fallback_paths)


def _load_pae_matrices(npz_paths: Sequence[Path]) -> List[np.ndarray]:
    """Load PAE matrices from NPZ sidecars when available."""
    matrices: List[np.ndarray] = []
    for path in npz_paths:
        try:
            with np.load(path) as payload:
                candidate_keys = [key for key in ("pae", "predicted_aligned_error", "arr_0") if key in payload.files]
                candidate_keys.extend(key for key in payload.files if key not in candidate_keys)
                for key in candidate_keys:
                    array = _coerce_numeric_matrix(payload[key])
                    if array is not None:
                        matrices.append(array)
                        break
        except (OSError, ValueError):
            continue
    return matrices


def _load_ranked_pae_matrices(
    *,
    search_roots: Sequence[Path],
    predicted_path: Path,
    protein_id: str,
    model_key: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load matched PAE NPZ sidecars first, with a broad fallback for older layouts."""
    candidate_paths: List[Path] = []
    seen_paths: set[Path] = set()
    for path in _preferred_pae_npz_paths(predicted_path, model_key):
        if path in seen_paths:
            continue
        seen_paths.add(path)
        candidate_paths.append(path)
    for root in search_roots:
        for path in sorted(root.rglob("*.npz")):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            candidate_paths.append(path)

    prioritized_paths: List[Path] = []
    fallback_paths: List[Path] = []
    scored_paths = sorted(
        (
            (
                _sidecar_match_score(
                    sidecar_path=path,
                    predicted_path=predicted_path,
                    protein_id=protein_id,
                    model_key=model_key,
                ),
                path,
            )
            for path in candidate_paths
        ),
        key=lambda item: (-item[0], str(item[1])),
    )
    for score, path in scored_paths:
        if score > 0:
            prioritized_paths.append(path)
        else:
            fallback_paths.append(path)

    return _load_pae_matrices(prioritized_paths), _load_pae_matrices(fallback_paths)


def _extract_backend_confidence_metrics(
    *,
    cache_root: Path,
    protein_id: str,
    predicted_path: Path,
    model_key: str,
    local_indices: Sequence[int],
) -> Dict[str, Optional[float]]:
    """Extract backend-side confidence metrics such as PAE mean/local and pTM."""
    source_prediction_path = _resolve_backend_prediction_path(
        cache_root=cache_root,
        protein_id=protein_id,
        predicted_path=predicted_path,
        model_key=model_key,
    )
    search_roots = _candidate_confidence_roots(cache_root, protein_id, source_prediction_path)
    prioritized_payloads, fallback_payloads = _load_ranked_confidence_payloads(
        search_roots=search_roots,
        predicted_path=source_prediction_path,
        protein_id=protein_id,
        model_key=model_key,
    )
    prioritized_pae_matrices, fallback_pae_matrices = _load_ranked_pae_matrices(
        search_roots=search_roots,
        predicted_path=source_prediction_path,
        protein_id=protein_id,
        model_key=model_key,
    )

    pae_mean = None
    pae_local = None
    ptm = None

    for payloads in (prioritized_payloads, fallback_payloads):
        for payload in payloads:
            if ptm is None:
                ptm_matches = _recursive_find_numeric(payload, {"ptm"})
                if ptm_matches:
                    ptm = float(ptm_matches[0])

            if pae_mean is None or pae_local is None:
                matrix = _recursive_find_matrix(payload, {"pae", "predicted_aligned_error"})
                if matrix is not None:
                    if pae_mean is None:
                        pae_mean = float(np.nanmean(matrix))
                    if pae_local is None and local_indices:
                        valid_indices = [
                            idx for idx in local_indices if 0 <= idx < matrix.shape[0] and idx < matrix.shape[1]
                        ]
                        if valid_indices:
                            local_matrix = matrix[np.ix_(valid_indices, valid_indices)]
                            pae_local = float(np.nanmean(local_matrix))

            if pae_mean is None:
                pae_mean_matches = _recursive_find_numeric(payload, {"pae_mean", "mean_pae"})
                if pae_mean_matches:
                    pae_mean = float(pae_mean_matches[0])

        if ptm is not None and pae_mean is not None and (pae_local is not None or not local_indices):
            break

    for matrices in (prioritized_pae_matrices, fallback_pae_matrices):
        for matrix in matrices:
            if pae_mean is None:
                pae_mean = float(np.nanmean(matrix))
            if pae_local is None and local_indices:
                valid_indices = [idx for idx in local_indices if 0 <= idx < matrix.shape[0] and idx < matrix.shape[1]]
                if valid_indices:
                    local_matrix = matrix[np.ix_(valid_indices, valid_indices)]
                    pae_local = float(np.nanmean(local_matrix))

        if pae_mean is not None and (pae_local is not None or not local_indices):
            break

    return {
        "structure_pae_mean": pae_mean,
        "structure_pae_local": pae_local,
        "structure_ptm": ptm if model_key in {"protenix", "boltz2"} else None,
    }


def _extract_chain_plddt(
    predicted_chain: _StructureChain,
) -> Optional[float]:
    """Return the mean CA B-factor for a predicted protein chain as a proxy for pLDDT."""
    values: List[float] = []
    for residue in predicted_chain.residues:
        if "CA" not in residue:
            continue
        try:
            bfactor = float(residue["CA"].get_bfactor())
        except (TypeError, ValueError):
            continue
        if np.isfinite(bfactor):
            values.append(bfactor)
    if not values:
        return None
    return float(np.mean(values))


def _extract_structure_plddt(
    predicted_path: Path,
    *,
    model_key: str,
    target_sequence: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
) -> Optional[float]:
    """Extract a prediction-level pLDDT, preferring structure B-factors and backend metadata as fallback."""
    try:
        pred_structure = _load_structure(predicted_path, label="pred")
    except Exception as exc:  # pragma: no cover - parsing errors depend on input data
        logger.warning("Failed to parse structure file for pLDDT extraction: %s", exc)
    else:
        pred_chain = _select_best_chain(
            _collect_structure_chains(pred_structure),
            preferred_chain_id=predicted_chain_id,
            target_sequence=target_sequence,
            label="predicted",
        )
        if pred_chain is not None:
            plddt = _extract_chain_plddt(pred_chain)
            if plddt is not None:
                return plddt

    if model_key == "protenix":
        return _load_protenix_plddt(predicted_path)
    return None


class _ChainSelect(Select):
    """Select a single model/chain when exporting a temporary structure."""

    def __init__(self, model_id: Any, chain_id: str):
        self.model_id = model_id
        self.chain_id = chain_id

    def accept_model(self, model):
        return 1 if model.id == self.model_id else 0

    def accept_chain(self, chain):
        return 1 if str(chain.id) == self.chain_id else 0

    def accept_residue(self, residue):
        return 1 if _residue_to_aa(residue) is not None else 0


def _export_chain_to_pdb(structure: Any, chain: _StructureChain, output_path: Path) -> None:
    """Write the selected chain to a temporary PDB for external alignment tools."""
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(output_path), _ChainSelect(chain.model_id, chain.chain_id))


def _compute_ca_rmsd(
    predicted_path: Path,
    reference_path: Path,
    *,
    target_sequence: Optional[str] = None,
    reference_chain_id: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
) -> Optional[float]:
    """Return RMSD between predicted and reference structures using sequence-mapped CA atoms."""
    try:
        ref_structure = _load_structure(reference_path, label="ref")
        pred_structure = _load_structure(predicted_path, label="pred")
    except Exception as exc:  # pragma: no cover - parsing errors depend on input data
        logger.error("Failed to parse structure files for RMSD: %s", exc)
        return None

    ref_chain, pred_chain = _select_chain_pair(
        ref_structure,
        pred_structure,
        target_sequence=target_sequence,
        reference_chain_id=reference_chain_id,
        predicted_chain_id=predicted_chain_id,
    )
    if ref_chain is None or pred_chain is None:
        logger.warning("Missing protein chains in structures; cannot compute RMSD.")
        return None

    ref_atoms, pred_atoms = _collect_aligned_ca_atoms(ref_chain, pred_chain)

    if not ref_atoms or not pred_atoms:
        logger.warning("Missing aligned CA atoms in structures; cannot compute RMSD.")
        return None

    sup = Superimposer()
    sup.set_atoms(ref_atoms, pred_atoms)
    return float(sup.rms)


def _resolve_tmalign_binary(tmalign_binary: str) -> Optional[str]:
    """Resolve a TM-align executable name or explicit path."""
    requested = Path(tmalign_binary)
    names_to_try = [requested.name]
    if requested.name == "TM-align":
        names_to_try.extend(["TMalign", "tmalign"])
    elif requested.name == "TMalign":
        names_to_try.extend(["TM-align", "tmalign"])

    seen_paths: set[Path] = set()
    candidates: List[Path] = []
    for name in names_to_try:
        binary = shutil.which(name)
        if binary:
            path = Path(binary)
            if path not in seen_paths:
                seen_paths.add(path)
                candidates.append(path)

        if requested.parent != Path("."):
            path = requested.with_name(name)
            if path not in seen_paths:
                seen_paths.add(path)
                candidates.append(path)

        path = Path(name)
        if path not in seen_paths:
            seen_paths.add(path)
            candidates.append(path)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return str(candidate.resolve())
    return None


def _extract_tmalign_score(stdout: str) -> Optional[float]:
    """Extract the TM-score normalized by Chain_2 length from TM-align output."""
    match = re.search(
        r"TM-score=\s*([0-9.]+)\s+\(if normalized by length of Chain_2",
        stdout,
    )
    if match:
        return float(match.group(1))
    return None


def _compute_tm_align_score(
    predicted_path: Path,
    reference_path: Path,
    *,
    target_sequence: Optional[str] = None,
    tmalign_binary: str = "TM-align",
    reference_chain_id: Optional[str] = None,
    predicted_chain_id: Optional[str] = None,
) -> Optional[float]:
    """Run TM-align on the selected chain pair and return the reference-normalized TM-score."""
    binary = _resolve_tmalign_binary(tmalign_binary)
    if not binary:
        logger.warning("TM-align binary '%s' was not found; skipping TM-score.", tmalign_binary)
        return None

    try:
        ref_structure = _load_structure(reference_path, label="ref")
        pred_structure = _load_structure(predicted_path, label="pred")
    except Exception as exc:  # pragma: no cover - parsing errors depend on input data
        logger.error("Failed to parse structure files for TM-align: %s", exc)
        return None

    ref_chain, pred_chain = _select_chain_pair(
        ref_structure,
        pred_structure,
        target_sequence=target_sequence,
        reference_chain_id=reference_chain_id,
        predicted_chain_id=predicted_chain_id,
    )
    if ref_chain is None or pred_chain is None:
        logger.warning("Missing protein chains in structures; cannot compute TM-score.")
        return None

    with tempfile.TemporaryDirectory(prefix="tmalign_") as tmpdir:
        pred_chain_path = Path(tmpdir) / "pred_chain.pdb"
        ref_chain_path = Path(tmpdir) / "ref_chain.pdb"
        _export_chain_to_pdb(pred_structure, pred_chain, pred_chain_path)
        _export_chain_to_pdb(ref_structure, ref_chain, ref_chain_path)
        result = subprocess.run(
            [binary, str(pred_chain_path), str(ref_chain_path)],
            capture_output=True,
            text=True,
            check=False,
        )

    if result.returncode != 0:
        logger.warning("TM-align failed with exit code %s: %s", result.returncode, result.stderr.strip())
        return None

    tm_score = _extract_tmalign_score(result.stdout)
    if tm_score is None:
        logger.warning("Unable to parse TM-align output for TM-score.")
    return tm_score


def _load_structure(path: Path, label: str):
    """Load PDB or mmCIF structure using a parser appropriate for the suffix."""
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        try:
            return MMCIFParser(QUIET=True).get_structure(label, path)
        except Exception:
            return PDBParser(QUIET=True).get_structure(label, path)
    return PDBParser(QUIET=True).get_structure(label, path)


def _read_fasta_records(path: Path) -> List[str]:
    records: List[str] = []
    current: List[str] = []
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


def _load_fasta_headers_by_sequence(path: Path) -> Dict[str, List[str]]:
    """Load FASTA headers keyed by sequence, preserving order for duplicate sequences."""
    headers_by_sequence: Dict[str, List[str]] = {}
    if not path.exists():
        return headers_by_sequence

    current_header: Optional[str] = None
    seq_chunks: List[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None and seq_chunks:
                    sequence = "".join(seq_chunks)
                    headers_by_sequence.setdefault(sequence, []).append(current_header)
                current_header = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line)

    if current_header is not None and seq_chunks:
        sequence = "".join(seq_chunks)
        headers_by_sequence.setdefault(sequence, []).append(current_header)
    return headers_by_sequence


def _load_decoded_names_by_sequence(raw_csv_path: Path) -> Dict[str, List[str]]:
    """Load decoded sequence names from the raw decoder CSV, preserving row order."""
    names_by_sequence: Dict[str, List[str]] = {}
    if not raw_csv_path.exists():
        return names_by_sequence
    with raw_csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sequence = str(row.get("full_seq") or "")
            sequence_name = str(row.get("sequence_name") or "")
            if sequence and sequence_name:
                names_by_sequence.setdefault(sequence, []).append(sequence_name)
    return names_by_sequence


def compute_metrics(
    all_results,
    ligandmpnn_outputs,
    output_dir,
    *,
    scoring_contexts: Optional[List[Dict[str, Any]]] = None,
    raw_csv_name: str = "decoded_sequences_raw.csv",
    fasta_name: str = "decoded_sequences.fasta",
    output_filename: str = "decoded_sequences_metrics.csv",
) -> pd.DataFrame:
    """
    Compute evaluation metrics for decoded sequences and prepend baseline/reference rows.
    all_results: List of decoded sequences and associated scores from LigandMPNN.
    ligandmpnn_outputs: List of (fasta_path, npz_path) tuples from LigandMPNN output.
    output_dir: Directory to save any output files.
    Returns a DataFrame with computed metrics.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_results = []
    results_by_idx = dict(all_results)

    for idx, (fasta_path, npz_path) in enumerate(ligandmpnn_outputs, 1):
        fasta_path = Path(fasta_path)
        npz_path = Path(npz_path)
        scoring_ctx = scoring_contexts[idx - 1] if scoring_contexts and idx - 1 < len(scoring_contexts) else None
        decode_log_probs = None
        if scoring_ctx:
            log_probs = scoring_ctx.get("log_probs")
            if log_probs is None:
                raise ValueError(f"Missing scoring log_probs for LigandMPNN output #{idx}")
            if isinstance(log_probs, np.ndarray) and log_probs.ndim == 3 and log_probs.shape[0] == 1:
                log_probs = log_probs.squeeze(0)
            wildtype_seq = str(scoring_ctx.get("wildtype_seq") or "")
            comparison_optimal_seq = str(scoring_ctx.get("optimal_seq") or wildtype_seq)
            decode_log_probs = scoring_ctx.get("decode_log_probs")
            if isinstance(decode_log_probs, np.ndarray) and decode_log_probs.ndim == 3 and decode_log_probs.shape[0] == 1:
                decode_log_probs = decode_log_probs.squeeze(0)
            if not wildtype_seq:
                raise ValueError(f"Missing scoring wildtype_seq for LigandMPNN output #{idx}")
        else:
            log_probs = np.load(npz_path)["log_probs"]
            if log_probs.ndim == 3 and log_probs.shape[0] == 1:
                log_probs = log_probs.squeeze(0)
            fasta_records = _read_fasta_records(fasta_path)
            if len(fasta_records) >= 2:
                wildtype_seq, comparison_optimal_seq = fasta_records[0], fasta_records[1]
            elif len(fasta_records) == 1:
                wildtype_seq = comparison_optimal_seq = fasta_records[0]
            else:
                continue

        probs = np.exp(log_probs)
        expected_len = int(log_probs.shape[0]) if isinstance(log_probs, np.ndarray) and log_probs.ndim >= 1 else 0
        decode_probs = None
        decode_optimal_seq = None
        if isinstance(decode_log_probs, np.ndarray):
            decode_probs = np.exp(decode_log_probs)
            decode_optimal_seq = optimal_sequence_from_log_probs(decode_log_probs)
        if scoring_ctx:
            mpnn_reference_seq = comparison_optimal_seq
        else:
            fasta_records = _read_fasta_records(fasta_path)
            if len(fasta_records) >= 2:
                mpnn_reference_seq = fasta_records[1]
            elif len(fasta_records) == 1:
                mpnn_reference_seq = fasta_records[0]
            else:
                mpnn_reference_seq = comparison_optimal_seq
        mpnn_argmax_seq = mpnn_argmax_sequence(log_probs)

        # Find best_seqs for this LigandMPNN run
        best_seqs = results_by_idx.get(idx, [])
        decoded_names_by_sequence = _load_decoded_names_by_sequence(output_dir / raw_csv_name)
        if not decoded_names_by_sequence:
            decoded_names_by_sequence = _load_fasta_headers_by_sequence(output_dir / fasta_name)
        decoded_name_index: Dict[str, int] = {}

        # Normalize best_seqs into (sequence, score, start_node, start_pos) tuples regardless of structure
        normalized_seqs = []
        for entry in best_seqs:
            # Case (a): entry is a sequence string
            if isinstance(entry, str):
                if entry:
                    normalized_seqs.append((entry, None, None, None))
            # Case (b): entry is a dict with keys like "sequence" and "score"
            elif isinstance(entry, dict):
                seq = entry.get("sequence") or entry.get("seq") or entry.get("decoded_seq")
                score = entry.get("score") or entry.get("prob") or None
                start_node = entry.get("start_node")
                start_pos = entry.get("start_pos")
                if seq:
                    normalized_seqs.append((seq, score, start_node, start_pos))
            # Case (c): entry is a tuple/list, e.g. (sequence, score)
            elif isinstance(entry, (tuple, list)) and len(entry) >= 1:
                seq = entry[0]
                score = entry[1] if len(entry) > 1 else None
                start_node = entry[2] if len(entry) > 2 else None
                start_pos = entry[3] if len(entry) > 3 else None
                if seq:
                    normalized_seqs.append((seq, score, start_node, start_pos))
            else:
                logger.warning(f"Unexpected best_seqs entry format: {type(entry)}")
                continue

        mpnn_reference_mean_logprob = sequence_mean_logprob(mpnn_reference_seq, log_probs)
        mpnn_argmax_mean_logprob = sequence_mean_logprob(mpnn_argmax_seq, log_probs)
        wildtype_entropy_norm = sequence_shannon_entropy_normalized(wildtype_seq)
        wildtype_homopolymer_run = longest_homopolymer_run_length(wildtype_seq)
        wildtype_homopolymer_fraction = longest_homopolymer_run_fraction(wildtype_seq)
        wildtype_complexity = sequence_complexity_score(wildtype_seq)
        fasta_stem = fasta_path.stem

        def prediction_name_for_row(
            *,
            sequence_label: str,
            sequence: str,
            seq_index: Optional[int],
            decoded_name: Optional[str] = None,
        ) -> Optional[str]:
            if sequence_label == "decoded":
                if decoded_name:
                    return decoded_name
                sequence_title = (
                    f"{fasta_stem}_{seq_index:03d}" if seq_index is not None else fasta_stem
                )
                return _build_prediction_id(sequence, sequence_title=sequence_title)
            if sequence_label == "mpnn_reference":
                return _build_prediction_id(sequence, sequence_title=f"{fasta_stem}_mpnn_reference")
            if sequence_label == "mpnn_argmax":
                return _build_prediction_id(sequence, sequence_title=f"{fasta_stem}_mpnn_argmax")
            return None

        def build_metrics_row(
            *,
            sequence_label: str,
            sequence: str,
            seq_index: Optional[int],
            sequence_name: Optional[str],
            decoding_score: Optional[float],
            start_node: Optional[str],
            start_pos: Optional[int],
        ) -> Dict[str, Any]:
            mean_logprob = sequence_mean_logprob(sequence, log_probs)
            needle_vs_wildtype = needle_like_alignment_summary(sequence, wildtype_seq)
            entropy_norm = sequence_shannon_entropy_normalized(sequence)
            homopolymer_run = longest_homopolymer_run_length(sequence)
            homopolymer_fraction = longest_homopolymer_run_fraction(sequence)
            complexity = sequence_complexity_score(sequence)
            metrics_results.append({
                "ligandmpnn_run": idx,
                "seq_index": seq_index,
                "sequence_name": sequence_name,
                "sequence_label": sequence_label,
                "sequence": sequence,
                "seq_length": len(sequence),
                "expected_seq_length": expected_len,
                "seq_length_delta": len(sequence) - expected_len,
                "length_matches_reference": len(sequence) == expected_len,
                "decoding_score": decoding_score,
                "start_node": start_node,
                "start_pos": start_pos,
                "sequence_recovery_vs_wildtype": positional_identity(sequence, wildtype_seq),
                "needle_score_vs_wildtype": needle_vs_wildtype["score"],
                "needle_score_norm_vs_wildtype": needle_vs_wildtype["normalized_score"],
                "needle_identity_vs_wildtype": needle_vs_wildtype["identity"],
                "needle_similarity_vs_wildtype": needle_vs_wildtype["similarity"],
                "needle_gap_fraction_vs_wildtype": needle_vs_wildtype["gap_fraction"],
                "sequence_entropy_norm": entropy_norm,
                "sequence_longest_homopolymer_run": homopolymer_run,
                "sequence_longest_homopolymer_fraction": homopolymer_fraction,
                "sequence_complexity_score": complexity,
                "wildtype_sequence_entropy_norm": wildtype_entropy_norm,
                "wildtype_sequence_longest_homopolymer_run": wildtype_homopolymer_run,
                "wildtype_sequence_longest_homopolymer_fraction": wildtype_homopolymer_fraction,
                "wildtype_sequence_complexity_score": wildtype_complexity,
                "delta_sequence_entropy_norm_vs_wildtype": (
                    entropy_norm - wildtype_entropy_norm
                    if pd.notna(entropy_norm) and pd.notna(wildtype_entropy_norm)
                    else np.nan
                ),
                "delta_sequence_longest_homopolymer_run_vs_wildtype": (
                    homopolymer_run - wildtype_homopolymer_run
                    if pd.notna(homopolymer_run) and pd.notna(wildtype_homopolymer_run)
                    else np.nan
                ),
                "delta_sequence_longest_homopolymer_fraction_vs_wildtype": (
                    homopolymer_fraction - wildtype_homopolymer_fraction
                    if pd.notna(homopolymer_fraction) and pd.notna(wildtype_homopolymer_fraction)
                    else np.nan
                ),
                "delta_sequence_complexity_score_vs_wildtype": (
                    complexity - wildtype_complexity
                    if pd.notna(complexity) and pd.notna(wildtype_complexity)
                    else np.nan
                ),
                "sequence_recovery_vs_mpnn_reference": positional_identity(sequence, mpnn_reference_seq),
                "sequence_recovery_vs_mpnn_argmax": positional_identity(sequence, mpnn_argmax_seq),
                "highconf_recovery_vs_mpnn_reference_p90": high_confidence_recovery(
                    sequence,
                    mpnn_reference_seq,
                    probs,
                    threshold=0.9,
                ),
                "mean_logprob": mean_logprob,
                "perplexity": sequence_perplexity(sequence, log_probs),
                "delta_mean_logprob_vs_mpnn_reference": (
                    mean_logprob - mpnn_reference_mean_logprob
                    if pd.notna(mean_logprob) and pd.notna(mpnn_reference_mean_logprob)
                    else np.nan
                ),
                "delta_mean_logprob_vs_mpnn_argmax": (
                    mean_logprob - mpnn_argmax_mean_logprob
                    if pd.notna(mean_logprob) and pd.notna(mpnn_argmax_mean_logprob)
                    else np.nan
                ),
            })
            return metrics_results[-1]

        build_metrics_row(
            sequence_label="wildtype",
            sequence=wildtype_seq,
            seq_index=None,
            sequence_name=None,
            decoding_score=None,
            start_node=None,
            start_pos=None,
        )
        build_metrics_row(
            sequence_label="mpnn_reference",
            sequence=mpnn_reference_seq,
            seq_index=None,
            sequence_name=prediction_name_for_row(
                sequence_label="mpnn_reference",
                sequence=mpnn_reference_seq,
                seq_index=None,
            ),
            decoding_score=None,
            start_node=None,
            start_pos=None,
        )
        build_metrics_row(
            sequence_label="mpnn_argmax",
            sequence=mpnn_argmax_seq,
            seq_index=None,
            sequence_name=prediction_name_for_row(
                sequence_label="mpnn_argmax",
                sequence=mpnn_argmax_seq,
                seq_index=None,
            ),
            decoding_score=None,
            start_node=None,
            start_pos=None,
        )

        for i, (seq, score, start_node, start_pos) in enumerate(normalized_seqs, 1):
            matching_names = decoded_names_by_sequence.get(seq, [])
            next_idx = decoded_name_index.get(seq, 0)
            decoded_name = None
            if next_idx < len(matching_names):
                decoded_name = matching_names[next_idx]
                decoded_name_index[seq] = next_idx + 1
            build_metrics_row(
                sequence_label="decoded",
                sequence=seq,
                seq_index=i,
                sequence_name=prediction_name_for_row(
                    sequence_label="decoded",
                    sequence=seq,
                    seq_index=i,
                    decoded_name=decoded_name,
                ),
                decoding_score=score,
                start_node=start_node,
                start_pos=start_pos,
            )

    metrics_df = pd.DataFrame(metrics_results)
    column_order = [
        "ligandmpnn_run",
        "sequence_label",
        "seq_index",
        "sequence_name",
        "seq_length",
        "expected_seq_length",
        "seq_length_delta",
        "length_matches_reference",
        "decoding_score",
        "start_node",
        "start_pos",
        "sequence_recovery_vs_wildtype",
        "needle_score_vs_wildtype",
        "needle_score_norm_vs_wildtype",
        "needle_identity_vs_wildtype",
        "needle_similarity_vs_wildtype",
        "needle_gap_fraction_vs_wildtype",
        "sequence_entropy_norm",
        "sequence_longest_homopolymer_run",
        "sequence_longest_homopolymer_fraction",
        "sequence_complexity_score",
        "wildtype_sequence_entropy_norm",
        "wildtype_sequence_longest_homopolymer_run",
        "wildtype_sequence_longest_homopolymer_fraction",
        "wildtype_sequence_complexity_score",
        "delta_sequence_entropy_norm_vs_wildtype",
        "delta_sequence_longest_homopolymer_run_vs_wildtype",
        "delta_sequence_longest_homopolymer_fraction_vs_wildtype",
        "delta_sequence_complexity_score_vs_wildtype",
        "sequence_recovery_vs_mpnn_reference",
        "sequence_recovery_vs_mpnn_argmax",
        "highconf_recovery_vs_mpnn_reference_p90",
        "mean_logprob",
        "perplexity",
        "delta_mean_logprob_vs_mpnn_reference",
        "delta_mean_logprob_vs_mpnn_argmax",
        "sequence",
    ]
    metrics_df = metrics_df[column_order]
    metrics_csv = output_dir / output_filename
    metrics_df.to_csv(metrics_csv, index=False)
    logger.info(f"Saved decoded sequence metrics to: {metrics_csv}")

    return metrics_df
