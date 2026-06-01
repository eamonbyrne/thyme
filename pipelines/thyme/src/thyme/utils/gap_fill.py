from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np


def normalize_log_probs_shape(
    log_probs: np.ndarray,
    target_len: int,
    aa_dim: int = 20,
    allow_extra_channel: bool = True,
    allow_length_mismatch: bool = False,
) -> np.ndarray:
    """
    Normalize LigandMPNN log_probs to shape (target_len, aa_dim).

    Handles common cases:
      - (target_len, aa_dim)
      - (1, target_len, aa_dim)
      - (target_len, aa_dim, 1)  # rare
    Also unwraps single-element object arrays.
    """
    arr = np.asarray(log_probs)
    if arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.item())

    # Squeeze leading singleton batch dimension (e.g., (1, L, 20) or (1, L, 21))
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            allowed_dims = {aa_dim}
            if allow_extra_channel:
                allowed_dims.add(aa_dim + 1)
            if arr.shape[2] not in allowed_dims:
                raise ValueError(
                    f"Unsupported log_probs last dimension {arr.shape[2]}; expected {sorted(allowed_dims)}."
                )
            arr = arr[0]
        elif arr.shape[2] == 1 and arr.shape[0] == target_len:
            arr = arr[:, :, 0]

    if arr.ndim != 2:
        raise ValueError(
            f"Unsupported log_probs shape {arr.shape}; expected (target_len, {aa_dim}) or (1, target_len, {aa_dim})."
        )

    # Handle transposed case (20, L) or (21, L)
    if arr.shape[0] in (aa_dim, aa_dim + 1) and arr.shape[1] == target_len:
        arr = arr.T

    allowed_widths = {aa_dim}
    if allow_extra_channel:
        allowed_widths.add(aa_dim + 1)

    if (not allow_length_mismatch and arr.shape[0] != target_len) or arr.shape[1] not in allowed_widths:
        raise ValueError(
            f"Normalized log_probs has shape {arr.shape}, "
            f"expected width in {sorted(allowed_widths)} and length {target_len}."
        )

    return arr


def expand_log_probs_to_uniprot(
    uniprot_seq: str,
    log_probs: np.ndarray,
    residue_map: List[Tuple[int, int]],
    gap_fill_mode: str = "neg_inf",
    gap_fill_value: Optional[float] = None,
) -> np.ndarray:
    """
    Expand LigandMPNN log_probs (PDB-ordered) into UniProt sequence space.

    Parameters
    ----------
    uniprot_seq : str
        Full UniProt sequence for length reference.
    log_probs : np.ndarray
        Array of shape (L_pdb, 20) containing per-position log-probabilities.
    residue_map : List[Tuple[int, int]]
        List of (pdb_residue_number, uniprot_residue_number) for the chain, ordered by PDB position.
    gap_fill_mode : str
        How to score UniProt positions not present in the structure:
          - "neg_inf": forbid (default)
          - "uniform": equal log-prob over 20 AAs
          - "zero": zero log-prob (exp = 1.0)
          - "custom": use gap_fill_value
    gap_fill_value : Optional[float]
        Used when gap_fill_mode == "custom".

    Returns
    -------
    np.ndarray
        Array of shape (len(uniprot_seq), 20) with mapped log_probs and gap filling.
    """
    aa_dim = log_probs.shape[1]
    if gap_fill_mode == "neg_inf":
        fill_value = -np.inf
    elif gap_fill_mode == "uniform":
        fill_value = np.log(1.0 / aa_dim)
    elif gap_fill_mode == "zero":
        fill_value = 0.0
    elif gap_fill_mode == "custom":
        if gap_fill_value is None:
            raise ValueError("gap_fill_mode 'custom' requires gap_fill_value.")
        fill_value = float(gap_fill_value)
    else:
        raise ValueError(f"Unknown gap_fill_mode: {gap_fill_mode}")

    full_log_probs = np.full((len(uniprot_seq), aa_dim), fill_value, dtype=log_probs.dtype)
    for row_idx, (_, unp_pos) in enumerate(residue_map):
        full_log_probs[unp_pos - 1, :] = log_probs[row_idx, :]

    return full_log_probs
