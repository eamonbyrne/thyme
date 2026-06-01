"""Helpers for applying fixed-residue overrides to activity matrices."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Tuple
import numpy as np

from .pdb_to_uniprot_variant_matrix import AA_TO_IDX

AA3_TO_AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def parse_fixed_residue_tokens(fixed_residues: object) -> Tuple[List[Tuple[str, int, str]], List[str]]:
    tokens: List[str] = []
    if isinstance(fixed_residues, (list, tuple)):
        for item in fixed_residues:
            if item is None:
                continue
            tokens.extend(str(item).split())
    else:
        tokens = str(fixed_residues).split()

    parsed: List[Tuple[str, int, str]] = []
    invalid: List[str] = []
    for token in tokens:
        t = token.strip()
        if not t:
            continue
        match = re.match(r"^([A-Za-z])(\d+)$", t)
        if not match:
            invalid.append(t)
            continue
        chain = match.group(1)
        pos = int(match.group(2))
        parsed.append((chain, pos, t))
    return parsed, invalid


def load_pdb_residue_identities(structure_path: Path) -> Dict[Tuple[str, int], str]:
    residues: Dict[Tuple[str, int], str] = {}
    with open(structure_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt_loc = line[16].strip()
            if alt_loc not in ("", "A"):
                continue
            resname = line[17:20].strip()
            chain_id = line[21].strip()
            resseq_raw = line[22:26].strip()
            if not chain_id or not resseq_raw:
                continue
            try:
                resseq = int(resseq_raw)
            except ValueError:
                continue
            aa1 = AA3_TO_AA1.get(resname)
            if not aa1:
                continue
            key = (chain_id, resseq)
            if key not in residues:
                residues[key] = aa1
    return residues


def apply_fixed_residue_overrides(
    activity_matrix,
    activity_meta: Dict[str, object],
    fixed_residues: object,
    structure_path: Path,
    pdb_id: str,
    uniprot_acc: str,
    get_pdb_to_uniprot_residue_map,
    logger,
    override_score: float = 0.95,
) -> None:
    if not fixed_residues or activity_matrix is None:
        return

    fixed_overrides = resolve_fixed_residue_overrides(
        fixed_residues=fixed_residues,
        structure_path=structure_path,
        pdb_id=pdb_id,
        uniprot_acc=uniprot_acc,
        get_pdb_to_uniprot_residue_map=get_pdb_to_uniprot_residue_map,
        logger=logger,
    )
    for override in fixed_overrides:
        unp_idx = int(override["uniprot_position"]) - 1
        aa_idx = int(override["aa_idx"])
        prev_score = float(activity_matrix[unp_idx, aa_idx])
        new_score = max(prev_score, override_score)
        activity_matrix[unp_idx, aa_idx] = new_score
        override["previous_score"] = prev_score
        override["new_score"] = new_score

    if fixed_overrides:
        activity_meta["fixed_residue_overrides"] = fixed_overrides
        logger.info(f"Applied {len(fixed_overrides)} fixed-residue overrides to activity matrix.")
        fixed_tokens = [f"{entry['chain']}{entry['pdb_position']}" for entry in fixed_overrides]
        logger.info(
            "These residues will be fixed within the activity matrix:  [ %s ]",
            ", ".join(fixed_tokens),
        )


def resolve_fixed_residue_overrides(
    fixed_residues: object,
    structure_path: Path,
    pdb_id: str,
    uniprot_acc: str | None,
    get_pdb_to_uniprot_residue_map,
    logger,
) -> List[Dict[str, object]]:
    if not fixed_residues or not uniprot_acc:
        return []

    parsed_fixed, invalid_fixed = parse_fixed_residue_tokens(fixed_residues)
    for token in invalid_fixed:
        logger.warning(f"Skipping invalid fixed residue token: {token}")
    if not parsed_fixed:
        return []

    pdb_residues = load_pdb_residue_identities(structure_path)
    chain_maps: Dict[str, Dict[int, int] | None] = {}
    fixed_overrides: List[Dict[str, object]] = []

    for chain_id, pdb_pos, raw_token in parsed_fixed:
        aa1 = pdb_residues.get((chain_id, pdb_pos))
        if not aa1:
            logger.warning(f"Skipping fixed residue {raw_token}: not found in PDB {pdb_id}.")
            continue
        if chain_id not in chain_maps:
            try:
                residue_map, _ = get_pdb_to_uniprot_residue_map(
                    pdb_id=pdb_id,
                    accession=uniprot_acc,
                    preferred_chain=chain_id,
                )
            except Exception as exc:
                logger.warning(
                    f"Skipping fixed residues on chain {chain_id}: no UniProt mapping ({exc})."
                )
                chain_maps[chain_id] = None
            else:
                chain_maps[chain_id] = {pdb_r: unp_r for pdb_r, unp_r in residue_map}
        mapping = chain_maps.get(chain_id)
        if not mapping:
            continue
        unp_pos = mapping.get(pdb_pos)
        if not unp_pos:
            logger.warning(
                f"Skipping fixed residue {raw_token}: no UniProt mapping for PDB position {pdb_pos}."
            )
            continue
        aa_idx = AA_TO_IDX.get(aa1)
        if aa_idx is None:
            logger.warning(f"Skipping fixed residue {raw_token}: unsupported residue {aa1}.")
            continue
        fixed_overrides.append(
            {
                "chain": chain_id,
                "pdb_position": pdb_pos,
                "uniprot_position": unp_pos,
                "residue": aa1,
                "aa_idx": aa_idx,
            }
        )
    return fixed_overrides


def build_fixed_residue_adjustment_matrix(
    sequence_length: int,
    aa_count: int,
    fixed_overrides: List[Dict[str, object]],
    *,
    override_score: float,
    baseline_score: float = 0.40,
    neutral_score: float = 1.0,
) -> np.ndarray:
    matrix = np.full((sequence_length, aa_count), float(neutral_score), dtype=np.float32)
    if not fixed_overrides:
        return matrix

    override_score = float(override_score)
    baseline_score = float(baseline_score)
    for override in fixed_overrides:
        unp_idx = int(override["uniprot_position"]) - 1
        aa_idx = int(override["aa_idx"])
        if not (0 <= unp_idx < sequence_length and 0 <= aa_idx < aa_count):
            continue
        matrix[unp_idx, :] = baseline_score
        matrix[unp_idx, aa_idx] = max(override_score, baseline_score)
    return matrix
