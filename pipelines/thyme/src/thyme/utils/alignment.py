from __future__ import annotations

from typing import List, Tuple


def build_alignment_snapshot(
    uniprot_seq: str, pdb_seq: str, residue_map: List[Tuple[int, int]], max_len: int = 200
) -> Tuple[str, str]:
    """
    Build truncated alignment strings (UniProt vs PDB-derived sequence) using a residue map.

    Gaps in the PDB coverage are rendered as '-'. Returns two strings truncated for log readability.
    """
    align_unp: List[str] = []
    align_pdb: List[str] = []
    prev_unp = 0
    for seq_idx, (_, unp_pos) in enumerate(residue_map):
        gap = unp_pos - prev_unp - 1
        if gap > 0:
            align_unp.append(uniprot_seq[prev_unp : unp_pos - 1])
            align_pdb.append("-" * gap)
        align_unp.append(uniprot_seq[unp_pos - 1])
        aa_pdb = pdb_seq[seq_idx] if seq_idx < len(pdb_seq) else "?"
        align_pdb.append(aa_pdb)
        prev_unp = unp_pos
    if prev_unp < len(uniprot_seq):
        align_unp.append(uniprot_seq[prev_unp:])
        align_pdb.append("-" * (len(uniprot_seq) - prev_unp))

    def _truncate(s: str, max_len: int) -> str:
        if len(s) <= max_len:
            return s
        half = max_len // 2
        return f"{s[:half]}...{s[-half:]}"

    align_unp_str = "".join(align_unp)
    align_pdb_str = "".join(align_pdb)
    return _truncate(align_unp_str, max_len), _truncate(align_pdb_str, max_len)
