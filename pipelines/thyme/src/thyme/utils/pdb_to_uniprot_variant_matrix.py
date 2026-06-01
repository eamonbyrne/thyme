#!/usr/bin/env python3
"""
pdb_to_uniprot_variant_matrix.py

In this pipeline, we aim to harvest plain text variant annotations from
the Uniprot entry that matches our input PDB structure, and convert these
into a quantitative (L x 20) matrix of relative activity scores. This matrix
can then be used to bias sequence design towards functional variants by, for
instance, biasing against single amino acid variants that are deleterious to
the expression or function of the protein.

Pipeline:
  1) Input: PDB ID
  2) PDB -> UniProt via PDBe SIFTS
  3) UniProt -> canonical sequence via UniProt REST
  4) UniProt -> AlphaMissense pathogenicity scores (preferred) or
     variants via EBI Proteins variation API (fallback)
       https://www.ebi.ac.uk/proteins/api/variation/<accession>?format=json
  5) Build (L x 20) matrix of relative activity scores

Scoring:
  - AlphaMissense (default): score each substitution as activity = 1 - pathogenicity.
  - EBI Proteins fallback: infer activity from functional text + clinical significance,
    and keep the minimum score when multiple annotations collide.
"""

from __future__ import annotations

import sys
import re
import json
import logging
import csv
import io
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import requests
import numpy as np

logger = logging.getLogger(__name__)

# --- Constants ---
PDBe_SIFTS_URL = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id}"
UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
PROTEINS_VARIATION_URL = "https://www.ebi.ac.uk/proteins/api/variation/{accession}"
ALPHAFOLD_AM_SUBSTITUTIONS_URL = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-aa-substitutions.csv"
ENSEMBL_SEQUENCE_URL = "https://rest.ensembl.org/sequence/id/{identifier}"
ENSEMBL_VEP_HGVS_URL = "https://rest.ensembl.org/vep/human/hgvs"
ENSEMBL_VEP_BATCH_SIZE = 200
DNA_BASES = ("A", "C", "G", "T")

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
Mapping = List[Tuple[int, int]]


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return None
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
    return None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        value = float(val)
        if np.isfinite(value):
            return value
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            value = float(s)
        except ValueError:
            return None
        if np.isfinite(value):
            return value
    return None


def _pos_from_dict(val: Any, keys: Tuple[str, ...]) -> int | None:
    if not isinstance(val, dict):
        return None
    for key in keys:
        parsed = _as_int(val.get(key))
        if parsed is not None:
            return parsed
    return None


def _pdb_pos_to_int(val: Any) -> int | None:
    """
    Parse a PDB position from SIFTS start/end payloads.

    Prefer author numbering so indices line up with residue numbers parsed
    from the local structure file (which uses auth_seq_id semantics).
    """
    parsed = _as_int(val)
    if parsed is not None:
        return parsed
    return _pos_from_dict(
        val,
        (
            "auth_seq_id",
            "author_residue_number",
            "pdb_residue_number",
            "residue_number",
            "residue",
        ),
    )


def _pdb_auth_pos_to_int(val: Any) -> int | None:
    return _pos_from_dict(val, ("auth_seq_id", "author_residue_number"))


def _pdb_label_pos_to_int(val: Any) -> int | None:
    return _pos_from_dict(val, ("residue_number", "pdb_residue_number", "residue"))


def _uniprot_pos_to_int(val: Any) -> int | None:
    """Parse a UniProt position from SIFTS payloads."""
    parsed = _as_int(val)
    if parsed is not None:
        return parsed
    return _pos_from_dict(
        val,
        (
            "residue_number",
            "uniprot_residue_number",
            "unp_residue_number",
            "residue",
        ),
    )


def _pos_to_int(val: Any) -> int | None:
    """
    Normalize a position value that might be an int or a dict containing an int.
    PDBe SIFTS may return {'residue_number': X, ...} for start/end.
    """
    return _uniprot_pos_to_int(val)


def _is_pdb_id(structuredb_id: str) -> bool:
    return re.fullmatch(r"[0-9][A-Za-z0-9]{3}", structuredb_id) is not None


def _uniprot_base_accession(raw_id: str) -> str:
    return re.sub(r"-\d+$", "", raw_id.strip().upper())


def _is_likely_uniprot_accession(raw_id: str) -> bool:
    candidate = _uniprot_base_accession(raw_id)
    # Common UniProt accession formats (6-char and 10-char variants).
    if re.fullmatch(r"[OPQ][0-9][A-Z0-9]{3}[0-9]", candidate):
        return True
    if re.fullmatch(r"[A-NR-Z][0-9][A-Z0-9]{3}[0-9]", candidate):
        return True
    if re.fullmatch(r"[A-Z0-9]{10}", candidate):
        return True
    return False


def _uniprot_from_alphafold_id(structuredb_id: str) -> str | None:
    # Example AlphaFold IDs:
    # AF-P06280-F1
    # AF-P06280-F1-v4
    match = re.fullmatch(r"AF-([A-Za-z0-9]+)-F\d+(?:-v\d+)?", structuredb_id)
    if not match:
        return None
    return _uniprot_base_accession(match.group(1))

# --- PDB -> UniProt ---
def get_uniprot_from_pdb(pdb_id: str, preferred_chains: str | List[str] | None = None) -> str:
    """
    Use PDBe SIFTS mapping to find the UniProt accession for a PDB ID.
    If multiple UniProt IDs exist, pick the one with the largest mapped coverage.

    If preferred_chains is provided, prefer accessions with coverage on those chains.
    """
    pdb_id_l = pdb_id.lower()
    url = PDBe_SIFTS_URL.format(pdb_id=pdb_id_l)
    r = requests.get(url)
    r.raise_for_status()
    data = r.json()

    if pdb_id_l not in data or "UniProt" not in data[pdb_id_l]:
        raise RuntimeError(f"No UniProt mapping found for PDB {pdb_id}")

    uni_dict = data[pdb_id_l]["UniProt"]

    def _normalize_chains(value: str | List[str] | None) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [str(item) for item in value if item]

    preferred_chain_list = _normalize_chains(preferred_chains)

    candidates = []
    best_acc = None
    best_cov = -1
    best_pref_cov = -1
    for acc, info in uni_dict.items():
        mappings = info.get("mappings", [])
        total_coverage = 0
        chain_coverage: Dict[str, int] = {}
        for m in mappings:
            unp_start = _uniprot_pos_to_int(m.get("unp_start"))
            unp_end = _uniprot_pos_to_int(m.get("unp_end"))
            if unp_start is None or unp_end is None:
                continue
            span = unp_end - unp_start + 1
            total_coverage += span
            chain_id = m.get("chain_id") or m.get("struct_asym_id") or m.get("chain")
            if chain_id:
                chain_coverage[chain_id] = chain_coverage.get(chain_id, 0) + span
        preferred_coverage = sum(chain_coverage.get(ch, 0) for ch in preferred_chain_list)
        chains = sorted(
            {
                m.get("chain_id") or m.get("struct_asym_id") or m.get("chain")
                for m in mappings
                if m.get("chain_id") or m.get("struct_asym_id") or m.get("chain")
            }
        )
        candidates.append(
            {
                "acc": acc,
                "coverage": total_coverage,
                "preferred_coverage": preferred_coverage,
                "n_mappings": len(mappings),
                "chains": chains,
            }
        )
        if preferred_chain_list:
            if preferred_coverage > best_pref_cov or (
                preferred_coverage == best_pref_cov and total_coverage > best_cov
            ):
                best_pref_cov = preferred_coverage
                best_cov = total_coverage
                best_acc = acc
        else:
            if total_coverage > best_cov:
                best_cov = total_coverage
                best_acc = acc

    if not best_acc:
        raise RuntimeError(f"Could not determine best UniProt accession for PDB {pdb_id}")

    candidates.sort(key=lambda entry: (entry["preferred_coverage"], entry["coverage"]), reverse=True)
    logger.info("UniProt mapping candidates for PDB %s:", pdb_id)
    for entry in candidates:
        chains = ",".join(entry["chains"]) if entry["chains"] else "unknown"
        logger.info(
            "  - %s: coverage=%s, preferred_coverage=%s, segments=%s, chains=%s",
            entry["acc"],
            entry["coverage"],
            entry["preferred_coverage"],
            entry["n_mappings"],
            chains,
        )
    if preferred_chain_list:
        logger.info(
            "Selected best UniProt accession: %s (preferred_coverage=%s, coverage=%s, preferred_chains=%s)",
            best_acc,
            best_pref_cov,
            best_cov,
            ",".join(preferred_chain_list),
        )
    else:
        logger.info("Selected best UniProt accession: %s (coverage=%s)", best_acc, best_cov)

    return best_acc


def resolve_uniprot_accession_from_structuredb(
    structuredb_id: str,
    preferred_chains: str | List[str] | None = None,
) -> str:
    """
    Resolve a UniProt accession from a structuredb identifier.

    Supported forms:
      - PDB IDs (resolved via PDBe SIFTS)
      - AlphaFold IDs like AF-P06280-F1(-vN) (parsed directly)
      - UniProt accessions (returned directly; isoform suffix stripped)
    """
    value = str(structuredb_id).strip()
    if not value:
        raise ValueError("structuredb_id cannot be empty.")

    if _is_pdb_id(value):
        return get_uniprot_from_pdb(value, preferred_chains=preferred_chains)

    af_acc = _uniprot_from_alphafold_id(value)
    if af_acc:
        return af_acc

    if _is_likely_uniprot_accession(value):
        return _uniprot_base_accession(value)

    # Fall back to treating this as a UniProt-like identifier.
    # Downstream UniProt fetch will validate and fail clearly if invalid.
    return _uniprot_base_accession(value)

def get_pdb_to_uniprot_residue_map(pdb_id: str, accession: str, preferred_chain: str | None = None) -> Tuple[Mapping, str]:
    """
    Build a residue-level mapping between a PDB chain and UniProt accession using PDBe SIFTS.

    Returns:
      (mapping, chain_used)
        mapping: list of (pdb_residue_number, uniprot_residue_number) sorted by pdb_residue_number
        chain_used: the PDB chain ID that was used for mapping
    """
    pdb_id_l = pdb_id.lower()
    url = PDBe_SIFTS_URL.format(pdb_id=pdb_id_l)
    r = requests.get(url)
    r.raise_for_status()
    data = r.json()

    if pdb_id_l not in data or "UniProt" not in data[pdb_id_l]:
        raise RuntimeError(f"No UniProt mapping found for PDB {pdb_id}")

    uni_dict = data[pdb_id_l]["UniProt"]
    if accession not in uni_dict:
        raise RuntimeError(f"Accession {accession} not found in SIFTS mapping for PDB {pdb_id}")

    mappings = uni_dict[accession].get("mappings", [])
    if not mappings:
        raise RuntimeError(f"No residue mappings for accession {accession} in PDB {pdb_id}")

    # Choose chain: preferred if present; otherwise highest coverage
    chain_to_segments: Dict[str, List[Dict[str, Any]]] = {}
    for seg in mappings:
        chain_id = seg.get("chain_id")
        if not chain_id:
            continue
        chain_to_segments.setdefault(chain_id, []).append(seg)

    if preferred_chain and preferred_chain in chain_to_segments:
        chosen_chain = preferred_chain
    else:
        # pick chain with max coverage
        best_chain = None
        best_cov = -1
        for chain_id, segs in chain_to_segments.items():
            cov = sum(s["unp_end"] - s["unp_start"] + 1 for s in segs)
            if cov > best_cov:
                best_cov = cov
                best_chain = chain_id
        if best_chain is None:
            raise RuntimeError(f"Could not select chain for PDB {pdb_id} and accession {accession}")
        chosen_chain = best_chain

    mapping: Mapping = []
    for seg in chain_to_segments[chosen_chain]:
        start_obj = seg.get("start")
        end_obj = seg.get("end")
        pdb_start = _pdb_pos_to_int(start_obj)
        pdb_end = _pdb_pos_to_int(end_obj)
        unp_start = _uniprot_pos_to_int(seg.get("unp_start"))
        unp_end = _uniprot_pos_to_int(seg.get("unp_end"))
        if None in (pdb_start, pdb_end, unp_start, unp_end):
            continue
        expected_len = unp_end - unp_start + 1
        length = pdb_end - pdb_start + 1
        if length != expected_len:
            auth_start = _pdb_auth_pos_to_int(start_obj)
            auth_end = _pdb_auth_pos_to_int(end_obj)
            label_start = _pdb_label_pos_to_int(start_obj)
            label_end = _pdb_label_pos_to_int(end_obj)

            auth_len = (auth_end - auth_start + 1) if None not in (auth_start, auth_end) else None
            label_len = (label_end - label_start + 1) if None not in (label_start, label_end) else None

            if auth_len == expected_len and auth_start is not None:
                pdb_start = auth_start
                length = expected_len
            elif label_len == expected_len and label_start is not None:
                pdb_start = label_start
                length = expected_len
            else:
                logger.debug(
                    "Skipping SIFTS segment for %s chain %s: pdb_len=%s auth_len=%s label_len=%s unp_len=%s",
                    pdb_id,
                    chosen_chain,
                    length,
                    auth_len,
                    label_len,
                    expected_len,
                )
                continue
        for i in range(length):
            mapping.append((pdb_start + i, unp_start + i))

    mapping.sort(key=lambda x: x[0])

    if not mapping:
        raise RuntimeError(f"No residue-level mappings found for chain {chosen_chain} in PDB {pdb_id}")

    return mapping, chosen_chain


def _load_chain_residue_positions(structure_path: str | Path) -> Dict[str, List[int]]:
    """
    Parse a structure PDB file and return residue positions by chain, using CA atoms.
    """
    chain_to_positions: Dict[str, List[int]] = {}
    seen: set[tuple[str, int]] = set()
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
            chain_id = line[21].strip() or "_"
            resseq_raw = line[22:26].strip()
            if not resseq_raw:
                continue
            try:
                resseq = int(resseq_raw)
            except ValueError:
                continue
            key = (chain_id, resseq)
            if key in seen:
                continue
            seen.add(key)
            chain_to_positions.setdefault(chain_id, []).append(resseq)
    for chain_id in chain_to_positions:
        chain_to_positions[chain_id].sort()
    return chain_to_positions


def _reconcile_pdb_mapping_with_structure_positions(
    mapping: Mapping,
    structure_path: str | Path,
    chain_used: str,
) -> Mapping:
    """
    Reconcile SIFTS PDB residue indices with residues present in the local structure file.

    Some SIFTS payloads expose label-style numbering while local parsed structures are keyed by
    author-style numbering. This projects the residue map onto observed structure residues and
    reconciles a consistent numbering offset when needed.
    """
    chain_to_positions = _load_chain_residue_positions(structure_path)
    structure_positions = chain_to_positions.get(chain_used)
    if not structure_positions or not mapping:
        return mapping

    mapped_positions = [pdb_pos for pdb_pos, _ in mapping]
    if mapped_positions == structure_positions:
        return mapping

    pdb_to_unp: Dict[int, int] = {}
    for pdb_pos, unp_pos in mapping:
        if pdb_pos not in pdb_to_unp:
            pdb_to_unp[pdb_pos] = unp_pos

    # Try to detect a consistent offset between structure residue numbering and SIFTS residue numbering.
    candidate_deltas = {0}
    limit = min(64, len(structure_positions), len(mapped_positions))
    for idx in range(limit):
        candidate_deltas.add(structure_positions[idx] - mapped_positions[idx])

    best_delta = 0
    best_count = -1
    for delta in candidate_deltas:
        count = sum(1 for s in structure_positions if (s - delta) in pdb_to_unp)
        if count > best_count:
            best_count = count
            best_delta = delta

    if best_count <= 0:
        return mapping

    coverage = best_count / len(structure_positions)
    if coverage >= 0.9:
        projected = [
            (s, pdb_to_unp[s - best_delta])
            for s in structure_positions
            if (s - best_delta) in pdb_to_unp
        ]
        if not projected:
            return mapping

        if projected != mapping:
            overlap_fraction = (
                sum(1 for p in mapped_positions if p in set(structure_positions)) / max(len(mapping), 1)
            )
            projected_ratio = len(projected) / max(len(structure_positions), 1)
            offset_label = f"{best_delta:+d}" if best_delta else "0"
            logger.info(
                "Reconciled residue mapping for chain %s using structure residues "
                "(offset=%s, structure_coverage=%.1f%%, projected=%s/%s, raw_overlap=%.1f%%).",
                chain_used,
                offset_label,
                coverage * 100.0,
                len(projected),
                len(structure_positions),
                overlap_fraction * 100.0,
            )
        return projected

    # If coverage is poor but lengths match, last resort: map by order.
    if len(structure_positions) == len(mapping):
        remapped = [(structure_positions[idx], unp_pos) for idx, (_pdb_pos, unp_pos) in enumerate(mapping)]
        logger.info(
            "Adjusted residue mapping for chain %s using structure residue numbering "
            "(order-based fallback; %s residues).",
            chain_used,
            len(mapping),
        )
        return remapped

    return mapping


def get_structure_to_uniprot_residue_map(
    structuredb_id: str,
    accession: str,
    structure_path: str | Path | None = None,
    preferred_chain: str | None = None,
) -> Tuple[Mapping, str]:
    """
    Build a residue-level structure->UniProt mapping.

    - For PDB inputs, uses PDBe SIFTS mapping.
    - For non-PDB inputs (UniProt/AlphaFold-derived structures), uses identity-by-order mapping:
      sorted residue positions in the selected chain map to UniProt positions 1..N.
    """
    if _is_pdb_id(str(structuredb_id)):
        mapping, chain_used = get_pdb_to_uniprot_residue_map(
            pdb_id=str(structuredb_id),
            accession=accession,
            preferred_chain=preferred_chain,
        )
        if structure_path is not None:
            mapping = _reconcile_pdb_mapping_with_structure_positions(
                mapping=mapping,
                structure_path=structure_path,
                chain_used=chain_used,
            )
        return mapping, chain_used

    if structure_path is None:
        raise ValueError("structure_path is required for non-PDB structure residue mapping.")

    chain_to_positions = _load_chain_residue_positions(structure_path)
    if not chain_to_positions:
        raise RuntimeError("No CA residues found in structure; cannot build residue mapping.")

    if preferred_chain and preferred_chain in chain_to_positions:
        chain_used = preferred_chain
    else:
        chain_used = max(chain_to_positions, key=lambda c: len(chain_to_positions[c]))
    positions = chain_to_positions[chain_used]
    if not positions:
        raise RuntimeError(f"No residues found for selected chain {chain_used}.")

    mapping: Mapping = [(pdb_pos, idx + 1) for idx, pdb_pos in enumerate(positions)]
    return mapping, chain_used

# --- UniProt canonical sequence ---
def fetch_uniprot_entry(accession: str) -> Dict[str, Any]:
    """Fetch UniProtKB entry JSON."""
    url = UNIPROT_ENTRY_URL.format(accession=accession)
    r = requests.get(url, headers={"Accept": "application/json"})
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected UniProt entry payload for {accession}: {type(data)}")
    return data


def fetch_uniprot_sequence(accession: str) -> str:
    """
    Fetch UniProtKB entry and return the canonical sequence string.
    """
    data = fetch_uniprot_entry(accession)
    seq = data.get("sequence", {}).get("value", "")
    if not seq:
        raise RuntimeError(f"No sequence found in UniProt entry for {accession}")
    return seq


def _strip_version(identifier: str) -> str:
    return identifier.split(".", 1)[0].strip()


def _extract_ensembl_transcript_ids_from_uniprot_entry(entry: Dict[str, Any]) -> List[str]:
    xrefs = entry.get("uniProtKBCrossReferences")
    if not isinstance(xrefs, list):
        return []

    transcript_ids: List[str] = []
    seen: set[str] = set()
    for database in ("MANE-Select", "Ensembl"):
        for xref in xrefs:
            if not isinstance(xref, dict) or xref.get("database") != database:
                continue
            raw_id = xref.get("id")
            if not isinstance(raw_id, str):
                continue
            transcript_id = _strip_version(raw_id)
            if not transcript_id.startswith("ENST") or transcript_id in seen:
                continue
            seen.add(transcript_id)
            transcript_ids.append(transcript_id)
    return transcript_ids


def fetch_ensembl_transcript_cds(transcript_id: str) -> str:
    r = requests.get(
        ENSEMBL_SEQUENCE_URL.format(identifier=transcript_id),
        params={
            "type": "cds",
            "object_type": "transcript",
            "species": "homo_sapiens",
        },
        headers={"Content-Type": "text/plain"},
    )
    r.raise_for_status()
    seq = "".join(str(r.text).split()).upper()
    if not seq:
        raise RuntimeError(f"No CDS returned by Ensembl for transcript {transcript_id}")
    if len(seq) % 3 != 0:
        raise RuntimeError(
            f"Unexpected CDS length for transcript {transcript_id}: {len(seq)} is not divisible by 3"
        )
    return seq


def _build_ensembl_hgvs_notations_for_cds(transcript_id: str, cds_seq: str) -> List[str]:
    hgvs_notations: List[str] = []
    for idx, ref_base in enumerate(cds_seq, start=1):
        if ref_base not in DNA_BASES:
            continue
        for alt_base in DNA_BASES:
            if alt_base == ref_base:
                continue
            hgvs_notations.append(f"{transcript_id}:c.{idx}{ref_base}>{alt_base}")
    return hgvs_notations


def _iter_batches(items: List[str], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _extract_alphamissense_records_from_ensembl_vep_results(
    results: List[Dict[str, Any]],
    transcript_id: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        consequences = result.get("transcript_consequences")
        if not isinstance(consequences, list):
            continue
        for consequence in consequences:
            if not isinstance(consequence, dict):
                continue
            if consequence.get("transcript_id") != transcript_id:
                continue
            terms = consequence.get("consequence_terms")
            if not isinstance(terms, list) or "missense_variant" not in terms:
                continue
            am_block = consequence.get("alphamissense")
            if not isinstance(am_block, dict):
                continue
            path_score = _as_float(am_block.get("am_pathogenicity"))
            pos = _as_int(consequence.get("protein_start"))
            pos_end = _as_int(consequence.get("protein_end"))
            amino_acids = consequence.get("amino_acids")
            if path_score is None or pos is None or pos_end is None or pos != pos_end:
                continue
            if not isinstance(amino_acids, str) or "/" not in amino_acids:
                continue
            wild_raw, alt_raw = amino_acids.split("/", 1)
            wild = wild_raw.strip().upper()
            alt = alt_raw.strip().upper()
            if len(wild) != 1 or len(alt) != 1:
                continue
            if wild not in AA_TO_IDX or alt not in AA_TO_IDX:
                continue
            records.append(
                {
                    "position": pos,
                    "wildType": wild,
                    "alt": alt,
                    "pathogenicity": path_score,
                }
            )
            break
    return records


def fetch_alphamissense_records_from_ensembl(
    accession: str,
    entry: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    if entry is None:
        entry = fetch_uniprot_entry(accession)

    transcript_ids = _extract_ensembl_transcript_ids_from_uniprot_entry(entry)
    if not transcript_ids:
        logger.warning("No Ensembl transcript cross-reference found in UniProt entry for %s.", accession)
        return []

    last_error: Exception | None = None
    for transcript_id in transcript_ids:
        try:
            cds_seq = fetch_ensembl_transcript_cds(transcript_id)
            hgvs_notations = _build_ensembl_hgvs_notations_for_cds(transcript_id, cds_seq)
            if not hgvs_notations:
                continue

            results: List[Dict[str, Any]] = []
            for batch in _iter_batches(hgvs_notations, ENSEMBL_VEP_BATCH_SIZE):
                response = requests.post(
                    ENSEMBL_VEP_HGVS_URL,
                    params={"AlphaMissense": 1},
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                    json={"hgvs_notations": batch},
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, list):
                    results.extend(item for item in payload if isinstance(item, dict))

            records = _extract_alphamissense_records_from_ensembl_vep_results(results, transcript_id)
            if records:
                logger.info(
                    "Fetched %s AlphaMissense records from Ensembl VEP for %s via transcript %s.",
                    len(records),
                    accession,
                    transcript_id,
                )
                return records
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Ensembl AlphaMissense fetch failed for %s via transcript %s (%s).",
                accession,
                transcript_id,
                exc,
            )

    if last_error is not None:
        logger.warning("No Ensembl AlphaMissense records available for %s after transcript attempts.", accession)
    return []


def _extract_uniprot_feature_position(feature: Dict[str, Any]) -> int | None:
    loc = feature.get("location")
    if isinstance(loc, dict):
        start_obj = loc.get("start")
        end_obj = loc.get("end")
        start = _as_int(start_obj.get("value") if isinstance(start_obj, dict) else start_obj)
        end = _as_int(end_obj.get("value") if isinstance(end_obj, dict) else end_obj)
        if start is not None and end is not None and start == end:
            return start
    begin = _as_int(feature.get("begin"))
    end = _as_int(feature.get("end"))
    if begin is not None and end is not None and begin == end:
        return begin
    return None


def _extract_alt_amino_acids(feature: Dict[str, Any]) -> List[str]:
    candidates = [
        feature.get("mutatedType"),
        feature.get("alternativeSequence"),
        feature.get("alternativeSequences"),
        feature.get("alternativeAminoAcid"),
    ]

    alts: List[str] = []
    for raw in candidates:
        if isinstance(raw, dict):
            nested_alts = raw.get("alternativeSequences")
            if isinstance(nested_alts, list):
                candidates.extend(nested_alts)
            elif isinstance(nested_alts, str):
                candidates.append(nested_alts)
            single_alt = raw.get("alternativeSequence")
            if isinstance(single_alt, str):
                candidates.append(single_alt)
            continue
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and len(item) == 1 and item in AA_TO_IDX:
                    alts.append(item)
            continue
        if not isinstance(raw, str):
            continue
        value = raw.strip().upper()
        if len(value) == 1 and value in AA_TO_IDX:
            alts.append(value)
            continue
        parsed = re.findall(r"\b([ACDEFGHIKLMNPQRSTVWY])\b", value)
        for aa in parsed:
            if aa in AA_TO_IDX:
                alts.append(aa)

    deduped: List[str] = []
    seen: set[str] = set()
    for aa in alts:
        if aa in seen:
            continue
        seen.add(aa)
        deduped.append(aa)
    return deduped


def _extract_wild_type_amino_acid(feature: Dict[str, Any]) -> str | None:
    wild = feature.get("wildType")
    if isinstance(wild, str):
        wild = wild.strip().upper()
        if len(wild) == 1 and wild in AA_TO_IDX:
            return wild

    alt_seq = feature.get("alternativeSequence")
    if isinstance(alt_seq, dict):
        original = alt_seq.get("originalSequence")
        if isinstance(original, str):
            original = original.strip().upper()
            if len(original) == 1 and original in AA_TO_IDX:
                return original
    return None


def _iter_dict_nodes(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _iter_dict_nodes(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_dict_nodes(item)


def _extract_alphamissense_pathogenicity(feature: Dict[str, Any]) -> float | None:
    candidate_keys = (
        "am_pathogenicity",
        "alphamissense_pathogenicity",
        "alphamissense_score",
        "pathogenicity",
        "score",
        "value",
    )

    # Try explicit prediction blocks first.
    predictions = feature.get("predictions")
    if isinstance(predictions, list):
        for pred in predictions:
            if not isinstance(pred, dict):
                continue
            marker = any("alphamissense" in str(k).lower() for k in pred.keys())
            if not marker:
                marker = any(
                    isinstance(v, str) and "alphamissense" in v.lower()
                    for v in pred.values()
                )
            if not marker:
                continue
            for key in candidate_keys:
                score = _as_float(pred.get(key))
                if score is not None and 0.0 <= score <= 1.0:
                    return score

    # Fallback: detect any dict node tagged with AlphaMissense and harvest a 0..1 score.
    for node in _iter_dict_nodes(feature):
        marker = any("alphamissense" in str(k).lower() for k in node.keys())
        if not marker:
            marker = any(isinstance(v, str) and "alphamissense" in v.lower() for v in node.values())
        if not marker:
            continue
        for key in candidate_keys:
            score = _as_float(node.get(key))
            if score is not None and 0.0 <= score <= 1.0:
                return score
        for value in node.values():
            if isinstance(value, str):
                match = re.search(r"([01](?:\.\d+)?)", value)
                if not match:
                    continue
                score = _as_float(match.group(1))
                if score is not None and 0.0 <= score <= 1.0:
                    return score
            else:
                score = _as_float(value)
                if score is not None and 0.0 <= score <= 1.0:
                    return score
    return None


def _extract_alphamissense_records_from_features(
    features: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        feature_type = str(feature.get("type") or feature.get("featureType") or "").lower()
        if feature_type and "variant" not in feature_type:
            continue
        pos = _extract_uniprot_feature_position(feature)
        if pos is None:
            continue
        alts = _extract_alt_amino_acids(feature)
        if not alts:
            continue
        path_score = _extract_alphamissense_pathogenicity(feature)
        if path_score is None:
            continue
        wild = _extract_wild_type_amino_acid(feature)
        for alt in alts:
            records.append(
                {
                    "position": pos,
                    "wildType": wild,
                    "alt": alt,
                    "pathogenicity": path_score,
                }
            )
    return records


def _extract_features_from_uniprot_search_payload(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return []
    first = results[0]
    if not isinstance(first, dict):
        return []
    features = first.get("features")
    if isinstance(features, list):
        return [f for f in features if isinstance(f, dict)]
    return []


def _parse_alphafold_substitution_token(token: str) -> Tuple[str, int, str] | None:
    match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", str(token).strip().upper())
    if not match:
        return None
    wild, pos_raw, alt = match.groups()
    pos = _as_int(pos_raw)
    if pos is None:
        return None
    if wild not in AA_TO_IDX or alt not in AA_TO_IDX or wild == alt:
        return None
    return wild, pos, alt


def fetch_alphamissense_records_from_alphafold(accession: str) -> List[Dict[str, Any]]:
    url = ALPHAFOLD_AM_SUBSTITUTIONS_URL.format(accession=_uniprot_base_accession(accession))
    r = requests.get(url, headers={"Accept": "text/csv"})
    if r.status_code == 404:
        logger.warning(
            "No AlphaFold AlphaMissense substitution CSV found for UniProt %s (HTTP 404).",
            accession,
        )
        return []
    r.raise_for_status()

    records: List[Dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(r.text))
    for row in reader:
        if not isinstance(row, dict):
            continue
        parsed = _parse_alphafold_substitution_token(row.get("protein_variant", ""))
        if parsed is None:
            continue
        wild, pos, alt = parsed
        path_score = _as_float(row.get("am_pathogenicity"))
        if path_score is None or not (0.0 <= path_score <= 1.0):
            continue
        records.append(
            {
                "position": pos,
                "wildType": wild,
                "alt": alt,
                "pathogenicity": path_score,
            }
        )
    return records


def fetch_alphamissense_records_from_uniprot(accession: str) -> List[Dict[str, Any]]:
    """
    Fetch AlphaMissense pathogenicity values via UniProt REST and normalize them
    into residue-level missense records.
    """
    try:
        records = fetch_alphamissense_records_from_alphafold(accession)
    except Exception as exc:
        logger.warning("AlphaFold AlphaMissense CSV fetch failed for %s (%s).", accession, exc)
        records = []
    if records:
        logger.info("Using AlphaFold AlphaMissense substitution CSV for %s.", accession)
        return records

    features: List[Dict[str, Any]] = []
    entry: Dict[str, Any] | None = None

    try:
        r = requests.get(
            UNIPROT_SEARCH_URL,
            params={
                "query": f"accession:{accession}",
                "format": "json",
                "fields": "ft_variant",
                "size": 1,
            },
            headers={"Accept": "application/json"},
        )
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, dict):
            features = _extract_features_from_uniprot_search_payload(payload)
    except Exception as exc:
        logger.warning(
            "UniProt variant feature query failed for %s (%s); falling back to full entry payload.",
            accession,
            exc,
        )

    if not features:
        try:
            entry = fetch_uniprot_entry(accession)
        except Exception as exc:
            logger.warning("Could not fetch UniProt entry for AlphaMissense parsing (%s).", exc)
            entry = None
        if entry is not None:
            raw_features = entry.get("features")
            if isinstance(raw_features, list):
                features = [f for f in raw_features if isinstance(f, dict)]

    records = _extract_alphamissense_records_from_features(features)
    if records:
        return records

    try:
        return fetch_alphamissense_records_from_ensembl(accession, entry=entry)
    except Exception as exc:
        logger.warning("Ensembl VEP AlphaMissense fallback failed for %s (%s).", accession, exc)
        return []


def _validate_unit_interval(values: List[float], label: str) -> None:
    outside = [v for v in values if not np.isfinite(v) or v < 0.0 or v > 1.0]
    if outside:
        sample = ", ".join(f"{v:.6g}" for v in outside[:5])
        raise RuntimeError(f"{label} contained out-of-range values outside [0, 1]: {sample}")


def build_activity_matrix_from_alphamissense(
    sequence: str,
    am_records: List[Dict[str, Any]],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Build an (L x 20) activity matrix from AlphaMissense pathogenicity scores.

    AlphaMissense pathogenicity is scaled [0, 1] from less to more pathogenic.
    We invert that scale to activity via: activity = 1.0 - pathogenicity.
    """
    L = len(sequence)
    activity_matrix = np.full((L, len(AA_ORDER)), np.nan, dtype=float)
    used_records: List[Dict[str, Any]] = []
    pathogenicity_scores: List[float] = []
    activity_scores: List[float] = []

    for rec in am_records:
        pos = _as_int(rec.get("position"))
        alt = rec.get("alt")
        path_score = _as_float(rec.get("pathogenicity"))
        if pos is None or not isinstance(alt, str) or path_score is None:
            continue
        alt_aa = alt.strip().upper()
        if alt_aa not in AA_TO_IDX:
            continue
        pos_idx = pos - 1
        if pos_idx < 0 or pos_idx >= L:
            continue

        activity_score = 1.0 - path_score
        alt_idx = AA_TO_IDX[alt_aa]
        current = activity_matrix[pos_idx, alt_idx]
        if np.isnan(current):
            activity_matrix[pos_idx, alt_idx] = activity_score
        else:
            activity_matrix[pos_idx, alt_idx] = min(current, activity_score)

        pathogenicity_scores.append(path_score)
        activity_scores.append(activity_score)
        used_records.append(
            {
                "position": pos,
                "wildType": rec.get("wildType"),
                "alt": alt_aa,
                "pathogenicity_score": path_score,
                "activity_score": activity_score,
            }
        )

    if not used_records:
        return None, {
            "sequence_length": L,
            "sequence": sequence,
            "aa_order": AA_ORDER,
            "n_variants_used": 0,
            "variants": [],
        }

    _validate_unit_interval(pathogenicity_scores, "AlphaMissense pathogenicity scores")
    _validate_unit_interval(activity_scores, "Activity scores converted from AlphaMissense")

    fill_value = float(np.mean(activity_scores))
    nan_mask = np.isnan(activity_matrix)
    if np.any(nan_mask):
        activity_matrix[nan_mask] = fill_value

    metadata = {
        "sequence_length": L,
        "sequence": sequence,
        "aa_order": AA_ORDER,
        "n_variants_used": len(used_records),
        "variants": used_records,
        "source": "alphamissense",
        "default_fill_value": fill_value,
    }
    return activity_matrix, metadata

# --- EBI Proteins variation API ---
def fetch_variants_from_proteins(accession: str) -> List[Dict[str, Any]]:
    """
    Fetch variants from the EBI Proteins variation API.

    Example:
      https://www.ebi.ac.uk/proteins/api/variation/P06280?format=json

    The response is typically a list of variant records.
    """
    url = PROTEINS_VARIATION_URL.format(accession=accession)
    r = requests.get(url, params={"format": "json"}, headers={"Accept": "application/json"})
    if r.status_code == 404:
        logger.warning(
            "No variant records found for UniProt %s (Proteins API 404). Using empty variants list.",
            accession,
        )
        return []
    r.raise_for_status()
    data = r.json()

    # Robustness: API usually returns a list; if it's a dict with 'features', handle that too.
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "features" in data:
        return data["features"]
    else:
        raise RuntimeError(f"Unexpected variation JSON structure for {accession}: {type(data)}")

# --- Scoring helpers ---
def activity_score_from_description(desc: str | None) -> float | None:
    """
    Translate variant descriptive text into an activity score (0–1).

    Rules:
      - "loss of enzyme activity"              -> 0.02
      - "decreased enzyme activity"            -> 0.20
      - "has XX% of wild-type activity"        -> XX/100
      - otherwise -> None (caller falls back to 0.40)
    """
    if not desc:
        return None

    d = desc.lower()

    if "loss of enzyme activity" in d:
        return 0.02

    if "decreased enzyme activity" in d:
        return 0.20

    # e.g. "has 4% of wild-type activity"
    m = re.search(r"has\s+(\d+)\s*%\s+of\s+wild-type\s+activity", d)
    if m:
        try:
            pct = int(m.group(1))
            return pct / 100.0
        except ValueError:
            pass

    return None

def clinical_score_from_variant_record(var: Dict[str, Any]) -> float | None:
    """
    Look for clinical significance annotations on a Proteins variation record.

    We consider any 'Pathogenic' or 'Likely pathogenic' in:
      - var['clinicalSignificances']
      - association[].clinicalSignificances[]

    → score 0.02

    Returns:
      0.02 if pathogenic / likely pathogenic is found
      None otherwise
    """
    clin_types: List[str] = []

    # Top-level clinicalSignificances
    for cs in var.get("clinicalSignificances", []) or []:
        t = cs.get("type")
        if isinstance(t, str):
            clin_types.append(t)

    # Nested in association[].clinicalSignificances
    for assoc in var.get("association", []) or []:
        for cs in assoc.get("clinicalSignificances", []) or []:
            t = cs.get("type")
            if isinstance(t, str):
                clin_types.append(t)

    for ct in clin_types:
        t_lower = ct.lower()
        if t_lower in ("pathogenic", "likely pathogenic"):
            return 0.02

    return None

def collect_descriptive_text(var: Dict[str, Any]) -> str:
    """
    Collect description-like text from a variation record to feed into
    activity_score_from_description.

    We pull from:
      - var['descriptions'][].value
      - association[].description
    """
    parts: List[str] = []

    for d in var.get("descriptions", []) or []:
        val = d.get("value")
        if isinstance(val, str):
            parts.append(val)

    for assoc in var.get("association", []) or []:
        desc = assoc.get("description")
        if isinstance(desc, str):
            parts.append(desc)

    return "; ".join(parts)

# --- Matrix builder using Proteins variation data ---

def build_activity_matrix(sequence: str, variants: List[Dict[str, Any]]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build an (L x 20) activity matrix.

    Inputs:
      - sequence: UniProt canonical sequence (string)
      - variants: list of variation records from the Proteins variation API

    Matrix semantics:
      - L = sequence length (UniProt canonical)
      - columns = AA_ORDER ("ACDEFGHIKLMNPQRSTVWY")

      Base scores:
        - wild-type residue baseline       -> 0.75
        - missing substitutions            -> protein mean score (computed post hoc)

      Variant scores per record:
        - functional text (descr):
            "loss of enzyme activity"      -> 0.02
            "decreased enzyme activity"    -> 0.20
            "has XX% of wild-type activity" -> XX/100
        - clinical significance:
            "Pathogenic" / "Likely pathogenic" -> 0.02

        - if multiple annotations exist, take the LOWEST score.
        - if nothing specific is found, variant falls back to 0.40.

      If multiple variant records hit the same (position, alt AA),
      keep the MIN (worst) score.
    """
    L = len(sequence)
    activity_matrix = np.full((L, len(AA_ORDER)), np.nan, dtype=float)

    # Wild-type residues
    for i, aa in enumerate(sequence):
        idx = AA_TO_IDX.get(aa)
        if idx is not None:
            activity_matrix[i, idx] = 0.75

    used_variants: List[Dict[str, Any]] = []

    for var in variants:
        if var.get("type") != "VARIANT":
            continue

        begin = var.get("begin")
        end = var.get("end")

        try:
            pos_start = int(begin)
            pos_end = int(end)
        except (TypeError, ValueError):
            continue

        # Only handle single-residue missense for now
        if pos_start != pos_end:
            continue

        pos = pos_start
        pos_idx = pos - 1
        if pos_idx < 0 or pos_idx >= L:
            continue

        wild = var.get("wildType")
        alt = var.get("mutatedType") or var.get("alternativeSequence")

        if not (wild and alt):
            continue
        if len(wild) != 1 or len(alt) != 1:
            continue

        alt_aa = alt
        if alt_aa not in AA_TO_IDX:
            continue

        alt_idx = AA_TO_IDX[alt_aa]

        # Collect description-like text
        desc_text = collect_descriptive_text(var)
        desc_score = activity_score_from_description(desc_text)

        # Clinical significance-based score
        clin_score = clinical_score_from_variant_record(var)

        score_candidates = [s for s in (desc_score, clin_score) if s is not None]

        if score_candidates:
            score = min(score_candidates)
        else:
            score = 0.40

        current = activity_matrix[pos_idx, alt_idx]
        if np.isnan(current):
            activity_matrix[pos_idx, alt_idx] = score
        else:
            activity_matrix[pos_idx, alt_idx] = min(current, score)

        used_variants.append(
            {
                "position": pos,
                "wildType": wild,
                "alt": alt_aa,
                "score": score,
                "desc_score": desc_score,
                "clin_score": clin_score,
                "desc_text": desc_text,
                "clinicalSignificances": var.get("clinicalSignificances"),
            }
        )

    observed_scores = activity_matrix[np.isfinite(activity_matrix)]
    if observed_scores.size:
        fill_value = float(np.mean(observed_scores))
    else:
        fill_value = 0.40
    activity_matrix[np.isnan(activity_matrix)] = fill_value

    metadata = {
        "sequence_length": L,
        "sequence": sequence,
        "aa_order": AA_ORDER,
        "n_variants_used": len(used_variants),
        "variants": used_variants,
        "default_fill_value": fill_value,
    }

    return activity_matrix, metadata

# --- CLI / main ---
def fetch_build_protein_activity_matrix(
    structuredb_id: str | None = None,
    output_dir: str = ".",
    preferred_chains: str | List[str] | None = None,
    variants_source: str = "alphamissense",
    pdb_id: str | None = None,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Given a structuredb identifier, resolve the corresponding UniProt accession and fetch UniProt sequence.
    Then build activity matrix from one of:
      - AlphaMissense scores from UniProt REST (default)
      - EBI Proteins variation API (fallback or explicit source)

    Returns (None, metadata) if no UniProt mapping is available.
    """
    if structuredb_id is None:
        structuredb_id = pdb_id
    if structuredb_id is None:
        raise ValueError("fetch_build_protein_activity_matrix requires structuredb_id (or legacy pdb_id).")
    structuredb_id = str(structuredb_id)
    variants_source = str(variants_source).strip().lower()
    allowed_sources = {"alphamissense", "ebi_proteins_variation"}
    if variants_source not in allowed_sources:
        raise ValueError(
            f"Unsupported variants_source '{variants_source}'. Expected one of: {sorted(allowed_sources)}"
        )

    logger.info("Resolving UniProt accession for structuredb_id %s...", structuredb_id)
    try:
        acc = resolve_uniprot_accession_from_structuredb(
            structuredb_id,
            preferred_chains=preferred_chains,
        )
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 404:
            logger.warning(
                "No UniProt mapping found for structuredb_id %s (HTTP 404). "
                "Continuing without activity matrix.",
                structuredb_id,
            )
            return None, {
                "sequence": "",
                "uniprot_accession": None,
                "error": f"pdbe_sifts_http_{status}",
            }
        raise
    except Exception as exc:
        logger.warning(
            "Failed to resolve UniProt mapping for structuredb_id %s (%s). Continuing without activity matrix.",
            structuredb_id,
            exc,
        )
        return None, {
            "sequence": "",
            "uniprot_accession": None,
            "error": str(exc),
        }
    logger.info("  -> Selected UniProt accession: %s", acc)

    logger.info("Fetching UniProt sequence for %s...", acc)
    seq = fetch_uniprot_sequence(acc)
    logger.info("  Sequence length: %s", len(seq))

    meta_base: Dict[str, Any] = {
        "sequence_length": len(seq),
        "sequence": seq,
        "aa_order": AA_ORDER,
        "uniprot_accession": acc,
        "variants_source_requested": variants_source,
    }

    def _build_from_ebi_variation() -> Tuple[Optional[np.ndarray], Dict[str, Any], bool]:
        logger.info("Fetching variants from Proteins API for %s...", acc)
        variants = fetch_variants_from_proteins(acc)
        logger.info("  Total variant records fetched: %s", len(variants))
        if not variants:
            meta = dict(meta_base)
            meta.update(
                {
                    "source": "ebi_proteins_variation",
                    "n_variants_used": 0,
                    "variants": [],
                }
            )
            return None, meta, False
        activity_matrix, meta = build_activity_matrix(seq, variants)
        meta.update(meta_base)
        meta["source"] = "ebi_proteins_variation"
        has_data = int(meta.get("n_variants_used", 0)) > 0
        if not has_data:
            return None, meta, False
        return activity_matrix, meta, True

    activity_matrix: Optional[np.ndarray] = None
    meta: Dict[str, Any]

    if variants_source == "ebi_proteins_variation":
        activity_matrix, meta, has_data = _build_from_ebi_variation()
        if not has_data:
            logger.warning(
                "No usable ebi_proteins_variation data available for UniProt %s. Continuing without activity matrix.",
                acc,
            )
    else:
        logger.info("Fetching AlphaMissense pathogenicity scores via UniProt REST for %s...", acc)
        am_records = fetch_alphamissense_records_from_uniprot(acc)
        logger.info("  Total AlphaMissense records fetched: %s", len(am_records))

        has_am_data = False
        if am_records:
            try:
                activity_matrix, meta = build_activity_matrix_from_alphamissense(seq, am_records)
                has_am_data = activity_matrix is not None and int(meta.get("n_variants_used", 0)) > 0
            except Exception as exc:
                logger.warning(
                    "AlphaMissense data for %s failed validation/parsing (%s). Treating as unavailable.",
                    acc,
                    exc,
                )
                activity_matrix = None
                meta = {}
            if has_am_data:
                meta.update(meta_base)
                logger.info("Using AlphaMissense activity matrix for %s.", acc)
            else:
                logger.warning(
                    "AlphaMissense records were present for %s but no usable substitution scores were parsed.",
                    acc,
                )
        if not has_am_data:
            logger.warning(
                "AlphaMissense data unavailable for %s. Falling back to ebi_proteins_variation.",
                acc,
            )
            activity_matrix, meta, has_ebi_data = _build_from_ebi_variation()
            if not has_ebi_data:
                logger.warning(
                    "Neither AlphaMissense nor ebi_proteins_variation data are available for %s. "
                    "Continuing without activity matrix.",
                    acc,
                )
                activity_matrix = None
                meta = dict(meta_base)
                meta.update(
                    {
                        "source": "none",
                        "n_variants_used": 0,
                        "variants": [],
                    }
                )

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    artifact_prefix = structuredb_id.upper()
    npy_name = output_dir_path / f"{artifact_prefix}_{acc}_activity_matrix.npy"
    json_name = output_dir_path / f"{artifact_prefix}_{acc}_variants_metadata.json"

    if activity_matrix is not None:
        logger.info("Matrix shape: %s (positions x amino acids)", activity_matrix.shape)
        logger.info("Number of variant records used: %s", meta.get("n_variants_used", 0))
        np.save(npy_name, activity_matrix)
        logger.info("Saved matrix to: %s", npy_name)
    else:
        logger.info("No activity matrix generated for %s.", acc)

    with open(json_name, "w") as fh:
        json.dump(meta, fh, indent=2)

    logger.info("Saved variant metadata to: %s", json_name)

    return activity_matrix, meta

if __name__ == "__main__":
    if len(sys.argv) != 2:
        logger.info("Usage: %s <PDB_ID>", sys.argv[0])
        sys.exit(1)
    fetch_build_protein_activity_matrix(sys.argv[1])
