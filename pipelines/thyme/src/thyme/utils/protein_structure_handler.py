import os
import re
from pathlib import Path

import requests

from common import DATA_DIR

import logging
logger = logging.getLogger(__name__)

PIPELINE_DATA_ROOT = DATA_DIR / "thyme"
DEFAULT_PDB_DIR = PIPELINE_DATA_ROOT / "target_proteins"
DEFAULT_ALPHAFOLD_VERSION = 6


def _alphafold_file_info(structuredb_id: str) -> str:
    base_id = structuredb_id
    version = DEFAULT_ALPHAFOLD_VERSION
    if "-v" in structuredb_id:
        prefix, _, suffix = structuredb_id.rpartition("-v")
        if suffix.isdigit():
            base_id = prefix
            version = int(suffix)
    filename = f"{base_id}-model_v{version}.pdb"
    return f"https://alphafold.ebi.ac.uk/files/{filename}"


def _select_latest_alphafold_entry(entries: list[dict], base_uniprot_id: str) -> dict:
    matches = [
        entry for entry in entries
        if str(entry.get("uniprotAccession", "")).upper() == base_uniprot_id.upper()
    ]
    if not matches:
        matches = entries
    latest = [entry for entry in matches if entry.get("latestVersion") is True]
    if latest:
        return latest[0]

    def _version_key(entry: dict) -> int:
        try:
            return int(entry.get("version", -1))
        except (TypeError, ValueError):
            return -1

    return max(matches, key=_version_key)


def _alphafold_pdb_url_for_uniprot(uniprot_id: str) -> tuple[str, str]:
    base_id = re.sub(r"-\d+$", "", uniprot_id)
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{base_id}"
    r = requests.get(api_url)
    r.raise_for_status()
    data = r.json()
    entries = data if isinstance(data, list) else [data]
    if not entries:
        raise ValueError(f"No AlphaFold entries returned for UniProt ID {base_id}.")
    entry = _select_latest_alphafold_entry(entries, base_id)
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        raise ValueError(f"AlphaFold entry missing pdbUrl for UniProt ID {base_id}.")
    return pdb_url, base_id


def fetch_and_prepare_structure(
    structuredb_id=None,
    output_dir: str | os.PathLike[str] | None = None,
    pdb_id=None,
):
    if structuredb_id is None:
        structuredb_id = pdb_id
    if structuredb_id is None:
        raise ValueError("fetch_and_prepare_structure requires structuredb_id (or legacy pdb_id).")

    structuredb_id = str(structuredb_id)
    if output_dir is None:
        output_dir = DEFAULT_PDB_DIR / structuredb_id
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if structuredb_id.upper().startswith("AF-"):
        structure_url = _alphafold_file_info(structuredb_id)
        structure_path = output_dir / f"{structuredb_id}.pdb"
        source_label = f"AlphaFold structure {structuredb_id}"
    elif re.fullmatch(r"[0-9][A-Za-z0-9]{3}", structuredb_id):
        structure_url = f"https://files.rcsb.org/download/{structuredb_id}.pdb"
        structure_path = output_dir / f"{structuredb_id}.pdb"
        source_label = f"PDB structure {structuredb_id}"
    else:
        structure_url, base_id = _alphafold_pdb_url_for_uniprot(structuredb_id)
        structure_path = output_dir / f"{base_id}.pdb"
        source_label = f"AlphaFold UniProt structure {base_id}"

    if os.path.exists(structure_path):
        logger.info(f"Structure file {structure_path} already exists. Skipping download.")
        return structure_path

    logger.info(f"Fetching {source_label}...")
    r = requests.get(structure_url)
    r.raise_for_status()
    with open(structure_path, "wb") as f:
        f.write(r.content)

    logger.info(f"Structure saved to {structure_path}")
    # TODO: Add annotation fixes if needed (renumber residues, clean altlocs, etc.)
    return structure_path
