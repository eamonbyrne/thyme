import os
import random
import shutil
from pathlib import Path

import requests
from Bio import SeqIO
from Bio.Seq import Seq

from common import DATA_DIR

import logging
logger = logging.getLogger(__name__)

RAW_PROTEOME_DIR = DATA_DIR / "thyme" / "proteomes"

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/stream?format=fasta&query=organism_id:9606%20AND%20reviewed:true"


def fetch_consensus_proteome(output_path: str | os.PathLike[str] | None = None) -> str:
    """Downloads the consensus human proteome from UniProt (SwissProt)."""
    if output_path is None:
        output_path = RAW_PROTEOME_DIR / "consensus_proteome.fasta"
    output_path = Path(output_path)
    if os.path.exists(output_path):
        logger.info(f"{output_path} already exists. Skipping download.")
        return output_path
    logger.info("Fetching consensus proteome from UniProt...")
    r = requests.get(UNIPROT_URL)
    r.raise_for_status()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(r.content)
    logger.info(f"Saved consensus proteome to {output_path}")
    return output_path

def make_dummy_proteome(input_path, output_path=None, mutation_rate=0.001, seed: int = 0) -> str:
    """Makes a dummy proteome with random mutations."""
    input_path = Path(input_path)
    if output_path is None:
        output_path = RAW_PROTEOME_DIR / "dummy_proteome.fasta"
    rng = random.Random(seed)
    internal_dir = os.path.abspath(RAW_PROTEOME_DIR)
    output_abs_path = os.path.abspath(output_path)
    if os.path.exists(output_abs_path):
        # Check if output_path is inside internal directory
        if not output_abs_path.startswith(internal_dir):
            # Copy to internal directory
            internal_output_path = os.path.join(internal_dir, os.path.basename(output_path))
            os.makedirs(internal_dir, exist_ok=True)
            logger.info(f"Found existing dummy proteome at external path {output_abs_path}. Copying to internal path {internal_output_path}.")
            shutil.copy(output_abs_path, internal_output_path)
            return internal_output_path
        else:
            logger.info(f"{output_abs_path} already exists. Skipping dummy proteome creation.")
            return output_abs_path
    # If file does not exist, create dummy proteome
    os.makedirs(os.path.dirname(output_abs_path), exist_ok=True)
    records = []
    mutation_count = 0
    for record in SeqIO.parse(str(input_path), "fasta"):
        seq_list = list(str(record.seq))
        for i in range(len(seq_list)):
            if rng.random() < mutation_rate:
                seq_list[i] = rng.choice("ACDEFGHIKLMNPQRSTVWY")
                mutation_count += 1
        record.seq = Seq("".join(seq_list))
        records.append(record)
    logger.info(f"Total mutations made: {mutation_count}")
    SeqIO.write(records, output_abs_path, "fasta")
    logger.info(f"Saved dummy proteome to {output_abs_path}")
    return output_abs_path

if __name__ == "__main__":
    consensus_path = fetch_consensus_proteome()
    make_dummy_proteome(consensus_path)
