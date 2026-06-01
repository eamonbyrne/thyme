# kmer_generator.py
from collections import Counter
from Bio import SeqIO
import csv
import os
from tqdm import tqdm
import pickle
import logging
logger = logging.getLogger(__name__)

def generate_and_save_kmers(fasta_path, output_csv, ks=(9, 10, 11), external_pickle_path=None):
    """
    Generate and save a list of kmers and their frequencies to a CSV file.
    fasta_path: Path to the input FASTA file.
    output_csv: Path to the output CSV file.
    ks: tuple of k-mer lengths to extract.
    external_pickle_path: Path to an external pickle file to load/save k-mer data.
    This function reads sequences from the FASTA file, counts k-mers of specified lengths,
    and saves the counts to a CSV file.
    If the output CSV or external pickle already exists, it loads from them accordingly.
    Returns a dict of {k: {kmer: count}}.
    """

    # Convert ks to tuple if it's a single int
    if isinstance(ks, int):
        ks = (ks,)

    # If external pickle exists, load from it and save CSV copy if CSV doesn't exist
    if external_pickle_path is not None and os.path.exists(external_pickle_path):
        logger.info(f"Loading k-mer dictionary from external pickle file: {external_pickle_path}")
        with open(external_pickle_path, "rb") as pf:
            kmer_dict = pickle.load(pf)
        logger.info(f"Loaded k-mer dictionary from pickle with {sum(len(v) for v in kmer_dict.values())} k-mers.")
        if not os.path.exists(output_csv):
            logger.info(f"CSV file {output_csv} does not exist. Saving CSV copy.")
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
            with open(output_csv, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["k", "kmer", "count"])
                for k in ks:
                    for kmer, count in kmer_dict.get(k, {}).items():
                        writer.writerow([k, kmer, count])
            logger.info(f"Saved CSV copy to {output_csv}")
        else:
            logger.info(f"CSV file {output_csv} already exists. Skipping CSV write.")
        return kmer_dict

    # If external pickle doesn't exist, check if CSV exists and load from CSV
    if os.path.exists(output_csv):
        logger.info(f"Loading k-mer dictionary from existing CSV file: {output_csv}")
        kmer_dict = {k: {} for k in ks}
        with open(output_csv, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                k = int(row["k"])
                if k in ks:
                    kmer = row["kmer"]
                    count = int(row["count"])
                    kmer_dict[k][kmer] = count
        logger.info(f"Loaded k-mer dictionary from CSV with {sum(len(v) for v in kmer_dict.values())} k-mers.")
        return kmer_dict

    # If neither external pickle nor CSV exists, generate k-mers from FASTA
    logger.info(f"Processing FASTA file: {fasta_path} with k values: {ks}")
    kmer_counts = Counter()
    seq_count = 0

    # Read protein sequences from FASTA
    for record in tqdm(SeqIO.parse(fasta_path, "fasta"), desc="Processing sequences"):
        seq_count += 1
        seq = str(record.seq).upper()
        for k in ks:
            for i in range(len(seq) - k + 1):
                kmer = seq[i:i+k]
                kmer_counts[kmer] += 1

    logger.info(f"Processed {seq_count} sequences, generated {len(kmer_counts)} unique k-mers.")
    if len(kmer_counts) == 0:
        logger.warning("Warning: No k-mers were generated from the input FASTA file. Please check the input sequences and k values.")

    # Sort k-mers by frequency
    sorted_kmers = sorted(kmer_counts.items(), key=lambda x: x[1], reverse=True)
    logger.info(f"Sorted k-mers by frequency, in descending order.")
    logger.info(f"Top 10 most common k-mers:")
    for kmer, count in sorted_kmers[:10]:
        logger.info(f"{kmer}: {count}")

    # Prepare return value: dict of {k: {kmer: count}}
    kmer_dict = {k: {kmer: count for kmer, count in kmer_counts.items() if len(kmer) == k} for k in ks}

    # Ensure output directory exists before writing CSV
    logger.info(f"Saving k-mer counts to CSV file: {output_csv}")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "kmer", "count"])
        for kmer, count in tqdm(kmer_counts.items(), desc="Writing k-mers to CSV"):
            writer.writerow([len(kmer), kmer, count])
    logger.info(f"Saved {len(kmer_counts)} k-mers to {output_csv}")

    # Save k-mer dictionary to external pickle if path provided
    if external_pickle_path is not None:
        logger.info(f"Saving k-mer dictionary to external pickle file: {external_pickle_path}")
        os.makedirs(os.path.dirname(external_pickle_path), exist_ok=True)
        with open(external_pickle_path, "wb") as pf:
            pickle.dump(kmer_dict, pf)
        logger.info(f"Saved pickle file to {external_pickle_path}")

    return kmer_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate k-mers from a FASTA file and save to CSV.")
    parser.add_argument("fasta_path", help="Path to the input FASTA file.")
    parser.add_argument("output_csv", help="Path to the output CSV file.")
    parser.add_argument("--ks", type=int, nargs='*', default=[9, 10, 11], help="List of k-mer lengths to extract (default: 9, 10, 11).")
    parser.add_argument("--external_pickle_path", type=str, default=None, help="Path to external pickle file for loading/saving k-mer dictionary.")
    
    args = parser.parse_args()

    # Handle ks argument: if empty list, use default; if single int, convert to tuple
    if not args.ks:
        ks = (9, 10, 11)
    elif len(args.ks) == 1:
        ks = args.ks[0]
    else:
        ks = tuple(args.ks)
    
    generate_and_save_kmers(args.fasta_path, args.output_csv, ks, args.external_pickle_path)
    logger.info("K-mer generation complete.")