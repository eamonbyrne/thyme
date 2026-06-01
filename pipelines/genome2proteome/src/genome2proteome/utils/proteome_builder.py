"""Convert sample-specific variants into a personalized proteome."""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from Bio import SeqIO

from .paths import resolve_project_path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import AnnotationConfig, RuntimeConfig
from .igsr import SampleInfo
from .gff3_formatcheck import check_gff3_for_csq


class ProteomeBuildError(RuntimeError):
    """Raised when proteome synthesis fails."""


AA3_TO_1 = {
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
    "SEC": "U",
    "PYL": "O",
}


@dataclass
class ProteinTranslation:
    transcript_id: str
    protein_id: str
    gene_symbol: Optional[str]
    sequence: str


def _load_fetch_consensus_proteome():
    """Load the consensus proteome fetcher without importing full thyme."""
    module_path = resolve_project_path("pipelines/thyme/src/thyme/utils/proteome_fetcher.py")
    spec = spec_from_file_location("thyme_proteome_fetcher", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load proteome_fetcher module from {module_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fetch_consensus_proteome


def _run_command(command: List[str | Path], logger, cwd: Optional[Path] = None) -> None:
    prepared_cmd = [os.fspath(arg) for arg in command]
    logger.info("Running command: %s", " ".join(prepared_cmd))
    try:
        result = subprocess.run(prepared_cmd, cwd=cwd, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        missing = command[0]
        logger.error("Required executable '%s' was not found on PATH", missing)
        raise ProteomeBuildError(
            f"Missing dependency: '{missing}' is required to run this step. "
            "Install the tool or adjust your PATH."
        ) from exc
    if result.returncode != 0:
        logger.error("Command failed (%s): %s", result.returncode, result.stderr.strip())
        raise ProteomeBuildError(f"Command failed: {' '.join(prepared_cmd)}")
    if result.stdout.strip():
        logger.debug(result.stdout.strip())


def _capture_command(command: List[str | Path], logger, cwd: Optional[Path] = None) -> str:
    prepared_cmd = [os.fspath(arg) for arg in command]
    logger.info("Running command: %s", " ".join(prepared_cmd))
    try:
        result = subprocess.run(prepared_cmd, cwd=cwd, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        missing = command[0]
        logger.error("Required executable '%s' was not found on PATH", missing)
        raise ProteomeBuildError(
            f"Missing dependency: '{missing}' is required to run this step. "
            "Install the tool or adjust your PATH."
        ) from exc
    if result.returncode != 0:
        logger.error("Command failed (%s): %s", result.returncode, result.stderr.strip())
        raise ProteomeBuildError(f"Command failed: {' '.join(prepared_cmd)}")
    if result.stderr.strip():
        logger.debug(result.stderr.strip())
    return result.stdout


def _concatenate_vcfs(vcfs: Iterable[Path], target: Path, logger, threads: int) -> Path:
    """Concatenate multiple VCFs into a single bgzipped VCF using bcftools concat."""
    vcf_list = list(vcfs)
    if len(vcf_list) == 1:
        src = vcf_list[0]
        if src != target:
            shutil.copy2(src, target)
        return target
    command = [
        "bcftools",
        "concat",
        "--threads",
        str(threads),
        "-Oz",
        "-o",
        str(target),
        *[str(v) for v in vcf_list],
    ]
    _run_command(command, logger)
    _run_command(["bcftools", "index", str(target)], logger)
    return target


def _normalize_vcf(vcf_path: Path, reference_fasta: Path, threads: int, logger) -> Path:
    """Normalize VCF using bcftools norm: left-align and normalize indels, split multiallelics.
    """
    normalized = vcf_path.with_suffix("")
    normalized = normalized.with_suffix(".norm.vcf.gz")
    command = [
        "bcftools",
        "norm",
        "-f",
        str(reference_fasta),
        "-d",
        "any",
        "-Oz",
        str(vcf_path),
        "-o",
        str(normalized),
        "--threads",
        str(threads),
    ]
    _run_command(command, logger)
    _run_command(["bcftools", "index", str(normalized)], logger)
    return normalized


def _run_bcftools_csq(
    vcf_path: Path,
    reference_fasta: Path,
    gff3_path: Path,
    output_dir: Path,
    threads: int,
    logger,
    extra_args: Optional[List[str]] = None,
) -> Path:
    """Annotate VCF using bcftools csq to predict coding consequences."""
    annotated_vcf = output_dir / "bcftools_csq.vcf.gz"
    args = [str(arg) for arg in (extra_args or ["-p", "a"])]
    command = [
        "bcftools",
        "csq",
        "--threads",
        str(threads),
        "-f",
        str(reference_fasta),
        "-g",
        str(gff3_path),
        "-Oz",
        "-o",
        str(annotated_vcf),
        str(vcf_path),
    ]
    # insert args before input path (last element currently vcf_path)
    command = command[:-1] + args + command[-1:]
    logger.debug("Running bcftools csq: %s", " ".join(command))
    _run_command(command, logger)
    _run_command(["bcftools", "index", "--force", str(annotated_vcf)], logger)
    return annotated_vcf


def _rename_vcf_chromosomes(
    vcf_path: Path,
    chrom_map: Path,
    logger,
    threads: int,
) -> Path:
    """Rename VCF chromosomes using bcftools annotate --rename-chrs."""
    renamed_path = vcf_path.with_suffix("")
    renamed_path = renamed_path.with_suffix(".chr.vcf.gz")
    command = [
        "bcftools",
        "annotate",
        "--rename-chrs",
        str(chrom_map),
        "--threads",
        str(max(1, threads)),
        "-Oz",
        "-o",
        str(renamed_path),
        str(vcf_path),
    ]
    _run_command(command, logger)
    _run_command(["bcftools", "index", "--force", str(renamed_path)], logger)
    logger.debug("Renamed VCF saved to %s", renamed_path)
    return renamed_path


def _load_protein_translations(protein_fasta_path: Path, logger) -> Dict[str, ProteinTranslation]:
    """Load protein translations from a FASTA file into a dictionary."""
    translations: Dict[str, ProteinTranslation] = {}
    if not protein_fasta_path.exists():
        raise ProteomeBuildError(
            "Protein translation FASTA not found at "
            f"{protein_fasta_path}. Download the GENCODE protein translations manually "
            "or verify your reference cache."
        )
    open_fn = gzip.open if str(protein_fasta_path).endswith(".gz") else open
    try:
        handle = open_fn(protein_fasta_path, "rt", encoding="utf-8")
    except OSError as exc:  # pragma: no cover - depends on runtime filesystem state
        raise ProteomeBuildError(
            f"Failed to open protein translation FASTA at {protein_fasta_path}: {exc}."
            " Ensure the file is accessible in this runtime."
        ) from exc
    with handle:
        for record in SeqIO.parse(handle, "fasta"):
            description_fields = record.description.split()
            # Initialize transcript_id and gene_symbol for fallback
            transcript_id = None
            gene_symbol = None
            attrs: Dict[str, str] = {}
            for token in description_fields:
                if ":" in token:
                    key, value = token.split(":", 1)
                    attrs[key] = value
            # Update transcript_id and gene_symbol from attrs if present
            transcript_id = attrs.get("transcript") or transcript_id
            gene_symbol = attrs.get("gene_symbol") or attrs.get("gene") or gene_symbol
            # Fallback: handle pipe-delimited headers like
            # >ENSP...|ENST...|ENSG...|OTTHUMG...|OTTHUMT...|<transcript_name>|<gene_symbol>|<len>
            if transcript_id is None and "|" in record.description:
                pipe_tokens = [t.strip() for t in record.description.split("|") if t.strip()]
                # try to find ENST token
                for tok in pipe_tokens:
                    if tok.startswith("ENST"):
                        transcript_id = tok
                        break
                # gene symbol is usually second-to-last token in GENCODE/Ensembl pipe headers
                if gene_symbol is None and len(pipe_tokens) >= 2:
                    cand = pipe_tokens[-2]
                    # avoid taking numeric length or Ensembl IDs as symbol
                    if not cand.startswith(("ENSP", "ENST", "ENSG", "OTTHUMG", "OTTHUMT")) and not cand.isdigit():
                        gene_symbol = cand
            if not transcript_id:
                logger.debug("Skipping translation without transcript id: %s", record.id)
                continue
            transcript_base = transcript_id.split(".")[0]
            translation = ProteinTranslation(
                transcript_id=transcript_id,
                protein_id=record.id,
                gene_symbol=gene_symbol,
                sequence=str(record.seq),
            )
            translations.setdefault(transcript_base, translation)
            translations.setdefault(transcript_id, translation)
    logger.debug(
        "Translations loaded: %d entries (sample keys: %s)",
        len(translations),
        list(translations.keys())[:5],
    )
    if not translations:
        raise ProteomeBuildError(
            "No protein translations were parsed from "
            f"{protein_fasta_path}. The file may be empty or in an unexpected format. "
            "Confirm the file is readable (e.g., `zgrep -m1 '^>' <file>`), and note that both key:value and pipe-delimited Ensembl headers are supported."
        )
    logger.info("Loaded %d protein translations from %s", len(translations), protein_fasta_path)
    return translations


def _aa_token_to_one_letter(token: str) -> Optional[str]:
    token = token.strip()
    if not token:
        return None
    if len(token) == 1 and token.upper() in "ACDEFGHIKLMNPQRSTVWYOU*":
        mapped = token.upper()
        return "*" if mapped in {"*", "X"} else mapped
    upper = token.upper()
    if upper in AA3_TO_1:
        return AA3_TO_1[upper]
    if upper in {"TER", "STOP"}:
        return "*"
    return None


_AMINO_CHANGE_RE = re.compile(r"p\.([A-Za-z\*]{1,3})(\d+)([A-Za-z\*=?]{1,3})(?:.*)")
_AMINO_CHANGE_NUMERIC_RE = re.compile(
    r"^(?:(\d+)([A-Za-z\*])>(?:\d+)?([A-Za-z\*])|([A-Za-z\*])(\d+)([A-Za-z\*]))$"
) # Pattern 1: 172A>172V or Pattern 2: A172V


def _normalise_amino_change(token: str) -> str:
    token = (token or "").strip()
    if not token or token.startswith("p."):
        return token
    m = _AMINO_CHANGE_NUMERIC_RE.match(token)
    if m:
        # Pattern 1: 172A>172V (groups 1,2,3) – second numeric may be absent
        if m.group(1) and m.group(2) and m.group(3):
            pos = m.group(1)
            ref = m.group(2)
            alt = m.group(3)
            return f"p.{ref}{pos}{alt}"
        # Pattern 2: A172V (groups 4,5,6)
        if m.group(4) and m.group(5) and m.group(6):
            ref = m.group(4)
            pos = m.group(5)
            alt = m.group(6)
            return f"p.{ref}{pos}{alt}"
    return token


def _parse_amino_acid_change(annotation: str) -> Optional[Dict[str, str]]:
    if annotation in {"p.=", "p.?", "p."}:
        return None
    match = _AMINO_CHANGE_RE.match(annotation)
    if not match:
        return None
    ref_token, pos_str, alt_token = match.groups()
    if alt_token.endswith("fs"):
        return {"type": "frameshift"}
    if alt_token.endswith("X") and len(alt_token) > 1:
        alt_token = alt_token[-1]
    ref_aa = _aa_token_to_one_letter(ref_token)
    alt_aa = _aa_token_to_one_letter(alt_token.rstrip("=?"))
    if not pos_str.isdigit():
        return None
    pos = int(pos_str)
    if alt_token.startswith("="):
        return None
    if alt_aa == "*":
        return {"type": "stop_gained", "ref": ref_aa, "pos": pos}
    if not ref_aa or not alt_aa:
        return None
    return {"type": "substitution", "ref": ref_aa, "pos": pos, "alt": alt_aa}


def _apply_amino_acid_change(sequence: str, change: Dict[str, str], logger) -> Optional[str]:
    pos = change.get("pos")
    if not pos or pos <= 0 or pos > len(sequence):
        return None
    if change["type"] == "substitution":
        idx = pos - 1
        seq_list = list(sequence)
        ref = change.get("ref")
        if ref and seq_list[idx] != ref:
            logger.debug("Reference amino acid mismatch at position %s: expected %s, observed %s", pos, ref, seq_list[idx])
        seq_list[idx] = change["alt"]
        logger.debug("Applied substitution at position %s: %s -> %s", pos, ref, change["alt"])
        return "".join(seq_list)
    if change["type"] == "stop_gained":
        return sequence[: pos - 1]
    return None


def _parse_bcftools_csq(
    annotated_vcf: Path,
    translations: Dict[str, ProteinTranslation],
    logger,
) -> Dict[str, Dict[str, str]]:
    """Parse bcftools csq-annotated VCF to extract mutated protein sequences."""
    mutated_sequences: Dict[str, str] = {}
    sequence_cache: Dict[str, str] = {}
    consequences: Dict[str, set[str]] = defaultdict(set)
    hgvsp: Dict[str, List[str]] = defaultdict(list)
    protein_metadata: Dict[str, ProteinTranslation] = {}

    # First try FORMAT/BCSQ (haplotype-aware, per-sample). For single-sample VCFs,
    # bcftools csq typically stores consequences in FORMAT rather than INFO.
    stdout = _capture_command([
        "bcftools",
        "query",
        "-f",
        "[%BCSQ]\n",
        str(annotated_vcf),
    ], logger)
    lines = stdout.splitlines()
    nonempty_fmt = sum(1 for ln in lines if ln and ln != ".")

    def _looks_like_bcsq(entry: str) -> bool:
        if "|" in entry or "p." in entry or ":" in entry:
            return True
        lowered = entry.lower()
        return bool(re.search(r"(missense|synonymous|stop|start|frameshift)", lowered))

    use_info = nonempty_fmt == 0
    if not use_info:
        sample_entries = [ln for ln in lines if ln and ln != "."]
        if sample_entries:
            representative = sample_entries[0]
            if not _looks_like_bcsq(representative):
                use_info = True

    if use_info:
        # Fall back to INFO/BCSQ (site-level) if FORMAT is empty
        stdout = _capture_command([
            "bcftools",
            "query",
            "-f",
            "%INFO/BCSQ\n",
            str(annotated_vcf),
        ], logger)
        lines = stdout.splitlines()
        logger.debug("bcftools query (INFO/BCSQ) returned %d lines", len(lines))
    else:
        logger.debug("bcftools query (FORMAT/BCSQ) returned %d lines (%d non-empty)", len(lines), nonempty_fmt)

    # BCSQ default format (per header):
    # Consequence|gene|transcript|biotype|strand|amino_acid_change|dna_change
    # Entries for multiple transcripts are typically comma-separated, and
    # there can be multiple haplotypes separated by semicolons in some csq modes.
    skipped_no_trans = skipped_no_p = skipped_frameshift = skipped_no_parse = 0

    def _iter_entries(line: str):
        # Split on commas and semicolons to be robust to multiple-haplotype encodings
        for part in re.split(r"[;,]", line):
            part = part.strip()
            if part:
                yield part

    def _normalise_transcript_token(token: str) -> str:
        token = (token or "").strip()
        if not token:
            return token
        # Drop any parenthetical annotation bcftools may append
        if "(" in token:
            token = token.split("(", 1)[0].strip()
        # Remove known prefixes like transcript: / mrna: / gene:
        lower = token.lower()
        if lower.startswith(("transcript:", "mrna:", "gene:")) and ":" in token:
            token = token.split(":", 1)[1]
        # Some encodings include the transcript ID later in the string; pull out the first ENST-like token.
        match = re.search(r"(EN[ST]\w+(?:\.\d+)?)", token)
        if match:
            return match.group(1)
        return token

    for line in lines:
        if not line or line == ".":
            continue
        for entry in _iter_entries(line):
            # Prefer pipe-delimited parsing (BCSQ spec)
            if "|" in entry:
                fields = entry.split("|")
                # Pad to length 7 to avoid IndexError on malformed rows
                while len(fields) < 7:
                    fields.append("")
                consequence_term, gene, transcript_token, biotype, strand, amino_change, dna_change = fields[:7]
                transcript_token = _normalise_transcript_token(transcript_token)
                amino_change = _normalise_amino_change(amino_change)
                if transcript_token or amino_change:
                    logger.debug("Parsed BCSQ entry: transcript=%s amino_change=%s", transcript_token, amino_change)
            else:
                # Fallback: legacy colon-delimited parsing seen in some pipelines
                segments = entry.split(":")
                if not segments:
                    continue
                transcript_token = segments[0].lstrip(":").strip()
                remainder = segments[1:]
                if transcript_token == "transcript" and remainder:
                    transcript_token = remainder[0]; remainder = remainder[1:]
                elif transcript_token.startswith("transcript") and len(transcript_token.split("transcript", 1)) > 1:
                    t2 = transcript_token.split("transcript", 1)[1]
                    transcript_token = t2[1:] if t2.startswith(":") else t2
                if transcript_token.startswith("gene") and remainder:
                    transcript_token = remainder[0]; remainder = remainder[1:]
                if "(" in transcript_token:
                    transcript_token = transcript_token.split("(")[0]
                consequence_term = remainder[0] if remainder else ""
                amino_change = None
                for token in reversed(remainder):
                    if token.startswith("p."):
                        amino_change = token
                        break
                amino_change = _normalise_amino_change(amino_change)
                transcript_token = _normalise_transcript_token(transcript_token)

            if not transcript_token:
                skipped_no_trans += 1
                continue

            transcript_base = transcript_token.split(".")[0]
            translation = translations.get(transcript_token) or translations.get(transcript_base)
            if not translation:
                # Not found in translations; skip silently but keep stats if needed
                continue

            if not amino_change or not amino_change.startswith("p."):
                skipped_no_p += 1
                continue

            change = _parse_amino_acid_change(amino_change)
            if not change:
                skipped_no_parse += 1
                continue
            if change.get("type") == "frameshift":
                skipped_frameshift += 1
                continue

            current_seq = mutated_sequences.get(translation.protein_id)
            if current_seq is None:
                current_seq = translation.sequence
            new_seq = _apply_amino_acid_change(current_seq, change, logger)
            if new_seq is None:
                continue

            mutated_sequences[translation.protein_id] = new_seq
            sequence_cache.setdefault(translation.protein_id, translation.sequence)
            protein_metadata[translation.protein_id] = translation
            consequences[translation.protein_id].add(consequence_term or "unknown")
            hgvsp[translation.protein_id].append(amino_change)

    logger.debug(
        "BCSQ parse stats: skipped_no_trans=%d skipped_no_p=%d skipped_frameshift=%d skipped_no_parse=%d",
        skipped_no_trans, skipped_no_p, skipped_frameshift, skipped_no_parse,
    )

    mutated: Dict[str, Dict[str, str]] = {}
    for protein_id, seq in mutated_sequences.items():
        reference_seq = sequence_cache.get(protein_id)
        if reference_seq and seq == reference_seq:
            continue
        translation = protein_metadata[protein_id]
        hgvsp_label = ";".join(sorted(set(hgvsp[protein_id]))) if hgvsp.get(protein_id) else "NA"
        key = f"{protein_id}|{hgvsp_label}"
        mutated[key] = {
            "sequence": seq,
            "gene": translation.gene_symbol or "UNKNOWN",
            "transcript_id": translation.transcript_id,
            "protein_id": protein_id,
            "consequence": ",".join(sorted(consequences[protein_id])) if consequences.get(protein_id) else "unknown",
            "hgvsp": hgvsp_label,
        }

    logger.info("Derived %d mutated protein sequences using bcftools csq", len(mutated))
    logger.debug("Mutated protein IDs: %s", list(mutated.keys())[:10])
    return mutated


def _run_vep(
    vcf_path: Path,
    reference_fasta: Path,
    gtf_path: Path,
    output_dir: Path,
    threads: int,
    logger,
) -> Path:
    output_json = output_dir / "vep_output.json"
    command = [
        "vep",
        "--input_file",
        str(vcf_path),
        "--output_file",
        str(output_json),
        "--force_overwrite",
        "--offline",
        "--cache",
        "--format",
        "vcf",
        "--json",
        "--symbol",
        "--protein",
        "--canonical",
        "--pick_allele",
        "--fasta",
        str(reference_fasta),
        "--gtf",
        str(gtf_path),
        "--assembly",
        "GRCh38",
        "--fork",
        str(threads),
    ]
    _run_command(command, logger)
    return output_json


def _parse_vep_json(json_path: Path, logger) -> Dict[str, Dict[str, str]]:
    mutated: Dict[str, Dict[str, str]] = {}
    with open(json_path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            for tc in record.get("transcript_consequences", []):
                protein_seq = tc.get("protein_sequence")
                if not protein_seq:
                    continue
                transcript_id = tc.get("transcript_id")
                protein_id = tc.get("protein_id") or transcript_id
                consequence = ",".join(tc.get("consequence_terms", []))
                hgvsp = tc.get("hgvsp")
                key = f"{protein_id}|{hgvsp or 'NA'}"
                mutated[key] = {
                    "sequence": protein_seq,
                    "gene": tc.get("gene_symbol") or tc.get("gene_id") or "UNKNOWN",
                    "transcript_id": transcript_id,
                    "protein_id": protein_id,
                    "consequence": consequence,
                    "hgvsp": hgvsp,
                }
    logger.info("Parsed %d mutated protein sequences from VEP", len(mutated))
    return mutated


def _load_reference_proteome(reference_fasta_path: Path, logger) -> Dict[str, str]:
    """Load reference proteome sequences from FASTA into a dictionary."""
    proteins = {}
    for record in SeqIO.parse(str(reference_fasta_path), "fasta"):
        proteins[record.id] = str(record.seq)
    logger.info("Loaded %d reference protein sequences", len(proteins))
    return proteins


def build_individual_proteome(
    sample_info: SampleInfo,
    variant_paths: List[Path],
    reference_paths: Dict[str, Path],
    output_dir: Path,
    external_dir: Optional[Path],
    runtime: "RuntimeConfig",
    annotation: "AnnotationConfig",
    logger,
) -> Path:
    """
    Build an individualized proteome FASTA for a sample (i.e. single human) given its variants (i.e. genome differences relative to the reference genome).

    Steps: 
    1) Concatenate per-chromosome VCFs (from one individual) into a single all-chromosome VCF; 
    2) Rename chromosomes and normalize file format to ensure compatibility with bcftools_csq; 
    3) Annotate variants to predict protein consequences (i.e. does a variant cause a missense mutation, frameshift, etc?) using bcftools_csq (default, lighter computationally) or VEP (better, heavier computationally); 
    4) Apply predicted protein changes to reference proteome to generate individualized proteome FASTA.

    Args:
        sample_info: SampleInfo object for the target sample.
        variant_paths: List of VCF paths with sample-specific variants.
        reference_paths: Dictionary of reference asset paths (fasta, gtf, etc).
        output_dir: Directory to write per-sample outputs.
        external_dir: Optional external directory to copy final FASTA to.
        runtime: RuntimeConfig with runtime parameters.
        annotation: AnnotationConfig with annotation tool parameters.
        logger: Logger for logging messages.
    Returns:
        Path to the generated individualized proteome FASTA file.
    Raises:
        ProteomeBuildError: If any step in the proteome building process fails.
    """
    sample_output = output_dir / sample_info.sample_id
    sample_output.mkdir(parents=True, exist_ok=True)

    translations_for_reference: Optional[Dict[str, ProteinTranslation]] = None

    if runtime.dry_run:
        logger.warning("Dry-run enabled: skipping variant annotation and emitting stub proteome")
        mutated_proteins: Dict[str, Dict[str, str]] = {}
    else:
        merged_vcf = sample_output / f"{sample_info.sample_id}.merged.vcf.gz"
        merged_vcf = _concatenate_vcfs(variant_paths, merged_vcf, logger, runtime.num_threads)
        chrom_map_path = reference_paths.get("chrom_map")
        if chrom_map_path:
            logger.debug("Renaming VCF contigs using map %s", chrom_map_path)
            merged_vcf = _rename_vcf_chromosomes(merged_vcf, Path(chrom_map_path), logger, runtime.num_threads)
        else:
            logger.warning("Chromosome mapping file unavailable; proceeding without renaming contigs")
        normalized_vcf = _normalize_vcf(merged_vcf, reference_paths["fasta"], runtime.num_threads, logger)
        logger.debug("Normalized VCF path: %s", normalized_vcf)

        tool = (annotation.tool or "bcftools_csq").lower()
        if tool == "vep":
            logger.info(
                "Running VEP to predict protein consequences (est. resources: %s threads, >=16 GB RAM, CPU-intensive)",
                runtime.num_threads,
            )
            vep_json = _run_vep(
                normalized_vcf,
                reference_paths["fasta"],
                reference_paths["gtf"],
                sample_output,
                runtime.num_threads,
                logger,
            )
            mutated_proteins = _parse_vep_json(vep_json, logger)
        elif tool == "bcftools_csq":
            if "csq_gff" not in reference_paths or "protein_fasta" not in reference_paths:
                raise ProteomeBuildError(
                    "Reference assets must include csq-compatible GFF3 and protein translation FASTA for bcftools csq workflow"
                )
            try:
                check_gff3_for_csq(Path(reference_paths["csq_gff"]), logger)
            except ValueError as exc:
                raise ProteomeBuildError(str(exc)) from exc
            logger.info("Running bcftools csq to annotate coding consequences")
            annotated_vcf = _run_bcftools_csq(
                normalized_vcf,
                reference_paths["fasta"],
                reference_paths["csq_gff"],
                sample_output,
                runtime.num_threads,
                logger,
                annotation.bcftools_csq_opts,
            )
            logger.debug("Loading protein translations from %s", reference_paths["protein_fasta"])
            translations = _load_protein_translations(reference_paths["protein_fasta"], logger)
            translations_for_reference = translations
            mutated_proteins = _parse_bcftools_csq(annotated_vcf, translations, logger)
        else:
            raise ProteomeBuildError(f"Unsupported annotation tool: {annotation.tool}")
        logger.debug(
            "Annotation completed using %s; mutated entries=%d",
            tool,
            len(mutated_proteins),
        )

    reference_proteins: Dict[str, str]
    if translations_for_reference:
        reference_proteins = {}
        for translation in translations_for_reference.values():
            reference_proteins.setdefault(translation.protein_id, translation.sequence)
        logger.info("Using protein translations FASTA as reference proteome (%d entries)", len(reference_proteins))
    elif "protein_fasta" in reference_paths:
        logger.debug("Loading protein translations for reference proteome from %s", reference_paths["protein_fasta"])
        translations_for_reference = _load_protein_translations(reference_paths["protein_fasta"], logger)
        reference_proteins = {}
        for translation in translations_for_reference.values():
            reference_proteins.setdefault(translation.protein_id, translation.sequence)
        logger.info("Using protein translations FASTA as reference proteome (%d entries)", len(reference_proteins))
    else:
        fetch_consensus_proteome = _load_fetch_consensus_proteome()
        consensus_path = fetch_consensus_proteome()
        reference_proteins = _load_reference_proteome(Path(consensus_path), logger)

    fasta_lines: List[str] = []

    # Index mutated entries by protein_id so we can replace matching reference sequences.
    mutated_by_protein: Dict[str, Dict[str, str]] = {}
    for meta in mutated_proteins.values():
        protein_id = meta.get("protein_id")
        if not protein_id:
            continue
        mutated_by_protein[protein_id] = meta

    for accession, seq in reference_proteins.items():
        meta = mutated_by_protein.pop(accession, None)
        if meta:
            header_parts = [
                sample_info.sample_id,
                meta.get("gene") or "UNKNOWN",
                meta.get("protein_id") or accession,
                "mut",
            ]
            if meta.get("hgvsp"):
                header_parts.append(meta["hgvsp"].replace(":", "_"))
            header = ">" + "|".join(header_parts)
            fasta_lines.append(header)
            fasta_lines.append(meta["sequence"])
        else:
            header = f">{sample_info.sample_id}|{accession}|reference"
            fasta_lines.append(header)
            fasta_lines.append(seq)

    # Emit any mutated entries whose protein IDs were not present in the reference.
    for unique_id, meta in mutated_proteins.items():
        protein_id = meta.get("protein_id")
        if protein_id in reference_proteins:
            continue
        header_parts = [
            sample_info.sample_id,
            meta.get("gene") or "UNKNOWN",
            meta.get("protein_id") or unique_id,
            "mut",
        ]
        if meta.get("hgvsp"):
            header_parts.append(meta["hgvsp"].replace(":", "_"))
        header = ">" + "|".join(header_parts)
        fasta_lines.append(header)
        fasta_lines.append(meta["sequence"])

    fasta_text = "\n".join(fasta_lines) + "\n"
    output_fasta = sample_output / f"{sample_info.sample_id}_proteome.fasta"
    output_fasta.write_text(fasta_text)

    if external_dir:
        dest_dir = external_dir / "individual_proteomes"
        dest_dir.mkdir(parents=True, exist_ok=True)
        external_path = dest_dir / output_fasta.name
        shutil.copy2(output_fasta, external_path)
        return external_path

    return output_fasta
