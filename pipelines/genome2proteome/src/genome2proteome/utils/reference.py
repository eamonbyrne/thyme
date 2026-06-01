"""Reference genome asset management."""

from __future__ import annotations

import gzip
import shutil
import subprocess
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import requests
from requests import RequestException
from Bio import SeqIO

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import ReferenceConfig

GRCH38_PRIMARY_ASM = "https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz"
GENCODE_V39_GTF = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_39/gencode.v39.annotation.gtf.gz"
GENCODE_V39_GFF3 = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_39/gencode.v39.annotation.gff3.gz"
GENCODE_V39_PROTEIN = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_39/gencode.v39.pc_translations.fa.gz"

_REFERENCE_BUILD_CONFIG = {
    "GRCh38": {
        "dir_name": "GRCh38",
        "fasta_url": GRCH38_PRIMARY_ASM,
        "fasta_filename": "GRCh38.fna.gz",
    },
}

_GENCODE_RELEASE_CONFIG = {
    "v39": {
        "dir_name": "GENCODE_v39",
        "gtf_url": GENCODE_V39_GTF,
        "gff3_url": GENCODE_V39_GFF3,
        "protein_url": GENCODE_V39_PROTEIN,
        "gtf_filename": "gencode.v39.annotation.gtf.gz",
        "gff3_filename": "gencode.v39.annotation.gff3.gz",
        "protein_filename": "gencode.v39.pc_translations.fa.gz",
    },
}

class ReferenceAssets(Dict[str, Path]):
    """Dictionary wrapper for reference file paths."""


def _download_file(url: str, target: Path, logger) -> Path:
    if target.exists():
        logger.info("Reference asset already present: %s", target)
        return target
    logger.info("Downloading %s -> %s", url, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(target, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        handle.write(chunk)
    except RequestException as exc:  # pragma: no cover - network variability
        if target.exists():
            target.unlink()
        raise RuntimeError(
            f"Failed to download required reference asset from {url}. "
            "Check your network connection or download the file manually."
        ) from exc
    return target


def _ensure_uncompressed_fasta(gz_path: Path, logger) -> Path:
    """Expand the downloaded gzip FASTA into an uncompressed file for indexing."""

    fasta_path = gz_path.with_suffix("")  # Strip the .gz extension
    if fasta_path.exists():
        return fasta_path

    logger.info("Decompressing reference FASTA: %s -> %s", gz_path, fasta_path)
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz_path, "rb") as src, open(fasta_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return fasta_path


_NC_TO_CHR = {
    "NC_000001.11": "1",
    "NC_000002.12": "2",
    "NC_000003.12": "3",
    "NC_000004.12": "4",
    "NC_000005.10": "5",
    "NC_000006.12": "6",
    "NC_000007.14": "7",
    "NC_000008.11": "8",
    "NC_000009.12": "9",
    "NC_000010.11": "10",
    "NC_000011.10": "11",
    "NC_000012.12": "12",
    "NC_000013.11": "13",
    "NC_000014.9": "14",
    "NC_000015.10": "15",
    "NC_000016.10": "16",
    "NC_000017.11": "17",
    "NC_000018.10": "18",
    "NC_000019.10": "19",
    "NC_000020.11": "20",
    "NC_000021.9": "21",
    "NC_000022.11": "22",
    "NC_000023.11": "X",
    "NC_000024.10": "Y",
    "NC_012920.1": "MT",
}


def _normalize_contig(label: str) -> str:
    token = label.strip().split()[0]
    if token in _NC_TO_CHR:
        return _NC_TO_CHR[token]
    base = token.split(".")[0]
    if base in _NC_TO_CHR:
        return _NC_TO_CHR[base]
    if token.lower().startswith("chr"):
        token = token[3:]
    upper = token.upper()
    if upper in {"X", "Y"}:
        return upper
    if upper in {"M", "MT"}:
        return "MT"
    return token


def _contig_sort_key(label: str) -> Tuple[int, str]:
    norm = _normalize_contig(label)
    try:
        return (int(norm), norm)
    except ValueError:
        order_map = {"X": 23, "Y": 24, "MT": 25}
        order = order_map.get(norm.upper(), 1000)
        return (order, norm)


def _ensure_chr_prefixed_fasta(fasta_path: Path, logger) -> Path:
    chr_path = fasta_path.with_name(fasta_path.stem + ".numeric" + fasta_path.suffix)
    if chr_path.exists():
        return chr_path

    logger.info("Generating chr-prefixed FASTA: %s -> %s", fasta_path, chr_path)
    records = []
    with open(fasta_path, "r", encoding="utf-8") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            src_id = record.id.split()[0]
            new_id = _normalize_contig(src_id)
            record.id = new_id
            record.name = new_id
            record.description = new_id
            records.append(record)
    chr_path.parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(records, chr_path, "fasta")
    return chr_path


def _ensure_cds_regions(gtf_gz_path: Path, logger) -> Path:
    """Derive CDS intervals from the GENCODE GTF to accelerate bcftools subsetting."""

    gtf_path = gtf_gz_path.with_suffix("")  # remove .gz -> .gtf
    regions_path = gtf_path.with_suffix(".cds.regions")
    if regions_path.exists():
        return regions_path

    logger.info("Deriving CDS regions from %s -> %s", gtf_gz_path, regions_path)
    regions_path.parent.mkdir(parents=True, exist_ok=True)
    entries: List[Tuple[Tuple[int, str], int, str]] = []
    with gzip.open(gtf_gz_path, "rt", encoding="utf-8") as src:
        for line in src:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            if fields[2] != "CDS":
                continue
            chrom = _normalize_contig(fields[0])
            try:
                start = int(fields[3])  # 1-based inclusive per GTF spec
            except ValueError:
                continue
            end = fields[4]
            entries.append((_contig_sort_key(chrom), start, end))

    entries.sort(key=lambda item: (item[0], item[1]))
    with open(regions_path, "w", encoding="utf-8") as dst:
        for key, start, end in entries:
            dst.write(f"{key[1]}\t{start}\t{end}\n")
    return regions_path


def _prepare_csq_gff3(gff3_path: Path, logger) -> Path:
    csq_path = gff3_path.with_suffix(".csq.gff3.gz")
    if csq_path.exists():
        return csq_path

    logger.info("Preparing bcftools csq compatible GFF3: %s -> %s", gff3_path, csq_path)
    csq_path.parent.mkdir(parents=True, exist_ok=True)

    def _strip_version(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return value.split(".")[0]

    def _set_attr(pairs, attr_dict, key, value):
        attr_dict[key] = value
        for idx, (k, _) in enumerate(pairs):
            if k == key:
                pairs[idx] = (k, value)
                return
        pairs.append((key, value))

    header_lines: List[str] = []
    sequence_regions: List[Tuple[Tuple[int, str], int, int]] = []
    feature_records: List[Tuple[Tuple[int, str], int, str, List[str]]] = []
    gene_id_map: Dict[str, str] = {}
    protein_coding_genes: set[str] = set()
    protein_coding_transcripts: set[str] = set()
    protein_coding_tokens = {"protein_coding"}
    excluded_transcripts: set[str] = set()
    transcript_cds_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def _alias_variants(value: Optional[str]) -> List[str]:
        if not value:
            return []
        variants: List[str] = []
        seen = set()

        def _add(token: Optional[str]):
            if token and token not in seen:
                seen.add(token)
                variants.append(token)

        stripped = _strip_version(value)
        _add(value)
        _add(stripped)
        if value and not value.startswith("gene:"):
            _add(f"gene:{value}")
        if stripped and not stripped.startswith("gene:"):
            _add(f"gene:{stripped}")
        return variants

    def _record_gene_alias(alias: Optional[str], canonical: str):
        for token in _alias_variants(alias):
            gene_id_map[token] = canonical

    def _has_protein_coding(attr_dict: Dict[str, str], keys: Tuple[str, ...]) -> bool:
        for key in keys:
            value = attr_dict.get(key)
            if not value:
                continue
            for token in value.split(","):
                if token.strip().lower() in protein_coding_tokens:
                    return True
        return False

    with gzip.open(gff3_path, "rt", encoding="utf-8") as src:
        for raw_line in src:
            if raw_line.startswith("##sequence-region"):
                parts = raw_line.strip().split()
                if len(parts) >= 4:
                    contig = _normalize_contig(parts[1])
                    sequence_regions.append((_contig_sort_key(contig), int(parts[2]), int(parts[3])))
                continue
            if raw_line.startswith("#"):
                header_lines.append(raw_line)
                continue

            line = raw_line.rstrip("\n")
            fields = line.split("\t")
            if len(fields) < 9:
                continue
            fields[0] = _normalize_contig(fields[0])
            feature_type = fields[2]
            attr_tokens = [token.strip() for token in fields[8].split(";") if token.strip()]
            attr_pairs: List[Tuple[str, str]] = []
            attr_dict: Dict[str, str] = {}
            other_tokens: List[str] = []
            for token in attr_tokens:
                if "=" in token:
                    key, value = token.split("=", 1)
                    attr_pairs.append((key, value))
                    attr_dict[key] = value
                else:
                    other_tokens.append(token)

            feature_lower = feature_type.lower()
            related_transcripts: List[str] = []
            if feature_lower == "gene":
                gene_attr_id = attr_dict.get("ID")
                gene_id_value = attr_dict.get("gene_id")
                canonical_gene_id = gene_attr_id
                if canonical_gene_id and not canonical_gene_id.startswith("gene:"):
                    canonical_gene_id = f"gene:{canonical_gene_id}"
                if not canonical_gene_id and gene_id_value:
                    canonical_gene_id = (
                        gene_id_value if gene_id_value.startswith("gene:") else f"gene:{gene_id_value}"
                    )
                if canonical_gene_id:
                    _set_attr(attr_pairs, attr_dict, "ID", canonical_gene_id)
                    _record_gene_alias(gene_attr_id, canonical_gene_id)
                    _record_gene_alias(gene_id_value, canonical_gene_id)
                    gene_entry_id = canonical_gene_id
                else:
                    gene_entry_id = None
                if gene_entry_id and _has_protein_coding(attr_dict, ("biotype", "gene_type", "gene_biotype")):
                    _set_attr(attr_pairs, attr_dict, "biotype", "protein_coding")
                    protein_coding_genes.add(gene_entry_id)
            elif feature_lower in {"transcript", "mrna"}:
                transcript_id = attr_dict.get("transcript_id") or attr_dict.get("ID")
                gene_id = attr_dict.get("gene_id")
                parent_attr = attr_dict.get("Parent")
                transcript_base = _strip_version(transcript_id)
                if transcript_base:
                    _set_attr(attr_pairs, attr_dict, "ID", f"transcript:{transcript_base}")
                canonical_transcript_id = attr_dict.get("ID")
                parent_id: Optional[str] = None
                for candidate in _alias_variants(gene_id):
                    parent_id = gene_id_map.get(candidate)
                    if parent_id:
                        break
                if not parent_id and parent_attr:
                    for token in parent_attr.split(","):
                        token = token.strip()
                        if not token:
                            continue
                        for candidate in _alias_variants(token):
                            parent_id = gene_id_map.get(candidate)
                            if parent_id:
                                break
                        if parent_id:
                            break
                if not parent_id and gene_id:
                    parent_id = gene_id if gene_id.startswith("gene:") else f"gene:{gene_id}"
                elif not parent_id and parent_attr:
                    parent_id = parent_attr
                if parent_id:
                    _set_attr(attr_pairs, attr_dict, "Parent", parent_id)
                transcript_is_protein = _has_protein_coding(
                    attr_dict, ("biotype", "transcript_type", "transcript_biotype")
                )
                if not transcript_is_protein and parent_id and parent_id in protein_coding_genes:
                    transcript_is_protein = True
                if transcript_is_protein:
                    _set_attr(attr_pairs, attr_dict, "biotype", "protein_coding")
                    if canonical_transcript_id:
                        protein_coding_transcripts.add(canonical_transcript_id)
                if canonical_transcript_id:
                    related_transcripts = [canonical_transcript_id]
            else:
                parent_value = attr_dict.get("Parent")
                if parent_value:
                    parents = []
                    parent_transcripts = []
                    for item in parent_value.split(","):
                        item = item.strip()
                        if not item:
                            continue
                        if item.startswith("transcript:"):
                            parents.append(item)
                            parent_transcripts.append(item)
                        else:
                            parents.append(f"transcript:{_strip_version(item) or item}")
                            parent_transcripts.append(f"transcript:{_strip_version(item) or item}")
                    if parents:
                        _set_attr(attr_pairs, attr_dict, "Parent", ",".join(parents))
                    related_transcripts = parent_transcripts

                if feature_lower == "cds":
                    try:
                        start_val = int(fields[3])
                        end_val = int(fields[4])
                        cds_len = abs(end_val - start_val) + 1
                    except ValueError:
                        cds_len = None
                    phase_field = fields[7]
                    if cds_len is not None and phase_field.isdigit() and related_transcripts:
                        phase_val = int(phase_field)
                        if cds_len % 3 != phase_val:
                            flagged = sorted(set(related_transcripts))
                            excluded_transcripts.update(flagged)
                            if logger:
                                logger.warning(
                                    "Excluding transcript %s due to CDS length/phase mismatch (len=%s, phase=%s)",
                                    ",".join(flagged),
                                    cds_len,
                                    phase_val,
                                )
                    if related_transcripts and cds_len is not None:
                        for transcript in related_transcripts:
                            intervals = transcript_cds_intervals[transcript]
                            overlap_found = False
                            for existing_start, existing_end in intervals:
                                if not (end_val < existing_start or start_val > existing_end):
                                    overlap_found = True
                                    break
                            if overlap_found:
                                if transcript not in excluded_transcripts:
                                    excluded_transcripts.add(transcript)
                                    if logger:
                                        logger.warning(
                                            "Excluding transcript %s due to overlapping CDS intervals (%s-%s)",
                                            transcript,
                                            start_val,
                                            end_val,
                                        )
                            else:
                                intervals.append((start_val, end_val))

            if feature_lower in {"start_codon", "stop_codon"}:
                parent_tokens = []
                parent_value = attr_dict.get("Parent")
                if parent_value:
                    parent_tokens = [token.strip() for token in parent_value.split(",") if token.strip()]
                if any(parent in protein_coding_transcripts for parent in parent_tokens):
                    _set_attr(attr_pairs, attr_dict, "biotype", "protein_coding")

            attr_components = [f"{k}={v}" for k, v in attr_pairs if v]
            attr_components.extend(other_tokens)
            fields[8] = ";".join(attr_components)
            if not related_transcripts and feature_lower in {"transcript", "mrna"}:
                canon_id = attr_dict.get("ID")
                if canon_id:
                    related_transcripts = [canon_id]

            feature_records.append((
                _contig_sort_key(fields[0]),
                int(fields[3]) if fields[3].isdigit() else 0,
                "\t".join(fields) + "\n",
                related_transcripts,
            ))

    sequence_regions.sort(key=lambda item: item[0])
    feature_records.sort(key=lambda item: (item[0], item[1]))

    with gzip.open(csq_path, "wt", encoding="utf-8") as dst:
        for line in header_lines:
            dst.write(line)
        for key, start, end in sequence_regions:
            dst.write(f"##sequence-region {key[1]} {start} {end}\n")
        for _, _, record, related_transcripts in feature_records:
            if related_transcripts and excluded_transcripts.intersection(related_transcripts):
                continue
            dst.write(record)

    return csq_path


def _ensure_chrom_map(cache_dir: Path, logger) -> Path:
    mapping_dir = cache_dir / "chrom_aliases"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = mapping_dir / "chr_prefix.map"
    if mapping_path.exists():
        return mapping_path

    logger.info("Writing chromosome rename map to %s", mapping_path)
    lines = []
    for num in range(1, 23):
        lines.append(f"chr{num}\t{num}\n")
        lines.append(f"{num}\t{num}\n")
    lines.extend(
        [
            "chrX\tX\n",
            "X\tX\n",
            "chrY\tY\n",
            "Y\tY\n",
            "chrM\tMT\n",
            "chrMT\tMT\n",
            "M\tMT\n",
            "MT\tMT\n",
        ]
    )
    for accession, chrom in _NC_TO_CHR.items():
        base = accession.split(".")[0]
        lines.append(f"{accession}\t{chrom}\n")
        lines.append(f"{base}\t{chrom}\n")
    with open(mapping_path, "w", encoding="utf-8") as handle:
        handle.writelines(lines)
    return mapping_path


def ensure_reference_assets(
    reference_root,
    logger,
    reference: Optional["ReferenceConfig"] = None,
) -> ReferenceAssets:
    """
    Ensure that all required reference genome assets are available locally.
    Downloads and prepares reference genome FASTA, GTF, GFF3, and derived files as needed.
    Returns a ReferenceAssets object mapping asset types to file paths.
    """
    reference_dir = Path(reference_root)
    reference_dir.mkdir(parents=True, exist_ok=True)

    build = reference.build if reference else "GRCh38"
    gencode_release = reference.gencode_release if reference else "v39"

    build_cfg = _REFERENCE_BUILD_CONFIG.get(build)
    if not build_cfg:
        raise ValueError(
            f"Unsupported reference build '{build}'. Supported builds: {sorted(_REFERENCE_BUILD_CONFIG)}"
        )
    gencode_cfg = _GENCODE_RELEASE_CONFIG.get(gencode_release)
    if not gencode_cfg:
        raise ValueError(
            "Unsupported GENCODE release "
            f"'{gencode_release}'. Supported releases: {sorted(_GENCODE_RELEASE_CONFIG)}"
        )
    if reference:
        logger.info("Using reference build=%s gencode_release=%s", build, gencode_release)

    fasta_gz_path = reference_dir / build_cfg["dir_name"] / build_cfg["fasta_filename"]
    gencode_dir = reference_dir / gencode_cfg["dir_name"]
    gtf_path = gencode_dir / gencode_cfg["gtf_filename"]
    gff3_path = gencode_dir / gencode_cfg["gff3_filename"]
    protein_fasta_path = gencode_dir / gencode_cfg["protein_filename"]

    _download_file(build_cfg["fasta_url"], fasta_gz_path, logger)
    _download_file(gencode_cfg["gtf_url"], gtf_path, logger)
    _download_file(gencode_cfg["gff3_url"], gff3_path, logger)
    _download_file(gencode_cfg["protein_url"], protein_fasta_path, logger)

    raw_fasta_path = _ensure_uncompressed_fasta(fasta_gz_path, logger)
    chr_fasta_path = _ensure_chr_prefixed_fasta(raw_fasta_path, logger)
    cds_regions_path = _ensure_cds_regions(gtf_path, logger)
    csq_gff_path = _prepare_csq_gff3(gff3_path, logger)
    chrom_map_path = _ensure_chrom_map(reference_dir, logger)

    samtools = shutil.which("samtools")
    if samtools:
        for fasta_path in (chr_fasta_path, raw_fasta_path):
            fai_file = fasta_path.with_suffix(fasta_path.suffix + ".fai")
            if not fai_file.exists():
                logger.info("Indexing reference FASTA with samtools faidx: %s", fasta_path)
                subprocess.run([samtools, "faidx", str(fasta_path)], check=True)
    else:
        logger.warning(
            "samtools not found on PATH; recommend running 'samtools faidx %s' before bcftools steps",
            chr_fasta_path,
        )

    return ReferenceAssets({
        "fasta": chr_fasta_path,
        "fasta_raw": raw_fasta_path,
        "gtf": gtf_path,
        "gff3": gff3_path,
        "csq_gff": csq_gff_path,
        "protein_fasta": protein_fasta_path,
        "cds_regions": cds_regions_path,
        "chrom_map": chrom_map_path,
    })


__all__ = ["ensure_reference_assets", "ReferenceAssets"]
