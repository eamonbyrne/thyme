"""Lightweight checks to ensure GFF3 is compatible with bcftools csq."""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _parse_attributes(field: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    if not field:
        return attrs
    for token in field.split(";"):
        token = token.strip()
        if not token:
            continue
        if "=" in token:
            key, value = token.split("=", 1)
            attrs[key] = value
    return attrs


def _normalise_identifier(value: str) -> str:
    if not value:
        return value
    return value.split(":", 1)[-1]


@dataclass
class GFF3Audit:
    genes: Dict[str, Dict]  # gene_id -> meta
    transcripts: Dict[str, Dict]
    cds_parents: List[str]
    errors: List[str]


def _is_protein_coding(attrs: Dict[str, str], keys: Tuple[str, ...]) -> bool:
    for key in keys:
        value = attrs.get(key)
        if not value:
            continue
        for token in value.split(","):
            if token.strip().lower() == "protein_coding":
                return True
    return False


def _analyse_gff3(lines: Iterable[str]) -> GFF3Audit:
    genes: Dict[str, Dict] = {}
    transcripts: Dict[str, Dict] = {}
    cds_parents: List[str] = []
    errors: List[str] = []

    for lineno, raw in enumerate(lines, start=1):
        raw = raw.rstrip("\n")
        if not raw or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if len(fields) < 9:
            errors.append(f"Line {lineno}: expected 9 columns, found {len(fields)}")
            continue
        chrom, source, feature_type, start, end, score, strand, phase, attr_field = fields
        feature_type = feature_type.lower()
        attrs = _parse_attributes(attr_field)

        if feature_type == "gene":
            gene_id = attrs.get("ID") or attrs.get("gene_id")
            if not gene_id:
                errors.append(f"Line {lineno}: gene feature missing ID")
                continue
            is_protein_gene = _is_protein_coding(attrs, ("biotype", "gene_type", "gene_biotype"))
            norm_gene_id = _normalise_identifier(gene_id)
            genes.setdefault(
                norm_gene_id,
                {
                    "line": lineno,
                    "raw_id": gene_id,
                    "biotype": attrs.get("biotype"),
                    "is_protein": is_protein_gene,
                },
            )
            continue

        if feature_type in {"transcript", "mrna"}:
            transcript_id = attrs.get("ID") or attrs.get("transcript_id")
            parent = attrs.get("Parent")
            if not transcript_id:
                errors.append(f"Line {lineno}: transcript feature missing ID")
                continue
            if not parent:
                errors.append(f"Line {lineno}: transcript {transcript_id} missing Parent")
            transcript_pc_hint = _is_protein_coding(
                attrs, ("biotype", "transcript_type", "transcript_biotype")
            )
            norm_transcript = _normalise_identifier(transcript_id)
            norm_parents = [_normalise_identifier(p) for p in parent.split(",")] if parent else []
            transcripts[norm_transcript] = {
                "line": lineno,
                "parents": norm_parents,
                "raw_id": transcript_id,
                "biotype": attrs.get("biotype"),
                "is_protein_hint": transcript_pc_hint,
            }
            continue

        if feature_type == "cds":
            parent = attrs.get("Parent")
            if not parent:
                errors.append(f"Line {lineno}: CDS feature missing Parent")
                continue
            parent_ids = [_normalise_identifier(p) for p in parent.split(",") if p]
            if not parent_ids:
                errors.append(f"Line {lineno}: CDS feature has empty Parent attribute")
            cds_parents.extend(parent_ids)
            continue

    return GFF3Audit(genes=genes, transcripts=transcripts, cds_parents=cds_parents, errors=errors)


def _read_gff_lines(gff_path: Path) -> List[str]:
    path = Path(gff_path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read().splitlines()
    return path.read_text(encoding="utf-8").splitlines()


def check_gff3_for_csq(gff_path: Path, logger=None) -> None:
    """Validate that GFF3 structure matches bcftools csq expectations.

    Raises
    ------
    ValueError
        If critical structural issues are detected.
    """

    audit = _analyse_gff3(_read_gff_lines(gff_path))
    for transcript_id, meta in audit.transcripts.items():
        if not meta["parents"]:
            audit.errors.append(
                f"Transcript {meta['raw_id']} (line {meta['line']}) missing Parent reference"
            )
            continue
        for parent in meta["parents"]:
            if parent not in audit.genes:
                audit.errors.append(
                    f"Transcript {meta['raw_id']} (line {meta['line']}) references unknown gene '{parent}'"
                )

    # Enforce biotype only for protein-coding genes/transcripts
    for gene_id, meta in audit.genes.items():
        if meta["is_protein"]:
            biotype = meta.get("biotype")
            if not biotype:
                audit.errors.append(
                    f"Line {meta['line']}: gene {meta['raw_id']} missing biotype attribute"
                )
            elif biotype.lower() != "protein_coding":
                audit.errors.append(
                    f"Line {meta['line']}: gene {meta['raw_id']} has unsupported biotype '{biotype}'"
                )

    for transcript_id, meta in audit.transcripts.items():
        requires_biotype = meta["is_protein_hint"]
        if not requires_biotype:
            for parent in meta["parents"]:
                parent_meta = audit.genes.get(parent)
                if parent_meta and parent_meta["is_protein"]:
                    requires_biotype = True
                    break
        if requires_biotype:
            biotype = meta.get("biotype")
            if not biotype:
                audit.errors.append(
                    f"Line {meta['line']}: transcript {meta['raw_id']} missing biotype attribute"
                )
            elif biotype.lower() != "protein_coding":
                audit.errors.append(
                    f"Line {meta['line']}: transcript {meta['raw_id']} has unsupported biotype '{biotype}'"
                )

    for parent in audit.cds_parents:
        if parent not in audit.transcripts:
            audit.errors.append(f"CDS references unknown transcript '{parent}'")

    if audit.errors:
        if logger:
            for err in audit.errors:
                logger.error("GFF3 validation: %s", err)
        raise ValueError(
            "GFF3 file is incompatible with bcftools csq. "
            "Please inspect the logged errors and adjust the annotation."
        )

    if logger:
        logger.debug(
            "GFF3 validation successful: %d genes, %d transcripts, %d CDS parents",
            len(audit.genes),
            len(audit.transcripts),
            len(audit.cds_parents),
        )


def validate_gff3_format(gff_path: Path, logger=None) -> None:
    """Backward-compatible alias for check_gff3_for_csq."""
    check_gff3_for_csq(gff_path, logger=logger)


__all__ = ["check_gff3_for_csq", "validate_gff3_format"]
