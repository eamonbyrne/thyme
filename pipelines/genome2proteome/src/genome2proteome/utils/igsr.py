"""Utilities for interacting with IGSR / 1000 Genomes datasets."""

from __future__ import annotations

import csv
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Dict, List, Optional

import requests

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import DatasetConfig, RuntimeConfig

IGSR_SAMPLE_PANEL_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"
# Legacy per-sample exome gVCFs (deprecated, retained for backwards compatibility).
IGSR_EXOME_BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000g_2504_high_coverage/working/20220407_liftover_grch38/freebayes"
# Multi-individual Phase 3 variant releases (GRCh38 liftover) across several mirrors.
PHASE3_VARIANT_SOURCES = [
    {
        "base": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/GRCh38_positions",
        "pattern": "ALL.{chrom}_GRCh38.genotypes.20170504.vcf.gz",
    },
    {
        "base": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/GRCh38_positions",
        "pattern": "ALL.{chrom_nochr}_GRCh38.genotypes.20170504.vcf.gz",
    },
    {
        "base": "https://hgdownload.soe.ucsc.edu/gbdb/hg38/1000Genomes",
        "pattern": "ALL.{chrom}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz",
    },
    {
        "base": "https://hgdownload.soe.ucsc.edu/gbdb/hg38/1000Genomes",
        "pattern": "ALL.{chrom_nochr}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz",
    },
]
PHASE3_CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
PHASE3_OPTIONAL_CHROMOSOMES = {"chrY"}


def _bcf_filename_from_vcf(basename: str) -> str:
    """Return the expected BCF filename for the given VCF basename."""

    return Path(basename).with_suffix("").with_suffix(".bcf").name


def _bcf_index_path(bcf_path: Path) -> Path:
    """Return the CSI index path corresponding to a BCF file."""

    return Path(str(bcf_path) + ".csi")


@dataclass
class SampleInfo:
    dataset: str
    sample_id: str
    population: Optional[str] = None
    super_population: Optional[str] = None
    gender: Optional[str] = None


def _download_stream(url: str, destination: Path, logger, chunk_size: int = 1 << 20, timeout: int = 60) -> Path:
    """Download a remote resource to `destination`, respecting caching."""

    if destination.exists():
        return destination

    logger.info("Trying to download from %s", url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
    return destination


def _download_panel(panel_path: Path, logger) -> Path:
    if panel_path.exists():
        return panel_path
    logger.info("Fetching IGSR sample panel: %s", IGSR_SAMPLE_PANEL_URL)
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(IGSR_SAMPLE_PANEL_URL, stream=True, timeout=30) as response:
        response.raise_for_status()
        with open(panel_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
    return panel_path


def resolve_sample(
    dataset: "DatasetConfig",
    genomes_root: Path,
    random_seed: Optional[int],
    logger,
) -> SampleInfo:
    """
    Resolve a sample from the IGSR ("1000 Genomes") dataset according to the configuration.
    If a specific sample ID is provided in the configuration, that sample is used.
    Otherwise, a random sample is selected from the IGSR sample panel.
    Args:
        dataset: Dataset configuration.
        genomes_dir: Directory under which to store per-sample genome data.
        random_seed: Optional random seed for reproducible sample selection.
        logger: Logger for diagnostic output.
    Returns:
        Resolved SampleInfo object.
    Raises:
        ValueError: If a specified sample ID is not found in the IGSR panel.
    """

    panel_dir = genomes_root / "manifests"
    panel_dir.mkdir(parents=True, exist_ok=True)
    panel_path = panel_dir / "igsr_panel.tsv"
    _download_panel(panel_path, logger)

    with open(panel_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)

    if dataset.sample_id:
        for row in rows:
            if row["sample"] == dataset.sample_id:
                return SampleInfo(
                    dataset=dataset.name,
                    sample_id=row["sample"],
                    population=row.get("pop") or None,
                    super_population=row.get("super_pop") or None,
                    gender=row.get("gender") or None,
                )
        raise ValueError(f"Sample {dataset.sample_id} not found in IGSR panel")

    rng = random.Random(random_seed)
    chosen = rng.choice(rows)
    return SampleInfo(
        dataset=dataset.name,
        sample_id=chosen["sample"],
        population=chosen.get("pop") or None,
        super_population=chosen.get("super_pop") or None,
        gender=chosen.get("gender") or None,
    )


def build_exome_vcf_urls(sample_id: str) -> List[str]:
    chromosomes = [f"chr{idx}" for idx in list(range(1, 23)) + ["X", "Y"]]
    urls = []
    for chrom in chromosomes:
        url = f"{IGSR_EXOME_BASE}/{sample_id}/{sample_id}.{chrom}.exome.vcf.gz"
        urls.append(url)
    return urls


def _phase3_chromosome_artifacts(chromosome: str) -> List[Dict[str, str]]:
    """Return possible URLs for a chromosome's multi-sample VCF (mirrors/patterns)."""

    chrom_nochr = chromosome[3:] if chromosome.startswith("chr") else chromosome
    candidates: List[Dict[str, str]] = []
    for source in PHASE3_VARIANT_SOURCES:
        basename = source["pattern"].format(chrom=chromosome, chrom_nochr=chrom_nochr)
        vcf_url = f"{source['base']}/{basename}"
        index_url = f"{vcf_url}.tbi"
        candidates.append({"vcf": vcf_url, "index": index_url, "basename": basename})
    return candidates


def _iter_bcf_candidates(
    chrom: str,
    cache_dir: Path,
    external_bcf_dir: Optional[Path],
) -> List[Path]:
    paths: List[Path] = []
    seen: set[str] = set()
    artifacts_options = _phase3_chromosome_artifacts(chrom)
    for artifacts in artifacts_options:
        bcf_name = _bcf_filename_from_vcf(artifacts["basename"])
        if bcf_name in seen:
            continue
        seen.add(bcf_name)
        if external_bcf_dir:
            paths.append(external_bcf_dir / bcf_name)
        paths.append(cache_dir / bcf_name)
        # also consider corresponding VCF paths for fallback conversion
        paths.append(cache_dir / artifacts["basename"])
    return paths


def _ensure_phase3_multisample_assets(
    cache_dir: Path,
    threads: int,
    logger,
    external_bcf_dir: Optional[Path],
) -> Dict[str, Path]:
    """Download (if needed) the GRCh38 Phase 3 multi-individual VCFs.

    These files contain large tables of genome-wide variants across all single-person samples in the dataset. 
    Rows are variants (i.e. DNA differences at particular positions in the genome); columns are samples (i.e. individual humans) with 0|0 for no mutation, 0|1 or 1|0 for heterozygous mutation, 1|1 for homozygous mutation at that position.
    
    These files are converted to BCF (binary) for faster downstream processing and cached."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    if external_bcf_dir:
        external_bcf_dir.mkdir(parents=True, exist_ok=True)
    chromosome_vcfs: Dict[str, Path] = {}

    for chrom in PHASE3_CHROMOSOMES:
        existing_bcf: Optional[Path] = None
        candidates = _iter_bcf_candidates(chrom, cache_dir, external_bcf_dir)
        for candidate in candidates:
            if candidate.suffix == ".bcf" and candidate.exists():
                _ensure_bcf_index(candidate, threads, logger)
                existing_bcf = candidate
                logger.info("Reusing cached multi-sample BCF for %s: %s", chrom, candidate)
                break
        if existing_bcf:
            chromosome_vcfs[chrom] = existing_bcf
            continue

        last_error: Optional[Exception] = None
        artifacts_options = _phase3_chromosome_artifacts(chrom)
        for artifacts in artifacts_options:
            vcf_path = cache_dir / artifacts["basename"]
            if not vcf_path.exists():
                try:
                    _download_stream(artifacts["vcf"], vcf_path, logger)
                except requests.exceptions.HTTPError as exc:
                    last_error = exc
                    status = getattr(exc.response, "status_code", None)
                    if status == 404:
                        logger.debug("Variant mirror missing %s (%s); trying fallback", artifacts["vcf"], status)
                        continue
                    raise

            bcf_path = _convert_to_bcf(vcf_path, threads, logger)
            # Ensure consistent chrom labels (chr-prefixed) in case the VCF uses numeric contigs
            chrom_map = cache_dir / "chrom_aliases" / "chr_prefix.map"
            if chrom_map.exists():
                logger.debug("Renaming chromosomes in BCF using %s", chrom_map)
                rename_cmd = [
                    "bcftools",
                    "annotate",
                    "--rename-chrs",
                    str(chrom_map),
                    "-Ob",
                    "-o",
                    str(bcf_path),
                    str(bcf_path),
                ]
                _run_bcftools(rename_cmd, logger)
                _ensure_bcf_index(bcf_path, threads, logger)
            chromosome_vcfs[chrom] = bcf_path
            logger.debug("Converted %s to %s", vcf_path, bcf_path)

            if external_bcf_dir:
                external_bcf_path = external_bcf_dir / bcf_path.name
                index_src = _bcf_index_path(bcf_path)
                index_dst = _bcf_index_path(external_bcf_path)
                if external_bcf_path.resolve() != bcf_path.resolve():
                    external_bcf_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(bcf_path, external_bcf_path)
                    shutil.copy2(index_src, index_dst)
                    logger.info("Cached %s to external directory %s", bcf_path.name, external_bcf_dir)

            if artifacts is not artifacts_options[0]:
                logger.info("Using alternate Phase 3 mirror for %s: %s", chrom, artifacts["vcf"])
            break
        else:
            if chrom in PHASE3_OPTIONAL_CHROMOSOMES:
                logger.warning(
                    "Skipping Phase 3 multi-sample download for optional chromosome %s; last error: %s",
                    chrom,
                    last_error,
                )
                continue
            raise RuntimeError(
                f"Failed to download Phase 3 variants for {chrom} from known mirrors; last error: {last_error}"
            )
    return chromosome_vcfs


def _run_bcftools(command: List[str | Path], logger) -> None:
    prepared_cmd = [os.fspath(arg) for arg in command]
    logger.info("Executing bcftools command: %s", " ".join(prepared_cmd))
    try:
        result = subprocess.run(prepared_cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("bcftools is required but was not found on PATH") from exc
    if result.returncode != 0:
        stderr = result.stderr.strip()
        logger.error("bcftools command failed (%s): %s", result.returncode, stderr or "no stderr output")
        raise RuntimeError(
            f"bcftools command failed ({result.returncode}): {' '.join(command)} :: {stderr or 'no stderr output'}"
        )
    if result.stderr.strip():
        logger.debug(result.stderr.strip())
    if result.stdout.strip():
        logger.debug(result.stdout.strip())


def _ensure_bcf_index(bcf_path: Path, threads: int, logger) -> Path:
    """Guarantee a CSI index exists for the given BCF."""

    index_path = _bcf_index_path(bcf_path)
    if index_path.exists():
        return index_path

    index_cmd = [
        "bcftools",
        "index",
        "--force",
        "--threads",
        str(max(1, threads)),
        str(bcf_path),
    ]
    try:
        _run_bcftools(index_cmd, logger)
    except RuntimeError as exc:
        message = str(exc)
        if "--threads" in message and "unrecognized option '--threads'" in message:
            logger.warning("bcftools index does not support --threads; retrying without multithreading")
            fallback_cmd = ["bcftools", "index", "--force", str(bcf_path)]
            _run_bcftools(fallback_cmd, logger)
        else:
            raise
    return index_path


def _convert_to_bcf(vcf_path: Path, threads: int, logger) -> Path:
    """Convert a multi-sample VCF into a compressed BCF for faster downstream operations."""

    bcf_path = vcf_path.with_suffix("")  # drop .gz -> .vcf
    bcf_path = bcf_path.with_suffix(".bcf")
    if bcf_path.exists():
        return bcf_path

    logger.info("Transcoding %s -> %s for faster access", vcf_path.name, bcf_path.name)
    convert_cmd = [
        "bcftools",
        "view",
        "--threads",
        str(max(1, threads)),
        "-Ob",
        "-o",
        str(bcf_path),
        str(vcf_path),
    ]
    _run_bcftools(convert_cmd, logger)

    _ensure_bcf_index(bcf_path, threads, logger)
    return bcf_path


def _subset_phase3_sample_variants(
    sample_id: str,
    chromosome_vcfs: Dict[str, Path],
    sample_dir: Path,
    threads: int,
    regions_path: Optional[Path],
    logger,
) -> List[Path]:
    """
    Create per-chromosome VCFs for a single sample (i.e. all the genome variants of a single human, split by chromosome into different output files) from the multi-sample dataset.
    Args:
        sample_id: Sample identifier.
        chromosome_vcfs: Mapping of chromosome names to multi-sample VCF paths.
        sample_dir: Directory under which to store per-sample VCFs.
        threads: Number of threads to use for subsetting.
        regions_path: Optional path to BED file defining regions of interest for subsetting.
        logger: Logger for diagnostic output.
    Returns:
        List of per-chromosome VCF paths for the given sample.
    Raises:
        RuntimeError: If no multi-sample VCFs are provided.
    """

    if not chromosome_vcfs:
        raise RuntimeError(f"No Phase 3 multi-sample variants available for subsetting {sample_id}")

    max_workers = max(1, min(len(chromosome_vcfs), max(1, threads)))
    ordered_chroms = list(chromosome_vcfs.keys())
    results: Dict[str, Path] = {}

    def _process_chromosome(chrom: str, multi_vcf: Path) -> Path:
        target = sample_dir / f"{sample_id}.{chrom}.vcf.gz"
        if target.exists():
            logger.info("Reusing cached per-sample VCF for %s: %s", chrom, target)
        else:
            logger.info("Subsetting %s for sample %s", multi_vcf.name, sample_id)
            command = [
                "bcftools",
                "view",
                "--threads",
                str(max(1, threads)),
                "--samples",
                sample_id,
            ]
            if regions_path and regions_path.exists():
                command.extend(["--regions-file", str(regions_path)])
            command.extend(
                [
                    "-Oz",
                    "-o",
                    str(target),
                    str(multi_vcf),
                ]
            )
            _run_bcftools(command, logger)

        index_command = [
            "bcftools",
            "index",
            "--force",
            "--threads",
            str(max(1, threads)),
            str(target),
        ]
        try:
            _run_bcftools(index_command, logger)
        except RuntimeError as exc:
            if "--threads" in " ".join(index_command) and "unrecognized option '--threads'" in str(exc):
                logger.warning("bcftools index does not support --threads; retrying without multithreading")
                fallback_cmd = ["bcftools", "index", "--force", str(target)]
                _run_bcftools(fallback_cmd, logger)
            else:
                raise
        logger.debug("Subset complete for %s: source=%s target=%s", chrom, multi_vcf, target)
        return target

    if max_workers == 1:
        for chrom, multi_vcf in chromosome_vcfs.items():
            results[chrom] = _process_chromosome(chrom, multi_vcf)
    else:
        logger.info("Subsetting chromosomes in parallel using %d workers", max_workers)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(_process_chromosome, chrom, multi_vcf): chrom
                for chrom, multi_vcf in chromosome_vcfs.items()
            }
            for future in as_completed(future_map):
                chrom = future_map[future]
                results[chrom] = future.result()

    return [results[chrom] for chrom in ordered_chroms if chrom in results]


def download_sample_variants(
    dataset: "DatasetConfig",
    sample_info: SampleInfo,
    genomes_root: Path,
    runtime: "RuntimeConfig",
    regions_path: Optional[Path],
    external_cache_dir: Optional[Path],
    logger,
) -> List[Path]:
    """Materialize per-sample variant VCFs by subsetting GRCh38 Phase 3 multi-sample archives (i.e. pull out all the genome variants for a single human from the multi-human variant file).

    The heavy multi-sample BCF intermediates are cached under ``genomes_dir/phase3_multisample`` and,
    when provided, mirrored into ``external_cache_dir`` so subsequent runs can pick up where they left off.
    Args:
        dataset: Dataset configuration.
        sample_info: Resolved sample information.
        genomes_dir: Directory under which to store per-sample genome data.
        runtime: Runtime configuration.
        regions_path: Optional path to BED file defining regions of interest for subsetting.
        external_cache_dir: Optional external directory for mirroring cached multi-sample BCFs.
        logger: Logger for diagnostic output.
    Returns:
        List of per-chromosome VCF paths for the given sample.
    """

    sample_dir = genomes_root / sample_info.sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    if dataset.use_exome_only:
        logger.warning(
            "Per-sample exome downloads from IGSR are deprecated. Falling back to Phase 3 multi-sample subsetting."
        )

    multisample_cache = genomes_root / "phase3_multisample"
    logger.debug(
        "Ensuring multi-sample assets in cache=%s external=%s",
        multisample_cache,
        external_cache_dir,
    )
    logger.info("Ensuring Phase 3 multi-sample VCF cache is populated at %s", multisample_cache)
    chromosome_vcfs = _ensure_phase3_multisample_assets(
        multisample_cache, runtime.num_threads, logger, external_cache_dir
    )
    logger.debug(
        "Chromosome BCF sources: %s",
        {chrom: str(path) for chrom, path in chromosome_vcfs.items()},
    )
    logger.info("Subsetting multi-sample VCFs to derive variants for %s", sample_info.sample_id)
    return _subset_phase3_sample_variants(
        sample_info.sample_id,
        chromosome_vcfs,
        sample_dir,
        runtime.num_threads,
        regions_path,
        logger,
    )


__all__ = ["resolve_sample", "download_sample_variants", "SampleInfo"]
