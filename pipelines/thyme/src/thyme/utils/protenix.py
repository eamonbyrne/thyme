import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _predict_with_protenix(
    decoded_seq: str,
    cache_root: Path,
    protein_id: str,
    query_name: str,
    model_name: Optional[str],
    cli_name: str,
    use_default_params: bool,
    use_msa: bool,
    seeds: Optional[str],
    timeout: int,
) -> Optional[Path]:
    """Run Protenix prediction via the CLI and return the predicted CIF path."""

    protenix_exe = shutil.which(cli_name)
    if not protenix_exe:
        logger.error("Could not find Protenix CLI '%s' in PATH.", cli_name)
        return None

    resolved_model_name = model_name or "protenix_base_default_v1.0.0"

    job_dir = cache_root / "protenix_runs" / protein_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_json = job_dir / "input.json"
    output_dir = job_dir / "output"

    payload = [
        {
            "name": protein_id,
            "covalent_bonds": [],
            "sequences": [
                {
                    "proteinChain": {
                        "count": 1,
                        "sequence": decoded_seq,
                        "modifications": [],
                    }
                }
            ],
        }
    ]
    input_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cmd = [
        protenix_exe,
        "pred",
        "-i",
        str(input_json),
        "-o",
        str(output_dir),
        "-n",
        resolved_model_name,
    ]
    if seeds:
        cmd.extend(["-s", str(seeds)])
    cmd.extend(["--use_default_params", "true" if use_default_params else "false"])
    cmd.extend(["--use_msa", "true" if use_msa else "false"])

    logger.info("Running Protenix prediction: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.error("Protenix prediction timed out after %s seconds for %s", timeout, query_name)
        return None
    except subprocess.CalledProcessError as exc:
        logger.error(
            "Protenix prediction failed (exit %s): %s",
            exc.returncode,
            exc.stderr.decode("utf-8", errors="ignore"),
        )
        return None
    else:
        if result.stdout:
            logger.debug("Protenix stdout:\n%s", result.stdout.decode("utf-8", errors="ignore"))
        if result.stderr:
            logger.debug("Protenix stderr:\n%s", result.stderr.decode("utf-8", errors="ignore"))

    predicted_path = _locate_protenix_cif(output_dir, protein_id)
    if not predicted_path:
        logger.error("Unable to locate Protenix output for %s in %s", protein_id, output_dir)
        return None
    return predicted_path


def _locate_protenix_cif(output_root: Path, protein_name: str) -> Optional[Path]:
    """Search Protenix outputs and prefer the sample with the highest pLDDT."""

    candidate_roots = [output_root / protein_name, output_root]
    best_match: Optional[tuple[float, float, Path]] = None

    for root in candidate_roots:
        if not root.exists():
            continue
        for pattern in ("predictions/*.cif", "predictions/*.pdb"):
            for structure_path in root.rglob(pattern):
                score = _load_protenix_plddt(structure_path)
                if score is None:
                    continue
                candidate = (score, structure_path.stat().st_mtime, structure_path)
                if best_match is None or candidate > best_match:
                    best_match = candidate

    if best_match is not None:
        return best_match[2]

    for root in candidate_roots:
        if not root.exists():
            continue
        for pattern in ("predictions/*.cif", "predictions/*.pdb"):
            matches = sorted(
                root.rglob(pattern),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0]
    return None


def _load_protenix_plddt(structure_path: Path) -> Optional[float]:
    """Return the pLDDT from the matching Protenix summary JSON, if present."""

    stem = structure_path.stem
    sample_marker = "_sample_"
    if sample_marker not in stem:
        return None

    prefix, sample_suffix = stem.rsplit(sample_marker, 1)
    summary_name = f"{prefix}_summary_confidence_sample_{sample_suffix}.json"
    summary_path = structure_path.with_name(summary_name)
    if not summary_path.exists():
        return None

    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read Protenix confidence summary %s: %s", summary_path, exc)
        return None

    plddt = payload.get("plddt")
    if plddt is None:
        return None
    try:
        return float(plddt)
    except (TypeError, ValueError):
        logger.warning("Invalid Protenix pLDDT value in %s: %r", summary_path, plddt)
        return None
