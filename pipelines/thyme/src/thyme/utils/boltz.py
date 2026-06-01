import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _predict_with_boltz(
    decoded_seq: str,
    cache_root: Path,
    protein_id: str,
    repo_location: Optional[str],
    use_msa_server: bool,
    timeout: int,
) -> Optional[Path]:
    """Run Boltz prediction and return the predicted PDB path."""

    boltz_cli = shutil.which("boltz")
    repo_path = Path(repo_location).expanduser().resolve() if repo_location else None
    chain_id = "A"

    if not boltz_cli:
        python_executable = os.environ.get("PYTHON", shutil.which("python") or shutil.which("python3"))
        if not python_executable:
            logger.error("Could not locate a python interpreter to invoke Boltz.")
            return None
        boltz_command = [python_executable, "-m", "boltz.cli", "predict"]
    else:
        boltz_command = [boltz_cli, "predict"]

    if repo_path is not None and not repo_path.exists():
        if boltz_cli:
            logger.warning(
                "Boltz repository not found at %s. Proceeding with installed CLI '%s'.",
                repo_path,
                boltz_cli,
            )
            repo_path = None
        else:
            logger.error("Boltz repository not found at %s. Clone it or provide a valid --boltz_repo.", repo_path)
            return None

    job_dir = cache_root / "boltz_runs" / protein_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_yaml = job_dir / f"{protein_id}.yaml"

    yaml_payload = (
        "sequences:\n"
        f"  - protein:\n"
        f"      id: {chain_id}\n"
        f"      sequence: {decoded_seq}\n"
    )
    input_yaml.write_text(yaml_payload, encoding="utf-8")

    env = os.environ.copy()
    if repo_path is not None:
        env["PYTHONPATH"] = (
            f"{repo_path}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else str(repo_path)
        )

    cmd = [*boltz_command, str(input_yaml.resolve())]
    if use_msa_server:
        cmd.append("--use_msa_server")

    logger.info("Running Boltz prediction: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            cwd=job_dir,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.error("Boltz prediction timed out after %s seconds for %s", timeout, protein_id)
        return None
    except subprocess.CalledProcessError as exc:
        logger.error(
            "Boltz prediction failed (exit %s): %s",
            exc.returncode,
            exc.stderr.decode("utf-8", errors="ignore"),
        )
        return None
    else:
        if result.stdout:
            logger.debug("Boltz stdout:\n%s", result.stdout.decode("utf-8", errors="ignore"))
        if result.stderr:
            logger.debug("Boltz stderr:\n%s", result.stderr.decode("utf-8", errors="ignore"))

    predicted_path = _locate_boltz_pdb(job_dir, repo_path, protein_id, cache_root)
    if not predicted_path:
        logger.error("Unable to locate Boltz output for %s", protein_id)
        return None
    return predicted_path


def _locate_boltz_pdb(
    job_dir: Path,
    repo_path: Optional[Path],
    protein_id: str,
    cache_root: Path,
) -> Optional[Path]:
    """Search plausible Boltz output directories for a structure matching `protein_id`."""

    candidate_roots = [
        job_dir / f"boltz_results_{protein_id}",
        job_dir / "outputs",
        job_dir / "output",
        job_dir,
        cache_root / "boltz_runs",
    ]
    if repo_path is not None:
        candidate_roots.extend(
            [
                repo_path / f"boltz_results_{protein_id}",
                repo_path / "outputs",
                repo_path / "output",
            ]
        )

    for root in candidate_roots:
        if not root.exists():
            continue
        search_order = [
            f"predictions/*{protein_id}*.pdb",
            f"predictions/*{protein_id}*.cif",
            f"*{protein_id}*.pdb",
            f"*{protein_id}*.cif",
            "predictions/*.pdb",
            "predictions/*.cif",
            "*.pdb",
            "*.cif",
        ]
        for pattern in search_order:
            matches = sorted(root.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                return matches[0]
    return None
