# run_ligandmpnn.py
import os
import re
import subprocess
from pathlib import Path
from typing import Any
import numpy as np

from common.paths import DATA_DIR, LIGANDMPNN_DIR, PROJECT_ROOT

import logging
logger = logging.getLogger(__name__)

PIPELINE_DATA_ROOT = DATA_DIR / "thyme"
DEFAULT_TARGET_PROTEIN_ROOT = PIPELINE_DATA_ROOT / "target_proteins"
DEFAULT_TARGET_PROTEIN_ROOT.mkdir(parents=True, exist_ok=True)

_DEFAULT_MODEL_PARAMS = {
    "protein_mpnn": "proteinmpnn_v_48_020.pt",
}


def _resolve_python_binary(value: str) -> str:
    """Resolve repo-relative interpreter paths to absolute paths."""
    if not value:
        return value
    if os.path.sep in value or (os.path.altsep and os.path.altsep in value):
        path = Path(value)
        if not path.is_absolute():
            # Use an absolute path without dereferencing symlinks so venv entrypoints
            # keep their environment semantics instead of collapsing to the base Python.
            return os.path.abspath(os.fspath(PROJECT_ROOT / path))
    return value


def _validate_ligandmpnn_install(model_type: str) -> None:
    """Fail early with setup instructions when required LigandMPNN assets are missing."""
    ligandmpnn_dir = Path(LIGANDMPNN_DIR)
    run_py = ligandmpnn_dir / "run.py"
    if not run_py.exists():
        raise FileNotFoundError(
            f"LigandMPNN run.py not found at {run_py}. "
            "Install external tools from the repository root with: "
            "DOWNLOAD_LIGANDMPNN_MODELS=1 bash scripts/setup_external_tools.sh"
        )

    checkpoint_name = _DEFAULT_MODEL_PARAMS.get(str(model_type))
    if not checkpoint_name:
        return

    checkpoint_path = ligandmpnn_dir / "model_params" / checkpoint_name
    if checkpoint_path.exists():
        return

    raise FileNotFoundError(
        f"LigandMPNN checkpoint not found: {checkpoint_path}. "
        "Download the model weights from the repository root with: "
        "DOWNLOAD_LIGANDMPNN_MODELS=1 bash scripts/setup_external_tools.sh. "
        "Alternatively, from external/LigandMPNN run: "
        "bash ./get_model_params.sh ./model_params"
    )


def _infer_sequence_length_from_log_probs(log_probs: np.ndarray) -> int | None:
    """Infer sequence length from log_probs shape."""
    if not isinstance(log_probs, np.ndarray) or log_probs.ndim == 0:
        return None
    for axis, dim in enumerate(log_probs.shape):
        if dim in (20, 21) and axis > 0:
            return int(log_probs.shape[axis - 1])
    if log_probs.ndim >= 2 and log_probs.shape[-1] in (20, 21):
        return int(log_probs.shape[-2])
    return int(log_probs.shape[0])


def _normalize_seq_text(value: str) -> str:
    return re.sub(r"[^A-Za-z]", "", value).upper()


def _collect_sequence_candidates(value: Any, out: list[str], seen: set[str]) -> None:
    if value is None:
        return
    if isinstance(value, (bytes, np.bytes_)):
        try:
            value = value.decode("utf-8")
        except Exception:
            value = value.decode("latin-1", errors="ignore")
    if isinstance(value, (str, np.str_)):
        seq = _normalize_seq_text(str(value))
        if seq and seq not in seen:
            seen.add(seq)
            out.append(seq)
        return
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            _collect_sequence_candidates(value.item(), out, seen)
            return
        _collect_sequence_candidates(value.tolist(), out, seen)
        return
    if isinstance(value, (list, tuple)):
        string_items: list[str] = []
        all_stringish = True
        for item in value:
            if isinstance(item, (str, np.str_, bytes, np.bytes_)):
                if isinstance(item, (bytes, np.bytes_)):
                    try:
                        item = item.decode("utf-8")
                    except Exception:
                        item = item.decode("latin-1", errors="ignore")
                string_items.append(str(item))
            else:
                all_stringish = False
        if string_items and all(len(s.strip()) == 1 for s in string_items):
            _collect_sequence_candidates("".join(string_items), out, seen)
        if string_items and all_stringish:
            _collect_sequence_candidates("".join(string_items), out, seen)
            for item in string_items:
                _collect_sequence_candidates(item, out, seen)
        for item in value:
            _collect_sequence_candidates(item, out, seen)


def _select_sequence(raw_sequence: Any, log_probs: np.ndarray) -> str | None:
    candidates: list[str] = []
    _collect_sequence_candidates(raw_sequence, candidates, set())
    if not candidates:
        return None
    expected_len = _infer_sequence_length_from_log_probs(log_probs)
    if expected_len is not None:
        for seq in candidates:
            if len(seq) == expected_len:
                return seq
    return max(candidates, key=len)


def run_ligandmpnn(
    mpnn_cfg,
    structure_path=None,
    seeds=None,
    temps=None,
    output_dir=None,
):
    """Run LigandMPNN and return generated FASTA/NPZ artifacts."""
    if structure_path is None:
        structure_path = getattr(mpnn_cfg, "structure_path", None)
    if structure_path is None:
        structure_path = getattr(mpnn_cfg, "pdb_path", None)
    if seeds is None:
        seed_val = getattr(mpnn_cfg, "seed", 1)
        seeds = seed_val if isinstance(seed_val, (list, tuple)) else [seed_val]
    if temps is None:
        temp_val = getattr(mpnn_cfg, "temperature", 0.05)
        temps = temp_val if isinstance(temp_val, (list, tuple)) else [temp_val]

    def get_cfg_value(cfg, key, default=None):
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        else:
            return getattr(cfg, key, default)

    structure_stem = Path(structure_path).stem if structure_path else "unknown_structure"

    out_folder_value = getattr(mpnn_cfg, "out_folder", None)
    if output_dir is not None:
        out_dir = Path(output_dir)
    elif out_folder_value:
        out_dir = Path(out_folder_value)
    else:
        out_dir = DEFAULT_TARGET_PROTEIN_ROOT / structure_stem / "ligandmpnn"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in seeds:
        for temp in temps:
            out_subdir = out_dir / f"{Path(structure_path).stem}_seed{seed}_temp{temp}"
            out_subdir.mkdir(parents=True, exist_ok=True)

            python_binary = _resolve_python_binary(str(get_cfg_value(mpnn_cfg, "python_binary", "python")))
            model_type = str(get_cfg_value(mpnn_cfg, "model_type", "protein_mpnn"))
            _validate_ligandmpnn_install(model_type)
            cmd = [
                python_binary,
                str(Path(LIGANDMPNN_DIR) / "run.py"),
                "--model_type", model_type,
                "--pdb_path", str(structure_path),
                "--out_folder", str(out_subdir),
                "--batch_size", str(get_cfg_value(mpnn_cfg, "batch_size", 1)),
                "--number_of_batches", str(get_cfg_value(mpnn_cfg, "number_of_batches", 1)),
                "--save_stats", "1",
            ]

            # Add optional parameters only if explicitly defined and non-empty
            if seed is not None:
                cmd.extend(["--seed", str(seed)])

            if temp is not None:
                cmd.extend(["--temperature", str(temp)])

            zero_indexed = get_cfg_value(mpnn_cfg, "zero_indexed", True)
            cmd.extend(["--zero_indexed", "1" if zero_indexed else "0"])

            file_ending = get_cfg_value(mpnn_cfg, "file_ending", None)
            if file_ending:
                cmd.extend(["--file_ending", str(file_ending)]) 

            chains_to_design = get_cfg_value(mpnn_cfg, "chains_to_design", None)
            if chains_to_design:
                if isinstance(chains_to_design, (list, tuple)):
                    chains_str = " ".join(str(c) for c in chains_to_design)
                else:
                    chains_str = str(chains_to_design)
                cmd.extend(["--chains_to_design", chains_str])

            parse_these_chains_only = get_cfg_value(mpnn_cfg, "parse_these_chains_only", None)
            if parse_these_chains_only:
                if isinstance(parse_these_chains_only, (list, tuple)):
                    chains_str = " ".join(str(c) for c in parse_these_chains_only)
                else:
                    chains_str = str(parse_these_chains_only)
                cmd.extend(["--parse_these_chains_only", chains_str])

            redesigned_residues = get_cfg_value(mpnn_cfg, "redesigned_residues", None)
            if redesigned_residues:
                if isinstance(redesigned_residues, (list, tuple)):
                    redesigned_str = " ".join(str(r) for r in redesigned_residues)
                else:
                    redesigned_str = str(redesigned_residues)
                cmd.extend(["--redesigned_residues", redesigned_str])

            

            logger.info(f"Running LigandMPNN with command: {' '.join(cmd)}")
            subprocess.run(cmd, check=True, cwd=LIGANDMPNN_DIR)

            # Determine result files
            results_file = out_subdir / "results_dict.npz"
            loaded_from = None
            if results_file.exists():
                out_dict = np.load(results_file)
                loaded_from = str(results_file)
                logger.info(f"LigandMPNN results loaded from {results_file}")
            elif (out_subdir / "results_dict.pt").exists():
                import torch
                pt_file = out_subdir / "results_dict.pt"
                out_dict = torch.load(pt_file, map_location="cpu")
                loaded_from = str(pt_file)
                logger.info(f"LigandMPNN results loaded from {pt_file}")
            else:
                # Fallback: check for a .pt file in stats/ subdirectory
                import torch
                stats_file = out_subdir / "stats" / f"{Path(structure_path).stem}.pt"
                if not stats_file.exists():
                    file_ending = get_cfg_value(mpnn_cfg, "file_ending", None)
                    if file_ending:
                        alt_stats_file = out_subdir / "stats" / f"{Path(structure_path).stem}{file_ending}.pt"
                        if alt_stats_file.exists():
                            stats_file = alt_stats_file
                if stats_file.exists():
                    out_dict = torch.load(stats_file, map_location="cpu")
                    loaded_from = str(stats_file)
                    logger.info(f"LigandMPNN results loaded from stats subdirectory: {stats_file}")
                else:
                    raise FileNotFoundError(
                        "No LigandMPNN output found (results_dict.npz, results_dict.pt, or stats/<structure_id>.pt)."
                    )

            # Extract log_probs and sequence, and determine output file locations
            log_probs = out_dict["log_probs"]
            sequence = _select_sequence(out_dict["sequence"], np.asarray(log_probs)) if "sequence" in out_dict else None

            genp_npz_path = out_subdir / "log_probs.npz"
            np.savez(genp_npz_path, log_probs=log_probs)

            # Try to determine the FASTA output file location
            genp_fasta_path = None
            if sequence:
                genp_fasta_path = out_subdir / "sampled_sequences.fasta"
                with open(genp_fasta_path, "w") as f:
                    f.write(">LigandMPNN_generated\n")
                    f.write(sequence + "\n")
            else:
                # Try to find the FASTA file in the seqs subdirectory
                fa_path = out_subdir / "seqs" / f"{Path(structure_path).stem}.fa"
                if fa_path.exists():
                    genp_fasta_path = fa_path
                else:
                    file_ending = get_cfg_value(mpnn_cfg, "file_ending", None)
                    if file_ending:
                        alt_fa_path = out_subdir / "seqs" / f"{Path(structure_path).stem}{file_ending}.fa"
                        if alt_fa_path.exists():
                            genp_fasta_path = alt_fa_path

            # Only require the FASTA file if it exists or was generated, otherwise just log a warning if missing
            if genp_fasta_path is not None and not os.path.exists(genp_fasta_path):
                raise FileNotFoundError(f"Expected fasta output not found at {genp_fasta_path}")
            if not os.path.exists(genp_npz_path):
                raise FileNotFoundError(f"Expected log_probs npz output not found at {genp_npz_path}")

            results.append((genp_fasta_path, genp_npz_path))
            logger.info(f"LigandMPNN output saved to fasta: {genp_fasta_path} and npz: {genp_npz_path}")

    return results[0] if len(results) == 1 else results
