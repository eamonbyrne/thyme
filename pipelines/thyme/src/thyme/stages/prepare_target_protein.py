"""Stage 2: prepare target protein and UniProt-aligned log_probs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import ThymeConfig
from ..utils import (
    build_alignment_snapshot,
    expand_log_probs_to_uniprot,
    fetch_and_prepare_structure,
    fetch_build_protein_activity_matrix,
    get_pdb_to_uniprot_residue_map,
    normalize_log_probs_shape,
    run_ligandmpnn,
)
from ..utils.fixed_residue_overrides import (
    apply_fixed_residue_overrides,
    build_fixed_residue_adjustment_matrix,
    load_pdb_residue_identities,
    resolve_fixed_residue_overrides,
)
from ..utils.metrics import percent_identity
from ..utils.pdb_to_uniprot_variant_matrix import get_structure_to_uniprot_residue_map


def _normalize_values(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _resolve_ligandmpnn_cached_outputs(
    structure_path: Path,
    ligandmpnn_dir: Path,
    seed_values: list,
    temp_values: list,
    file_ending: Optional[str] = None,
) -> Optional[list[tuple[Path, Path]]]:
    outputs: list[tuple[Path, Path]] = []
    structure_stem = structure_path.stem
    for seed in seed_values:
        for temp in temp_values:
            out_subdir = ligandmpnn_dir / f"{structure_stem}_seed{seed}_temp{temp}"
            npz_path = out_subdir / "log_probs.npz"
            if not npz_path.exists():
                return None
            fasta_path = out_subdir / "sampled_sequences.fasta"
            if not fasta_path.exists():
                alt_fa = out_subdir / "seqs" / f"{structure_stem}.fa"
                if not alt_fa.exists() and file_ending:
                    alt_fa = out_subdir / "seqs" / f"{structure_stem}{file_ending}.fa"
                if not alt_fa.exists():
                    return None
                fasta_path = alt_fa
            outputs.append((fasta_path.resolve(), npz_path.resolve()))
    return outputs


def _alpha_signature(alpha: float, eps: float) -> str:
    return f"a{alpha:.6g}_e{eps:.3g}".replace(".", "p").replace("-", "m")


def _load_mapping_cache(path: Path) -> tuple[Optional[list[tuple[int, int]]], Optional[str]]:
    if not path.exists():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    residue_map = payload.get("residue_map")
    if not isinstance(residue_map, list):
        return None, None
    normalized = []
    for pair in residue_map:
        if isinstance(pair, list) and len(pair) == 2:
            normalized.append((int(pair[0]), int(pair[1])))
    chain_used = payload.get("chain_used")
    return normalized, (str(chain_used) if chain_used else None)


def prepare_target_protein(
    config: ThymeConfig,
    logger,
    target_proteins_root: Path,
    target_protein_dir: Optional[Path] = None,
    array_export_dir: Optional[Path] = None,
    pdb_id_safe: Optional[str] = None,
    target_cache_label: Optional[str] = None,
    structure_id_safe: Optional[str] = None,
) -> Dict[str, object]:
    """Stage: prepare_target_protein.

    Responsibilities:
    - Fetch/prepare target structure and create the working directory.
    - Run or reuse LigandMPNN outputs.
    - Fetch UniProt activity data, apply fixed-residue overrides, and cache artifacts.
    - Map structure residues to UniProt positions and expand log_probs to UniProt length.
    - Combine log_probs with activity matrix and persist prepared runs.
    """

    logger.info("=== STAGE 2: RUN STRUCT2SEQ ON TARGET PROTEIN ===")
    structure_id = str(config.ligandmpnn.structuredb_id)
    if structure_id_safe is None:
        structure_id_safe = pdb_id_safe or structure_id
    if pdb_id_safe is None:
        pdb_id_safe = structure_id_safe
    if target_cache_label is None:
        target_cache_label = structure_id_safe
    if target_protein_dir is None:
        target_protein_dir = target_proteins_root / target_cache_label
    if array_export_dir is None:
        array_export_dir = target_proteins_root.parent / "array_exports" / target_cache_label
    logger.info("Target cache label: %s", target_cache_label)

    logger.info("=== Stage 2a: Fetch and prepare target protein structure ===")
    target_protein_dir.mkdir(parents=True, exist_ok=True)
    array_export_dir.mkdir(parents=True, exist_ok=True)
    structure_path = fetch_and_prepare_structure(
        structuredb_id=config.ligandmpnn.structuredb_id,
        output_dir=target_protein_dir,
    )
    ligandmpnn_dir = target_protein_dir / "ligandmpnn"
    ligandmpnn_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Stage 2b: Run LigandMPNN on target protein to obtain log_probs ===")
    seeds = _normalize_values(config.ligandmpnn.seed)
    temps = _normalize_values(config.ligandmpnn.temperature)
    logger.info(
        "Running LigandMPNN for %s seed(s) × %s temperature(s) = %s runs",
        len(seeds),
        len(temps),
        len(seeds) * len(temps),
    )
    ligandmpnn_outputs = _resolve_ligandmpnn_cached_outputs(
        structure_path=structure_path,
        ligandmpnn_dir=ligandmpnn_dir,
        seed_values=seeds,
        temp_values=temps,
        file_ending=config.ligandmpnn.file_ending,
    )
    if ligandmpnn_outputs is None:
        logger.info("No complete cached LigandMPNN outputs found. Running LigandMPNN.")
        ligandmpnn_outputs = run_ligandmpnn(
            structure_path=structure_path,
            mpnn_cfg=config.ligandmpnn,
            output_dir=ligandmpnn_dir,
        )
        if isinstance(ligandmpnn_outputs, tuple):
            ligandmpnn_outputs = [ligandmpnn_outputs]
        ligandmpnn_outputs = [(Path(fasta).resolve(), Path(npz).resolve()) for fasta, npz in ligandmpnn_outputs]
    else:
        logger.info("Using cached LigandMPNN outputs from %s", ligandmpnn_dir.resolve())

    def _normalize_chains(value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [str(item) for item in value if item]

    preferred_chains = []
    preferred_chains.extend(_normalize_chains(config.ligandmpnn.chains_to_design))
    for chain in _normalize_chains(config.ligandmpnn.parse_these_chains_only):
        if chain not in preferred_chains:
            preferred_chains.append(chain)

    logger.info("=== Stage 2c: Generate activity matrix for target protein from Uniprot data ===")
    activity_enabled = bool(config.activity_matrix.variants_enabled)
    variants_source = str(config.activity_matrix.variants_source).strip().lower()
    source_tag = variants_source.replace("/", "_").replace("-", "_")
    activity_matrix_cache_path = target_protein_dir / f"activity_matrix_{source_tag}.npy"
    activity_meta_cache_path = target_protein_dir / f"activity_meta_{source_tag}.json"
    used_activity_cache = activity_matrix_cache_path.exists() and activity_meta_cache_path.exists()
    if used_activity_cache:
        logger.info("Using cached activity matrix and metadata from %s", target_protein_dir.resolve())
        activity_matrix = np.load(activity_matrix_cache_path)
        activity_meta = json.loads(activity_meta_cache_path.read_text(encoding="utf-8"))
    else:
        activity_matrix, activity_meta = fetch_build_protein_activity_matrix(
            structuredb_id=config.ligandmpnn.structuredb_id,
            output_dir=target_protein_dir,
            preferred_chains=preferred_chains or None,
            variants_source=variants_source,
        )
        activity_meta = dict(activity_meta or {})
        if activity_matrix is not None:
            np.save(activity_matrix_cache_path, activity_matrix)
        activity_meta_cache_path.write_text(json.dumps(activity_meta, indent=2), encoding="utf-8")
    activity_meta = dict(activity_meta or {})
    uniprot_seq = activity_meta.get("sequence", "") if activity_meta else ""
    uniprot_acc = activity_meta.get("uniprot_accession") if activity_meta else None
    if not uniprot_seq or not uniprot_acc:
        logger.warning(
            "UniProt mapping unavailable for PDB %s. Proceeding without activity matrix and using "
            "PDB-derived sequence length for alignment.",
            config.ligandmpnn.structuredb_id,
        )
        uniprot_seq = ""
        uniprot_acc = None
    alpha = float(config.activity_matrix.combine_alpha)
    eps = float(config.activity_matrix.combine_eps)
    alpha_sig = _alpha_signature(alpha, eps)
    reference_length_mode = config.ligandmpnn.reference_length_mode
    scaled_activity_matrix = None
    fixed_residue_overrides = []
    fixed_residue_adjustment_matrix = None
    fixed_adjustment_baseline = 0.40

    pdb_residues_cache = None

    def _get_pdb_residues():
        nonlocal pdb_residues_cache
        if pdb_residues_cache is None:
            pdb_residues_cache = load_pdb_residue_identities(structure_path)
        return pdb_residues_cache

    def _mapping_observed_identity(mapping: list[tuple[int, int]], chain_id: str) -> tuple[float, int]:
        if not uniprot_seq:
            return 0.0, 0
        pdb_residues = _get_pdb_residues()
        observed = 0
        matches = 0
        for pdb_pos, unp_pos in mapping:
            if not (0 < unp_pos <= len(uniprot_seq)):
                continue
            aa = pdb_residues.get((chain_id, pdb_pos))
            if not aa:
                continue
            observed += 1
            if aa == uniprot_seq[unp_pos - 1]:
                matches += 1
        if observed == 0:
            return 0.0, 0
        return matches / observed, observed

    def _structure_residue_map(accession: str, preferred_chain: str | None = None):
        try:
            mapping, chain_used = get_structure_to_uniprot_residue_map(
                structuredb_id=config.ligandmpnn.structuredb_id,
                accession=accession,
                structure_path=structure_path,
                preferred_chain=preferred_chain,
            )
        except Exception as structure_exc:
            mapping, chain_used = get_pdb_to_uniprot_residue_map(
                pdb_id=config.ligandmpnn.structuredb_id,
                accession=accession,
                preferred_chain=preferred_chain,
            )
            logger.info(
                "Falling back to legacy PDB residue mapping for %s after structure-aware mapping failed: %s",
                config.ligandmpnn.structuredb_id,
                structure_exc,
            )
        if not uniprot_seq:
            return mapping, chain_used

        base_score, base_obs = _mapping_observed_identity(mapping, chain_used)
        if base_obs < 50:
            return mapping, chain_used

        best_mapping = mapping
        best_shift = 0
        best_score = base_score
        best_obs = base_obs
        min_obs = max(50, int(base_obs * 0.9))
        for shift in range(-20, 21):
            if shift == 0:
                continue
            shifted = [
                (pdb_pos, unp_pos + shift)
                for pdb_pos, unp_pos in mapping
                if 0 < (unp_pos + shift) <= len(uniprot_seq)
            ]
            score, obs = _mapping_observed_identity(shifted, chain_used)
            if obs < min_obs:
                continue
            if score > best_score:
                best_mapping = shifted
                best_shift = shift
                best_score = score
                best_obs = obs

        if best_shift != 0 and best_score >= base_score + 0.05:
            logger.info(
                "Adjusted UniProt indices for chain %s by %+d based on observed residue identity "
                "(%.3f -> %.3f over %s/%s positions).",
                chain_used,
                best_shift,
                base_score,
                best_score,
                best_obs,
                base_obs,
            )
            return best_mapping, chain_used

        return mapping, chain_used

    if activity_matrix is not None and not used_activity_cache:
        if uniprot_acc:
            apply_fixed_residue_overrides(
                activity_matrix=activity_matrix,
                activity_meta=activity_meta,
                fixed_residues=config.activity_matrix.fixed_residues,
                structure_path=structure_path,
                pdb_id=config.ligandmpnn.structuredb_id,
                uniprot_acc=uniprot_acc,
                get_pdb_to_uniprot_residue_map=lambda pdb_id, accession, preferred_chain=None: _structure_residue_map(
                    accession=accession,
                    preferred_chain=preferred_chain,
                ),
                logger=logger,
                override_score=config.activity_matrix.fixed_residue_score,
            )
        np.save(activity_matrix_cache_path, activity_matrix)
        activity_meta_cache_path.write_text(
            json.dumps(activity_meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    if uniprot_acc and config.activity_matrix.fixed_residues:
        fixed_residue_overrides = resolve_fixed_residue_overrides(
            fixed_residues=config.activity_matrix.fixed_residues,
            structure_path=structure_path,
            pdb_id=config.ligandmpnn.structuredb_id,
            uniprot_acc=uniprot_acc,
            get_pdb_to_uniprot_residue_map=lambda pdb_id, accession, preferred_chain=None: _structure_residue_map(
                accession=accession,
                preferred_chain=preferred_chain,
            ),
            logger=logger,
        )

    if activity_matrix is not None:
        activity_matrix_path = array_export_dir / f"{pdb_id_safe}_activity_matrix.npy"
        np.save(activity_matrix_path, activity_matrix)
        logger.info("Saved activity matrix for visualization: %s", activity_matrix_path.resolve())
        scaled_activity_matrix = alpha * np.log(activity_matrix + eps)
        scaled_activity_matrix_path = array_export_dir / f"{pdb_id_safe}_scaled_activity_matrix_{alpha_sig}.npy"
        np.save(scaled_activity_matrix_path, scaled_activity_matrix)
        logger.info("Saved scaled activity matrix for visualization: %s", scaled_activity_matrix_path.resolve())
        if activity_meta and activity_meta.get("default_fill_value") is not None:
            fixed_adjustment_baseline = float(activity_meta["default_fill_value"])
    else:
        logger.info("Skipping scaled activity matrix save (no activity matrix available).")

    if fixed_residue_overrides and uniprot_seq:
        fixed_residue_adjustment_matrix = build_fixed_residue_adjustment_matrix(
            sequence_length=len(uniprot_seq),
            aa_count=20,
            fixed_overrides=fixed_residue_overrides,
            override_score=config.activity_matrix.fixed_residue_score,
            baseline_score=fixed_adjustment_baseline,
        )
        fixed_adjustment_path = array_export_dir / f"{pdb_id_safe}_fixed_residue_adjustment_matrix.npy"
        np.save(fixed_adjustment_path, fixed_residue_adjustment_matrix)
        logger.info("Saved fixed-residue adjustment matrix for visualization: %s", fixed_adjustment_path.resolve())

    logger.info("=== Stage 2d: Map LigandMPNN outputs to UniProt sequence ===")

    def _infer_sequence_length_from_log_probs(log_probs: np.ndarray) -> int | None:
        if not isinstance(log_probs, np.ndarray) or log_probs.ndim == 0:
            return None
        for axis, dim in enumerate(log_probs.shape):
            if dim in (20, 21) and axis > 0:
                return int(log_probs.shape[axis - 1])
        if log_probs.ndim >= 2 and log_probs.shape[-1] in (20, 21):
            return int(log_probs.shape[-2])
        return int(log_probs.shape[0])

    def _read_fasta_records(fasta_path: Path) -> list[str]:
        records: list[str] = []
        current: list[str] = []
        with open(fasta_path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current:
                        records.append("".join(current))
                        current = []
                    continue
                current.append(line)
        if current:
            records.append("".join(current))
        return records

    def _write_residue_mapping(path: Path, mapping: list[tuple[int, int]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("pdb_residue\tuniprot_residue\n")
            for pdb_res, unp_res in mapping:
                handle.write(f"{pdb_res}\t{unp_res}\n")

    def _trim_sequence(seq: str, length: int, label: str, run_idx: int) -> str:
        if len(seq) == length:
            return seq
        logger.warning(
            "%s sequence length %s differs from target scoring length %s for LigandMPNN output #%s. Truncating.",
            label,
            len(seq),
            length,
            run_idx,
        )
        return seq[:length]

    def _expand_sequence_to_uniprot(sequence: str, mapping: list[tuple[int, int]], uniprot_reference: str) -> str:
        if not uniprot_reference:
            return sequence
        expanded = list(uniprot_reference)
        for seq_idx, (_pdb_pos, unp_pos) in enumerate(mapping):
            if seq_idx >= len(sequence):
                break
            if 0 < unp_pos <= len(expanded):
                expanded[unp_pos - 1] = sequence[seq_idx]
        return "".join(expanded)

    residue_map = None
    chain_used = None
    mapping_saved = False
    mapping_cache_path = target_protein_dir / "residue_mapping.json"
    if uniprot_acc:
        residue_map, chain_used = _load_mapping_cache(mapping_cache_path)
        if residue_map is None:
            chain_pref = preferred_chains[0] if preferred_chains else None
            try:
                residue_map, chain_used = _structure_residue_map(accession=uniprot_acc, preferred_chain=chain_pref)
            except Exception as exc:
                logger.warning(
                    "Residue mapping unavailable for structure %s (%s). Falling back to identity mapping.",
                    config.ligandmpnn.structuredb_id,
                    exc,
                )
                residue_map = None
                chain_used = None
            else:
                mapping_cache_path.write_text(
                    json.dumps(
                        {
                            "chain_used": chain_used,
                            "residue_map": [[pdb_pos, unp_pos] for pdb_pos, unp_pos in residue_map],
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
        else:
            logger.info("Using cached residue mapping from %s", mapping_cache_path.resolve())
        if residue_map:
            logger.info(
                "Residue mapping for structure %s chain %s: %s residues map PDB %s–%s to UniProt %s–%s "
                "(UniProt length %s)",
                config.ligandmpnn.structuredb_id,
                chain_used,
                len(residue_map),
                residue_map[0][0],
                residue_map[-1][0],
                residue_map[0][1],
                residue_map[-1][1],
                len(uniprot_seq),
            )
            mapping_path = array_export_dir / f"{pdb_id_safe}_uniprot_mapping_chain_{chain_used}.tsv"
            _write_residue_mapping(mapping_path, residue_map)
            logger.info("Saved residue mapping to %s", mapping_path.resolve())
            mapping_saved = True

    genp_fasta_path = [pair[0] for pair in ligandmpnn_outputs]
    genp_npz_path = [pair[1] for pair in ligandmpnn_outputs]

    prepared_runs = []
    for idx, (fasta_path, npz_path) in enumerate(zip(genp_fasta_path, genp_npz_path), 1):
        logger.info("=== Stage 2e: Prepare UniProt-aligned log_probs for LigandMPNN output #%s ===", idx)

        log_probs = np.load(npz_path)["log_probs"]
        expected_seq_len = _infer_sequence_length_from_log_probs(log_probs)
        fasta_records = _read_fasta_records(Path(fasta_path))
        if not fasta_records:
            raise ValueError(f"No sequence records found in LigandMPNN FASTA: {fasta_path}")
        if len(fasta_records) > 1:
            logger.info(
                "LigandMPNN FASTA contains %s sequence records; selecting one record for alignment.",
                len(fasta_records),
            )
        pdb_seq = fasta_records[0]
        if expected_seq_len is not None:
            match = next((seq for seq in fasta_records if len(seq) == expected_seq_len), None)
            if match is not None:
                pdb_seq = match
            else:
                logger.warning(
                    "No FASTA sequence record matches inferred log_probs length %s; using first record length %s.",
                    expected_seq_len,
                    len(pdb_seq),
                )

        if residue_map is None:
            if not uniprot_seq:
                uniprot_seq = pdb_seq
            map_len = min(len(pdb_seq), len(uniprot_seq))
            residue_map = [(i + 1, i + 1) for i in range(map_len)]
            logger.warning(
                "No UniProt mapping available for structure %s; using identity residue map (length %s).",
                config.ligandmpnn.structuredb_id,
                len(residue_map),
            )
            if not mapping_saved:
                mapping_path = array_export_dir / f"{pdb_id_safe}_identity_mapping.tsv"
                _write_residue_mapping(mapping_path, residue_map)
                logger.info("Saved identity residue mapping to %s", mapping_path.resolve())
                mapping_saved = True
        elif uniprot_acc is None and len(residue_map) != len(pdb_seq):
            if not uniprot_seq or len(uniprot_seq) != len(pdb_seq):
                uniprot_seq = pdb_seq
            residue_map = [(i + 1, i + 1) for i in range(len(pdb_seq))]
            logger.warning(
                "No UniProt accession available; resetting to identity residue map (length %s).",
                len(residue_map),
            )
            if not mapping_saved:
                mapping_path = array_export_dir / f"{pdb_id_safe}_identity_mapping.tsv"
                _write_residue_mapping(mapping_path, residue_map)
                logger.info("Saved identity residue mapping to %s", mapping_path.resolve())
                mapping_saved = True

        log_probs = normalize_log_probs_shape(
            log_probs,
            target_len=len(residue_map),
            aa_dim=20,
            allow_extra_channel=True,
            allow_length_mismatch=True,
        )
        effective_len = min(len(residue_map), log_probs.shape[0], len(pdb_seq))
        if log_probs.shape[0] != len(residue_map):
            logger.warning(
                "LigandMPNN log_probs length %s differs from residue mapping length %s. Truncating to %s.",
                log_probs.shape[0],
                len(residue_map),
                effective_len,
            )
        if len(pdb_seq) != len(residue_map):
            logger.warning(
                "Input-structure-derived sequence length %s differs from residue mapping length %s. Truncating to %s.",
                len(pdb_seq),
                len(residue_map),
                effective_len,
            )
        log_probs_eff = log_probs[:effective_len, :]
        residue_map_eff = residue_map[:effective_len]
        pdb_seq_eff = pdb_seq[:effective_len]
        wildtype_seq = fasta_records[0]
        optimal_seq = fasta_records[1] if len(fasta_records) >= 2 else wildtype_seq
        wildtype_seq_eff = _trim_sequence(wildtype_seq, effective_len, "Wildtype", idx)
        optimal_seq_eff = _trim_sequence(optimal_seq, effective_len, "Optimal", idx)

        pdb_seq_for_alignment = pdb_seq_eff
        if uniprot_seq:
            if chain_used:
                pdb_residues = load_pdb_residue_identities(structure_path)
                pdb_mapped = []
                missing_count = 0
                for _seq_idx, (pdb_pos, _unp_pos) in enumerate(residue_map_eff):
                    aa = pdb_residues.get((chain_used, pdb_pos))
                    if not aa:
                        aa = "-"
                        missing_count += 1
                    pdb_mapped.append(aa)
                if pdb_mapped:
                    pdb_seq_for_alignment = "".join(pdb_mapped)
                if any(aa != "-" for aa in pdb_mapped):
                    if missing_count:
                        logger.info(
                            "Alignment has %s/%s mapped positions absent in structure chain %s (rendered as '-').",
                            missing_count,
                            len(pdb_mapped),
                            chain_used,
                        )
                    if missing_count == len(pdb_mapped):
                        logger.warning(
                            "No usable structure residues found for chain %s for mapped positions.",
                            chain_used,
                        )
            pairs_for_pid = []
            for (_pdb_pos, unp_pos), aa in zip(residue_map_eff, pdb_seq_for_alignment):
                if aa == "-":
                    continue
                if 0 < unp_pos <= len(uniprot_seq):
                    pairs_for_pid.append((uniprot_seq[unp_pos - 1], aa))
            if pairs_for_pid:
                uniprot_mapped = "".join(unp for unp, _aa in pairs_for_pid)
                pdb_pid_seq = "".join(aa for _unp, aa in pairs_for_pid)
                pid = percent_identity(uniprot_mapped, pdb_pid_seq)
                logger.info(
                    "UniProt vs structure chain alignment percent identity: %.3f (observed mapped length %s).",
                    pid,
                    len(pairs_for_pid),
                )
                if pid < 0.5:
                    logger.warning(
                        "Low UniProt/structure alignment (%.3f). Check chain selection and UniProt mapping.",
                        pid,
                    )

        gap_mode = getattr(config.ligandmpnn, "gap_fill_mode", "uniform")
        gap_val = getattr(config.ligandmpnn, "gap_fill_value", None)
        full_log_probs_path = array_export_dir / f"ligandmpnn_output_{idx}_full_log_probs.npy"
        if full_log_probs_path.exists():
            full_log_probs = np.load(full_log_probs_path)
            logger.info(
                "Loaded cached UniProt-aligned full_log_probs for LigandMPNN output #%s: %s",
                idx,
                full_log_probs_path.resolve(),
            )
        else:
            full_log_probs = expand_log_probs_to_uniprot(
                uniprot_seq=uniprot_seq,
                log_probs=log_probs_eff,
                residue_map=residue_map_eff,
                gap_fill_mode=gap_mode,
                gap_fill_value=gap_val,
            )
            np.save(full_log_probs_path, full_log_probs)
            logger.info(
                "Saved UniProt-aligned full_log_probs for LigandMPNN output #%s: %s",
                idx,
                full_log_probs_path.resolve(),
            )

        structure_scoring_log_probs = log_probs_eff
        if activity_matrix is not None:
            structure_activity_matrix = np.full(
                (effective_len, activity_matrix.shape[1]),
                fixed_adjustment_baseline,
                dtype=activity_matrix.dtype,
            )
            for row_idx, (_pdb_pos, unp_pos) in enumerate(residue_map_eff):
                if 0 < unp_pos <= activity_matrix.shape[0]:
                    structure_activity_matrix[row_idx, :] = activity_matrix[unp_pos - 1, :]
            scaled_structure_activity_matrix = alpha * np.log(structure_activity_matrix + eps)
        else:
            scaled_structure_activity_matrix = None
        if fixed_residue_adjustment_matrix is not None:
            structure_fixed_adjustment_matrix = np.full(
                (effective_len, fixed_residue_adjustment_matrix.shape[1]),
                1.0,
                dtype=fixed_residue_adjustment_matrix.dtype,
            )
            for row_idx, (_pdb_pos, unp_pos) in enumerate(residue_map_eff):
                if 0 < unp_pos <= fixed_residue_adjustment_matrix.shape[0]:
                    structure_fixed_adjustment_matrix[row_idx, :] = fixed_residue_adjustment_matrix[unp_pos - 1, :]
            scaled_structure_fixed_adjustment = alpha * np.log(structure_fixed_adjustment_matrix + eps)
        else:
            scaled_structure_fixed_adjustment = None

        adjusted_log_probs_path = (
            array_export_dir / f"ligandmpnn_output_{idx}_adjusted_log_probs_{reference_length_mode}_{alpha_sig}.npy"
        )
        if adjusted_log_probs_path.exists():
            adjusted_log_probs = np.load(adjusted_log_probs_path)
            scoring_log_probs_path = (
                array_export_dir / f"ligandmpnn_output_{idx}_scoring_log_probs_{reference_length_mode}.npy"
            )
            scoring_log_probs = np.load(scoring_log_probs_path) if scoring_log_probs_path.exists() else None
            if reference_length_mode == "uniprot":
                scoring_wildtype_seq = uniprot_seq or wildtype_seq_eff
                scoring_optimal_seq = (
                    _expand_sequence_to_uniprot(optimal_seq_eff, residue_map_eff, uniprot_seq)
                    if uniprot_seq
                    else optimal_seq_eff
                )
                decode_seq_length = len(scoring_wildtype_seq)
            else:
                scoring_wildtype_seq = wildtype_seq_eff
                scoring_optimal_seq = optimal_seq_eff
                decode_seq_length = effective_len
            logger.info(
                "Loaded cached %s-space adjusted_log_probs for LigandMPNN output #%s: %s",
                reference_length_mode,
                idx,
                adjusted_log_probs_path.resolve(),
            )
            prepared_runs.append(
                {
                    "idx": idx,
                    "adjusted_log_probs": adjusted_log_probs,
                    "adjusted_log_probs_path": adjusted_log_probs_path,
                    "scoring_log_probs": scoring_log_probs,
                    "scoring_log_probs_path": scoring_log_probs_path,
                    "scoring_wildtype_seq": scoring_wildtype_seq,
                    "scoring_optimal_seq": scoring_optimal_seq,
                    "decode_seq_length": decode_seq_length,
                    "reference_length_mode": reference_length_mode,
                }
            )
            continue

        if reference_length_mode == "uniprot":
            scoring_log_probs = full_log_probs
            scoring_wildtype_seq = uniprot_seq or wildtype_seq_eff
            scoring_optimal_seq = (
                _expand_sequence_to_uniprot(optimal_seq_eff, residue_map_eff, uniprot_seq)
                if uniprot_seq
                else optimal_seq_eff
            )
            decode_seq_length = len(scoring_wildtype_seq)

            if activity_enabled and activity_matrix is not None:
                if scaled_activity_matrix is None:
                    raise ValueError("Scaled activity matrix missing despite activity matrix being available.")
                if full_log_probs.shape[1] not in (activity_matrix.shape[1], activity_matrix.shape[1] + 1):
                    raise ValueError(
                        f"Expanded log_probs width {full_log_probs.shape[1]} incompatible with activity matrix width "
                        f"{activity_matrix.shape[1]}."
                    )

                align_unp_str, align_pdb_str = build_alignment_snapshot(
                    uniprot_seq, pdb_seq_for_alignment, residue_map_eff
                )
                logger.info("UniProt vs structure sequence alignment snapshot:")
                logger.info("UniProt: %s", align_unp_str)
                logger.info("Struct : %s", align_pdb_str)

                logger.info("Combining LigandMPNN log_probs with activity matrix for decoding in UniProt space.")
                adjusted_log_probs = full_log_probs.copy()
                if full_log_probs.shape[0] != scaled_activity_matrix.shape[0]:
                    raise ValueError(
                        "Length mismatch when combining UniProt-aligned log_probs with activity matrix: "
                        f"log_probs length={full_log_probs.shape[0]}, activity length={scaled_activity_matrix.shape[0]}. "
                        "Check residue mapping and UniProt sequence alignment."
                    )
                adjusted_log_probs[:, : activity_matrix.shape[1]] = (
                    full_log_probs[:, : activity_matrix.shape[1]] + scaled_activity_matrix
                )
            elif fixed_residue_adjustment_matrix is not None:
                logger.info("Activity matrix weighting disabled/unavailable. Applying fixed-residue adjustments only in UniProt space.")
                adjusted_log_probs = full_log_probs.copy()
                adjusted_log_probs[:, : fixed_residue_adjustment_matrix.shape[1]] = (
                    full_log_probs[:, : fixed_residue_adjustment_matrix.shape[1]]
                    + alpha * np.log(fixed_residue_adjustment_matrix + eps)
                )
            else:
                logger.info("No activity weighting adjustments available. Using UniProt-aligned log_probs directly for decoding.")
                adjusted_log_probs = full_log_probs
        else:
            scoring_log_probs = structure_scoring_log_probs
            scoring_wildtype_seq = wildtype_seq_eff
            scoring_optimal_seq = optimal_seq_eff
            decode_seq_length = effective_len

            if activity_enabled and scaled_structure_activity_matrix is not None:
                logger.info("Combining LigandMPNN log_probs with activity matrix on structure-mapped positions.")
                adjusted_log_probs = structure_scoring_log_probs.copy()
                adjusted_log_probs[:, : activity_matrix.shape[1]] = (
                    structure_scoring_log_probs[:, : activity_matrix.shape[1]] + scaled_structure_activity_matrix
                )
            elif scaled_structure_fixed_adjustment is not None:
                logger.info("Activity matrix weighting disabled/unavailable. Applying fixed-residue adjustments on structure-mapped positions.")
                adjusted_log_probs = structure_scoring_log_probs.copy()
                adjusted_log_probs[:, : scaled_structure_fixed_adjustment.shape[1]] = (
                    structure_scoring_log_probs[:, : scaled_structure_fixed_adjustment.shape[1]]
                    + scaled_structure_fixed_adjustment
                )
            else:
                logger.info("No activity weighting adjustments available. Using structure-length LigandMPNN log_probs directly.")
                adjusted_log_probs = structure_scoring_log_probs

        if adjusted_log_probs.shape[1] == 20:
            pad_col = np.full((adjusted_log_probs.shape[0], 1), -np.inf, dtype=adjusted_log_probs.dtype)
            adjusted_log_probs = np.hstack([adjusted_log_probs, pad_col])
        scoring_log_probs_path = array_export_dir / f"ligandmpnn_output_{idx}_scoring_log_probs_{reference_length_mode}.npy"
        np.save(scoring_log_probs_path, scoring_log_probs)
        np.save(adjusted_log_probs_path, adjusted_log_probs)
        logger.info(
            "Saved %s-space adjusted_log_probs for LigandMPNN output #%s: %s",
            reference_length_mode,
            idx,
            adjusted_log_probs_path.resolve(),
        )

        prepared_runs.append(
            {
                "idx": idx,
                "adjusted_log_probs": adjusted_log_probs,
                "adjusted_log_probs_path": adjusted_log_probs_path,
                "scoring_log_probs": scoring_log_probs,
                "scoring_log_probs_path": scoring_log_probs_path,
                "scoring_wildtype_seq": scoring_wildtype_seq,
                "scoring_optimal_seq": scoring_optimal_seq,
                "decode_seq_length": decode_seq_length,
                "reference_length_mode": reference_length_mode,
            }
        )

    return {
        "structure_path": structure_path,
        "ligandmpnn_outputs": ligandmpnn_outputs,
        "prepared_runs": prepared_runs,
        "uniprot_seq": uniprot_seq,
        "target_cache_label": target_cache_label,
    }
