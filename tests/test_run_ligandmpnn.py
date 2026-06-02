from __future__ import annotations

from pathlib import Path
import importlib

import pytest

ligandmpnn = importlib.import_module("thyme.utils.run_ligandmpnn")


def test_ligandmpnn_preflight_reports_missing_model_weights(monkeypatch, tmp_path: Path):
    ligand_dir = tmp_path / "LigandMPNN"
    ligand_dir.mkdir()
    (ligand_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    monkeypatch.setattr(ligandmpnn, "LIGANDMPNN_DIR", ligand_dir)

    with pytest.raises(FileNotFoundError) as exc:
        ligandmpnn._validate_ligandmpnn_install("protein_mpnn")

    message = str(exc.value)
    assert "proteinmpnn_v_48_020.pt" in message
    assert "DOWNLOAD_LIGANDMPNN_MODELS=1 bash scripts/setup_external_tools.sh" in message
