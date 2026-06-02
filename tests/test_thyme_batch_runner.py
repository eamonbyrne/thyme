from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "pipelines" / "thyme" / "src"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

if "hnswlib" not in sys.modules:
    sys.modules["hnswlib"] = types.SimpleNamespace(Index=object)
if "plotly" not in sys.modules:
    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")
    plotly_module.graph_objects = graph_objects_module
    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module

from thyme.batch.manifest import generate_manifest
from thyme.batch import runner as batch_runner
from thyme.batch.summarize import summarize_manifest


def test_batch_runner_resume_and_summarize(monkeypatch, tmp_path: Path):
    base_config_path = tmp_path / "base.yaml"
    targets_path = tmp_path / "targets.csv"
    proteomes_path = tmp_path / "proteomes.csv"
    batch_root = tmp_path / "batch"

    base_config_path.write_text(
        yaml.safe_dump(
            {
                "target_protein": {"structuredb_id": "3HG5", "ligandmpnn": {}},
                "proteome": {"source": "reference", "graph": {}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with open(targets_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_id", "target_protein.structuredb_id"])
        writer.writeheader()
        writer.writerow({"target_id": "T1", "target_protein.structuredb_id": "3HG5"})
        writer.writerow({"target_id": "T2", "target_protein.structuredb_id": "4OO8"})

    with open(proteomes_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["proteome_id", "proteome.source"])
        writer.writeheader()
        writer.writerow({"proteome_id": "P1", "proteome.source": "reference"})

    manifest_path, rows = generate_manifest(
        base_config_path=base_config_path,
        targets_path=targets_path,
        proteomes_path=proteomes_path,
        batch_root=batch_root,
    )
    assert len(rows) == 2

    def fake_subprocess_run(command, check, stdout, stderr, text):
        commands.append(command)
        cfg_path = Path(command[command.index("--config") + 1])
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        output_base = Path(cfg["output"]["base_dir"])
        run_label = cfg["output"]["run_label"]
        out_dir = output_base / "results" / run_label / "output_sequences_metrics" / "seed1"
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            [
                {
                    "sequence_label": "decoded",
                    "sequence_recovery_vs_wildtype": 0.9,
                    "needle_score_norm_vs_wildtype": 0.88,
                    "needle_identity_vs_wildtype": 0.9,
                    "needle_similarity_vs_wildtype": 0.95,
                    "sequence_recovery_vs_mpnn_reference": 0.8,
                    "sequence_recovery_vs_mpnn_argmax": 0.85,
                    "highconf_recovery_vs_mpnn_reference_p90": 0.7,
                    "delta_mean_logprob_vs_mpnn_reference": -0.1,
                    "delta_mean_logprob_vs_mpnn_argmax": -0.05,
                    "sequence": "ACD",
                }
            ]
        )
        df.to_csv(out_dir / "decoded_sequences_metrics.csv", index=False)
        return types.SimpleNamespace(returncode=0)

    commands = []
    monkeypatch.setattr(batch_runner.subprocess, "run", fake_subprocess_run)

    summary_a = batch_runner.run_manifest(manifest_path=manifest_path, max_workers=2, resume=False)
    assert summary_a["succeeded"] == 2
    assert all(command[:3] == [sys.executable, "-m", "thyme.cli"] for command in commands)

    summary_b = batch_runner.run_manifest(manifest_path=manifest_path, max_workers=2, resume=True)
    assert summary_b["skipped"] == 2

    merged = summarize_manifest(manifest_path=manifest_path)
    assert merged["rows"] == 2
    assert merged["metric_rows"] == 2
    summary_df = pd.read_csv(merged["summary_path"])
    assert set(summary_df["target_id"]) == {"T1", "T2"}
    assert set(summary_df["config_id"]) == {"cfg_default"}
