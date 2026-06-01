import json
from pathlib import Path

from pipelines.genome2proteome.src.genome2proteome.config import Genome2ProteomeConfig


def test_genome2proteome_config_from_dict_defaults():
    """Test that Genome2ProteomeConfig can be created from a dict with defaults."""
    cfg = Genome2ProteomeConfig.from_dict({})
    assert cfg.dataset.name == "igsr-1000g"
    assert cfg.reference.build == "GRCh38"
    assert cfg.output.base_dir
    assert cfg.runtime.num_threads == 8
    assert cfg.annotation.tool == "bcftools_csq"


def test_genome2proteome_config_from_file_json(tmp_path: Path):
    """Test loading Genome2ProteomeConfig from a JSON file."""
    payload = {
        "dataset": {"name": "igsr-1000g", "sample_id": "HG00096"},
        "reference": {"build": "GRCh38", "gencode_release": "v39"},
        "output": {"base_dir": "data/genome2proteome"},
        "runtime": {"num_threads": 2, "dry_run": True},
        "annotation": {"tool": "bcftools_csq"},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(payload), encoding="utf-8")

    cfg = Genome2ProteomeConfig.from_file(str(cfg_path))
    assert cfg.dataset.sample_id == "HG00096"
    assert cfg.runtime.dry_run is True
    assert cfg.runtime.num_threads == 2
