from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from pipelines.genome2proteome.src.genome2proteome.config import Genome2ProteomeConfig
from pipelines.genome2proteome.src.genome2proteome import cli as g2p_cli


def test_genome2proteome_run_pipeline_smoke(monkeypatch, tmp_path: Path):
    """Smoke test for the Genome2Proteome pipeline CLI."""
    def fake_resolve_project_path(path: str | Path):
        return tmp_path / Path(path)

    def fake_ensure_reference_assets(reference_root, logger, reference):
        return {
            "cds_regions": reference_root / "cds_regions.bed",
            "genome_fasta": reference_root / "genome.fa",
        }

    def fake_resolve_sample(dataset, genomes_root, random_seed, logger):
        return SimpleNamespace(sample_id=dataset.sample_id or "HG00096")

    def fake_download_sample_variants(
        dataset,
        sample_info,
        genomes_root,
        runtime,
        regions_path,
        external_cache_dir,
        logger,
    ):
        return [genomes_root / "variants.vcf.gz"]

    def fake_build_individual_proteome(
        sample_info,
        variant_paths,
        reference_paths,
        output_dir,
        external_dir,
        runtime,
        annotation,
        logger,
    ):
        return output_dir / f"{sample_info.sample_id}.fa"

    class FakeLogger:
        def info(self, *_args, **_kwargs):
            pass

        def debug(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(g2p_cli, "resolve_project_path", fake_resolve_project_path)
    monkeypatch.setattr(g2p_cli, "ensure_reference_assets", fake_ensure_reference_assets)
    monkeypatch.setattr(g2p_cli, "resolve_sample", fake_resolve_sample)
    monkeypatch.setattr(g2p_cli, "download_sample_variants", fake_download_sample_variants)
    monkeypatch.setattr(g2p_cli, "build_individual_proteome", fake_build_individual_proteome)
    monkeypatch.setattr(g2p_cli, "get_logger", lambda _name: FakeLogger())

    cfg = Genome2ProteomeConfig.from_dict(
        {
            "dataset": {"name": "igsr-1000g", "sample_id": "HG00096"},
            "reference": {"build": "GRCh38", "gencode_release": "v39"},
            "output": {"base_dir": "data/genome2proteome"},
        }
    )

    summary = g2p_cli.run_pipeline(cfg)

    assert summary["sample_id"] == "HG00096"
    assert summary["dataset"] == "igsr-1000g"
    assert summary["proteome_fasta"].endswith("HG00096.fa")
    assert "variants.vcf.gz" in summary["genome_variants"]
    assert "cds_regions.bed" in summary["reference_assets"]
