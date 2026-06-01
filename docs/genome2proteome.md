# Genome2Proteome

`genome2proteome` synthesizes personalized proteome FASTA files from individual genome VCFs. `thyme` can call it automatically when `proteome.source: genome`, or you can run it directly.

## Direct Run

```bash
genome2proteome \
  --config pipelines/genome2proteome/configs/example.yaml \
  --external_save_dirpath /tmp/proteomes
```

## Workflow

The pipeline:

1. Fetches IGSR/1000 Genomes manifests and selects a sample.
2. Downloads reference genome and GENCODE resources.
3. Prepares a bcftools-csq-compatible GFF3 annotation.
4. Downloads and normalizes sample VCFs.
5. Annotates coding consequences.
6. Rewrites affected protein sequences and writes a personalized proteome FASTA.

## Notes

- IGSR/1000 Genomes high-coverage exome VCFs provide a convenient open dataset for testing personalized proteome synthesis.
- The reference proteome mirrors GENCODE protein translations.
- Mutated proteins replace matching reference entries; variants whose proteins are absent from the reference are appended as mutated records.
- Heavy steps such as `bcftools concat`, `bcftools norm`, and VEP are CPU-bound.
- For full exomes, expect multiple threads, substantial RAM, and nontrivial runtime.
- Set `runtime.dry_run: true` to test wiring without invoking heavy external binaries.

## Use Inside Thyme

```yaml
proteome:
  source: genome
  genome2proteome:
    dataset:
      name: igsr-1000g
      sample_id: HG00096
    reference:
      build: GRCh38
      gencode_release: v39
    output:
      base_dir: data/genome2proteome/
```

When used from `thyme`, genome2proteome output is cached and reused when available.

