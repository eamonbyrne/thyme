# Troubleshooting

## Import Errors

Install the package from the repository root:

```bash
pip install -e ".[dev]"
```

Then verify console scripts are available:

```bash
thyme --help
thyme-batch --help
genome2proteome --help
```

## LigandMPNN Not Found

Check `target_protein.ligandmpnn.python_binary`. If you used the setup script with an isolated environment, it is usually:

```yaml
target_protein:
  ligandmpnn:
    python_binary: external/.venvs/ligandmpnn/bin/python
```

## Structure Metrics Are Slow

Structure metrics are usually GPU-bound. Disable them for quick sequence-only runs:

```yaml
metrics:
  structure:
    enabled: false
```

To reduce cost while keeping structure validation, enable subset selection:

```yaml
metrics:
  structure:
    enabled: true
    selection:
      enabled: true
      decoded_top_n: 3
      decoded_middle_n: 1
      decoded_bottom_n: 1
```

## Resume From A Snapshot

The pipeline writes context snapshots after stages. Resume with:

```bash
thyme \
  --config pipelines/thyme/configs/example.yaml \
  --load-ctx data/thyme/results/<run_id>/ctx_snapshots/<snapshot>.json \
  --stages run_decoder,run_metrics
```

## Genome2Proteome External Tool Failures

Confirm required binaries are on `PATH`:

```bash
bcftools --version
samtools --version
tabix --version
```

For wiring tests without heavy execution, set:

```yaml
runtime:
  dry_run: true
```
