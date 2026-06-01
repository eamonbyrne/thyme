# External Tools

`thyme` depends on Python packages listed in `pyproject.toml` plus several external tools for full pipeline runs.

## Licensing

External tools, model weights, and downloaded datasets are governed by their own upstream licenses and terms. The `thyme` license applies to this repository's code, configuration, and documentation, not to separately installed third-party tools or assets.

## Setup Script

```bash
bash scripts/setup_external_tools.sh
```

The setup script can:

- install this repository in editable mode
- clone the maintained LigandMPNN fork into `external/LigandMPNN`
- clone the maintained MHCnuggets fork into `external/mhcnuggets`
- create isolated virtual environments under `external/.venvs/`

Pinned installs are recommended:

```bash
LIGANDMPNN_REF=<commit-or-tag> \
MHCNUGGETS_REF=<commit-or-tag> \
bash scripts/setup_external_tools.sh
```

Useful environment variables:

- `PYTHON_BIN=python3`
- `LIGANDMPNN_PYTHON_MODE=venv` or `same`
- `MHCNUGGETS_PYTHON_MODE=venv` or `same`
- `DOWNLOAD_LIGANDMPNN_MODELS=1`
- `LIGANDMPNN_REPO_URL=<repo-url>`
- `MHCNUGGETS_REPO_URL=<repo-url>`

## LigandMPNN

If using the isolated LigandMPNN environment, configure:

```yaml
target_protein:
  ligandmpnn:
    python_binary: external/.venvs/ligandmpnn/bin/python
```

## MHCnuggets

MHCnuggets is only required when immunogenicity metrics are enabled.

```yaml
metrics:
  immunogenicity:
    enabled: true
    mhcnuggets_python_binary: external/.venvs/mhcnuggets/bin/python
```

## Structure Prediction Backends

Structure metrics require a supported structure predictor. These are optional and GPU usage is recommended.

Examples:

```bash
pip install protenix
pip install "boltz[cuda]" -U
```

The first Protenix inference may download model checkpoints.

## Genome2Proteome Command-Line Tools

For genome-derived proteomes:

```bash
apt-get -y install samtools bcftools tabix
```

VEP is optional when using the VEP annotation backend.
