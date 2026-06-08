# External Tools

`thyme` depends on Python packages listed in `pyproject.toml` plus several external tools for full pipeline runs.

## Licensing

External tools, model weights, and downloaded datasets are governed by their own upstream licenses and terms. The `thyme` license applies to this repository's code, configuration, and documentation, not to separately installed third-party tools or assets.

## Setup Script

```bash
DOWNLOAD_LIGANDMPNN_MODELS=1 bash scripts/setup_external_tools.sh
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

MHCnuggets is only required when immunogenicity metrics are enabled. This package does not use GPUs.

```yaml
metrics:
  immunogenicity:
    enabled: true
    mhcnuggets_python_binary: external/.venvs/mhcnuggets/bin/python
```

## Structure Prediction Backends

Structure metrics (i.e. `metrics.structure.enabled: true`) require a supported structure predictor (e.g. `metrics.structure.model: protenix`) to be installed. These are optional and GPU usage is recommended.

Examples:

```bash
pip install protenix
pip install "boltz[cuda]" -U
```

The first Protenix inference may download model checkpoints.

TM-align is also required when `metrics.structure.compute_tm_score: true` is enabled. The executable must be available on `PATH` as `TMalign`, or configured with `metrics.tmalign_binary`.

Colab/Linux source install example:

```bash
wget https://aideepmed.com/TM-align/TMalign.cpp
g++ -static -O3 -ffast-math -lm -o TMalign TMalign.cpp
mv TMalign /usr/local/bin/
TMalign -h
rm TMalign.cpp
```

See [configuration.md](configuration.md) for other options.

## Genome2Proteome Command-Line Tools

For genome-derived proteomes:

```bash
apt-get -y install samtools bcftools tabix
```

VEP is optional when using the VEP annotation backend.
