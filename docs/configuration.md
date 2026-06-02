# Configuration

The main pipeline is configured with YAML. See [../pipelines/thyme/configs/example.yaml](../pipelines/thyme/configs/example.yaml) for a runnable starting point.

## Top-Level Sections

- `output`: output base directory and optional run label.
- `proteome`: proteome source and graph settings.
- `target_protein`: target structure, LigandMPNN, and optional activity/fixed-residue settings.
- `decoder`: start-node selection, beam search, soft edges, funnel mode, and final selection.
- `metrics`: optional structure and immunogenicity metrics.

## Proteome Sources

```yaml
proteome:
  source: dummy  # dummy | reference | fasta | genome
```

- `dummy`: fetches the consensus human proteome and creates a randomly mutated dummy proteome.
- `reference`: uses the unmutated consensus human proteome.
- `fasta`: uses `proteome.proteome_fasta_path`.
- `genome`: runs `genome2proteome` from the nested `proteome.genome2proteome` config.

For a custom FASTA:

```yaml
proteome:
  source: fasta
  proteome_fasta_path: /path/to/proteome.fasta
```

For genome-derived proteomes:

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
    runtime:
      dry_run: false
```

## Graph Settings

```yaml
proteome:
  graph:
    primary_k: 9
    other_ks: [10, 11]
    other_k_bonus: 0.2
    lambda_edge: 0.1
    count_clip: null
    ann_use_residue_features: false
```

- `primary_k`: k-mer size used to build the primary de Bruijn graph.
- `other_ks`: additional k-mer sizes used as supporting signals during decoding.
- `other_k_bonus`: bonus applied when decoded sequence windows are also supported by `other_ks`.
- `lambda_edge`: scales graph edge support.
- `count_clip`: optional cap on k-mer count influence.
- `ann_use_residue_features`: uses residue feature vectors for ANN node encoding when enabled.

## Target Protein

```yaml
target_protein:
  structuredb_id: 1crn
  ligandmpnn:
    python_binary: external/.venvs/ligandmpnn/bin/python
    model_type: protein_mpnn
    seed: 123
    temperature: 0.2
    chains_to_design: [A]
    parse_these_chains_only: [A]
    batch_size: 1
    number_of_batches: 1
  activity:
    variants_source: alphamissense
    fixed_residues: ["A1 A2 A3 A10"]
    fixed_residue_score: 0.95
    combine_alpha: 0.5
```

`structuredb_id` can be a PDB ID, UniProt ID or AlphaFold ID. Fixed residues are treated as high-priority constraints during target-protein probability adjustment.

## Decoder

```yaml
decoder:
  num_start_nodes: 5
  num_final_seqs_per_start_node: 5
  beam_width: 10
  top_k_ann: 100
  ranking_metric: sequence_composite_v1
```

The decoder ranks candidates using `ranking_metric`. The default composite score combines decoder support, LigandMPNN consistency, wildtype similarity, key residue recovery, sequence complexity, and length penalties.

## Metrics

`run_metrics` always writes sequence-level metrics for decoded candidates and controls to `decoded_sequences_metrics.csv`. Structure and immunogenicity metrics are optional because they require additional tools and can be much slower than sequence-only scoring. See [metrics.md](metrics.md) for the full list of output columns and [external-tools.md](external-tools.md) for backend installation notes.

Sequence-only runs can omit `metrics` entirely or leave optional metrics disabled:

```yaml
metrics:
  structure:
    enabled: false
  immunogenicity:
    enabled: false
```

### Structure Metrics

Structure metrics predict structures for selected sequences, compare them to the target/reference structure, and can compute RMSD, confidence, contact, local-site, and optional TM-align metrics.

```yaml
metrics:
  structure:
    enabled: true
    compute_tm_score: true
    model: protenix       # protenix | boltz2
    reference_chain_id: A
    predicted_chain_id: A
```

- `enabled`: turns structure prediction and structure metric computation on or off.
- `compute_tm_score`: runs TM-align when enabled; requires the `TM-align` binary on `PATH` unless configured otherwise.
- `model`: structure prediction backend. Supported values are `protenix` and `boltz2`. Corresponding package must be pre-installed (See [external-tools.md](external-tools.md)).
- `reference_chain_id`: optional chain to use from the reference/target structure.
- `predicted_chain_id`: optional chain to use from predicted structures.

Backend-level settings live under `metrics`:

```yaml
metrics:
  cache_dir: data/structure_predictions
  timeout: 43200
  tmalign_binary: TM-align
  use_msa_server: true
  protenix_cli: protenix
  protenix_model_name: protenix_base_default_v1.0.0
  protenix_use_default_params: true
  protenix_use_msa: null
  protenix_seeds: null
  boltz_repo: null
```

Predicting structures for every decoded sequence can be expensive. Use `metrics.structure.selection` to evaluate a subset while keeping sequence metrics for every row:

```yaml
metrics:
  structure:
    enabled: true
    model: protenix
    selection:
      enabled: true
      rank_by: ranking_score
      dedupe_sequences: true
      decoded_top_n: 3
      decoded_middle_n: 1
      decoded_bottom_n: 1
      include_controls: [mpnn_reference, mpnn_argmax, wildtype]
```

- `rank_by`: metric used to sort decoded candidates before selecting top/middle/bottom rows.
- `dedupe_sequences`: avoids predicting identical sequences more than once.
- `decoded_top_n`, `decoded_middle_n`, `decoded_bottom_n`: number of decoded candidates to select from each rank band.
- `include_controls`: control sequences to include for structure evaluation.

### Immunogenicity Metrics

Immunogenicity metrics call MHCnuggets on overlapping peptides from each sequence and summarize predicted MHC-I and/or MHC-II binding burden. MHCnuggets is only needed when this section is enabled.

```yaml
metrics:
  immunogenicity:
    enabled: true
    mode: both          # mhc-i | mhc-ii | both
    alleles_i: [HLA-A02:01, HLA-B07:02]
    alleles_ii: [HLA-DRB101:01, HLA-DRB107:01]
    lengths_i: [8, 9, 10, 11]
    lengths_ii: [15]
    strong_ic50_threshold: 50.0
    weak_ic50_threshold: 500.0
    cache_dir: data/immunogenicity_predictions
    timeout: 3600
    mhcnuggets_python_binary: external/.venvs/mhcnuggets/bin/python
```

- `enabled`: turns MHC-binding prediction on or off.
- `mode`: selects `mhc-i`, `mhc-ii`, or both sets of predictors.
- `alleles_i`, `alleles_ii`: alleles to evaluate.
- `lengths_i`, `lengths_ii`: peptide lengths passed to the predictors.
- `strong_ic50_threshold`, `weak_ic50_threshold`: binder cutoffs used for burden summaries.
- `cache_dir`: stores prediction artifacts for reuse.
- `mhcnuggets_python_binary`: Python interpreter that can import/run MHCnuggets.

## Stage Selection

Use `--stages` to run a subset of the pipeline:

```bash
thyme \
  --config pipelines/thyme/configs/example.yaml \
  --stages prepare_proteome_graph,prepare_target_protein
```

Valid stages are:

- `prepare_proteome_graph`
- `prepare_target_protein`
- `run_decoder`
- `run_metrics`
