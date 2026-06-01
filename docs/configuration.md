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

