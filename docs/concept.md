# Concept

`thyme` is designed to explore protein redesigns that retain target protein constraints while reducing exposure to peptides that are absent from a configured proteome. The motivating hypothesis is that sequences composed of proteome-observed k-mers may be less likely to introduce unfamiliar linear peptide motifs.

## Workflow

The pipeline separates the problem into proteome preparation, target preparation, decoding, and scoring:

1. Resolve a proteome source and convert its sequences into k-mer counts.
2. Build a de Bruijn graph where graph edges correspond to observed proteome k-mers.
3. Run LigandMPNN on the target protein structure to obtain position-wise sequence probabilities.
4. Decode candidate sequences through the graph so candidate k-mers are drawn from the configured proteome.
5. Score decoded candidates with sequence metrics and optional structure/immunogenicity metrics.

## De Bruijn Graph

For a primary `k`, each graph node is a `(k - 1)`-mer and each directed edge is an observed `k`-mer. Edge weights are derived from proteome k-mer counts.

For example, with `k = 9`:

```python
graph = {
    "MFHTGCAD": {"FHTGCADT": 0.23, "FHTGCADS": 0.10},
    "FHTGCADT": {"HTGCADTF": 0.50},
}
```

The ANN index stores vectorized graph nodes so the decoder can quickly find proteome graph nodes close to high-probability target-protein motifs.

## Decoding

The decoder chooses confident start nodes and then traces paths through the graph using a confidence-guided Viterbi-style search. LigandMPNN probabilities provide target-structure pressure; the proteome graph provides k-mer constraints.

The practical question is:

> Which proteome-observed k-mer path best satisfies the target protein probabilities and configured activity/fixed-residue constraints?

