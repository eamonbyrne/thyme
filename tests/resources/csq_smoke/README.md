# bcftools csq smoke test assets

This directory contains a minimal set of reference and variant files that can be
used to verify that `bcftools csq` runs end-to-end in this repository.

## Files

| File | Description |
| ---- | ----------- |
| `ref.fa` | Tiny reference FASTA (chromosome `1`, length 12). |
| `ref.fa.fai` | Pre-generated FASTA index corresponding to `ref.fa`. |
| `annotation.gff3` | Minimal GFF3 describing one transcript/CDS on contig `1`. |
| `variants.vcf` | Single-sample VCF with a heterozygous SNP on contig `1`. |

## Usage

From the repository root:

```bash
bcftools csq \
  -f tests/resources/csq_smoke/ref.fa \
  -g tests/resources/csq_smoke/annotation.gff3 \
  tests/resources/csq_smoke/variants.vcf \
  -p a
```

You should see a line similar to:

```
1       5       .       A       G       .       PASS    BCSQ=tx1|missense|prot1|p.L5R        GT      0/1
```

If `BCSQ` is absent (`.`), double-check that your `bcftools` version is ≥1.10
and that the command includes the correct FASTA/GFF paths.
