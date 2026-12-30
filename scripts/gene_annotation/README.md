# FungiHelixSeek-Anno

FungiHelixSeek-Anno reads a fungal genome in FASTA format and predicts genes
on both DNA strands. It writes genes, transcripts, exons, coding sequences
(CDS) and untranslated regions (UTRs) to a GFF3 file.

## Set up the pipeline

If you need a copy of the repository, clone it and open the project directory.

```bash
git clone --branch dev https://github.com/zhangtaolab/FungiHelixSeek.git
cd FungiHelixSeek
```

Follow steps 2–4 of the [installation guide](../../docs/installation.md) to set up
Python, PyTorch and the project dependencies. Run the commands below from the
repository root. Skip the download if you already have the annotation model.

```bash
hf download zhangtaolab/FungiHelixSeek-Anno --local-dir models/FungiHelixSeek-Anno
```

The model is also available on [ModelScope](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek-Anno).

## Annotate a genome

Try the [example sequence](../../data/gene_annotation/test_genome.fa) included in the repository.

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --out tmp/anno/annotation.gff3
```

Open **`tmp/anno/annotation.gff3`** to view the predictions. The adjacent
`annotation.gff3.probs/` directory stores per-sequence probabilities for reuse.

For your own genome, replace the example path after `--genome-fasta` with a
plain or gzip-compressed FASTA file. A file can contain multiple sequences.
The first word after `>` in each header must be unique.

## Common options

| Option | When to use it |
| --- | --- |
| `--model-path` | Point to the model if you saved it outside `models/FungiHelixSeek-Anno/`. |
| `--device` | The script selects a device automatically. Use `--device cuda:0` to select the first GPU. |
| `--batch-size` | Defaults to 16. Try `--batch-size 2` if you run out of GPU memory. |
| `--decoder` | Splice-Graph is the default. Use `--decoder hmm` to select the HMM. |
| `--pad` | Gene and mRNA spans extend by up to 200 bp on each side. Use `--pad 0` for unpadded spans. Exon, CDS and UTR coordinates stay the same. |

Splice-Graph reports one transcript per gene and requires a complete CDS of
at least 150 bp. It does not report alternative isoforms or partial genes.

Run `python scripts/gene_annotation/annotate_genome.py --help` for all options.
