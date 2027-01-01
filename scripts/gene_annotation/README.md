# FungiHelixSeek-Anno

FungiHelixSeek-Anno reads a fungal genome in FASTA format and predicts genes
on both DNA strands. It writes genes, transcripts, exons, coding sequences
(CDS) and untranslated regions (UTRs) to a GFF3 file.

## Set up the pipeline

If you need a copy of the repository, clone it and open the project directory.

```bash
git clone https://github.com/zhangtaolab/FungiHelixSeek.git
cd FungiHelixSeek
```

Follow steps 2–4 of the [installation guide](../../docs/installation.md) to set up
Python, PyTorch and the project dependencies. Run the commands below from the
repository root.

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
| `--model-path` | Set the directory for the model, phase head and length priors. Defaults to `models/FungiHelixSeek-Anno/`. |
| `--phase-head` | Supply a different phase head in safetensors or NPZ format. |
| `--length-priors` | Supply a different NPZ file with intron and exon length priors. |
| `--device` | The script selects a device automatically. Use `--device cuda:0` to select the first GPU. |
| `--batch-size` | Defaults to 16. Try `--batch-size 2` if you run out of GPU memory. |
| `--legacy-attention-mask` | Use the original tokenizer and dense attention mask to reproduce earlier CUDA runs. The default uses direct base lookup and compact masks for equal-length windows with the bundled model. |
| `--stride` | By default, 8,192 bp windows advance by 4,096 bp (50% overlap). Use `--stride 2048` for 75% overlap. |
| `--decoder` | Splice-Graph is the default. Use `--decoder hmm` to select the HMM. |
| `--pad` | Gene and mRNA spans extend by up to 200 bp on each side. Use `--pad 0` for unpadded spans. Exon, CDS and UTR coordinates stay the same. |

Splice-Graph reports one transcript per gene and requires a complete CDS of
at least 150 bp. It does not report alternative isoforms or partial genes.

When reusing cached probabilities with `--skip-predict`, only the length priors
are needed from the model directory. Use `--length-priors` to supply them directly.

Run `python scripts/gene_annotation/annotate_genome.py --help` for all options.

## Evaluate predictions

Compare your predictions with a reference GFF3 for the **same genome assembly**.
Use the same sequence IDs in both files. The evaluator runs on CPU with SciPy
and accepts plain or gzip-compressed GFF3 files. It needs no model weights.

From the repository root, replace `reference.gff3` with your reference file.

```bash
python scripts/gene_annotation/evaluate_gff3.py \
    --predicted tmp/anno/annotation.gff3 \
    --reference-gff3 reference.gff3 \
    --output-dir tmp/anno/evaluation
```

Open **`tmp/anno/evaluation/summary.tsv`** for overall scores or
**`per_sequence.tsv`** in the same directory for individual sequences.
Both report TP, FP, FN, precision, recall and F1. The summary pools counts
across sequences before calculating rates. A sequence present in only one file
still contributes false positives or false negatives.

To compare several predictions against the same reference, use
`--predicted A=a.gff3 B=b.gff3`. Each label appears in the `model` column.

### Reading the six F1 scores

**Why can Transcript F1 be 0% when CDS Base F1 is 93.3%?** In this example,
the prediction splits reference transcript R into P1 and P2. Together they
cover 420 of 480 coding bases, but neither recovers the complete CDS chain.
Green marks the matches for each metric.

![Reference R has four CDS exons. P1 covers A and B. P2 covers the last 60 bases of C and all of D.](../../picture/FungiHelixSeek-Anno-evaluation.svg)

Reproduce the figure with the [reference](../../data/gene_annotation/evaluation/reference.gff3)
and [prediction](../../data/gene_annotation/evaluation/prediction.gff3) included in this repository.

```bash
python scripts/gene_annotation/evaluate_gff3.py \
    --predicted data/gene_annotation/evaluation/prediction.gff3 \
    --reference-gff3 data/gene_annotation/evaluation/reference.gff3 \
    --eval-mode all \
    --output-dir tmp/anno/example-evaluation
```

Matches require the same sequence and strand. The evaluator uses CDS coordinates
and transcript relationships. UTRs, padded gene boundaries and separate
`stop_codon` records do not affect the scores.

| Metric | What counts as a match in the figure | F1 |
| --- | --- | ---: |
| Transcript | A complete chain of CDS intervals must match exactly. Neither prediction matches R. | 0% |
| Transcript-aware Exon | Pair transcripts one-to-one to maximize exact CDS exon matches. R pairs with P1 for A and B. Both exons of the unpaired P2 still count as predictions. | 50% |
| CDS Exon | Compare distinct CDS intervals by both endpoints. A, B and D match. C′ is shorter than C. | 75% |
| CDS Base | Count shared coding bases, including the 60 bp overlap between C′ and C. | 93.3% |
| Intron | Count shared bases in gaps between consecutive CDS intervals of the same transcript. The gap between P1 and P2 is excluded, leaving 240 bp. | 80% |
| CDS + Intron | Count each base covered by a CDS or intron once per strand. The two matching spans total 660 bp. | 88% |

### Choosing reference transcripts

By default the evaluator reports all three modes separately. Use `--eval-mode all`
to score every distinct reference CDS chain, or select several modes with
`--eval-mode longest any`. The predictions stay the same. For gene-level
grouping, link each CDS to a transcript with `Parent` and each transcript
to its gene. A transcript without a gene parent is treated as its own gene.

Suppose a gene has two reference isoforms, A–B–C and A–C. The only prediction
matches the shorter isoform A–C exactly.

| Mode | Reference transcripts used | Transcript F1 |
| --- | --- | ---: |
| `longest` | Select the isoform with the greatest total CDS length per gene. Only A–B–C is scored. | 0% |
| `all` | Count each distinct CDS chain once. One of two matches. | 66.7% |
| `any` | Allow a match to any known isoform, with at most one match per reference gene. | 100% |

In `any` mode, the one-match-per-gene rule applies only to **Transcript** and
**Transcript-aware Exon**. For the latter, an unmatched reference gene contributes
the CDS exons of its longest coding isoform as false negatives. The other four
metrics use the same reference intervals as `all`.
