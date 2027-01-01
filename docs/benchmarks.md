# FungiHelixSeek benchmarks

[ITS taxonomy](#its-taxonomy) · [Genome annotation](#genome-annotation) · [Epigenomics](#epigenomics) · [Back to the project](../README.md)

## ITS taxonomy

FungiHelixSeek-Taxonomy assigns six taxonomic ranks to an internal transcribed
spacer (ITS) sequence. Its training set contained 5,230,185 sequences from
14,742 species.

We removed 825 exact matches to training sequences, checking both orientations,
from the filamentous fungi test set. Of the 10,794 remaining queries, 6,692 had
a species label. Each method was scored on those same 6,692 queries.

| Method | Species accuracy |
| --- | ---: |
| **FungiHelixSeek-Taxonomy** | **70.8%** |
| MycoAI | 64.0% |
| blastn | 49.5% |

The model assigned 4,740 queries to the correct species. Of the 1,952 incorrect
species assignments, 1,600 still matched the correct genus. At higher ranks,
more queries have reference labels, so the [rank-specific denominators](../scripts/species_classification/README.md#performance) differ.

## Genome annotation

We evaluated five tools on 20 fungal species excluded from supervised
fine-tuning. These species were part of the pretraining corpus.
For each metric, we pooled counts across sequences within a species, calculated
its F1 and gave every species equal weight in the mean.

| Mean F1 | FHS-Anno | ANNEVO | Tiberius | Helixer | AUGUSTUS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transcript | **0.500** | 0.450 | 0.434 | 0.258 | 0.165 |
| Transcript-aware exon | **0.769** | 0.741 | 0.724 | 0.577 | 0.439 |
| CDS exon | **0.776** | 0.749 | 0.731 | 0.585 | 0.468 |
| CDS base | **0.900** | 0.893 | 0.887 | 0.871 | 0.732 |
| Intron base | **0.833** | 0.829 | 0.805 | 0.767 | 0.539 |
| CDS + intron base | **0.903** | 0.898 | 0.891 | 0.880 | 0.744 |

FHS-Anno is the FungiHelixSeek-Anno checkpoint. Its transcript F1 ranked
first in all 20 species. A transcript match requires every coding interval
to match in order. A single misplaced boundary can change a transcript
match while affecting only a few bases. The [worked example](../scripts/gene_annotation/README.md#reading-the-six-f1-scores)
illustrates all six metrics.

### Inference and scoring

- FHS-Anno used genomic DNA alone, 8,192 bp windows on both strands and the
  Splice-Graph decoder. **Use `--stride 2048` for the benchmark overlap of 75%.**
  The [quick example](../README.md#genome-annotation) uses the CLI default of
  4,096 bp and 50% overlap.
- Comparisons used AUGUSTUS 3.5.0, ANNEVO 2.3.0, Tiberius 2.0.7 and Helixer 0.3.6.
  For tools reporting a stop codon separately next to the terminal CDS, the
  comparison included that codon in the CDS before scoring. The
  [standalone evaluator](../scripts/gene_annotation/README.md#evaluate-predictions)
  reads CDS intervals and ignores separate `stop_codon` records.
- The [example tracks](../picture/FungiHelixSeek-annotation.svg) show
  predictions on the bundled `test_contig`. Coding probability is the sum of
  the four CDS label probabilities at each base. The overview shows averages
  over 5 bp bins (10 bp on mobile). The close-up of `g14` shows individual
  bases and highlights both predicted introns. Both strands use forward
  genomic coordinates, which are 1-based and inclusive.

## Epigenomics

The 12 binary classifiers each score a 500 bp DNA window for a different
histone feature. F1 measures the balance between precision and recall.
We selected each checkpoint by validation F1 and averaged the 12 task scores
with equal weight.

- **Yeast** (*Saccharomyces cerevisiae*) contributes ten GUE tasks. H3 and H4
  measure occupancy. The other eight tasks measure histone modifications.
- **Rice blast fungus** (*Pyricularia oryzae* Guy11) contributes H3K27ac and
  H3K27me3 from ChIP–seq data ([PRJNA646251](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA646251)).
  Training used chromosomes 1, 2, 4, 5 and 7. Validation and testing used
  separate regions of chromosomes 3 and 6, respectively.

| Model | Mean F1 | Rank points out of 108 |
| --- | ---: | ---: |
| **FungiHelixSeek** | **0.826** | **107** |
| NT-v2 | 0.805 | 87 |
| GENERanno | 0.802 | 82 |
| PlantNT-6mer | 0.790 | 63 |
| DNABERT-2 | 0.777 | 49 |
| DNAMamba | 0.777 | 45 |
| ProkBERT | 0.771 | 59 |
| GENA-LM-yeast | 0.762 | 33 |
| Evo 2 | 0.654 | 15 |

Each task awards nine points for first place through one point for ninth.
FungiHelixSeek ranked first on 11 tasks and second on H4 occupancy.
The [heatmap](../picture/FungiHelixSeek-epigenomics.svg) and
[CSV](epigenomics.csv) show F1 to three decimal places. Rounding can hide
differences between models and affect means recalculated from the displayed scores.

### Contribution of pretraining

With the same architecture, data splits and fine-tuning protocol, mean F1 was
**0.8256 after pretraining** and **0.7067 from random initialization**.
The largest difference was on H4 occupancy, where F1 rose from 0.7034 to 0.9034.

[Model names and dataset subsets](finetune_datasets.md) · [Run a classifier](../README.md#epigenomics)
