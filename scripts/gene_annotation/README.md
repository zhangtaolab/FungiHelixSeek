# FungiHelixSeek-Anno — Fungal gene structure prediction

FungiHelixSeek-Anno predicts gene structures on both strands of a fungal genome and writes a GFF3 file. **Splice-Graph is the default decoder.** It uses the existing 263M-parameter annotation checkpoint, frozen reading-frame head and fungal length priors. It requires no extra training, ranker or external source checkout.

Use `--decoder hmm` to select the 15-state HMM. Both decoders can read the same probability cache.

## 1. Download

Run the commands from the repository root after following the [installation guide](../../docs/installation.md). Existing environments need `uv pip install "numba>=0.61.0"` for Splice-Graph. Numba compiles the graph kernels on first use and caches them for subsequent runs.

If you already have `models/FungiHelixSeek-Anno/`, skip the download. Otherwise, download the checkpoint from [Hugging Face](https://huggingface.co/zhangtaolab/FungiHelixSeek-Anno) or [ModelScope](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek-Anno).

```bash
huggingface-cli download zhangtaolab/FungiHelixSeek-Anno \
    --local-dir models/FungiHelixSeek-Anno
```

```bash
modelscope download --model zhangtaolab/FungiHelixSeek-Anno \
    --local_dir models/FungiHelixSeek-Anno
```

The loader uses `trust_remote_code=True` for the model's Python architecture files. Use a trusted checkpoint.

## 2. Usage

### Run the default pipeline

This example uses the bundled 80 kb test contig. Replace the FASTA path with your own genome for a full run. Each FASTA record needs a unique ID and a nonempty sequence. The first whitespace-delimited field after `>` is the ID.

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --model-path models/FungiHelixSeek-Anno \
    --out annotation.gff3 \
    --batch-size 2 --device auto
```

Omitting `--decoder` here is equivalent to `--decoder splice-graph`. On CUDA the predictor requests SDPA and BF16, with FP32 retained for the model's `A_log` and `dt_bias` parameters. CPU and MPS use FP32. Decoding runs on the CPU.

### Reuse probabilities and switch decoders

The first command writes `annotation.gff3.probs/`. Use the same FASTA and cache to compare decoders without another model pass.

```bash
# Decode with the 15-state HMM
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --skip-predict --probs-dir annotation.gff3.probs \
    --decoder hmm --out annotation.hmm.gff3

# Splice-Graph with unpadded gene and mRNA spans
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --skip-predict --probs-dir annotation.gff3.probs \
    --decoder splice-graph --pad 0 --out annotation.unpadded.gff3
```

Use `--skip-decode` to create a cache alone. Repeat prediction if the sequence, checkpoint, phase head, window size or stride changes. Contig names and array shapes alone cannot detect a different sequence of the same length.

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--genome-fasta` | Required | Plain, gzip or bgzip FASTA |
| `--out` | Required | Output GFF3 path |
| `--decoder` | `splice-graph` | Choose `splice-graph` or `hmm` |
| `--model-path` | `models/FungiHelixSeek-Anno` | Checkpoint directory with weights, tokenizer and architecture files |
| `--phase-head` | `data/gene_annotation/phase_head_fungi.npz` | Four-class frame head for prediction. Use `none` for uniform phase with the released checkpoint |
| `--length-priors` | `decoder/length_priors.npz` | Override the intron and exon length tables for either decoder |
| `--batch-size` | 16 | Inference windows per batch. Reduce this if GPU memory is limited |
| `--window-size` | 8192 | Inference window length in bases |
| `--stride` | 2048 | Step in bases. Overlapping windows contribute their mean probabilities |
| `--device` | `auto` | `auto`, `cuda:0`, `mps` or `cpu` |
| `--processes` | 5 | CPU workers for independent contigs. Lower this for long contigs or limited RAM |
| `--source` | `FungiHelixSeek` | GFF3 source and ID prefix |
| `--pad` | 200 | Extend gene and mRNA spans by up to this many bases per side. Use 0 for the predicted spans |
| `--probs-dir` | `<out>.probs` | Directory containing one NPZ per contig |
| `--skip-predict` | Off | Decode existing probabilities |
| `--skip-decode` | Off | Stop after prediction |

### HMM options

When you omit `--decoder`, any of the following options selects the HMM. Combining one with an explicit `--decoder splice-graph` produces an error.

| HMM option | Default | Meaning |
|---|---|---|
| `--phase-floor` | 0.0625 | Add a constant to phase probabilities before computing HMM log emissions. Use 0 for the unchanged softmax |
| `--overlap-policy` | `keep` | Keep opposite-strand overlaps. Use `select` for greedy non-overlap selection scored on each gene's own strand |
| `--internal-stop-guard` | On | Prevent internal stops during Viterbi decoding and validate the assembled CDS. The explicit flag retains the default |

The HMM handles residual internal stops by re-decoding locally with a 300 bp flank, then retrying spans that fit within 20 kb. Remaining failures are split and checked for complete open reading frames. The Python API supports `rescue=False` to disable rescue while retaining the dynamic-programming guard, or `internal_stop_guard=False` for unguarded HMM diagnostics.

## 3. How decoding works

The predictor scans the forward sequence and its reverse complement in overlapping windows. It normalizes ambiguous bases to `N`. Each position receives one intergenic probability and four BILOU probabilities for each of CDS, intron, 5′ UTR and 3′ UTR. B, I, L and U denote the beginning, interior, last base and a single-base feature in transcription order.

**Splice-Graph** decodes each strand independently.

1. Build a graph of candidate starts, stops, splice donors and acceptors. Score exon and intron connections with the model's boundary, coding, intron and phase probabilities, plus empirical length priors.
2. Track the reading frame across junctions and reject in-frame stops, including stops split across exons. Retain complete CDS chains of at least 150 bp with an ATG start and a terminal TAA, TAG or TGA. Short unresolved runs of up to three bases can occur within an exon.
3. Use three scoring profiles (`boundary`, `tight`, `splice`) to vote on exact CDS chains. Weighted interval scheduling selects compatible chains per strand, with weight proportional to CDS length times the square root of the vote count. Opposite-strand genes can overlap.
4. Extend the selected chains with supported contiguous terminal UTRs. Convert reverse-strand predictions to forward genomic coordinates before writing GFF3.

These constraints favor complete coding genes. Short ORFs below 150 bp, partial genes at contig ends and alternative isoforms are outside the default decoder's scope.

### Cache and Python API

The NPZ files contain `contig_name` and the following arrays for each strand. Reverse arrays follow the reverse complement.

| Arrays | Shape | Use |
|---|---|---|
| `fwd_probs17`, `rev_probs17` | (L, 17) | Per-base BILOU probabilities cached as float16 |
| `fwd_phase`, `rev_phase` | (L, 4) | Frame probabilities. Missing phase arrays give uniform evidence |
| `fwd_bnd`, `rev_bnd` | (L,) | Boundary scores for the HMM |

Splice-Graph requires both BILOU arrays for cached decoding. It checks contig coverage, dimensions, finite values and probability sums. A missing contig or incompatible array stops the run. For custom length priors, provide an NPZ with finite, nonempty 1D arrays named `intron` and `exon` containing peak-normalized log probabilities indexed by length.

```python
from scripts.gene_annotation.lib import decode_core

seqs = decode_core.load_fasta("data/gene_annotation/test_genome.fa")
genes = decode_core.decode_cached(
    "test_contig", seqs["test_contig"], "annotation.gff3.probs/test_contig.npz"
)
```

For in-memory arrays, use `decode_core.decode_contig(name, seq, p17, phase, p17_r=rev17, p_phase_r=rev_phase)`. Omit reverse inputs to decode the forward strand alone. Both APIs return gene dictionaries with **0-based inclusive** genomic intervals. To match the HMM CLI through the Python API, pass `decoder="hmm", phase_floor=0.0625` and supply the boundary arrays. The HMM array API defaults to a phase floor of 0.

## 4. GFF3 output

Coordinates are **1-based inclusive** in GFF3. Gene IDs use `<source>_<contig>_g<N>` with one counter in FASTA order. Each gene has a single mRNA named `<gene>.t1`. Both decoders cap gene and mRNA padding at neighboring gap midpoints and contig ends. Exon, CDS and UTR coordinates stay fixed. CDS phase is computed in transcription order on both strands.

The graph adds two mRNA attributes. `path_support` counts the voting profiles that selected the exact CDS chain (1–3). `cds_N_count` counts ambiguous bases in the spliced CDS. The HMM retains its original attributes.

The first gene from the example run with default padding illustrates how the gene span extends beyond the observed exon.

```text
##gff-version 3
test_contig	FungiHelixSeek	gene	1	1368	.	+	.	ID=FungiHelixSeek_test_contig_g1
test_contig	FungiHelixSeek	mRNA	1	1368	.	+	.	ID=FungiHelixSeek_test_contig_g1.t1;Parent=FungiHelixSeek_test_contig_g1;path_support=3;cds_N_count=0
test_contig	FungiHelixSeek	exon	11	1168	.	+	.	Parent=FungiHelixSeek_test_contig_g1.t1
test_contig	FungiHelixSeek	CDS	11	1168	.	+	0	Parent=FungiHelixSeek_test_contig_g1.t1
```

When supported, the writer adds `five_prime_UTR` and `three_prime_UTR` features and includes them in the terminal exons.

## Decoder comparison

Both decoders used the same two-strand probability caches for *Serendipita indica*, *Phellinidium pouzarii* and *Lasallia pustulata*. Within each species, contigs were sorted by decreasing length, breaking ties by ID. The third contig in each group of five was used for graph parameter selection. The table reports the **2,962 held-out contigs** across those same species, with equal weight per species.

| Decoder | Transcript F1 | CDS exon F1 | CDS base F1 |
|---|---:|---:|---:|
| HMM | 35.78% | 69.09% | 89.28% |
| **Splice-Graph** | **45.29%** | **75.77%** | **90.23%** |
| Change in percentage points | +9.51 | +6.69 | +0.94 |

Transcript scoring requires an exact match of the ordered CDS intervals on the same contig and strand. CDS exon scoring requires exact segment boundaries. Base scoring uses the union of CDS positions per strand. Changes are calculated before rounding. Base-level gains varied by species and were concentrated in *P. pouzarii*. These results measure held-out contigs from the species used for parameter selection. Performance on additional species requires independent evaluation.

## Implementation

- [annotate_genome.py](annotate_genome.py) runs inference, dispatches decoding and writes the final GFF3.
- [lib/predict_core.py](lib/predict_core.py) loads the checkpoint and [phase head](../../data/gene_annotation/phase_head_fungi.npz).
- [lib/decode_core.py](lib/decode_core.py) provides the shared cache and array APIs.
- [decoder/splice_graph.py](decoder/splice_graph.py) implements the fungal graph, adapted from PlantHelixSeek under the [MIT license](decoder/LICENSE.splice_graph).
- [decoder/viterbi.py](decoder/viterbi.py) implements the optional HMM. Both decoders use [length priors](decoder/length_priors.npz) loaded by [decoder/priors.py](decoder/priors.py).
- [decoder/gff_writer.py](decoder/gff_writer.py) and [lib/extend_core.py](lib/extend_core.py) handle GFF3 features and padding.
