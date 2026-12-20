# FungiHelixSeek-Anno — Fungal Gene Structure Prediction

FungiHelixSeek-Anno is a token-classification model fine-tuned from the FungiHelixSeek base. It labels every nucleotide in a fungal genome FASTA with one of **17 BILOU tags** spanning gene features (CDS / intron / 5′UTR / 3′UTR / intergenic), then decodes the per-base probabilities into standard GFF3 gene models with a 15-state phase-aware HMM Viterbi, the only supported decoder.

## Pipeline

```
Download                        Predict + decode                          Output
huggingface-cli download   →   annotate_genome.py                      →   annotation.gff3
   (model weights)              (sliding-window inference +                 (gene / mRNA / exon /
                                 15-state phase-aware HMM)                   CDS / UTR features)
```

## Model

| Model | Base | Params | Task | Labels | Download |
|------------|------|:------:|------|:------:|----------|
| `FungiHelixSeek-Anno` | FungiHelixSeek (MLM pretrain) | 263M | Token classification | 17 (BILOU) | [🤗 HF](https://huggingface.co/zhangtaolab/FungiHelixSeek-Anno) · [🧩 MS](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek-Anno) |

Weights ship at `models/FungiHelixSeek-Anno/`; load with `trust_remote_code=True` (handled automatically by the script).

> 💡 If `models/FungiHelixSeek-Anno/` is already downloaded, skip [Download](#1-download) and go straight to [Usage](#2-usage-annotate_genomepy).

### Label scheme (17-class BILOU)

| Group | Tags |
|-------|------|
| intergenic | `O` |
| CDS | `B-CDS` `I-CDS` `L-CDS` `U-CDS` |
| Intron | `B-INTRON` `I-INTRON` `L-INTRON` `U-INTRON` |
| 5′ UTR | `B-UTR5` `I-UTR5` `L-UTR5` `U-UTR5` |
| 3′ UTR | `B-UTR3` `I-UTR3` `L-UTR3` `U-UTR3` |

`B`/`I`/`L`/`U` mark the first / interior / last / single base of each element along the direction of transcription.

---

## 1. Download

```bash
huggingface-cli download zhangtaolab/FungiHelixSeek-Anno \
    --local-dir models/FungiHelixSeek-Anno
```

**Via ModelScope**:

```bash
modelscope download --model zhangtaolab/FungiHelixSeek-Anno \
    --local_dir models/FungiHelixSeek-Anno
```

> 💡 Mirror option: `export HF_ENDPOINT=https://hf-mirror.com`.

---

## 2. Usage (`annotate_genome.py`)

```bash
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --model-path models/FungiHelixSeek-Anno \
    --out annotation.gff3 \
    --batch-size 16 --stride 2048 --device auto
```

The command above uses the default `--decoder hmm`, the only supported decoder. The CLI keeps `--decoder hmm` for compatibility; removed decoder names (`repair`, `viterbi`, `orf`) are rejected with an invalid-choice error.

```bash
# Reproduce the historical HMM output byte-for-byte
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta genome.fa --out annotation.legacy.gff3 \
    --decoder hmm --hmm-legacy
```

Run from the repository root. Plain and `.gz` FASTA are both accepted; each contig is processed independently. Decoder settings reuse cached probabilities with `--skip-predict`.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--genome-fasta` | *(required)* | Input genome FASTA (plain or gzip) |
| `--model-path` | `models/FungiHelixSeek-Anno` | Model dir (`config.json` + `model.safetensors` + `*.py` architecture code) |
| `--phase-head` | `data/gene_annotation/phase_head_fungi.npz` | 4-class reading-frame head used by the HMM; `none` disables it (uniform phase prior, lower HMM decode quality) |
| `--length-priors` | `None` (HMM falls back to `decoder/length_priors.npz`) | Override for the empirical intron/exon length-prior tables used by the HMM |
| `--out` | *(required)* | Output GFF3 path |
| `--probs-dir` | `<out>.probs` | Cache dir for per-contig probability npz |
| `--batch-size` | 16 | Inference batch size (RTX 5090: 16 at window 8192) |
| `--stride` | 2048 | Window step; `< window-size` enables overlap averaging (recommended) |
| `--window-size` | 8192 | Inference window (= model max positions) |
| `--decoder` | `hmm` | `hmm` is the 15-state phase-aware Fungi HMM, the only supported decoder |
| `--pad` | 200 | Gene-span padding in bp, capped at the midpoint between adjacent genes and at contig ends (non-legacy default) |
| `--phase-floor` | 0.0625 | Constant added to every phase probability before decoding. The HMM consumes `log(phase + eps)` without renormalising, so a positive floor raises the absolute phase emission magnitude and biases the path towards CDS states. `0` leaves the cached softmax untouched |
| `--overlap-policy` | `keep` | `keep` retains both strands' genes even when they overlap; `select` keeps a greedy non-overlapping gene set, scoring each gene with its own strand's probabilities |
| `--hmm-legacy` | off | Reproduce the historical HMM output byte-for-byte (phase floor 0, forward-strand scoring for every gene, swapped `u5`/`u3` mirroring, internal-stop guard disabled). Implicitly disables the internal-stop guard; cannot be combined with `--phase-floor`, `--overlap-policy`, or an explicit `--internal-stop-guard` |
| `--internal-stop-guard` | on (non-legacy) | HMM internal-stop guard: DP stop prevention, post-decode validation, and staged rescue (local re-decode, 20 kb bounded re-decode for genes whose span fits the bound, then split at remaining internal stops). Enabled by default for non-legacy decoding; this flag is retained for compatibility and produces the same output as the default. Requires general rescue to be enabled (`rescue=False` in the API keeps the DP guard but disables staged internal-stop rescue). `--hmm-legacy` implicitly disables it; passing this flag explicitly with `--hmm-legacy` is rejected |
| `--device` | auto | `auto` / `cuda:0` / `mps` / `cpu` |
| `--processes` | 5 | Decode worker processes (one contig per task) |
| `--source` | FungiHelixSeek | GFF3 source column |
| `--skip-predict` | off | Re-decode from cached probabilities (no GPU needed) |
| `--skip-decode` | off | Stop after caching probabilities (no GFF3) |

### Decoder

The only supported decoder is the 15-state phase-aware HMM Viterbi (`--decoder hmm`, the default). It uses the 4-class phase head and empirical length priors, applies split-gene rescue, and adds `--phase-floor` to the cached phase probabilities. Both strands' genes are retained by default (`--overlap-policy keep`); `--hmm-legacy` restores the historical byte-identical output. Removed decoder names (`repair`, `viterbi`, `orf`) are rejected by both the CLI and `decode_contig`.

The internal-stop guard is enabled by default for non-legacy decoding and is disabled by `--hmm-legacy`; `--internal-stop-guard` is kept as a compatibility flag and produces the same output as the default, while passing it explicitly with `--hmm-legacy` is rejected. In the API, `internal_stop_guard` is tri-state: `None` resolves to enabled for non-legacy decoding and disabled for legacy mode, `False` opts out for unguarded diagnostics, and `True` with legacy mode raises `ValueError`. When enabled, the guard adds hard internal-stop prevention in the DP, validates every emitted CDS with `find_internal_stops`, and repairs residual violations in stages: (1) local re-decode with a 300 bp flank, (2) bounded contig re-decode around genes whose original span fits the 20 kb bound (longer genes skip this stage rather than being truncated), and (3) split at all remaining internal stops. Every stage-3 piece (first, middle, and trailing) must pass both `find_internal_stops` and a complete-ORF check (ATG start, terminal stop, no trailing bases, correct frame/phase); non-complete middle/trailing segments are scanned deterministically for salvageable complete ORFs, and if none is found the invalid segment is omitted and logged with structured `event=stage3_failure reason=... stage=3 contig=... interval=... codon=...` fields. Re-decode candidates must overlap the target at the CDS level, cover the original CDS span completely, and avoid untouched neighbouring genes; staged rescue is disabled when general rescue is off (`rescue=False` / engine-level `rescue=False`), while DP stop prevention remains active. Successful stage-1/2 repairs and stage-3 failures are logged with structured `event=... stage=... contig=... interval=...` fields.

### How it works

1. **Predict** — the genome is scanned in 8 192 bp windows on both the forward strand and the reverse complement. With `--stride 2048` each base is covered by four overlapping windows whose softmax probabilities are averaged, which measurably improves boundary quality. Per-base 17-class probabilities, phase probabilities and boundary scores are cached per contig under `--probs-dir`.
2. **Decode** — the `hmm` decoder converts the cached arrays into gene models with a 15-state phase-aware Viterbi (ATG start → frame-tracking CDS states → GT/GC/AT..AG introns with hard splice constraints → stop codon → UTR), applies empirical intron/exon length priors and split-gene rescue, and uses the phase head. `+` strand genes come from the forward arrays; `−` strand genes come from the reverse-complement arrays and are mirrored back into forward genomic coordinates.
3. **Pad** — gene/mRNA footprints are extended by `--pad` bp (gap-capped between neighbours and clamped to `[1, contig_length]`) to recover UTR-flanked spans; CDS/exon coordinates and `Parent` links are never touched. The default is 200.

Throughput: ~3 Mb/min on an RTX 5090 D at `--stride 2048`; decoding adds ~1 s/contig-Mb on CPU. Re-tuning decoder settings (stride, pad, phase floor, overlap policy) reuses the cached npz via `--skip-predict` without re-running inference.

---

## 3. Output

`annotation.gff3` — standard GFF3 with `ID`/`Parent` hierarchy:

| Feature | Description |
|---------|-------------|
| `gene` | Gene footprint (CDS span ± detected UTRs, padded by `--pad`) |
| `mRNA` | Single transcript per gene (`<gene>.t1`) |
| `exon` | Exonic intervals (CDS + UTR segments merged across introns) |
| `CDS` | Coding segments with reading-frame phase (0/1/2) in column 8 |
| `five_prime_UTR` / `three_prime_UTR` | UTR segments when predicted (kept unpadded) |

Example from `--decoder hmm --pad 0` on `data/gene_annotation/test_genome.fa` (unpadded coordinates):

```
test_contig  FungiHelixSeek  gene   11    1168  .  +  .  ID=FungiHelixSeek_test_contig_g1
test_contig  FungiHelixSeek  mRNA   11    1168  .  +  .  ID=FungiHelixSeek_test_contig_g1.t1;Parent=FungiHelixSeek_test_contig_g1
test_contig  FungiHelixSeek  exon   11    1168  .  +  .  Parent=FungiHelixSeek_test_contig_g1.t1
test_contig  FungiHelixSeek  CDS    11    1168  .  +  0  Parent=FungiHelixSeek_test_contig_g1.t1
```

The default HMM (`--decoder hmm`) uses `--pad 200`, so its gene footprint can be wider than the CDS/UTR span above.

The HMM writes standard GFF3 schema. Internal coordinates are 0-based inclusive and converted to 1-based inclusive GFF3 at the writer boundary. Gene IDs follow `<source>_<contig>_g<N>` with one global counter in FASTA order; each mRNA is `<gene>.t1`. CDS phase, `Parent` links, exon rows, and the HMM's single `u5` / `u3` intervals are preserved as one `five_prime_UTR` and one `three_prime_UTR` row when predicted.

`<out>.probs/<contig>.npz` — cached probability arrays (`fwd/rev_probs17` (L,17) float16, `fwd/rev_phase` (L,4), `fwd/rev_bnd` (L,)), one file per contig. Cached reverse-strand arrays are reverse-complement oriented: the HMM decodes the reverse-complement sequence and mirrors coordinates back into forward genomic order.

Legacy compatibility: `--decoder hmm --pad 200 --hmm-legacy` reproduces the historical HMM output byte-for-byte, and serial versus parallel decoding is identical. Without `--hmm-legacy` the HMM path applies four corrections — strand-correct gene scoring during overlap resolution, in-place `u5`/`u3` mirroring, the default `--phase-floor 0.0625`, and contig-end padding clamps — plus the default-on internal-stop guard, so its output intentionally differs from the historical HMM. `--hmm-legacy` implicitly disables the internal-stop guard (legacy replay bypasses it entirely), while explicit `--internal-stop-guard` alongside `--hmm-legacy` is rejected. `--hmm-legacy` intentionally retains the historical unclamped padding as a replay-only exception.

---

## Requirements

- Python ≥ 3.12
- GPU recommended (bf16 autocast on CUDA); CPU works but is slow
- Deps: `numpy` for decoding; `torch`, `transformers`, `safetensors` for inference
- The decoder requires no external checkout or CLI

## Files

| File | Purpose |
|------|---------|
| `annotate_genome.py` | Main entry: FASTA → probabilities → HMM → GFF3 |
| `decoder/` | 15-state phase-aware HMM Viterbi and GFF writer |
| `decoder/length_priors.npz` | Empirical intron/exon length priors used by the HMM |
| `lib/predict_core.py` | Sliding-window inference + model loading (HF cache workaround) |
| `lib/decode_core.py` | Probability npz → HMM gene models; rejects removed decoder names |
| `lib/extend_core.py` | Gap-capped gene-span padding |
| `data/gene_annotation/phase_head_fungi.npz` | Frozen 4-class phase head used by the HMM |
| `data/gene_annotation/test_genome.fa` | 80 kb *S. pombe* test contig |
