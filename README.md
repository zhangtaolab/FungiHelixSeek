<h1 align="center">
  <picture>
    <source media="(max-width: 680px)" srcset="picture/FungiHelixSeek-cover-mobile.jpg">
    <img width="100%" src="picture/FungiHelixSeek-cover.jpg" alt="FungiHelixSeek — A foundation model for fungal DNA">
  </picture>
</h1>

<p align="center">
  <a href="https://huggingface.co/collections/zhangtaolab/fungihelixseek"><strong>Hugging&nbsp;Face</strong></a> &nbsp;·&nbsp;
  <a href="https://www.modelscope.cn/collections/zhangtaolab/FungiHelixSeek"><strong>ModelScope</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick&nbsp;start</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#fine-tuned-models">Models</a> &nbsp;·&nbsp;
  <a href="#fine-tune-datasets">Datasets</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<a href="picture/logo.png"><img src="picture/FungiHelixSeek-icon.png" align="right" width="87" alt="FungiHelixSeek logo"></a>

**FungiHelixSeek** is a DNA foundation model pretrained on **33.71 billion
nucleotides** from **775 fungal species** across **10 phyla**. It represents
each nucleotide using the sequence on both sides.

Use the base model to recover masked bases or extract sequence embeddings.
The **14 fine-tuned models** [classify ITS barcodes](#its-taxonomy),
[annotate genes](#genome-annotation) and [predict histone occupancy and modifications](#epigenomics).

<p>
  <a href="picture/architecture.png">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/FungiHelixSeek-encoder-mobile.svg">
      <img width="100%" src="picture/FungiHelixSeek-encoder.svg" alt="The 14-layer HelixSeek encoder predicts T in CCT?GTC. It has 263M parameters, about 112M active per token, an 8,192 bp window and 512 features per base.">
    </picture>
  </a>
</p>

## The foundation model

The **263M-parameter** encoder processes up to **8,192 bp** at once and
produces a **512-dimensional vector** for each base. In the
[verification example](scripts/huggingface/verify_install.py), it predicts
`T` at the masked position in `…CCT<mask>GTC…`.

<details>
<summary><strong>Architecture, expert routing and pretraining data</strong></summary>

The encoder repeats a seven-layer pattern twice. Each unit contains three
Transformer–Delta pairs followed by one latent attention layer.

- **6 Transformer layers** use 16-head bidirectional attention to connect
  each nucleotide to every position in the window.
- **6 HelixSeekDelta layers** combine short convolutions with Kimi Delta
  Attention (KDA) to capture local patterns and maintain a recurrent state.
- **2 HelixSeekMLA layers** use multi-head latent attention (MLA) to compress
  keys and values into 384 dimensions.

In each Delta and MLA layer, a sparse mixture of experts routes every token
to two of eight experts and adds the output of one shared expert.

![Encoder layers, attention mechanisms and expert routing](picture/architecture.png)

The vocabulary contains A, C, G, T, N and six special tokens. Pretraining used
masked language modeling on sequences from Ensembl Fungi release 62.
The 33.71 Gbp corpus includes overlapping windows and reverse complements.
Ascomycota and Basidiomycota account for 713 of the 775 species.

</details>

[Base model on Hugging Face](https://huggingface.co/zhangtaolab/FungiHelixSeek) ·
[ModelScope](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek) ·
[Embedding and scoring tools](scripts/dnallm/README.md)

<a name="benchmark"></a>

## Benchmarks

| Task | Result |
| --- | --- |
| [ITS taxonomy](docs/benchmarks.md#its-taxonomy) | **70.8%** species accuracy on 6,692 labeled ITS sequences from filamentous fungi. |
| [Genome annotation](docs/benchmarks.md#genome-annotation) | Highest mean F1 on all six metrics across 20 species excluded from fine-tuning, including **0.500** transcript F1 and **0.900** CDS base F1. |
| [Epigenomics](docs/benchmarks.md#epigenomics) | **0.826** mean F1 and first place on **11 of 12** tasks among nine models. |

The epigenomics benchmark covers ten yeast tasks and two histone modifications
in *Pyricularia oryzae*. FungiHelixSeek led NT-v2 by **0.021** in mean F1.
GENERanno scored highest on H4 occupancy.

<p>
  <a href="picture/FungiHelixSeek-epigenomics.svg">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/FungiHelixSeek-epigenomics-mobile.svg">
      <img width="100%" src="picture/FungiHelixSeek-epigenomics.svg" alt="F1 by model and histone task. FungiHelixSeek leads on eleven tasks. GENERanno leads on H4 with 0.905 against 0.903.">
    </picture>
  </a>
</p>

[Evaluation methods and results](docs/benchmarks.md) · [Full heatmap](picture/FungiHelixSeek-epigenomics.svg) · [Download F1 scores (CSV)](docs/epigenomics.csv)

## Quick start

For **Python 3.12+**, follow steps 1–4 of the [installation guide](docs/installation.md)
for CUDA, CPU or Apple Silicon. Run the examples from the repository root.
If you only need one application, go straight to its [fine-tuned checkpoint](#fine-tuned-models).

### Download and verify the base model

```bash
hf download zhangtaolab/FungiHelixSeek --local-dir models/FungiHelixSeek
python scripts/huggingface/verify_install.py --model_path models/FungiHelixSeek
```

The verification script loads the model and predicts a masked base. The scripts
use `trust_remote_code=True` to load the model's custom Transformers implementation.

<details>
<summary>Download from ModelScope instead</summary>

```bash
modelscope download --model zhangtaolab/FungiHelixSeek --local_dir models/FungiHelixSeek
```

</details>

### Recover masked bases

```bash
python scripts/huggingface/inference.py \
    --model_path models/FungiHelixSeek \
    --input_file data/test_data/inference_example.jsonl \
    --output_file tmp/mask_recovery.jsonl \
    --top_k 4
```

Open `tmp/mask_recovery.jsonl` to see the reconstructed sequences and
the ranked predictions for each `<mask>` in the [example inputs](data/test_data/inference_example.jsonl).

<details>
<summary><strong>Extract per-base embeddings in Python</strong></summary>

```python
import torch
from scripts.huggingface.common import get_device, load_model_and_tokenizer

model, tokenizer = load_model_and_tokenizer("models/FungiHelixSeek")
device = get_device()
model.to(device).eval()

sequence = "ATCGGCTAAGCCTTGTCAGTTACCGATCG"
inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=False).to(device)
with torch.inference_mode():
    output = model(**inputs, output_hidden_states=True)
    embeddings = output.hidden_states[-1][0]

assert embeddings.shape == (len(sequence), 512)
```

With special tokens disabled, row `i` corresponds to base `sequence[i]`.
For pooled embeddings, scoring and interpretation, see the [DNALLM examples](scripts/dnallm/README.md).

</details>

<a name="model-zoo"></a>

## Fine-tuned models

<p>
  <picture>
    <source media="(max-width: 680px)" srcset="picture/FungiHelixSeek-applications-mobile.svg">
    <img width="100%" src="picture/FungiHelixSeek-applications.svg" alt="One ITS classifier produces six taxonomic ranks. One annotator writes GFF3. Twelve histone classifiers score sequence windows.">
  </picture>
</p>

### ITS taxonomy

**FungiHelixSeek-Taxonomy** assigns each internal transcribed spacer (ITS)
barcode to six ranks from phylum to species. The CSV includes a confidence
score for each rank.

[Try the web demo](https://www.modelscope.cn/studios/zhangtaolab/FungiHelixSeek-Taxonomy-demo) ·
[Classification guide](scripts/species_classification/README.md) ·
[Hugging Face](https://huggingface.co/zhangtaolab/FungiHelixSeek-Taxonomy) ·
[ModelScope](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek-Taxonomy)

<details>
<summary>Classify an ITS FASTA file</summary>

Replace `your_its.fasta` with your barcode sequences.

```bash
hf download zhangtaolab/FungiHelixSeek-Taxonomy --local-dir models/FungiHelixSeek-Taxonomy
python scripts/species_classification/predict.py \
    --input_fasta your_its.fasta \
    --output tmp/taxonomy.csv
```

</details>

### Genome annotation

**FungiHelixSeek-Anno** predicts genes on both strands from genomic DNA alone.
It averages probabilities across overlapping windows. The Splice-Graph
decoder uses reading-frame predictions to assemble genes, transcripts, exons,
coding sequences (CDS) and untranslated regions (UTRs) in GFF3.

```bash
hf download zhangtaolab/FungiHelixSeek-Anno --local-dir models/FungiHelixSeek-Anno
python scripts/gene_annotation/annotate_genome.py \
    --genome-fasta data/gene_annotation/test_genome.fa \
    --out tmp/anno/annotation.gff3
```

<p>
  <a href="picture/FungiHelixSeek-annotation.svg">
    <picture>
      <source media="(max-width: 680px)" srcset="picture/FungiHelixSeek-annotation-mobile.svg">
      <img width="100%" src="picture/FungiHelixSeek-annotation.svg" alt="Coding probabilities and predicted coding segments on both strands of test_contig. In the close-up of g14, two drops in reverse-strand coding probability align with introns of 43 and 44 bp.">
    </picture>
  </a>
</p>

The gold bands mark two predicted introns in the [example genome](data/gene_annotation/test_genome.fa).
Both coincide with sharp drops in reverse-strand coding probability. To check
their boundaries, look for the three `CDS` records for `FungiHelixSeek_test_contig_g14`
in `tmp/anno/annotation.gff3`.

[Annotation guide](scripts/gene_annotation/README.md) ·
[Evaluate a GFF3 file](scripts/gene_annotation/README.md#evaluate-predictions) ·
[Hugging Face](https://huggingface.co/zhangtaolab/FungiHelixSeek-Anno) ·
[ModelScope](https://www.modelscope.cn/models/zhangtaolab/FungiHelixSeek-Anno)

### Epigenomics

Choose one of [12 classifiers](docs/finetune_datasets.md) for 500 bp DNA windows.
Two predict H3 or H4 occupancy and ten predict histone modifications.
These scores describe sequence associations with chromatin features.
Cell type and growth conditions can also affect the measured chromatin state.

<details>
<summary>Predict H3K4me3 from the example CSV</summary>

```bash
hf download zhangtaolab/FungiHelixSeek-H3K4me3 --local-dir models/finetuned/FungiHelixSeek-H3K4me3
python scripts/huggingface/predict.py \
    --model_path models/finetuned/FungiHelixSeek-H3K4me3 \
    --input_file data/test_data/predict_example.csv \
    --output_file tmp/predictions.csv
```

Use a CSV with a `sequence` column. Each output row includes the predicted
class and the probability of each class.

</details>

### Fine-tune datasets

| Dataset | Download |
| --- | --- |
| ITS barcodes · ~3.6 GB | [HF](https://huggingface.co/datasets/zhangtaolab/fungi-its-barcodes) · [ModelScope](https://www.modelscope.cn/datasets/zhangtaolab/fungi-its-barcodes) |
| Gene annotation · ~3.6 GB | [HF](https://huggingface.co/datasets/zhangtaolab/FungiHelixSeek-Anno) · [ModelScope](https://www.modelscope.cn/datasets/zhangtaolab/FungiHelixSeek-Anno) |
| Histone tasks · ~130 MB | [HF](https://huggingface.co/datasets/zhangtaolab/fungi-histone-modifications) · [ModelScope](https://www.modelscope.cn/datasets/zhangtaolab/fungi-histone-modifications) |

The annotation training data lives in `stage1/` and `stage2/` under
`data/gene_annotation_dataset/`.

[Model and dataset mapping](docs/finetune_datasets.md) ·
[Download commands](docs/finetune_datasets.md#download) ·
[Fine-tune a classifier](docs/finetune_datasets.md#usage)

## Citation

**FungiHelixSeek: a kingdom-scale DNA foundation model capturing fungal sequence grammar across taxonomic, structural and regulatory scales**<br>
YueChao Wu, Dian Zhang, Yong Zhang and Tao Zhang

<details>
<summary>BibTeX</summary>

```bibtex
@misc{wuFungiHelixSeek,
  title  = {{FungiHelixSeek}: a kingdom-scale {DNA} foundation model capturing fungal sequence grammar across taxonomic, structural and regulatory scales},
  author = {Wu, YueChao and Zhang, Dian and Zhang, Yong and Zhang, Tao},
  url    = {https://github.com/zhangtaolab/FungiHelixSeek}
}
```

</details>

<details>
<summary>Acknowledgments</summary>

The architecture draws on [Kimi Linear](https://github.com/MoonshotAI/Kimi-Linear)
and [Gated DeltaNet](https://arxiv.org/abs/2412.06464). The implementation uses
[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention),
[Transformers](https://github.com/huggingface/transformers) and
[DNALLM](https://github.com/zhangtaolab/dnallm). We thank the teams behind
[GUE](https://github.com/lingxinzhou/GUE), [MycoAI](https://github.com/MycoAI/MyCoAI)
and [UNITE](https://unite.ut.ee/) for their datasets and evaluation resources.

</details>

## License and contact

The [MIT license](LICENSE) covers the code. Model weights and datasets are
licensed under CC BY-NC 4.0. For commercial licensing or questions, contact
[wuyuechao@zhangtaolab.org](mailto:wuyuechao@zhangtaolab.org).
