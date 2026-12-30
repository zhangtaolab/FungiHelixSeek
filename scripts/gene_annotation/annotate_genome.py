#!/usr/bin/env python3
"""Predict fungal gene models from FASTA with FungiHelixSeek-Anno.

The predictor caches both strands' BILOU and phase probabilities per contig.
Splice-Graph (default) or a phase-aware HMM then decodes the cache to GFF3.
Use --skip-predict with --probs-dir to re-decode without running the model.

Example (from the repo root):
  python scripts/gene_annotation/annotate_genome.py --genome-fasta genome.fa.gz --out annotation.gff3
"""
from __future__ import annotations

import argparse
import logging
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import predict_core, decode_core, extend_core  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("annotate")

DEFAULT_PHASE_HEAD = REPO_ROOT / "data" / "gene_annotation" / "phase_head_fungi.npz"


def resolve_device(target: str):
    if target != "auto":
        return target
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_predict(args, probs_dir: Path) -> None:
    import torch

    seqs = predict_core.read_fasta(Path(args.genome_fasta))
    cache_names = {name: name.replace("/", "_") + ".npz" for name in seqs}
    if len(set(cache_names.values())) != len(seqs):
        raise ValueError("Contig IDs collide after replacing '/' with '_' in cache names")
    device = torch.device(resolve_device(args.device))
    phase_head = None
    if args.phase_head and args.phase_head.lower() != "none":
        phase_head = Path(args.phase_head)
        if not phase_head.exists():
            logger.warning("phase head %s not found -- continuing without it",
                           phase_head)
            phase_head = None
    model, tokenizer, has_phase = predict_core.load_model(
        Path(args.model_path), device, phase_head)
    overlap = args.stride < args.window_size
    probs_dir.mkdir(parents=True, exist_ok=True)
    for i, (name, seq) in enumerate(sorted(seqs.items()), 1):
        logger.info("[predict %d/%d] %s (%d bp)", i, len(seqs), name, len(seq))
        p17, phase, bnd = predict_core.predict_contig(
            model, tokenizer, seq, device, args.batch_size, has_phase,
            window=args.window_size, stride=args.stride, overlap_avg=overlap)
        rp17, rphase, rbnd = predict_core.predict_contig(
            model, tokenizer, predict_core.reverse_complement(seq), device,
            args.batch_size, has_phase, window=args.window_size,
            stride=args.stride, overlap_avg=overlap)
        np.savez_compressed(
            probs_dir / cache_names[name], contig_name=np.array(name),
            fwd_probs17=p17.astype(np.float16), fwd_phase=phase, fwd_bnd=bnd,
            rev_probs17=rp17.astype(np.float16), rev_phase=rphase, rev_bnd=rbnd)


def _decode_contig_task(task):
    """Top-level, picklable per-contig decode worker for ``Pool.map``."""
    name, seq, path, opts = task
    try:
        return decode_core.decode_cached(name, seq, path, **opts)
    except ValueError as exc:
        raise ValueError(f"Cannot decode {name} from {path}: {exc}") from exc


def _cache_index(probs_dir: Path, contigs) -> dict[str, Path]:
    """Match exact contig IDs first, then historical pipe-to-underscore aliases."""
    sources = {}
    for path in sorted(probs_dir.glob("*.npz")):
        with np.load(path) as data:
            name = str(data["contig_name"]) if "contig_name" in data.files else path.stem
        if name in sources:
            raise ValueError(f"Duplicate probability caches for {name}: {sources[name]}, {path}")
        sources[name] = path
    matches = {name: sources[name] for name in contigs if name in sources}
    for name, path in sources.items():
        alias = name.replace("|", "_")
        if alias not in contigs or alias in sources or name in contigs:
            continue
        if alias in matches:
            raise ValueError(f"Ambiguous probability caches for {alias}: {matches[alias]}, {path}")
        matches[alias] = path
    return matches


def run_decode(args, probs_dir: Path, raw_out: Path) -> dict[str, int]:
    seqs = decode_core.load_fasta(args.genome_fasta)
    sources = _cache_index(probs_dir, seqs)
    opts = {"decoder": args.decoder, "length_priors": getattr(args, "length_priors", None)}
    if args.decoder == "hmm":
        opts.update(
            phase_floor=getattr(args, "phase_floor", 0.0625),
            overlap_policy=getattr(args, "overlap_policy", "keep"),
            internal_stop_guard=getattr(args, "internal_stop_guard", None),
        )

    tasks = []
    for name, seq in seqs.items():
        path = sources.get(name)
        if path is None:
            if args.decoder == "splice-graph":
                raise ValueError(f"No probability cache for contig {name} in {probs_dir}")
            logger.warning("no probability npz for contig %s -- skipped", name)
            continue
        tasks.append((name, seq, path, opts))
    logger.info("decoding %d contigs with %s", len(tasks), args.decoder)
    if args.processes > 1 and len(tasks) > 1:
        with Pool(args.processes) as pool:
            results = pool.map(_decode_contig_task, tasks)
    else:
        results = [_decode_contig_task(t) for t in tasks]

    n_genes = 0
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_out, "w") as fh:
        fh.write("##gff-version 3\n")
        for (name, _, _, _), genes in zip(tasks, results):
            for g in genes:
                n_genes += 1
                gid = f"{args.source}_{name}_g{n_genes}"
                for ln in decode_core.gene_to_gff_lines(
                        name, g, gid, args.source, g["strand"]):
                    fh.write(ln + "\n")
    logger.info("decoded %d genes -> %s", n_genes, raw_out)
    return {name: len(seq) for name, seq in seqs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genome-fasta", required=True,
                    help="input genome FASTA (plain or bgzip/gzip)")
    ap.add_argument("--model-path", default="models/FungiHelixSeek-Anno",
                    help="FungiHelixSeek-Anno checkpoint dir (config.json + "
                         "model.safetensors + *.py architecture code)")
    ap.add_argument("--phase-head",
                    default=str(DEFAULT_PHASE_HEAD),
                    help="npz with the 4-class phase head (weight/bias) used "
                         "by both decoders; 'none' disables it (uniform "
                         "phase prior, lower decode quality)")
    ap.add_argument("--length-priors", default=None,
                    help="npz with intron/exon length-prior tables "
                         "(default: the tables shipped in decoder/)")
    ap.add_argument("--out", required=True, help="output GFF3 path")
    ap.add_argument("--probs-dir", default=None,
                    help="probability npz cache dir (default <out>.probs)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2048,
                    help="window step; < window-size enables overlap "
                         "averaging (recommended 2048)")
    ap.add_argument("--window-size", type=int, default=8192,
                    help="inference window (= model max positions)")
    ap.add_argument("--decoder", choices=decode_core.DECODERS,
                    help="splice-graph (default) or the 15-state phase-aware hmm")
    ap.add_argument("--pad", type=int, default=200,
                    help="gene-span padding bp, gap-capped between neighbours "
                         "(default 200)")
    hmm = ap.add_argument_group(
        "HMM options", "These options imply --decoder hmm if --decoder is omitted.")
    hmm.add_argument("--phase-floor", type=float, default=None,
                    help="constant added to every phase probability before "
                         "decoding (default 0.0625; 0 leaves the cached "
                         "softmax untouched)")
    hmm.add_argument("--overlap-policy", choices=("select", "keep"),
                    default=None,
                    help="keep = retain both strands' genes even when they "
                         "overlap (default); select = greedy non-overlapping "
                         "genes scored on their own strand")
    hmm.add_argument("--internal-stop-guard", action="store_true",
                    default=None,
                    help="prevent internal stops during HMM decoding and "
                         "validate and rescue CDS chains (on by default)")
    ap.add_argument("--device", default="auto",
                    help="auto | cuda:0 | mps | cpu (default auto)")
    ap.add_argument("--processes", type=int, default=5,
                    help="decode worker processes (per contig)")
    ap.add_argument("--source", default="FungiHelixSeek",
                    help="GFF3 source column")
    ap.add_argument("--skip-predict", action="store_true",
                    help="reuse cached probability npz in --probs-dir")
    ap.add_argument("--skip-decode", action="store_true",
                    help="stop after caching probabilities (no GFF3)")
    args = ap.parse_args()

    if min(args.stride, args.batch_size, args.processes) < 1:
        ap.error("--stride, --batch-size and --processes must be positive")
    if args.pad < 0:
        ap.error("--pad must be nonnegative")
    if args.stride > args.window_size:
        ap.error("--stride must be <= --window-size")

    try:
        args.decoder = decode_core.resolve_decoder(
            args.decoder, phase_floor=args.phase_floor,
            overlap_policy=args.overlap_policy,
            internal_stop_guard=args.internal_stop_guard)
    except ValueError as exc:
        ap.error(str(exc))

    if args.decoder == "hmm":
        if args.phase_floor is None:
            args.phase_floor = 0.0625
        if args.overlap_policy is None:
            args.overlap_policy = "keep"

    probs_dir = Path(args.probs_dir) if args.probs_dir else \
        Path(str(args.out) + ".probs")
    raw_out = Path(str(args.out) + ".raw")

    if not args.skip_predict:
        if not Path(args.model_path).exists():
            ap.error(f"--model-path {args.model_path} does not exist "
                     "(see README section 1. Download)")
        try:
            run_predict(args, probs_dir)
        except (ValueError, FileNotFoundError) as exc:
            ap.error(str(exc))
    if args.skip_decode:
        logger.info("probabilities cached in %s; decode skipped", probs_dir)
        return

    try:
        contig_lengths = run_decode(args, probs_dir, raw_out)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    extend_core.pad_gene_spans(
        gff3=str(raw_out),
        pad=args.pad,
        out=str(args.out),
        contig_lengths=contig_lengths,
    )
    raw_out.unlink()
    logger.info("final GFF3 -> %s", args.out)


if __name__ == "__main__":
    main()
