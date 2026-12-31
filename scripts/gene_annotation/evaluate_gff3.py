#!/usr/bin/env python3
"""Compare predicted and reference GFF3 annotations using strand-aware CDS metrics.

Only CDS coordinates and transcript ancestry contribute. Within each sequence,
deduplicate identical CDS chains (including strand). Group reference isoforms
by gene. "longest" breaks CDS-length ties by strand and genomic coordinates.
"all" scores all distinct reference chains. "any" allows one matched isoform
per reference gene for the two transcript metrics and uses all isoforms for
the other four metrics.

Transcript-aware Exon counts exactly matching CDS exons within an optimal
one-to-one assignment. Each transcript contributes its own exon count, including
unpaired transcripts. In "any", an unmatched gene contributes its longest CDS
isoform. Among assignments with the same total number of matched exons, prefer
fewer unmatched exons. The two transcript assignments are independent.

All intervals are 0-based and half-open internally. Introns are positive gaps
between consecutive CDS pieces on the same transcript. CDS + Intron is the
union of the individual coding spans. Neither metric requires explicit UTRs.
"""

# Adapted from PlantHelixSeek's evaluate_gff3.py and annotation_io.py.
# Copyright (c) 2025 Zhangtaolab. MIT License (see decoder/LICENSE.splice_graph).

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

MODES = ("longest", "all", "any")
METRICS = {
    "transcript": "Transcript",
    "transcript_aware_exon": "Transcript-aware Exon",
    "cds_exon": "CDS Exon",
    "cds_base": "CDS Base",
    "intron": "Intron",
    "cds_intron": "CDS + Intron",
}
Chain = tuple[str, tuple[tuple[int, int], ...]]
Genes = dict[str, set[Chain]]
Counts = tuple[int, int, int]  # TP, FP, FN


def read_gff(path: Path) -> dict[str, Genes]:
    """Resolve Parent links after parsing, including shared CDS and reused IDs across contigs."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    parents = {}
    pieces = defaultdict(set)
    strands = {}
    sequences = {}
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.startswith("##FASTA"):
                break
            if line.startswith("##sequence-region"):
                region = line.split()
                if len(region) != 4 or not (
                    region[2].isdigit()
                    and region[3].isdigit()
                    and 1 <= int(region[2]) <= int(region[3])
                ):
                    raise ValueError(f"{path}:{number}: invalid ##sequence-region directive")
                sequences.setdefault(region[1], {})
                continue
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"{path}:{number}: expected 9 tab-separated fields")
            chrom, _, kind, first, last, _, strand, _, text = fields
            sequences.setdefault(chrom, {})
            if kind not in ("CDS", "mRNA", "transcript"):
                continue
            attrs = dict(item.split("=", 1) for item in text.split(";") if "=" in item)
            if kind != "CDS":
                tid, gene = attrs.get("ID"), attrs.get("Parent")
                if not tid:
                    continue
                key = chrom, tid
                if strand in ("+", "-") and strands.setdefault(key, strand) != strand:
                    raise ValueError(f"{path}:{number}: conflicting strands for {chrom}/{tid}")
                if gene and parents.setdefault(key, gene) != gene:
                    raise ValueError(f"{path}:{number}: conflicting parents for {chrom}/{tid}")
                continue

            # CDS-only exports sometimes use the multipart CDS ID as the chain ID.
            tids = attrs.get("Parent") or attrs.get("ID", "")
            if strand not in ("+", "-") or not all(tids.split(",")):
                raise ValueError(f"{path}:{number}: CDS requires strand +/- and Parent or ID")
            try:
                a, b = int(first) - 1, int(last)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid CDS coordinates") from exc
            if not 0 <= a < b:
                raise ValueError(f"{path}:{number}: invalid CDS coordinates {first}-{last}")
            for tid in tids.split(","):
                key = chrom, tid
                if strands.setdefault(key, strand) != strand:
                    raise ValueError(f"{path}:{number}: mixed CDS strands for {chrom}/{tid}")
                pieces[key].add((a, b))

    for (chrom, tid), intervals in pieces.items():
        ordered = tuple(sorted(intervals))
        if any(b > c for (_, b), (c, _) in zip(ordered, ordered[1:])):
            raise ValueError(f"{path}: overlapping CDS pieces in {chrom}/{tid}")
        gene = parents.get((chrom, tid), tid)
        sequences[chrom].setdefault(gene, set()).add((strands[chrom, tid], ordered))
    return sequences


def longest(group: set[Chain]) -> Chain:
    return min(group, key=lambda chain: (-sum(b - a for a, b in chain[1]), chain))


def counts(tp, predicted, reference) -> Counts:
    return tp, predicted - tp, reference - tp


def scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1


def match(edges, scale=1):
    """Maximize matched units, then minimize the change in reference exon count.

    Edges map (prediction, reference) to (hits, change from default exon count).
    Only candidates with shared features need edges. A private dummy column lets
    any prediction go unmatched. The +1 shift avoids zero entries in sparse data.
    """
    # Most transcripts have no competing candidates. Match isolated pairs
    # directly and keep only the ambiguous subgraph in the assignment matrix.
    pred_degree = Counter(i for i, _ in edges)
    ref_degree = Counter(j for _, j in edges)
    pred_ids, ref_ids = {}, {}
    rows, cols, weights = [], [], []
    hits = delta = 0
    for (i, j), (shared, change) in edges.items():
        if pred_degree[i] == ref_degree[j] == 1:
            hits += shared
            delta += change
        else:
            rows.append(pred_ids.setdefault(i, len(pred_ids)))
            cols.append(ref_ids.setdefault(j, len(ref_ids)))
            weights.append(1 + shared * scale - change)
    if not rows:
        return hits, delta
    n_pred, n_ref = len(pred_ids), len(ref_ids)
    rows.extend(range(n_pred))
    cols.extend(range(n_ref, n_ref + n_pred))
    weights.extend([1] * n_pred)
    matrix = csr_matrix((weights, (rows, cols)), shape=(n_pred, n_ref + n_pred))
    left, right = min_weight_full_bipartite_matching(matrix, maximize=True)
    pred_keys, ref_keys = list(pred_ids), list(ref_ids)
    for i, j in zip(left, right, strict=True):
        if j < n_ref:
            shared, change = edges[pred_keys[i], ref_keys[j]]
            hits += shared
            delta += change
    return hits, delta


def transcript_counts(groups, predicted):
    """Each reference group is one target. Only 'any' groups can contain multiple chains."""
    index = defaultdict(list)
    exact_index = defaultdict(list)
    targets = []
    ref_exons = scale = 0
    for j, group in enumerate(groups):
        default_size = len(longest(group)[1])
        ref_exons += default_size
        # A single additional shared exon outweighs any possible change in total size.
        scale += max(len(c[1]) for c in group)
        for chain in group:
            strand, intervals = chain
            exact_index[chain].append(j)
            isoform = len(targets)
            targets.append((j, len(intervals) - default_size))
            for a, b in intervals:
                index[strand, a, b].append(isoform)

    exact = {}
    exon_matches = {}
    pred_exons = 0
    for i, chain in enumerate(predicted):
        strand, intervals = chain
        pred_exons += len(intervals)
        for j in exact_index.get(chain, ()):
            exact[i, j] = (1, 0)
        # Count shared pieces within the same isoform before choosing the best
        # candidate for a gene. Never pool exons from different isoforms.
        shared = Counter()
        for a, b in intervals:
            shared.update(index.get((strand, a, b), ()))
        for isoform, hits in shared.items():
            j, delta = targets[isoform]
            old_hits, old_delta = exon_matches.get((i, j), (0, 0))
            if (hits, -delta) > (old_hits, -old_delta):
                exon_matches[i, j] = (hits, delta)
    n, m = len(predicted), len(groups)
    exact_tp, _ = match(exact)
    exon_tp, delta = match(exon_matches, scale + 1)
    return counts(exact_tp, n, m), counts(exon_tp, pred_exons, ref_exons + delta)


def union(intervals):
    """Merge strand-specific intervals without allocating an array per base."""
    merged = []
    for strand, a, b in sorted(intervals):
        if merged and strand == merged[-1][0] and a <= merged[-1][2]:
            _, start, end = merged[-1]
            merged[-1] = strand, start, max(end, b)
        else:
            merged.append((strand, a, b))
    return merged


def base_counts(pred, ref):
    p, r = union(pred), union(ref)
    i = j = tp = 0
    while i < len(p) and j < len(r):
        s, a, b = p[i]
        t, x, y = r[j]
        if s == t:
            tp += max(0, min(b, y) - max(a, x))
        if (s, b) <= (t, y):
            i += 1
        else:
            j += 1
    return counts(tp, sum(b - a for _, a, b in p), sum(b - a for _, a, b in r))


def features(chains):
    exons, introns, spans = set(), set(), set()
    for strand, ivs in chains:
        exons.update((strand, a, b) for a, b in ivs)
        introns.update((strand, b, c) for (_, b), (c, _) in zip(ivs, ivs[1:]) if b < c)
        spans.add((strand, ivs[0][0], ivs[-1][1]))
    return exons, introns, spans


def evaluate_sequence(reference: Genes, prediction: Genes, modes=MODES):
    """Score one sequence, returning a separate TP/FP/FN triple per mode and metric."""
    predicted = sorted({c for group in prediction.values() for c in group})
    p_features = features(predicted)
    cached = {}
    result = {}
    for mode in modes:
        if mode == "longest":
            chains = {longest(group) for group in reference.values()}
        else:
            chains = {c for group in reference.values() for c in group}
        if mode == "any":
            groups = [reference[k] for k in sorted(reference)]
        else:
            groups = [{c} for c in sorted(chains)]
        exact, paired_exons = transcript_counts(groups, predicted)
        key = "longest" if mode == "longest" else "all"
        if key not in cached:
            r_features = features(chains)
            pe, re = p_features[0], r_features[0]
            cached[key] = (
                counts(len(pe & re), len(pe), len(re)),
                *(base_counts(p, r) for p, r in zip(p_features, r_features, strict=True)),
            )
        result[mode] = dict(zip(METRICS, (exact, paired_exons, *cached[key]), strict=True))
    return result


def parse_prediction(item):
    label, sep, filename = item.partition("=")
    if not sep:
        filename = item
        label = Path(item.removesuffix(".gz")).stem
    if not filename or not label.strip() or any(c in label for c in "\t\n\r"):
        raise ValueError(f"Invalid prediction argument {item!r}. Use [label=]file.gff3")
    return label, Path(filename)


def check_sequences(ref, pred, label):
    if not any(pred.values()):
        print(
            f"Warning: {label} contains no CDS. All reference features count as FN.",
            file=sys.stderr,
        )
    if pred and ref.keys().isdisjoint(pred):
        raise ValueError(f"{label}: no sequence IDs in common with the reference")
    if any(pred.values()) and not any(ref.get(c) and g for c, g in pred.items()):
        print(
            f"Warning: {label} and the reference have no CDS on the same sequence.", file=sys.stderr
        )
    for desc, missing in (
        ("reference-only", ref.keys() - pred.keys()),
        ("prediction-only", pred.keys() - ref.keys()),
    ):
        if missing:
            example = ", ".join(sorted(missing)[:3])
            print(
                f"Warning: {label} has {len(missing)} {desc} sequences ({example}). "
                "They are included in the totals.",
                file=sys.stderr,
            )


@contextmanager
def atomic_output(path: Path):
    """Keep previous results intact when a prediction file fails validation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, suffix=".part", delete=False
    )
    tmp = Path(handle.name)
    try:
        with handle:
            yield handle
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def evaluate_files(reference_path, predictions, directory, modes=MODES):
    summary = directory / "summary.tsv"
    per_sequence = directory / "per_sequence.tsv"
    inputs = {p.resolve() for p in [reference_path, *predictions.values()]}
    if any(p.resolve() in inputs for p in (summary, per_sequence)):
        raise ValueError("An output file would overwrite an input GFF")
    reference = read_gff(reference_path)
    if not any(reference.values()):
        raise ValueError(f"{reference_path}: reference contains no CDS features")
    fields = ["mode", "metric", "tp", "fp", "fn", "precision", "recall", "f1"]
    with atomic_output(summary) as whole, atomic_output(per_sequence) as detail:
        aggregate = csv.writer(whole, delimiter="\t", lineterminator="\n")
        individual = csv.writer(detail, delimiter="\t", lineterminator="\n")
        aggregate.writerow(["model", *fields])
        individual.writerow(["model", "seqid", *fields])
        for label, path in predictions.items():
            pred = read_gff(path)
            check_sequences(reference, pred, label)
            totals = defaultdict(lambda: [0, 0, 0])
            for chrom in sorted(reference.keys() | pred.keys()):
                metrics = evaluate_sequence(reference.get(chrom, {}), pred.get(chrom, {}), modes)
                for mode, values in metrics.items():
                    for metric, triple in values.items():
                        individual.writerow([label, chrom, mode, metric, *triple, *scores(*triple)])
                        for i, value in enumerate(triple):
                            totals[mode, metric][i] += value
            del pred
            for mode in modes:
                print(f"\n{label}  [{mode}]")
                print(f"{'Metric':<22} {'Precision':>10} {'Recall':>10} {'F1':>10}")
                for metric, title in METRICS.items():
                    triple = totals[mode, metric]
                    values = scores(*triple)
                    aggregate.writerow([label, mode, metric, *triple, *values])
                    print(f"{title:<22} " + " ".join(f"{x:>10.2%}" for x in values))
    print(f"\n{summary}\n{per_sequence}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate GFF3 coding annotations by sequence and strand (plain or gzip).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Reference modes (--eval-mode)
  longest  Select the transcript with the longest total CDS per gene.
  all      Score every distinct reference CDS chain.
  any      Allow one match per gene to any of its isoforms for Transcript
           and Transcript-aware Exon. The other four metrics use all isoforms.

If one gene has two distinct isoforms and the only prediction matches the
shorter one, Transcript F1 is 0% (longest), 66.7% (all) and 100% (any).

Sequences present on just one side still contribute to FP or FN.""",
    )
    parser.add_argument("--reference-gff3", type=Path, required=True, help="Reference GFF3")
    parser.add_argument(
        "--predicted",
        nargs="+",
        action="extend",
        required=True,
        metavar="[LABEL=]FILE",
        help="One or more prediction GFF3 files",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Write summary.tsv and per_sequence.tsv"
    )
    parser.add_argument(
        "--eval-mode",
        choices=MODES,
        nargs="+",
        default=MODES,
        help="Reference isoforms to score (default: run all three modes separately)",
    )
    args = parser.parse_args(argv)
    predictions = {}
    try:
        for item in args.predicted:
            label, path = parse_prediction(item)
            if label in predictions:
                raise ValueError(f"Duplicate model label {label!r}. Use distinct LABEL=FILE names")
            predictions[label] = path
        evaluate_files(
            args.reference_gff3, predictions, args.output_dir, tuple(dict.fromkeys(args.eval_mode))
        )
    except (OSError, EOFError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
