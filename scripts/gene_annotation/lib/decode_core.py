#!/usr/bin/env python3
"""Decode cached per-base probabilities into gene models on both strands."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ANNO_DIR = Path(__file__).resolve().parents[1]
if str(_ANNO_DIR) not in sys.path:
    sys.path.insert(0, str(_ANNO_DIR))

from decoder import gff_writer as GW  # noqa: E402
from decoder import viterbi as V  # noqa: E402
from decoder.priors import DEFAULT_PRIORS, load_length_priors  # noqa: E402
from . import predict_core as PC  # noqa: E402

N_LABELS = PC.N_LABELS
N_PHASE = PC.N_PHASE
DECODERS = ("splice-graph", "hmm")


def load_fasta(path) -> dict[str, str]:
    return PC.read_fasta(Path(path))


def _decode_strand(seq, p17, phase, bnd, len_prior, rescue,
                   internal_stop_guard=False, log_context=""):
    path, _ = V.viterbi_decode(
        seq, p17, phase, bnd, len_prior=len_prior,
        internal_stop_guard=internal_stop_guard)
    genes = [g for g in V.decode_to_genes(path) if g.get("cds")]
    if rescue and len(genes) > 1:
        genes = V.rescue_split_genes(
            seq, genes, p17, phase, bnd, len_prior=len_prior,
            internal_stop_guard=internal_stop_guard)
    if internal_stop_guard and rescue:
        genes = V.rescue_internal_stops(
            seq, genes, p17, phase, bnd, len_prior=len_prior,
            log_context=log_context)
    return [g for g in genes if g.get("cds") and g.get("end") is not None]


def _mirror(gene, length):
    def flip(interval):
        start, end = interval
        return (length - 1 - end, length - 1 - start)

    u5 = gene.get("u5")
    u3 = gene.get("u3")
    return {
        "start": length - 1 - gene["end"],
        "end": length - 1 - gene["start"],
        "cds": sorted(flip(iv) for iv in gene["cds"]),
        "introns": sorted(flip(iv) for iv in gene["introns"]),
        "u5": flip(u5) if u5 else None,
        "u3": flip(u3) if u3 else None,
        "strand": "-",
    }


def _gene_score(gene, fwd17, rev17=None):
    length = len(fwd17)
    start = max(0, gene["start"])
    end = min(length - 1, gene["end"])
    if end < start:
        return 0.0
    if gene.get("strand") == "-" and rev17 is not None:
        arr = rev17[length - 1 - end:length - start]
    else:
        arr = fwd17[start:end + 1]
    return float(arr[:, 1:].sum(axis=1).mean())


def _select_non_overlapping(genes, fwd17, rev17=None):
    ranked = sorted(
        genes,
        key=lambda g: _gene_score(g, fwd17, rev17),
        reverse=True,
    )
    kept: list[dict] = []
    for gene in ranked:
        if all(gene["end"] < k["start"] or gene["start"] > k["end"]
               for k in kept):
            kept.append(gene)
    return sorted(kept, key=lambda g: g["start"])


def _hmm_array(arr, length, width, fill):
    """Coerce one cached-style HMM array to float32 without changing values.

    ``None`` becomes the same neutral default the npz loader uses (uniform
    phase, zero boundary), and arrays longer than ``length`` are truncated.
    """
    if arr is None:
        shape = (length,) if width is None else (length, width)
        return np.full(shape, fill, dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)[:length]


def decode_hmm_arrays(name, seq, p17, phase, bnd, p17_r=None, p_phase_r=None,
                      p_bnd_r=None, len_prior=True, rescue=True,
                      phase_floor=0.0, overlap_policy="keep", *,
                      internal_stop_guard: bool | None = None):
    """Decode one contig with the 15-state HMM, returning gene dictionaries.

    Reverse arrays follow the reverse complement. Coordinates are mirrored
    back to genomic order while UTR labels keep their transcriptional meaning.

    ``phase_floor`` is added to every phase probability before decoding. The
    HMM consumes ``log(phase + eps)`` without renormalising, so a positive floor
    raises the absolute phase emission magnitude and biases the path towards
    CDS states.  ``overlap_policy`` is ``"keep"`` (retain both strands' genes
    even when they overlap, the default) or ``"select"`` (greedy non-overlapping
    selection, scoring each gene with its own strand's probabilities).
    Internal-stop prevention is enabled by default. Set ``rescue=False`` to
    disable staged rescue while keeping the guard, or ``internal_stop_guard=False``
    to disable the guard for diagnostics.
    """
    effective_guard = True if internal_stop_guard is None else bool(internal_stop_guard)
    length = len(seq)
    fwd17 = _hmm_array(p17, length, N_LABELS, 0.0)
    fwd_phase = _hmm_array(phase, length, N_PHASE, 1.0 / N_PHASE)
    fwd_bnd = _hmm_array(bnd, length, None, 0.0)
    if phase_floor:
        fwd_phase = fwd_phase + np.float32(phase_floor)

    forward = _decode_strand(
        seq, fwd17, fwd_phase, fwd_bnd, len_prior, rescue,
        internal_stop_guard=effective_guard,
        log_context=f"{name}:+")
    for gene in forward:
        gene["strand"] = "+"

    if p17_r is None:
        if overlap_policy == "keep":
            return sorted(forward, key=lambda g: g["start"])
        return _select_non_overlapping(forward, fwd17)

    rev17 = _hmm_array(p17_r, length, N_LABELS, 0.0)
    rev_phase = _hmm_array(p_phase_r, length, N_PHASE, 1.0 / N_PHASE)
    rev_bnd = _hmm_array(p_bnd_r, length, None, 0.0)
    if phase_floor:
        rev_phase = rev_phase + np.float32(phase_floor)

    rc = PC.reverse_complement(seq)
    reverse = _decode_strand(
        rc, rev17, rev_phase, rev_bnd, len_prior, rescue,
        internal_stop_guard=effective_guard,
        log_context=f"{name}:-")
    reverse = [_mirror(g, length) for g in reverse]

    combined = forward + reverse
    if overlap_policy == "keep":
        return sorted(combined, key=lambda g: g["start"])
    return _select_non_overlapping(combined, fwd17, rev17)


def resolve_decoder(decoder=None, *, phase_floor=None, overlap_policy=None,
                    internal_stop_guard=None, rescue=True):
    """Preserve HMM-only invocations while defaulting new callers to the graph."""
    hmm_options = (phase_floor is not None or overlap_policy is not None
                   or internal_stop_guard is not None or not rescue)
    if decoder is None:
        return "hmm" if hmm_options else "splice-graph"
    name = str(decoder).strip().lower()
    if name not in DECODERS:
        raise ValueError(f"Unsupported decoder {decoder!r}. Choose one of {DECODERS}")
    if name == "splice-graph" and hmm_options:
        raise ValueError(
            "--phase-floor, --overlap-policy, --internal-stop-guard "
            "and rescue=False require --decoder hmm and cannot be used with splice-graph")
    return name


def decode_contig(name, seq, p17, phase=None, bnd=None, p17_r=None, p_phase_r=None,
                  p_bnd_r=None, decoder=None, len_prior=True, rescue=True,
                  phase_floor=None, overlap_policy=None, *,
                  internal_stop_guard: bool | None = None, length_priors=None):
    """Return gene dictionaries with 0-based inclusive genomic coordinates.

    Splice-Graph uses (L, 17) BILOU arrays and optional (L, 4) phase arrays.
    Reverse arrays follow the reverse complement. Omit them for forward-only
    decoding. Boundary arrays are accepted for compatibility and used by HMM.
    Both decoders support a custom length-prior NPZ or len_prior=False.

    Select decoder="hmm" for the phase-aware HMM. HMM-specific options also
    select it when decoder is omitted. The HMM array API defaults to a phase
    floor of zero, while the CLI supplies its own default of 0.0625.
    """
    mode = resolve_decoder(
        decoder, phase_floor=phase_floor, overlap_policy=overlap_policy,
        internal_stop_guard=internal_stop_guard, rescue=rescue)
    if mode == "splice-graph":
        from decoder import splice_graph

        path = DEFAULT_PRIORS if length_priors is None else Path(length_priors)
        priors = load_length_priors(path) if len_prior else None
        return splice_graph.decode(seq, p17, phase, p17_r, p_phase_r, priors=priors)

    if length_priors is not None and len_prior:
        len_prior = load_length_priors(Path(length_priors))
    return decode_hmm_arrays(
        name, seq, p17, phase, bnd, p17_r=p17_r, p_phase_r=p_phase_r, p_bnd_r=p_bnd_r,
        len_prior=len_prior, rescue=rescue,
        phase_floor=0.0 if phase_floor is None else phase_floor,
        overlap_policy="keep" if overlap_policy is None else overlap_policy,
        internal_stop_guard=internal_stop_guard,
    )


def decode_cached(name, seq, path, *, decoder=None, length_priors=None, len_prior=True,
                  **hmm_options):
    """Decode a two-strand cache, loading boundary arrays only for the HMM."""
    mode = resolve_decoder(decoder, **hmm_options)
    with np.load(path) as z:
        if mode == "splice-graph":
            for key in ("fwd_probs17", "rev_probs17"):
                if key not in z.files:
                    raise ValueError(f"missing {key} for contig {name}")
        # HMM archives may lack arrays. Preserve their neutral
        # fills, including decoding a missing reverse strand with zero scores.
        reverse = z.get("rev_probs17")
        if reverse is None:
            reverse = np.zeros((len(seq), N_LABELS), dtype=np.float32)
        return decode_contig(
            name, seq, z.get("fwd_probs17"), z.get("fwd_phase"),
            z.get("fwd_bnd") if mode == "hmm" else None,
            p17_r=reverse, p_phase_r=z.get("rev_phase"),
            p_bnd_r=z.get("rev_bnd") if mode == "hmm" else None,
            decoder=mode, length_priors=length_priors, len_prior=len_prior, **hmm_options,
        )


def _decode_one(task, len_prior=True, rescue=True, phase_floor=0.0,
                overlap_policy="keep", *,
                internal_stop_guard: bool | None = None):
    """Decode an HMM cache job supplied as a task tuple."""
    name, seq, _kind, path, _extra = task
    return decode_cached(
        name, seq, path, decoder="hmm", len_prior=len_prior, rescue=rescue,
        phase_floor=phase_floor, overlap_policy=overlap_policy,
        internal_stop_guard=internal_stop_guard,
    )


def gene_to_gff_lines(seqid, gene, gid, source="FungiHelixSeek", strand="+"):
    return GW.gene_to_gff_lines(seqid, gene, gid, source=source, strand=strand)


__all__ = [
    "DECODERS",
    "resolve_decoder",
    "decode_cached",
    "decode_contig",
    "decode_hmm_arrays",
    "gene_to_gff_lines",
    "load_fasta",
    "_decode_one",
]
