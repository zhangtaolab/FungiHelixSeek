"""Phase-aware splice graph for FungiHelixSeek-Anno.

Nodes represent translation starts, donors, acceptors and stops. Each node
stores a score per reading frame. Three scoring profiles share these nodes
and vote on complete CDS chains before weighted interval scheduling.

The graph uses strand-oriented half-open intervals. Only the output adapter
changes them into the shared decoder's 0-based inclusive genomic coordinates.
"""

# Adapted from PlantHelixSeek's splice graph.
# Copyright (c) 2025 Zhangtaolab. MIT License (see LICENSE.splice_graph).

from bisect import bisect_right
from collections import Counter
import math
import re
from typing import NamedTuple

import numpy as np
from numba import njit

MIN_CDS = 150
MAX_N_RUN = 3
MIN_SIGNAL = 0.00015
MIN_INTRON = 25
MAX_EXON = 100_000
MAX_WEAK_INTRON = 500
MAX_INTRON_N = 100
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_STOPS = {"TAA", "TAG", "TGA"}

A, C, G, T = 65, 67, 71, 84
STOP, DONOR, START, ACCEPT = range(4)
# Each row holds one event. The prefix sums from COD through PH2 make
# coding, intron and frame evidence constant-time for any candidate edge.
POS, KIND, BND, NEAR, SITE, LEFT, RIGHT, PREV = range(8)
COD, INT, PH0, PH1, PH2, OLD0, OLD1, OLD2, GAP, AMB = range(8, 18)
SIZE = 18
NEG = -1e30


class _Profile(NamedTuple):
    coding: float = 0.001
    phase: float = 0.001
    intron: float = 0.001
    cds_bias: float = -0.3
    mix: float = 0.25
    terminal: float = 1.0
    intron_prior: float = 0.35
    exon_prior: float = 0.15
    gene_cost: float = 3.0
    gc_cost: float = 1.0
    max_intron: int = 3000


# The insertion order breaks ties between candidates with the same span.
PROFILES = {
    "boundary": _Profile(),
    "tight": _Profile(
        coding=0.006,
        phase=0.006,
        intron=0.009,
        mix=0.55,
        terminal=1.5,
        intron_prior=1.2,
        gene_cost=5.0,
        max_intron=900,
    ),
    "splice": _Profile(
        coding=0.003,
        intron=0.0,
        cds_bias=-1.0,
        mix=0.9,
        terminal=1.2,
        intron_prior=0.8,
        exon_prior=0.0,
        gene_cost=7.0,
        gc_cost=6.0,
    ),
}


@njit(cache=True, inline="always")
def _odds(p, q):
    return min(7.0, max(-9.0, math.log((p + 0.00004) / (q + 0.00004))))


@njit(cache=True, inline="always")
def _logit(p):
    return _odds(p, max(0.0, 1.0 - p))


@njit(cache=True, inline="always")
def _is_stop(q, r, s):
    return q == T and ((r == A and (s == A or s == G)) or (r == G and s == A))


@njit(cache=True, nogil=True)
def _events(s, p, ph):
    """Accumulate interval features only at candidate boundaries. Include the
    last complete stop in each absolute frame and the last long N run."""
    n = len(s)
    out = np.empty((n // 20 + 256, SIZE), np.float64)
    count = 0
    prefix = np.zeros(5, np.float64)
    stops = np.full(3, -1, np.int64)
    prev = np.full(4, -1, np.int64)
    gap = -1
    n_ambiguous = 0
    run = 0
    for i in range(n + 1):
        if count + 4 > len(out):
            temp = np.empty((len(out) * 2, SIZE), np.float64)
            temp[:count] = out[:count]
            out = temp
        l1 = s[i - 1] if i >= 1 else 0
        l2 = s[i - 2] if i >= 2 else 0
        r0 = s[i] if i < n else 0
        r1 = s[i + 1] if i + 1 < n else 0
        has_stop = i >= 3 and _is_stop(s[i - 3], l2, l1)
        for kind in range(4):
            site = 0
            if kind == STOP:
                if not has_stop:
                    continue
                # All stops constrain the exon, even if unlikely as a CDS end.
                old = stops[i % 3]
                stops[i % 3] = i - 3
                if p[i - 1, 3] < MIN_SIGNAL:
                    continue
                bnd = p[i - 1, 3]
                near = 0.0
            elif kind == DONOR:
                if i < 2 or i + 1 >= n:
                    continue
                if r0 == G and r1 == T:
                    site = 0
                elif r0 == G and r1 == C:
                    site = 1
                elif r0 == A and r1 == T:
                    site = 2
                else:
                    continue
                bnd = p[i - 1, 3]
                near = p[i, 5]
                if max(bnd, near) < MIN_SIGNAL:
                    continue
            elif kind == START:
                if i + 2 >= n or r0 != A or r1 != T or s[i + 2] != G:
                    continue
                bnd = p[i, 1]
                if bnd < MIN_SIGNAL:
                    continue
                near = 0.0
            else:
                if i < 2 or i + 1 >= n or l2 != A:
                    continue
                if l1 == G:
                    site = 0
                elif l1 == C:
                    site = 1
                else:
                    continue
                bnd = p[i, 1]
                near = p[i - 1, 7]
                if max(bnd, near) < MIN_SIGNAL:
                    continue
            row = out[count]
            row[POS] = i
            row[KIND] = kind
            row[BND] = _logit(bnd)
            row[NEAR] = _logit(near)
            row[SITE] = site
            # A split stop can be T|AA, T|AG, T|GA, TA|A, TA|G or TG|A.
            row[LEFT] = (
                (1 if l1 == T else 0)
                | (2 if l2 == T and l1 == A else 0)
                | (4 if l2 == T and l1 == G else 0)
            )
            row[RIGHT] = (
                (1 if _is_stop(T, r0, r1) else 0)
                | (2 if r0 == A or r0 == G else 0)
                | (4 if r0 == A else 0)
            )
            row[PREV] = prev[kind]
            prev[kind] = count
            for f in range(5):
                row[COD + f] = prefix[f]
            for f in range(3):
                row[OLD0 + f] = stops[f]
            if kind == STOP:
                row[OLD0 + i % 3] = old
            row[GAP] = gap
            row[AMB] = n_ambiguous
            count += 1
        if i == n:
            break
        if r0 != A and r0 != T and r0 != C and r0 != G:
            n_ambiguous += 1
            run += 1
            # Treat short unresolved runs as unknown bases, never as bases
            # that can define a start, a stop, or a splice dinucleotide.
            if run > MAX_N_RUN:
                gap = i
        else:
            run = 0
        pc = p[i, 1] + p[i, 2] + p[i, 3] + p[i, 4]
        pi = p[i, 5] + p[i, 6] + p[i, 7] + p[i, 8]
        prefix[0] += _logit(pc)
        prefix[1] += _logit(pi)
        mean = (ph[i, 1] + ph[i, 2] + ph[i, 3]) / 3
        for f in range(3):
            prefix[2 + f] += max(-4.0, math.log((ph[i, 1 + (i - f) % 3] + 0.001) / (mean + 0.001)))
    return out[:count]


@njit(cache=True, nogil=True)
def _best(ev, li, le, w):
    """Best non-overlapping path. Back-pointers at starts also record the best
    previously closed path, so multiple complete genes compete with a fusion."""
    m = len(ev)
    scores = np.full((m, 3), NEG)
    back = np.full((m, 3), -1, np.int32)
    global_score = 0.0
    closed = -1
    donor = -1
    opening = -1
    links = np.full(m, -1, np.int32)
    for i in range(m):
        b = int(ev[i, POS])
        t = int(ev[i, KIND])
        terminal = w.terminal * ev[i, BND]
        splice = (1 - w.mix) * ev[i, BND] + w.mix * ev[i, NEAR]
        if t == START:
            scores[i, 0] = global_score + terminal - w.gene_cost
            back[i, 0] = closed
            links[i] = opening
            opening = i
        elif t == ACCEPT:
            j = donor
            while j >= 0:
                a = int(ev[j, POS])
                d = b - a
                if d > w.max_intron:
                    break
                if a <= ev[i, GAP]:
                    # Only allow an ambiguous run inside a well-supported
                    # intron. Short masked runs are handled during event extraction.
                    if ev[i, AMB] - ev[j, AMB] > MAX_INTRON_N:
                        break
                    if min(ev[i, BND], ev[i, NEAR], ev[j, BND], ev[j, NEAR]) < 0.0:
                        j = int(ev[j, PREV])
                        continue
                site = ev[j, SITE]
                # GC-AG and AT-AC/AG are possible but less frequent.
                if (
                    d >= MIN_INTRON
                    and (ev[i, SITE] == 0 or site == 2)
                    and (
                        d <= MAX_WEAK_INTRON
                        or (
                            max(ev[j, BND], ev[j, NEAR]) >= -2
                            and max(ev[i, BND], ev[i, NEAR]) >= -2
                        )
                    )
                ):
                    e = ev[i, INT] - ev[j, INT] - 0.5 * d
                    val = (
                        splice
                        + w.intron * min(1000.0, max(-2800.0, e))
                        + w.intron_prior * li[min(d, len(li) - 1)]
                    )
                    pair = int(ev[j, LEFT]) & int(ev[i, RIGHT])
                    for k in range(3):
                        if k == 1 and (pair & 1) or k == 2 and (pair & 6):
                            continue
                        sc = scores[j, k] + val
                        if sc > scores[i, k]:
                            back[i, k] = j
                            scores[i, k] = sc
                j = int(ev[j, PREV])
            if back[i, 0] >= 0 or back[i, 1] >= 0 or back[i, 2] >= 0:
                links[i] = opening
                opening = i
        else:
            stop = t == STOP
            extra = (
                terminal
                if stop
                else splice - (w.gc_cost if ev[i, SITE] == 1 else 6.0 if ev[i, SITE] == 2 else 0.0)
            )
            lo = max(ev[i, GAP], min(ev[i, OLD0], ev[i, OLD1], ev[i, OLD2]))
            j = opening
            while j >= 0:
                a = int(ev[j, POS])
                if a <= lo or b - a > MAX_EXON:
                    break
                d = b - a
                initial = ev[j, KIND] == START
                if d >= (3 if initial or stop else 2):
                    val = extra + w.coding * (ev[i, COD] - ev[j, COD] + w.cds_bias * d)
                    if not stop and not initial:
                        val += w.exon_prior * le[min(d, len(le) - 1)]
                    for k in range(1 if initial else 3):
                        if scores[j, k] < NEG / 2:
                            continue
                        h = (d + k) % 3
                        if stop and h != 0:
                            continue
                        f = (a - k) % 3
                        if a <= ev[i, OLD0 + f]:
                            continue
                        score = scores[j, k] + val + w.phase * (ev[i, PH0 + f] - ev[j, PH0 + f])
                        if score > scores[i, h]:
                            scores[i, h] = score
                            back[i, h] = j
                j = links[j]
            if stop:
                if scores[i, 0] > global_score:
                    global_score = scores[i, 0]
                    closed = i
            else:
                donor = i
    return closed, back


def _paths(ev, params, priors):
    """Trace complete paths on one strand, ordered from 5′ to 3′."""
    closed, back = _best(ev, *priors, params)
    ret = []
    while closed >= 0:
        i, k = closed, 0
        segs = []
        while True:
            j = back[i, k]
            if j < 0:
                raise RuntimeError("Broken exon predecessor")
            a, b = int(ev[j, POS]), int(ev[i, POS])
            segs.append((a, b))
            k = (k - (b - a)) % 3
            i = back[j, k]
            if ev[j, KIND] == START:
                break
        ret.append(tuple(reversed(segs)))
        closed = i
    return ret[::-1]


def _schedule(votes):
    """Choose a maximum-weight set of non-overlapping CDS spans on one strand."""
    chains = sorted(votes, key=lambda c: (c[-1][1], c[0][0]))
    scores = [0.0]
    ends = []
    back = []
    for chain in chains:
        length = sum(b - a for a, b in chain)
        weight = length * math.sqrt(votes[chain]) / 600.0
        j = bisect_right(ends, chain[0][0])
        take = scores[j] + weight
        back.append(j if take > scores[-1] else -1)
        scores.append(max(take, scores[-1]))
        ends.append(chain[-1][1])

    selected = []
    i = len(chains)
    while i:
        if back[i - 1] < 0:
            i -= 1
        else:
            selected.append(chains[i - 1])
            i = back[i - 1]
    return selected[::-1]


def _utr_length(prob, seq):
    """Optional contiguous terminal extension only, with no inferred UTR introns."""
    if len(prob) == 0:
        return 0
    end = seq.find("N")
    if end >= 0:
        prob = prob[:end]
    if len(prob) == 0:
        return 0
    p = prob.sum(axis=1)
    if p[:10].mean() < 0.45:
        return 0
    odds = np.log((p + 0.01) / (np.maximum(1.0 - p, 0.0) + 0.01))
    evidence = np.cumsum(odds) + np.log(0.05 + prob[:, 2])
    n = int(evidence.argmax()) + 1
    return n if n >= 5 and evidence[n - 1] > 5 and p[:n].mean() >= 0.6 else 0


def _as_gene(seq, strand, p, chain, support, lower, upper):
    """Validate the spliced reading frame and map all intervals exactly once."""
    coding = "".join(seq[a:b] for a, b in chain)
    if (
        len(coding) % 3
        or coding[:3] != "ATG"
        or coding[-3:] not in _STOPS
        or any(coding[i : i + 3] in _STOPS for i in range(3, len(coding) - 3, 3))
    ):
        raise RuntimeError(f"Invalid {strand} splice graph path: {chain}")

    n = len(seq)

    def genomic(a, b):
        return (a, b - 1) if strand == "+" else (n - b, n - a - 1)

    # Score up to 1500 bp from each end, then clip at the neighbor midpoint.
    # Reverse B/I/L/U into L/I/B/U when scanning a 5' UTR towards the left.
    a, b = chain[0][0], chain[-1][1]
    left, right = max(0, a - 1500), min(n, b + 1500)
    five = _utr_length(p[left:a, 9:13][::-1, [2, 1, 0, 3]], seq[left:a][::-1])
    three = _utr_length(p[b:right, 13:17], seq[b:right])
    lo, hi = max(lower, a - five), min(upper, b + three)
    start, end = genomic(lo, hi)
    cds = sorted(genomic(x, y) for x, y in chain)
    return {
        "start": start,
        "end": end,
        "strand": strand,
        "cds": cds,
        "introns": [(x + 1, y - 1) for (_, x), (y, _) in zip(cds, cds[1:])],
        "u5": genomic(lo, a) if lo < a else None,
        "u3": genomic(b, hi) if b < hi else None,
        "path_support": support,
        "cds_N_count": coding.count("N"),
    }


def _signals(name, array, n, width):
    p = np.ascontiguousarray(array, dtype=np.float32)
    if p.shape != (n, width):
        raise ValueError(f"{name}: expected shape {(n, width)}, got {p.shape}")
    # Sum tolerance accommodates the float16 probability cache. A NaN
    # anywhere propagates to min/max and fails the bounds check.
    if p.size and not (
        p.min() >= 0.0
        and p.max() <= 1.001
        and np.allclose(p.sum(axis=1), 1.0, rtol=0.002, atol=0.0001)
    ):
        raise ValueError(f"{name}: expected finite probabilities summing to one")
    return p


def _strand(seq, strand, p17, phase, priors):
    n = len(seq)
    p = _signals(f"{strand} BILOU", p17, n, 17)
    h = (
        np.full((n, 4), 0.25, np.float32)
        if phase is None
        else _signals(f"{strand} phase", phase, n, 4)
    )
    if n < MIN_CDS:
        return []
    ev = _events(np.frombuffer(seq.encode("ascii"), np.uint8), p, h)
    if not np.any(ev[:, KIND] == START) or not np.any(ev[:, KIND] == STOP):
        return []
    votes = Counter()
    for profile in PROFILES.values():
        for chain in _paths(ev, profile, priors):
            if sum(b - a for a, b in chain) >= MIN_CDS:
                votes[chain] += 1
    chains = _schedule(votes)
    genes = []
    lower = 0
    for i, chain in enumerate(chains):
        # The shared midpoint belongs to the right genomic interval. On
        # the reverse strand use ceil to mirror floor in genomic coordinates.
        upper = n
        if i + 1 < len(chains):
            upper = (chain[-1][1] + chains[i + 1][0][0] + int(strand == "-")) // 2
        genes.append(_as_gene(seq, strand, p, chain, votes[chain], lower, upper))
        lower = upper
    return genes


def decode(seq, p17, phase, p17_r=None, phase_r=None, *, priors=None) -> list[dict]:
    """Decode either the forward strand or both strands of a contig.

    Reverse arrays must already follow the reverse-complement sequence.
    Missing phase heads contribute neutral frame evidence. Supply log length
    priors as (intron, exon) or leave them unset to disable length penalties.
    """
    if p17_r is None and phase_r is not None:
        raise ValueError("Reverse phase probabilities require reverse BILOU probabilities")
    if priors is None:
        priors = (np.zeros(1), np.zeros(1))
    else:
        priors = tuple(np.asarray(table, dtype=np.float64) for table in priors)
        if len(priors) != 2 or any(
            t.ndim != 1 or not t.size or not np.isfinite(t).all() for t in priors
        ):
            raise ValueError("Expected nonempty finite intron and exon log length priors")

    seq = re.sub("[^ACGTN]", "N", seq.upper())
    genes = _strand(seq, "+", p17, phase, priors)
    if p17_r is not None:
        reverse = seq.translate(_COMPLEMENT)[::-1]
        genes.extend(_strand(reverse, "-", p17_r, phase_r, priors))
    return sorted(genes, key=lambda g: (g["start"], g["end"], g["strand"]))
