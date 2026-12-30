import logging

import numpy as np

from . import states as ST
from .priors import DEFAULT_PRIORS, load_length_priors

NEG = -1e9
TRANS_LOG = -2.0
BND_BONUS = 1.0
EPS = 1e-8
BND_MIX = 0.2
INT_MIX = 0.4

INTRON_MIN, INTRON_MAX = 40, 2000
EXON_MIN = 20
LEN_PENALTY = -6.0
RESCUE_LOCAL_FLANK = 300
RESCUE_CONTIG_BOUND = 20000

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

logger = logging.getLogger(__name__)

_LEN_TABLE = None


def _length_tables():
    """Empirical log-pdf penalties (peak-normalized) from 60 train species."""
    global _LEN_TABLE
    if _LEN_TABLE is None:
        _LEN_TABLE = load_length_priors() if DEFAULT_PRIORS.exists() else False
    return _LEN_TABLE


def _len_penalty(d, table):
    return float(table[min(d, len(table) - 1)])

_CDS_GROUP = frozenset((ST.S0, ST.S1, ST.S2, *ST.CDS,
                        ST.STOP0, ST.STOP1, ST.STOP2))
_INT_GROUP = frozenset(ST.INT)

# p17 column indices (BILUO label ids)
_O, _B_CDS, _I_CDS, _L_CDS = 0, 1, 2, 3
_B_INT, _I_INT, _L_INT = 5, 6, 7
_UTR5 = slice(9, 13)
_UTR3 = slice(13, 17)

_SINGLE_GENE_STATES = frozenset((ST.S0, ST.S1, ST.S2, *ST.CDS, *ST.INT,
                                 ST.STOP0, ST.STOP1, ST.STOP2))


def _group(s):
    if s in _INT_GROUP:
        return 1
    if s in _CDS_GROUP:
        return 2
    return 0


def _precompute_seq_flags(seq):
    L = len(seq)
    is_A = np.frombuffer(seq.encode(), dtype=np.uint8) == ord("A")
    is_T = np.frombuffer(seq.encode(), dtype=np.uint8) == ord("T")
    is_G = np.frombuffer(seq.encode(), dtype=np.uint8) == ord("G")

    atg = np.zeros(L, dtype=bool)
    stop_start = np.zeros(L, dtype=bool)
    donor_ok = np.zeros(L, dtype=bool)
    acceptor_ok = np.zeros(L, dtype=bool)
    for p in range(L - 2):
        tri = seq[p:p + 3]
        if tri == "ATG":
            atg[p] = True
        if tri in ST.STOP_CODONS:
            stop_start[p] = True
    for p in range(L - 1):
        if seq[p:p + 2] in ST.DONORS:
            donor_ok[p] = True
        if seq[p:p + 2] == ST.ACCEPTOR:
            acceptor_ok[p] = True
    return is_A, is_T, is_G, atg, stop_start, donor_ok, acceptor_ok


def build_emissions(seq, p17, p_phase, p_bnd):
    """Per-state static emissions.

    Interiors use coarse class probabilities (sum of B/I/L/U per structure);
    BILUO boundary evidence enters only at the gene-terminal states S0
    (B-CDS) and STOP2 (L-CDS), blended with the coarse floor by BND_MIX.
    Splice-junction edges use the CDS and intron signals in _edge_emission.
    """
    L = len(seq)
    is_A, is_T, is_G, atg, stop_start, donor_ok, acceptor_ok = \
        _precompute_seq_flags(seq)
    em = np.full((L, ST.N_STATES), NEG, dtype=np.float64)

    p17 = p17.astype(np.float64)
    logp = np.log(p17 + EPS)
    log_phase = np.log(p_phase.astype(np.float64) + EPS)

    em[:, ST.IG] = logp[:, _O]
    em[:, ST.U5] = np.log(p17[:, _UTR5].sum(axis=1) + EPS)
    em[:, ST.U3] = np.log(p17[:, _UTR3].sum(axis=1) + EPS)

    cds_coarse = np.log(p17[:, _B_CDS:_L_CDS + 2].sum(axis=1) + EPS)
    em[:, ST.S0] = np.where(is_A, logp[:, _B_CDS], NEG)
    em[is_T, ST.S1] = cds_coarse[is_T]
    em[is_G, ST.S2] = cds_coarse[is_G]

    for i in range(3):
        cds_em = cds_coarse + log_phase[:, i + 1]
        if i == 0:
            cds_em = cds_em.copy()
            cds_em[stop_start] = NEG
        em[:, ST.CDS[i]] = cds_em

    for i in range(3):
        em[:, ST.INT[i]] = np.log(p17[:, _B_INT:_L_INT + 2].sum(axis=1) + EPS)

    em[stop_start, ST.STOP0] = cds_coarse[stop_start]
    em[:, ST.STOP1] = cds_coarse
    em[:, ST.STOP2] = logp[:, _L_CDS]

    logs = {"B_cds": logp[:, _B_CDS], "L_cds": logp[:, _L_CDS],
            "B_int": logp[:, _B_INT], "L_int": logp[:, _L_INT],
            "phase": log_phase,
            "cds_coarse": cds_coarse,
            "int_coarse": em[:, ST.INT[0]],
            "stop_start": stop_start}
    return em, donor_ok, acceptor_ok, logs


def _edge_emission(src, dst, p, em, logs):
    """Emission for splice-junction edges.

    CDS-side boundary evidence (L-CDS before donor, B-CDS at acceptor) is
    used hard -- it drove the cds_F1 gains. Intron-side evidence (B-INTRON
    at donor, L-INTRON before acceptor) is blended with a coarse floor
    (INT_MIX) -- used hard it cost intron recall (boundary tags occasionally
    sit 1-2bp off the GT-AG site the hard sequence constraint then forbids).
    """
    if dst in _INT_GROUP and src in ST.CDS:
        if p == 0:
            return NEG
        return (logs["L_cds"][p - 1]
                + _mix(logs["B_int"], logs["int_coarse"], p, INT_MIX))
    if dst in ST.CDS and src in _INT_GROUP:
        if p == 0:
            return NEG
        return (logs["B_cds"][p]
                + logs["phase"][p, ST.CDS.index(dst) + 1]
                + _mix(logs["L_int"], logs["int_coarse"], p - 1, INT_MIX))
    return em[p, dst]


def _mix(boundary_log, coarse_log, p, alpha):
    """log(exp(boundary) + alpha * exp(coarse)) at position p."""
    b = boundary_log[p]
    c = coarse_log[p] + np.log(alpha)
    m = max(b, c)
    return m + np.log(np.exp(b - m) + np.exp(c - m))


def viterbi_decode(seq, p17, p_phase, p_bnd, len_prior=True,
                   single_gene=False, internal_stop_guard=False,
                   forbidden_acceptors=None, forbidden_cds=None):
    L = len(seq)
    em, donor_ok, acceptor_ok, logs = build_emissions(seq, p17, p_phase,
                                                      p_bnd)
    stop_start = logs["stop_start"]
    forbidden_acceptors = frozenset(forbidden_acceptors or ())
    forbidden_cds = frozenset(forbidden_cds or ())
    constraints_active = bool(
        internal_stop_guard or forbidden_acceptors or forbidden_cds)
    track_runs = bool(len_prior or constraints_active)
    # A custom pair is local to this decode, including any rescue passes.
    tables = len_prior if isinstance(len_prior, tuple) else len_prior and _length_tables()
    edges = ST.transitions()
    if single_gene:
        edges = [(s, d) for s, d in edges
                 if s in _SINGLE_GENE_STATES and d in _SINGLE_GENE_STATES]
    group_of = np.array([_group(s) for s in range(ST.N_STATES)])

    start_states = [ST.S0] if single_gene else ST.START_STATES
    end_states = [ST.STOP2] if single_gene else ST.END_STATES

    dp = np.full(ST.N_STATES, NEG, dtype=np.float64)
    for s in start_states:
        dp[s] = 0.0
    dp += em[0]
    btr = np.zeros((L, ST.N_STATES), dtype=np.int8)
    log_bnd = np.log(p_bnd.astype(np.float64) + EPS)
    run_start = np.zeros(ST.N_STATES, dtype=np.int64)

    for p in range(1, L):
        best_prev = np.full(ST.N_STATES, NEG, dtype=np.float64)
        best_src = np.zeros(ST.N_STATES, dtype=np.int8)
        for src, dst in edges:
            splice = (src in ST.CDS and dst in _INT_GROUP) or \
                     (src in _INT_GROUP and dst in ST.CDS)
            if src == dst or (src, dst) in ST.STRUCTURAL_EDGES:
                score = dp[src] + em[p, dst]
            elif splice:
                score = dp[src] + TRANS_LOG \
                    + _edge_emission(src, dst, p, em, logs)
            else:
                score = dp[src] + TRANS_LOG + BND_BONUS * log_bnd[p] \
                    + em[p, dst]
            if len_prior and dp[src] > NEG / 2:
                d = p - run_start[src]
                if src in _INT_GROUP and dst not in _INT_GROUP:
                    if tables:
                        score += _len_penalty(d, tables[0])
                    elif d < INTRON_MIN or d > INTRON_MAX:
                        score += LEN_PENALTY
                elif src in _CDS_GROUP and dst in _INT_GROUP:
                    if tables:
                        score += _len_penalty(d, tables[1])
                    elif d < EXON_MIN:
                        score += LEN_PENALTY
            if not _seq_allows(src, dst, p, seq, donor_ok, acceptor_ok):
                continue
            if constraints_active and not _guard_allows(
                src, dst, p, seq, run_start, stop_start, L,
                internal_stop_guard, forbidden_acceptors, forbidden_cds,
            ):
                continue
            if score > best_prev[dst]:
                best_prev[dst] = score
                best_src[dst] = src
        if track_runs:
            run_start = np.where(
                (best_prev > NEG / 2) & (group_of == group_of[best_src]),
                run_start[best_src], p)
        dp = best_prev
        btr[p] = best_src

    end_state = max(end_states, key=lambda s: dp[s])
    path = np.zeros(L, dtype=np.int8)
    path[-1] = end_state
    for p in range(L - 1, 0, -1):
        path[p - 1] = btr[p][path[p]]
    return path, float(dp[end_state])


def _seq_allows(src, dst, p, seq, donor_ok, acceptor_ok):
    if dst in ST.INT and src in ST.CDS:
        return donor_ok[p] if p + 1 < len(seq) else False
    if dst in ST.CDS and src in ST.INT:
        return seq[p - 2:p] == ST.ACCEPTOR if p >= 2 else False
    return True


def _junction_split_stop(src, dst, p, seq, intron_start):
    length = len(seq)
    if src == ST.INT[0] and dst == ST.CDS[1]:
        first = intron_start - 1
        if first < 0 or p < 0 or p + 1 >= length:
            return False
        return seq[first] + seq[p] + seq[p + 1] in ST.STOP_CODONS
    if src == ST.INT[1] and dst == ST.CDS[2]:
        first = intron_start - 2
        second = intron_start - 1
        if first < 0 or second < 0 or p < 0 or p >= length:
            return False
        return seq[first] + seq[second] + seq[p] in ST.STOP_CODONS
    return False


def _guard_allows(src, dst, p, seq, run_start, stop_start, length,
                  internal_stop_guard, forbidden_acceptors, forbidden_cds):
    if dst in (ST.STOP0, ST.STOP1, ST.STOP2):
        return True
    if (p, dst) in forbidden_cds:
        return False
    if src in _INT_GROUP and dst in ST.CDS:
        if p in forbidden_acceptors:
            return False
        if internal_stop_guard:
            if dst == ST.CDS[0] and stop_start[p]:
                return False
            if _junction_split_stop(
                    src, dst, p, seq, int(run_start[src])):
                return False
    return True


def decode_to_genes(path):
    genes = []
    L = len(path)
    p = 0
    while p < L:
        if path[p] in (ST.S0,):
            gene = _parse_gene(path, p)
            if gene:
                genes.append(gene)
                p = gene["end"] + 1
                continue
        p += 1
    return genes


def _parse_gene(path, start):
    L = len(path)
    gene = {"start": start, "cds": [], "introns": [], "u5": None, "u3": None,
            "end": None}
    u5_start = None
    q = start - 1
    while q >= 0 and path[q] == ST.U5:
        u5_start = q
        q -= 1
    if u5_start is not None:
        gene["u5"] = (u5_start, start - 1)

    cur_cds_start = start
    cur_intron_start = None
    p = start
    while p < L:
        s = path[p]
        if s in ST.INT:
            if cur_intron_start is None:
                gene["cds"].append((cur_cds_start, p - 1))
                cur_cds_start = None
                cur_intron_start = p
            p += 1
            continue
        if s in ST.CDS or s in (ST.S0, ST.S1, ST.S2,
                                ST.STOP0, ST.STOP1, ST.STOP2):
            if cur_intron_start is not None:
                gene["introns"].append((cur_intron_start, p - 1))
                cur_intron_start = None
                cur_cds_start = p
            p += 1
            continue
        if cur_intron_start is not None:
            gene["introns"].append((cur_intron_start, p - 1))
            cur_intron_start = None
        if cur_cds_start is not None:
            gene["cds"].append((cur_cds_start, p - 1))
            cur_cds_start = None
        if s == ST.U3:
            u3_start = p
            while p < L and path[p] == ST.U3:
                p += 1
            gene["u3"] = (u3_start, p - 1)
            gene["end"] = p - 1
            return gene
        gene["end"] = p - 1
        return gene
    gene["end"] = L - 1
    return gene if gene["cds"] else None


_CORE_GENE_KEYS = frozenset(
    {"start", "end", "cds", "introns", "u5", "u3"})


def _revcomp(seq):
    return seq.translate(_COMPLEMENT)[::-1]


def _ordered_segments(cds_segments, strand="+"):
    segments = [(int(s), int(e)) for s, e in cds_segments]
    return sorted(segments, key=lambda iv: (iv[0], iv[1]),
                  reverse=(strand == "-"))


def _spliced_view(seq, cds_segments, strand="+"):
    ordered = _ordered_segments(cds_segments, strand=strand)
    length = len(seq)
    parts = []
    meta = []
    cumulative = 0
    for index, (start, end) in enumerate(ordered):
        lo = max(0, start)
        hi = min(length - 1, end)
        raw = seq[lo:hi + 1] if hi >= lo else ""
        if strand == "-":
            raw = _revcomp(raw)
        parts.append(raw)
        meta.append((start, end, len(raw), cumulative, index))
        cumulative += len(raw)
    return "".join(parts), meta, cumulative


def _gene_first_phase(gene):
    value = (gene or {}).get("first_phase", 0)
    return value if value in (0, 1, 2) else 0


def find_internal_stops(seq, cds_segments, strand="+", first_phase=0):
    segments = [(int(s), int(e)) for s, e in cds_segments]
    if not segments:
        return []
    ordered = _ordered_segments(segments, strand=strand)
    length = len(seq)
    parts = []
    meta = []
    cumulative = 0
    for index, (start, end) in enumerate(ordered):
        lo = max(0, start)
        hi = min(length - 1, end)
        raw = seq[lo:hi + 1] if hi >= lo else ""
        if strand == "-":
            raw = _revcomp(raw)
        parts.append(raw)
        meta.append((start, end, len(raw), cumulative, index))
        cumulative += len(raw)
    spliced = "".join(parts)
    offset = first_phase if first_phase in (0, 1, 2) else 0
    coding = spliced[offset:]
    coding_length = len(coding)
    trailing = coding_length % 3
    full_length = coding_length - trailing
    n_codons = full_length // 3
    violations = []
    for codon_index in range(n_codons):
        codon = coding[3 * codon_index:3 * codon_index + 3]
        if codon not in ST.STOP_CODONS:
            continue
        if codon_index == n_codons - 1 and trailing == 0:
            continue
        codon_start = offset + 3 * codon_index
        positions = []
        segment_indices = []
        for base_index in range(3):
            transcript_index = codon_start + base_index
            for start, end, seg_len, seg_cum, seg_idx in meta:
                if seg_cum <= transcript_index < seg_cum + seg_len:
                    local = transcript_index - seg_cum
                    positions.append(
                        (end - local) if strand == "-" else (start + local))
                    segment_indices.append(seg_idx)
                    break
            else:
                positions.append(None)
                segment_indices.append(None)
        valid = [seg for seg in segment_indices if seg is not None]
        spans = len(set(valid)) > 1
        acceptors = []
        if spans:
            for seg_idx in range(min(valid), max(valid)):
                next_start, next_end, _, _, _ = meta[seg_idx + 1]
                acceptors.append(
                    next_end if strand == "-" else next_start)
        violations.append({
            "codon": codon,
            "codon_index": codon_index,
            "codon_spliced_start": codon_start,
            "codon_spliced_end": codon_start + 2,
            "positions": positions,
            "segments": segment_indices,
            "spans_junction": spans,
            "acceptors": acceptors,
            "first_phase": offset,
            "trailing_bases": trailing,
            "coding_length": coding_length,
        })
    return violations


def _spliced_coding(seq, cds_segments, strand="+", first_phase=0):
    spliced, _, _ = _spliced_view(seq, cds_segments, strand=strand)
    offset = first_phase if first_phase in (0, 1, 2) else 0
    coding = spliced[offset:]
    trailing = len(coding) % 3
    full = coding[:len(coding) - trailing] if trailing else coding
    return coding, trailing, full


def _is_complete_orf(seq, cds_segments, strand="+", first_phase=0):
    if not cds_segments:
        return False
    if find_internal_stops(
            seq, cds_segments, strand=strand, first_phase=first_phase):
        return False
    _, trailing, complete = _spliced_coding(
        seq, cds_segments, strand=strand, first_phase=first_phase)
    if trailing != 0 or len(complete) < 6:
        return False
    return complete.startswith("ATG") and complete[-3:] in ST.STOP_CODONS


def _gene_span(gene):
    cds = [(int(s), int(e)) for s, e in gene.get("cds", [])]
    starts = [int(gene["start"])] if gene.get("start") is not None else []
    starts.extend(s for s, _ in cds)
    ends = []
    if gene.get("end") is not None:
        ends.append(int(gene["end"]))
    ends.extend(e for _, e in cds)
    for utr in (gene.get("u5"), gene.get("u3")):
        if utr:
            starts.append(int(utr[0]))
            ends.append(int(utr[1]))
    if not starts or not ends:
        return 0, 0
    return min(starts), max(ends)


def _cds_span(gene):
    cds = [(int(s), int(e)) for s, e in gene.get("cds", [])]
    if not cds:
        return None
    return min(s for s, _ in cds), max(e for _, e in cds)


def _constraints_from_violations(violations):
    acceptors = set()
    cds = set()
    for violation in violations:
        for position in violation.get("positions", []):
            if position is None:
                continue
            for state in ST.CDS:
                cds.add((position, state))
        for acceptor in violation.get("acceptors", []):
            if acceptor is not None:
                acceptors.add(acceptor)
    return frozenset(acceptors), frozenset(cds)


def _inherit_metadata(gene, template):
    if not template:
        return gene
    for key, value in template.items():
        if key in _CORE_GENE_KEYS or key == "first_phase":
            continue
        gene.setdefault(key, value)
    return gene


def _shift_gene(gene, offset, strand=None):
    def shift_interval(interval):
        if interval is None:
            return None
        return (int(interval[0]) + offset, int(interval[1]) + offset)

    cds = [(int(s) + offset, int(e) + offset)
           for s, e in gene.get("cds", [])]
    introns = [(int(s) + offset, int(e) + offset)
               for s, e in gene.get("introns", [])]
    start = gene.get("start")
    if start is None:
        start = min((s for s, _ in cds), default=offset) - offset
    shifted = dict(gene)
    shifted["start"] = int(start) + offset
    end = gene.get("end")
    if end is not None:
        shifted["end"] = int(end) + offset
    else:
        ends = [e for _, e in cds]
        if gene.get("u3"):
            ends.append(int(gene["u3"][1]) + offset)
        shifted["end"] = max(ends) if ends else None
    shifted["cds"] = cds
    shifted["introns"] = introns
    shifted["u5"] = shift_interval(gene.get("u5"))
    shifted["u3"] = shift_interval(gene.get("u3"))
    if strand is not None and "strand" not in shifted:
        shifted["strand"] = strand
    return shifted


def _redecode_region(seq, p17, p_phase, p_bnd, lo, hi, len_prior,
                     forbidden_acceptors, forbidden_cds):
    sub_acceptors = frozenset(
        acceptor - lo for acceptor in forbidden_acceptors
        if lo <= acceptor <= hi)
    sub_cds = frozenset(
        (position - lo, state) for position, state in forbidden_cds
        if lo <= position <= hi)
    path, _ = viterbi_decode(
        seq[lo:hi + 1], p17[lo:hi + 1], p_phase[lo:hi + 1],
        p_bnd[lo:hi + 1], len_prior=len_prior, internal_stop_guard=True,
        forbidden_acceptors=sub_acceptors, forbidden_cds=sub_cds)
    return [
        _shift_gene(gene, lo)
        for gene in decode_to_genes(path)
        if gene.get("cds") and gene.get("end") is not None
    ]


def _intervals_overlap(a_lo, a_hi, b_lo, b_hi):
    return a_lo <= b_hi and b_lo <= a_hi


def _merge_intervals(intervals):
    cleaned = sorted(
        (int(s), int(e)) for s, e in intervals if int(s) <= int(e))
    merged = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1] + 1:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _cds_overlap_length(cds, target_segments):
    total = 0
    for start, end in cds:
        for t_lo, t_hi in target_segments:
            lo = max(int(start), t_lo)
            hi = min(int(end), t_hi)
            if lo <= hi:
                total += hi - lo + 1
    return total


def _select_rescue_candidates(seq, candidates, target_gene, neighbor_spans):
    target_span = _cds_span(target_gene)
    if target_span is None:
        return None
    t_lo, t_hi = target_span
    target_segments = _merge_intervals(target_gene.get("cds", []))
    if not target_segments:
        return None
    records = []
    seen = set()
    for candidate in candidates:
        cds = candidate.get("cds") or []
        if not cds or candidate.get("end") is None:
            continue
        cds_span = _cds_span(candidate)
        if cds_span is None:
            continue
        c_lo, c_hi = cds_span
        # CDS-level overlap with the target, never UTR-only overlap.
        if c_hi < t_lo or c_lo > t_hi:
            continue
        span = _gene_span(candidate)
        if any(_intervals_overlap(span[0], span[1], n_lo, n_hi)
               for n_lo, n_hi in neighbor_spans):
            continue
        if find_internal_stops(
                seq, cds, strand="+",
                first_phase=_gene_first_phase(candidate)):
            continue
        key = tuple((int(s), int(e)) for s, e in sorted(cds))
        if key in seen:
            continue
        seen.add(key)
        records.append((
            c_lo, c_hi,
            _cds_overlap_length(cds, target_segments),
            candidate,
        ))
    records.sort(
        key=lambda item: (
            -item[2], item[0], item[1],
            item[3].get("start", 0), item[3].get("end", 0),
        ))
    selected = []
    for c_lo, c_hi, _overlap, candidate in records:
        span = _gene_span(candidate)
        overlaps_selected = False
        for chosen_lo, chosen_hi, chosen_span, _chosen in selected:
            if _intervals_overlap(
                    c_lo, c_hi, chosen_lo, chosen_hi):
                overlaps_selected = True
                break
            if _intervals_overlap(
                    span[0], span[1], chosen_span[0], chosen_span[1]):
                overlaps_selected = True
                break
        if overlaps_selected:
            continue
        selected.append((c_lo, c_hi, span, candidate))
    if not selected:
        return None
    candidate_lo = min(item[0] for item in selected)
    candidate_hi = max(item[1] for item in selected)
    if candidate_lo > t_lo or candidate_hi < t_hi:
        return None
    result = [item[3] for item in selected]
    result.sort(key=lambda g: (g.get("start", 0), g.get("end", 0)))
    return result


def _try_redecode(seq, target_gene, neighbor_spans, p17, p_phase, p_bnd,
                  lo, hi, len_prior, forbidden_acceptors, forbidden_cds):
    candidates = _redecode_region(
        seq, p17, p_phase, p_bnd, lo, hi, len_prior,
        forbidden_acceptors, forbidden_cds)
    selected = _select_rescue_candidates(
        seq, candidates, target_gene, neighbor_spans)
    if selected is None:
        return None
    for candidate in selected:
        _inherit_metadata(candidate, target_gene)
    return selected


def _bounded_window(center_lo, center_hi, length, bound):
    span = center_hi - center_lo + 1
    if span > bound:
        return None
    if length <= bound:
        return 0, length - 1
    pad = (bound - span) // 2
    lo = max(0, center_lo - pad)
    hi = min(length - 1, center_hi + pad)
    if hi - lo + 1 > bound:
        hi = lo + bound - 1
    return lo, hi


def _slice_cds_segments(meta, start_spliced, end_spliced, strand="+"):
    if start_spliced > end_spliced:
        return []
    intervals = []
    for start, end, seg_len, seg_cum, _seg_idx in meta:
        seg_lo = seg_cum
        seg_hi = seg_cum + seg_len - 1
        a = max(start_spliced, seg_lo)
        b = min(end_spliced, seg_hi)
        if a > b:
            continue
        loc_a = a - seg_lo
        loc_b = b - seg_lo
        if strand == "-":
            g_lo = end - loc_b
            g_hi = end - loc_a
        else:
            g_lo = start + loc_a
            g_hi = start + loc_b
        if g_lo > g_hi:
            g_lo, g_hi = g_hi, g_lo
        intervals.append((int(g_lo), int(g_hi)))
    intervals.sort()
    return intervals


def _build_split_gene(cds, u5=None, u3=None, template=None,
                      first_phase=None):
    ordered = sorted(
        (int(s), int(e)) for s, e in cds if int(s) <= int(e))
    if not ordered:
        return None
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    ordered = merged
    introns = []
    for (s1, e1), (s2, _e2) in zip(ordered, ordered[1:]):
        if e1 + 1 < s2:
            introns.append((e1 + 1, s2 - 1))
    gene = {
        "start": ordered[0][0],
        "end": u3[1] if u3 else ordered[-1][1],
        "cds": ordered,
        "introns": introns,
        "u5": u5,
        "u3": u3,
    }
    if first_phase is not None:
        gene["first_phase"] = first_phase
    _inherit_metadata(gene, template)
    return gene


def _salvage_complete_orfs(seq, cds_segments, strand="+", first_phase=0,
                           template=None, u3=None):
    spliced, meta, _total = _spliced_view(
        seq, cds_segments, strand=strand)
    offset = first_phase if first_phase in (0, 1, 2) else 0
    coding = spliced[offset:]
    orfs = []
    pos = 0
    n = len(coding)
    while pos + 3 <= n:
        if coding[pos:pos + 3] != "ATG":
            pos += 1
            continue
        stop_pos = None
        cursor = pos + 3
        while cursor + 3 <= n:
            if coding[cursor:cursor + 3] in ST.STOP_CODONS:
                stop_pos = cursor
                break
            cursor += 3
        if stop_pos is None:
            pos += 1
            continue
        orf_end = stop_pos + 3
        if orf_end - pos < 6:
            pos += 1
            continue
        spliced_start = offset + pos
        spliced_end = offset + orf_end - 1
        cds = _slice_cds_segments(
            meta, spliced_start, spliced_end, strand=strand)
        gene = _build_split_gene(cds, template=template)
        if gene is not None and _is_complete_orf(
                seq, gene["cds"], strand=strand, first_phase=0):
            orfs.append(gene)
            pos = orf_end
        else:
            pos += 1
    if orfs and u3 is not None:
        orfs[-1]["u3"] = u3
        orfs[-1]["end"] = max(orfs[-1]["end"], int(u3[1]))
    return orfs


def _log_stage3_failure(reason, log_context, chunk, codon=None):
    lo, hi = _gene_span(chunk)
    suffix = (
        " (unrecoverable downstream interval)"
        if reason == "unrecoverable_downstream"
        else ""
    )
    logger.warning(
        "internal_stop_guard event=stage3_failure reason=%s stage=3 "
        "contig=%s interval=%d-%d codon=%s%s",
        reason, log_context or "contig", lo, hi, codon or "NA", suffix,
    )


def _split_gene_at_violation(seq, gene, violations, log_context,
                             strand="+"):
    if isinstance(violations, dict):
        violations = [violations]
    spliced, meta, total = _spliced_view(
        seq, gene.get("cds", []), strand=strand)
    if not spliced:
        return []
    first_phase = _gene_first_phase(gene)
    ordered_violations = sorted(
        violations, key=lambda v: v.get("codon_spliced_start", 0))
    pieces = []
    cursor = 0
    last_end = -1
    for violation in ordered_violations:
        end = violation.get("codon_spliced_end")
        if end is None:
            continue
        end = int(end)
        if end <= last_end or end < cursor:
            continue
        if end >= total:
            end = total - 1
        cds = _slice_cds_segments(meta, cursor, end, strand=strand)
        pieces.append({
            "cds": cds,
            "phase": first_phase if cursor == 0 else 0,
            "downstream": False,
            "codon": violation.get("codon"),
        })
        cursor = end + 1
        last_end = end
    if cursor < total:
        cds = _slice_cds_segments(meta, cursor, total - 1, strand=strand)
        pieces.append({
            "cds": cds,
            "phase": 0,
            "downstream": True,
            "codon": (ordered_violations[-1].get("codon")
                      if ordered_violations else None),
        })
    elif pieces:
        # The last violation codon ends at the exact end of the CDS.  Treat
        # that final piece as downstream so it still follows the complete-ORF
        # validation path rather than being emitted unconditionally.
        pieces[-1]["downstream"] = True
        pieces[-1]["codon"] = (ordered_violations[-1].get("codon")
                               if ordered_violations else None)
    result = []
    for index, piece in enumerate(pieces):
        cds = piece["cds"]
        if not cds:
            continue
        is_downstream = piece["downstream"]
        is_first = index == 0
        u5 = gene.get("u5") if is_first else None
        u3 = gene.get("u3") if is_downstream else None
        phase = piece["phase"]
        chunk = _build_split_gene(
            cds, u5=u5, u3=u3, template=gene,
            first_phase=first_phase if is_first else None)
        if chunk is None:
            continue
        chunk_violations = find_internal_stops(
            seq, chunk["cds"], strand=strand, first_phase=phase)
        if chunk_violations:
            salvaged = _salvage_complete_orfs(
                seq, chunk["cds"], strand=strand, first_phase=phase,
                template=gene, u3=u3)
            if salvaged:
                result.extend(salvaged)
                logger.info(
                    "internal_stop_guard event=stage3_salvage stage=3 "
                    "contig=%s interval=%d-%d recovered=%d",
                    log_context or "contig", *_gene_span(chunk),
                    len(salvaged),
                )
            if is_downstream:
                _log_stage3_failure(
                    "unrecoverable_downstream", log_context, chunk,
                    piece.get("codon"))
            else:
                _log_stage3_failure(
                    "invalid_upstream", log_context, chunk,
                    piece.get("codon"))
            continue
        if _is_complete_orf(
                seq, chunk["cds"], strand=strand, first_phase=phase):
            result.append(chunk)
            continue
        salvaged = _salvage_complete_orfs(
            seq, chunk["cds"], strand=strand, first_phase=phase,
            template=gene, u3=u3)
        if salvaged:
            result.extend(salvaged)
            logger.info(
                "internal_stop_guard event=stage3_salvage stage=3 "
                "contig=%s interval=%d-%d recovered=%d",
                log_context or "contig", *_gene_span(chunk),
                len(salvaged),
            )
            continue
        reason = (
            "unrecoverable_downstream"
            if is_downstream
            else "invalid_upstream"
        )
        _log_stage3_failure(
            reason, log_context, chunk, piece.get("codon"))
    return result


def rescue_internal_stops(seq, genes, p17, p_phase, p_bnd, len_prior=True,
                          log_context=""):
    length = len(seq)
    rescued = []
    for index, gene in enumerate(genes):
        if not gene.get("cds"):
            rescued.append(gene)
            continue
        first_phase = _gene_first_phase(gene)
        violations = find_internal_stops(
            seq, gene["cds"], strand="+", first_phase=first_phase)
        if not violations:
            rescued.append(gene)
            continue
        g_lo, g_hi = _gene_span(gene)
        neighbor_spans = [
            _gene_span(other)
            for j, other in enumerate(genes)
            if j != index and other.get("cds")
        ]
        forbidden_acceptors, forbidden_cds = _constraints_from_violations(
            violations)
        local_lo = max(0, g_lo - RESCUE_LOCAL_FLANK)
        local_hi = min(length - 1, g_hi + RESCUE_LOCAL_FLANK)
        fixed = _try_redecode(
            seq, gene, neighbor_spans, p17, p_phase, p_bnd,
            local_lo, local_hi, len_prior,
            forbidden_acceptors, forbidden_cds)
        if fixed is not None:
            logger.info(
                "internal_stop_guard event=repair_success stage=1 "
                "contig=%s interval=%d-%d replacements=%d",
                log_context or "contig", g_lo, g_hi, len(fixed),
            )
            rescued.extend(fixed)
            continue
        window = _bounded_window(
            g_lo, g_hi, length, RESCUE_CONTIG_BOUND)
        if window is not None:
            bound_lo, bound_hi = window
            fixed = _try_redecode(
                seq, gene, neighbor_spans, p17, p_phase, p_bnd,
                bound_lo, bound_hi, len_prior,
                forbidden_acceptors, forbidden_cds)
            if fixed is not None:
                logger.info(
                    "internal_stop_guard event=repair_success stage=2 "
                    "contig=%s interval=%d-%d replacements=%d",
                    log_context or "contig", g_lo, g_hi, len(fixed),
                )
                rescued.extend(fixed)
                continue
        fixed_parts = _split_gene_at_violation(
            seq, gene, violations, log_context)
        if fixed_parts:
            rescued.extend(fixed_parts)
    rescued.sort(
        key=lambda g: (
            g.get("start", 0),
            g.get("end") if g.get("end") is not None else 0,
        ))
    return rescued


def rescue_split_genes(seq, genes, p17, p_phase, p_bnd, len_prior=True,
                       max_join=2000, internal_stop_guard=False):
    """Merge adjacent same-strand genes when a single-transcript path
    (CDS..INT..CDS across the intergenic gap) scores higher than the split.

    Targets the dominant v2 failure mode: a whole intron predicted as
    intergenic, which splits one transcript into two genes. The constrained
    re-decode (single_gene=True: only ATG..CDS..INT..CDS..STOP states) can
    only join when a frame-consistent GT..AG junction exists, so false
    merges require the junction evidence to genuinely outweigh the split.
    """
    genes = sorted(genes, key=lambda g: g["start"])
    merged = []
    i = 0
    while i < len(genes):
        g1 = genes[i]
        if i + 1 < len(genes):
            g2 = genes[i + 1]
            lo = g1["cds"][0][0]
            hi = g2["cds"][-1][1]
            gap = g2["cds"][0][0] - g1["cds"][-1][1] - 1
            if INTRON_MIN <= gap <= max_join and hi - lo < 20000:
                sub = seq[lo:hi + 1]
                p17_sub = p17[lo:hi + 1]
                ph_sub = p_phase[lo:hi + 1]
                bnd_sub = p_bnd[lo:hi + 1]
                _, split_score = viterbi_decode(
                    sub, p17_sub, ph_sub, bnd_sub, len_prior=len_prior,
                    internal_stop_guard=internal_stop_guard)
                join_path, join_score = viterbi_decode(
                    sub, p17_sub, ph_sub, bnd_sub, len_prior=len_prior,
                    single_gene=True,
                    internal_stop_guard=internal_stop_guard)
                if join_score > split_score:
                    new = _parse_gene(join_path, 0)
                    if new and len(new["introns"]) >= 1:
                        new["start"] += lo
                        new["end"] += lo
                        new["cds"] = [(s + lo, e + lo) for s, e in new["cds"]]
                        new["introns"] = [(s + lo, e + lo)
                                          for s, e in new["introns"]]
                        new["u5"] = g1.get("u5")
                        new["u3"] = g2.get("u3")
                        new["strand"] = g1.get("strand", "+")
                        merged.append(new)
                        i += 2
                        continue
        merged.append(g1)
        i += 1
    return merged
