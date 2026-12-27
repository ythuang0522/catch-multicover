"""Select center sequences of homologous groups before probe design.

Homologous targets (for example one housekeeping gene across many species)
need not each be tiled with probes. A probe can capture sequences that differ
from it by a limited number of mismatches, so it is enough to design probes on
a few representative sequences: each member of a group is represented by a
center whose alignment to the member has at most R*W mismatches in every
W-nt window (W is normally the probe length).

Distances are computed from pairwise global alignments with free end gaps.
Two values are kept for each ordered pair (c, b), both in the coordinates of
c, the candidate center:

  - window mismatches: the largest number of mismatches in any W consecutive
    bases of c over the region where c and b overlap. A mismatch is a
    substitution, a base of c deleted in b and (when count_indels is set) a
    base inserted in b, counted at the preceding base of c. This decides
    whether b lies in the ball of c.
  - divergence: all mismatches over the overlapping alignment columns,
    divided by the number of those columns. Sums of divergence choose the
    medoid.

Two strategies choose centers until every member is represented:

  - 'medoid' (default): take the medoid of the members not yet represented
    (smallest weighted sum of divergence to them), assign every unrepresented
    member in its ball, and repeat.
  - 'greedy': take the member whose ball holds the most unrepresented
    members (by weight), breaking ties by the smallest sum of divergence, and
    repeat (greedy set cover over balls).

Identical sequences are merged first and carry their count as a weight.
"""

from collections import OrderedDict
import logging
import multiprocessing

import numpy as np
from Bio import Align

logger = logging.getLogger(__name__)

__author__ = 'Asia Pathogenomics'


def _make_aligner():
    a = Align.PairwiseAligner()
    a.mode = 'global'
    a.match_score = 2
    a.mismatch_score = -3
    a.open_gap_score = -5
    a.extend_gap_score = -2
    # Free end gaps: members of different lengths are not penalized for
    # their overhangs, which do not count as mismatches either
    # (end_gap_score covers both sequences; the per-sequence names were
    # renamed in Biopython 1.86)
    a.end_gap_score = 0
    return a


_ALIGNER = None


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        _ALIGNER = _make_aligner()
    return _ALIGNER


def mismatch_profile(c_aln, b_aln, count_indels=True):
    """Per-base mismatch counts along c from two gapped, aligned strings.

    Args:
        c_aln: aligned string of the candidate center (with '-')
        b_aln: aligned string of the member (with '-'), same length
        count_indels: if True, a base inserted in b (a gap in c) counts as a
            mismatch at the preceding base of c, and a base of c deleted in b
            counts as a mismatch at that base

    Returns:
        tuple (profile, n_cols) where profile is an int array with one entry
        per base of c in the overlap of c and b, and n_cols is the number of
        alignment columns in the overlap
    """
    n = len(c_aln)
    assert n == len(b_aln)
    # Overlap: from the first column where both have a base to the last
    first = last = None
    for i in range(n):
        if c_aln[i] != '-' and b_aln[i] != '-':
            first = i
            break
    for i in range(n - 1, -1, -1):
        if c_aln[i] != '-' and b_aln[i] != '-':
            last = i
            break
    if first is None:
        return np.zeros(0, dtype=np.int32), 0
    prof = []
    for i in range(first, last + 1):
        ci, bi = c_aln[i], b_aln[i]
        if ci == '-':
            # Insertion in b relative to c
            if count_indels and prof:
                prof[-1] += 1
            continue
        if bi == '-':
            prof.append(1 if count_indels else 0)
        else:
            prof.append(0 if ci.upper() == bi.upper() else 1)
    return np.asarray(prof, dtype=np.int32), last - first + 1


def max_window_mismatches(profile, w):
    """Largest sum of profile over any w consecutive bases.

    If the profile is shorter than w, the sum over the whole profile is
    scaled to w so that short overlaps are judged at the same rate.
    """
    if len(profile) == 0:
        return float('inf')
    if len(profile) < w:
        return float(profile.sum()) * w / len(profile)
    cs = np.concatenate(([0], np.cumsum(profile)))
    return float((cs[w:] - cs[:-w]).max())


def _pair(args):
    i, j, si, sj, w, count_indels = args
    aln = _aligner().align(si, sj)[0]
    ai, aj = aln[0], aln[1]
    pij, ncols = mismatch_profile(ai, aj, count_indels)
    pji, _ = mismatch_profile(aj, ai, count_indels)
    if ncols == 0:
        div = 1.0
    else:
        # Same total for both directions when indels are counted
        div = float(max(pij.sum(), pji.sum())) / ncols
    return (i, j, max_window_mismatches(pij, w),
            max_window_mismatches(pji, w), div)


def pairwise_matrices(seqs, w=120, count_indels=True, processes=None):
    """All-pairs window-mismatch and divergence matrices.

    Args:
        seqs: list of sequences (str)
        w: window length (normally the probe length)
        count_indels: see mismatch_profile()
        processes: number of worker processes (None: all CPUs)

    Returns:
        tuple (W, D) of float arrays: W[i, j] is the largest number of
        mismatches in any w-nt window of seqs[i] against seqs[j]; D is the
        symmetric divergence matrix
    """
    n = len(seqs)
    W = np.zeros((n, n))
    D = np.zeros((n, n))
    jobs = [(i, j, seqs[i], seqs[j], w, count_indels)
            for i in range(n) for j in range(i + 1, n)]
    if not jobs:
        return W, D
    if processes == 1 or len(jobs) < 50:
        results = map(_pair, jobs)
    else:
        pool = multiprocessing.Pool(processes)
        results = pool.imap_unordered(_pair, jobs, chunksize=64)
    for i, j, wij, wji, d in results:
        W[i, j], W[j, i] = wij, wji
        D[i, j] = D[j, i] = d
    if not (processes == 1 or len(jobs) < 50):
        pool.close()
        pool.join()
    return W, D


def choose_centers(W, D, weights, max_mismatches, strategy='medoid'):
    """Choose centers so that every member lies in the ball of a center.

    Args:
        W: window-mismatch matrix (W[c, b] in coordinates of c)
        D: divergence matrix
        weights: weight of each member (e.g., number of identical copies)
        max_mismatches: b is in ball(c) when W[c, b] <= max_mismatches
        strategy: 'medoid' or 'greedy' (see module docstring)

    Returns:
        tuple (centers, assign): list of center indices in the order chosen,
        and assign[b] = index of the center that represents b
    """
    n = len(weights)
    weights = np.asarray(weights, dtype=float)
    ball = W <= max_mismatches
    np.fill_diagonal(ball, True)
    left = np.ones(n, dtype=bool)
    assign = np.full(n, -1)
    centers = []
    while left.any():
        idx = np.where(left)[0]
        # Weighted sum of divergence to the unrepresented members
        sums = D[:, idx] @ weights[idx]
        if strategy == 'medoid':
            cand = idx
            c = cand[np.argmin(sums[cand])]
        elif strategy == 'greedy':
            gain = ball[:, idx] @ weights[idx]
            best = gain.max()
            cand = np.where(gain == best)[0]
            c = cand[np.argmin(sums[cand])]
        else:
            raise ValueError('unknown strategy %r' % strategy)
        members = idx[ball[c, idx]]
        if c not in members:
            members = np.append(members, c)
        assign[members] = c
        left[members] = False
        centers.append(int(c))
    return centers, assign


def select_centers(named_seqs, radius=0.10, window=120, count_indels=True,
                   strategy='medoid', processes=None):
    """Select center sequences of one homologous group.

    Args:
        named_seqs: OrderedDict {name: sequence}
        radius: largest fraction of mismatches allowed in any window
        window: window length in nt (normally the probe length)
        count_indels: see mismatch_profile()
        strategy: 'medoid' or 'greedy'
        processes: number of worker processes

    Returns:
        tuple (centers, rows): centers is an OrderedDict {name: sequence} of
        the chosen centers; rows is a list of dicts, one per input member,
        with keys member, center, divergence, max_window_mismatches
    """
    max_mm = int(np.floor(radius * window + 1e-9))
    # Merge identical sequences
    uniq = OrderedDict()
    for name, s in named_seqs.items():
        key = s.upper()
        uniq.setdefault(key, []).append(name)
    useqs = list(uniq.keys())
    unames = [v[0] for v in uniq.values()]
    weights = [len(v) for v in uniq.values()]
    logger.info("%d sequences, %d distinct; aligning %d pairs",
                len(named_seqs), len(useqs),
                len(useqs) * (len(useqs) - 1) // 2)
    W, D = pairwise_matrices(useqs, window, count_indels, processes)
    centers, assign = choose_centers(W, D, weights, max_mm, strategy)
    out = OrderedDict((unames[c], named_seqs[unames[c]]) for c in centers)
    rows = []
    for u, names in enumerate(uniq.values()):
        c = assign[u]
        for name in names:
            rows.append({
                'member': name,
                'center': unames[c],
                'divergence': 0.0 if c == u else D[c, u],
                'max_window_mismatches': 0.0 if c == u else W[c, u],
            })
    logger.info("%d centers at radius %.3f (<= %d mismatches per %d nt)",
                len(out), radius, max_mm, window)
    return out, rows
