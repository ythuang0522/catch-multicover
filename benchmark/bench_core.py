"""Core of the cost-coverage benchmark.

- Exact hit map: a probe hybridizes to a target window when the gapless
  alignment over the full probe length has at most m mismatches (N counts as
  a mismatch). Computed exhaustively by one-hot matrix products, so no hit is
  missed at any m.
- Greedy selection on the hit map, recording the order in which probes are
  chosen, so any prefix is the greedy design at that budget (greedy maximum
  coverage). Demand per base is 1 (set cover) or the required depth t
  (multicover; each probe adds at most 1 to a base).
- Evaluation of an ordered probe list at a series of budgets.
"""

import heapq
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GENES = ['dnaJ', 'groL', 'sodA', 'sodC', 'secA1', 'rpoB', 'ITS']
DEPTH = {'rpoB': 4, 'groL': 2}
L = 120
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate('ACGT'):
    CODE[ord(_b)] = _i
    CODE[ord(_b.lower())] = _i


def read_fasta(path):
    seqs, name, buf = [], None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if name:
                    seqs.append((name, ''.join(buf)))
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.upper())
    if name:
        seqs.append((name, ''.join(buf)))
    return seqs


def write_fasta(path, seqs, prefix='p'):
    with open(path, 'w') as f:
        for i, s in enumerate(seqs):
            f.write('>%s%d\n%s\n' % (prefix, i, s))


class Targets:
    """Target sequences of all genes in one role (design or heldout)."""

    def __init__(self, gene_dir):
        self.gene, self.name, self.species, self.seq = [], [], [], []
        for g in GENES:
            for n, s in read_fasta(os.path.join(gene_dir, g + '.fasta')):
                if len(s) < L:
                    continue
                self.gene.append(g)
                self.name.append(n)
                self.species.append(n.split('|')[0])
                self.seq.append(s)
        self.n = len(self.seq)
        self.length = np.array([len(s) for s in self.seq])
        self.offset = np.concatenate(([0], np.cumsum(self.length)))
        self.depth = np.array([DEPTH.get(g, 1) for g in self.gene])

    def subset(self, idx):
        t = Targets.__new__(Targets)
        for k in ('gene', 'name', 'species', 'seq'):
            setattr(t, k, [getattr(self, k)[i] for i in idx])
        t.n = len(idx)
        t.length = np.array([len(s) for s in t.seq])
        t.offset = np.concatenate(([0], np.cumsum(t.length)))
        t.depth = np.array([DEPTH.get(g, 1) for g in t.gene])
        return t


def onehot(s):
    idx = CODE[np.frombuffer(s.encode(), dtype=np.uint8)]
    m = np.zeros((len(s), 5), dtype=np.float32)
    m[np.arange(len(s)), idx] = 1
    return m[:, :4]


def probe_matrix(probes, both_strands):
    cols = []
    for p in probes:
        cols.append(onehot(p).reshape(-1))
        if both_strands:
            cols.append(onehot(p.translate(COMP)[::-1]).reshape(-1))
    return np.stack(cols, axis=1)


def candidates(targets, stride=30):
    """Windows at the given stride from every target (plus the last window),
    without N, deduplicated. Returns (sequences, gene of each)."""
    seen, seqs, genes = set(), [], []
    for g, s in zip(targets.gene, targets.seq):
        starts = list(range(0, len(s) - L + 1, stride))
        if starts[-1] != len(s) - L:
            starts.append(len(s) - L)
        for a in starts:
            w = s[a:a + L]
            if 'N' in w or w in seen:
                continue
            seen.add(w)
            seqs.append(w)
            genes.append(g)
    return seqs, genes


def hit_map(probes, targets, max_mm, probe_genes=None, both_strands=False,
            chunk=6000):
    """All hits with <= max_mm mismatches.

    Args:
        probes: list of probe sequences (length L)
        targets: Targets
        probe_genes: if given, a probe is tested only against targets of its
            gene (homologous genes do not cross-hybridize at these distances)
        both_strands: also test the reverse complement of each probe

    Returns:
        dict with int arrays 'target', 'start', 'probe', 'mm'
    """
    P = len(probes)
    if probe_genes is not None:
        by_gene = {}
        for i, g in enumerate(probe_genes):
            by_gene.setdefault(g, []).append(i)
    out = {'target': [], 'start': [], 'probe': [], 'mm': []}
    mats = {}
    for t in range(targets.n):
        s = targets.seq[t]
        if probe_genes is not None:
            pidx = np.array(by_gene.get(targets.gene[t], []), dtype=np.int64)
        else:
            pidx = np.arange(P)
        if len(pidx) == 0:
            continue
        win = sliding_window_view(onehot(s), (L, 4)).reshape(-1, 4 * L)
        for c0 in range(0, len(pidx), chunk):
            ids = pidx[c0:c0 + chunk]
            key = (targets.gene[t] if probe_genes is not None else None, c0)
            if key not in mats:
                mats[key] = probe_matrix([probes[i] for i in ids],
                                         both_strands)
            mm = L - (win @ mats[key])
            if both_strands:
                mm = np.minimum(mm[:, 0::2], mm[:, 1::2])
            w, p = np.nonzero(mm <= max_mm + 1e-6)
            out['target'].append(np.full(len(w), t, dtype=np.int32))
            out['start'].append(w.astype(np.int32))
            out['probe'].append(ids[p].astype(np.int32))
            out['mm'].append(np.rint(mm[w, p]).astype(np.int8))
    return {k: (np.concatenate(v) if v else np.zeros(0, dtype=np.int32))
            for k, v in out.items()}


def greedy_order(hits, n_probes, targets, multicover, max_select=None,
                 demand=None, return_demand=False):
    """Greedy selection order on a hit map over the design targets.

    Demand per base: 1 (set cover) or the target's required depth
    (multicover). The gain of a probe is the number of bases in its hit
    windows that still have unmet demand; each probe lowers each such base's
    demand by 1. Lazy evaluation (gains never increase).

    Returns the list of probe indices in the order chosen (stops when no
    probe has a positive gain or max_select is reached).
    """
    if demand is None:
        demand = np.repeat(targets.depth if multicover else
                           np.ones(targets.n, dtype=np.int64),
                           targets.length).astype(np.int16)
    else:
        demand = demand.copy()
    gstart = targets.offset[hits['target']] + hits['start']
    order = np.argsort(hits['probe'], kind='stable')
    probe_sorted = hits['probe'][order]
    gstart = gstart[order]
    bounds = np.searchsorted(probe_sorted, np.arange(n_probes + 1))
    ar = np.arange(L)

    def bases(p):
        st = gstart[bounds[p]:bounds[p + 1]]
        if len(st) == 0:
            return np.zeros(0, dtype=np.int64)
        idx = (st[:, None] + ar).ravel()
        return np.unique(idx)

    heap = [(-(bounds[p + 1] - bounds[p]) * L, p) for p in range(n_probes)
            if bounds[p + 1] > bounds[p]]
    heapq.heapify(heap)
    chosen = []
    while heap and (max_select is None or len(chosen) < max_select):
        negg, p = heapq.heappop(heap)
        b = bases(p)
        g = int((demand[b] > 0).sum())
        if g <= 0:
            continue
        if heap and g < -heap[0][0]:
            heapq.heappush(heap, (-g, p))
            continue
        chosen.append(p)
        sel = b[demand[b] > 0]
        demand[sel] -= 1
    if return_demand:
        return chosen, demand
    return chosen


def evaluate_budgets(hits, targets, budgets, m_values):
    """Coverage of ordered probe-list prefixes.

    hits: hit map of the ordered list (probe index = position in the list)
    Returns list of dicts (budget, m, per-target fractions).
    """
    res = []
    for m in m_values:
        keep = hits['mm'] <= m
        t_all, s_all, p_all = (hits['target'][keep], hits['start'][keep],
                               hits['probe'][keep])
        for B in budgets:
            sel = p_all < B
            t, s = t_all[sel], s_all[sel]
            frac1 = np.zeros(targets.n)
            fract = np.zeros(targets.n)
            order = np.argsort(t, kind='stable')
            t, s = t[order], s[order]
            b = np.searchsorted(t, np.arange(targets.n + 1))
            for i in range(targets.n):
                n = targets.length[i]
                d = np.zeros(n + 1, dtype=np.int32)
                st = s[b[i]:b[i + 1]]
                np.add.at(d, st, 1)
                np.add.at(d, np.minimum(st + L, n), -1)
                depth = np.cumsum(d)[:n]
                frac1[i] = (depth >= 1).mean()
                fract[i] = (depth >= targets.depth[i]).mean()
            res.append({'budget': B, 'm': m, 'frac1': frac1,
                        'fract': fract})
    return res


def summarize(targets, frac):
    """Species-balanced mean, 10th percentile of sequences, worst species."""
    sp = {}
    for s, v in zip(targets.species, frac):
        sp.setdefault(s, []).append(v)
    means = [np.mean(v) for v in sp.values()]
    return float(np.mean(means)), float(np.percentile(frac, 10)), \
        float(np.min(means))
