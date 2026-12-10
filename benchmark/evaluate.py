#!/usr/bin/env python3
"""Predicted per-base probe depth of target sequences.

A probe hybridizes to a target window when the gapless alignment of the probe
to that window (either strand) has at most M mismatches over the full probe
length; N counts as a mismatch. This is CATCH's model with the longest common
fragment equal to the probe length. The depth of a base is the number of
distinct probes that hybridize to a window containing it.

For each target sequence and each M, the output gives the share of bases at
depth >= 1 and at depth >= t (the required depth of its gene).
"""

import argparse
import csv
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CODE = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate('ACGT'):
    CODE[ord(b)] = i
    CODE[ord(b.lower())] = i
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if name:
                    seqs[name] = ''.join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.upper())
    if name:
        seqs[name] = ''.join(buf)
    return seqs


def onehot(s):
    idx = CODE[np.frombuffer(s.encode(), dtype=np.uint8)]
    m = np.zeros((len(s), 5), dtype=np.float32)
    m[np.arange(len(s)), idx] = 1
    return m[:, :4]          # N rows are all zero: never a match


def probe_matrix(probes):
    """(4*L, 2P) matrix of one-hot probes, both strands."""
    L = len(probes[0])
    cols = []
    for p in probes:
        for s in (p, p.translate(COMP)[::-1]):
            cols.append(onehot(s).reshape(-1))
    return np.stack(cols, axis=1), L


def depth(target, pmat, L, max_mm):
    """Per-base depth (distinct probes) for each value in max_mm."""
    n = len(target)
    if n < L:
        return {m: np.zeros(n, dtype=np.int32) for m in max_mm}
    t = onehot(target)
    win = sliding_window_view(t, (L, 4)).reshape(n - L + 1, 4 * L)
    matches = win @ pmat                     # (windows, 2P)
    mm = L - matches
    # Both strands of one probe count once
    mm = np.minimum(mm[:, 0::2], mm[:, 1::2])  # (windows, P)
    out = {}
    for m in max_mm:
        hit = mm <= m + 1e-6                  # (windows, P)
        # For each probe, bases covered by any of its hit windows
        start = np.zeros((n + 1, hit.shape[1]), dtype=np.int32)
        start[:n - L + 1] += hit
        start[L:n + 1] -= hit
        cov = np.cumsum(start, axis=0)[:n] > 0   # (bases, P)
        out[m] = cov.sum(axis=1).astype(np.int32)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('probes')
    p.add_argument('targets', nargs='+',
                   help="target FASTA files, one per gene (<gene>.fasta)")
    p.add_argument('-m', '--mismatches', type=int, nargs='+',
                   default=[3, 5, 8, 10, 12])
    p.add_argument('--depth', nargs='*', default=[],
                   help="required depth per gene, e.g. rpoB=4 groL=2")
    p.add_argument('-o', '--out', required=True)
    a = p.parse_args()
    req = {k: int(v) for k, v in (x.split('=') for x in a.depth)}
    probes = list(read_fasta(a.probes).values())
    pmat, L = probe_matrix(probes)
    with open(a.out, 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['gene', 'sequence', 'species', 'length', 'mismatches',
                    'required_depth', 'frac_depth_ge1', 'frac_depth_ge_t',
                    'median_depth'])
        for path in a.targets:
            gene = os.path.basename(path).split('.')[0]
            t_req = req.get(gene, 1)
            for name, s in read_fasta(path).items():
                d = depth(s, pmat, L, a.mismatches)
                for m in a.mismatches:
                    w.writerow([gene, name, name.split('|')[0], len(s), m,
                                t_req, '%.5f' % (d[m] >= 1).mean(),
                                '%.5f' % (d[m] >= t_req).mean(),
                                int(np.median(d[m]))])


if __name__ == '__main__':
    main()
