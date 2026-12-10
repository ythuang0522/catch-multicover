#!/usr/bin/env python3
"""P4: consensus design following the engineer's notes (CATCH 改動回顧 ③).

Per gene:
  1. Tree. All-pairs global alignment of the gene's design sequences
     (center_select.pairwise_matrices), average-linkage (UPGMA) tree on the
     divergence matrix. The notes use one full-length MSA; to avoid the MSA
     (author, 2026-12-03), members are instead aligned to one reference (the
     gene's medoid), a star alignment in reference coordinates.
  2. Artificial center. For a group of members and each 120-nt window of the
     reference (stride 30), the probe is the string that minimizes the
     largest Hamming distance to the members' aligned windows (closest-string
     heuristic: start from the column majority, then repeatedly change the
     column that most lowers the largest distance, ties by the sum). Gaps
     count as mismatches. Members with more than half of the window missing
     are left out of that window.
  3. Partition by probe count. Top-down from the root: a node is split when
     its two children need no more probes than the node itself (ties split),
     where a node's cost is the greedy multicover design for its members
     using its consensus windows plus the members' own windows (gap fill).
  4. Global selection. Consensus windows of all final groups plus every
     member window form one candidate pool; coverage is booked only by exact
     hits on the members' own sequences (m <= 10); greedy multicover (P4) and
     greedy set cover (P4sc) record the order.

Outputs: OUTDIR/ordered/P4.fasta, OUTDIR/external/ourP4sc_m10.fasta,
OUTDIR/external/ourP4_m10.fasta, OUTDIR/p4/partition.tsv, OUTDIR/p4/log.json
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import bench_core as bc
from catch.utils import center_select as cs

CODE = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
BASES = 'ACGT'
STRIDE = 30
M = 10


def star_alignment(ref, seqs):
    """Rows of codes (0-3 base, 4 gap/N) in reference coordinates."""
    al = cs._aligner()
    A = np.full((len(seqs), len(ref)), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        aln = al.align(ref, s)[0]
        r, q = aln[0], aln[1]
        pos = 0
        for a, b in zip(r, q):
            if a == '-':
                continue
            A[i, pos] = CODE.get(b, 4)
            pos += 1
    return A


def closest_string(W, max_iter=60):
    """Heuristic closest string of the rows of W (n x L codes, 4 = gap)."""
    n, L = W.shape
    counts = np.stack([(W == b).sum(0) for b in range(4)])
    S = counts.argmax(0).astype(np.uint8)
    d = (W != S).sum(1)
    for _ in range(max_iter):
        j = int(d.argmax())
        cols = np.where((W[j] != S) & (W[j] < 4))[0]
        if len(cols) == 0:
            break
        best = None
        for c in cols:
            b = W[j, c]
            delta = (W[:, c] != b).astype(int) - (W[:, c] != S[c]).astype(int)
            nd = d + delta
            key = (nd.max(), nd.sum())
            if best is None or key < best[0]:
                best = (key, c, b, nd)
        if best[0] >= (d.max(), d.sum()):
            break
        _, c, b, nd = best
        S[c] = b
        d = nd
    return ''.join(BASES[x] for x in S), int(d.max())


def consensus_windows(A, rows):
    out = []
    L = A.shape[1]
    starts = list(range(0, L - bc.L + 1, STRIDE))
    if starts and starts[-1] != L - bc.L:
        starts.append(L - bc.L)
    for x in starts:
        W = A[rows, x:x + bc.L]
        ok = (W == 4).sum(1) <= bc.L // 2
        if ok.sum() < 2:
            continue
        s, _ = closest_string(W[ok])
        out.append(s)
    return out


def node_cost(members, A, gene_targets):
    """Greedy multicover probe count for a group of members."""
    sub = gene_targets.subset(members)
    cand = consensus_windows(A, members)
    real, _ = bc.candidates(sub, STRIDE)
    pool = list(dict.fromkeys(cand + real))
    hits = bc.hit_map(pool, sub, M)
    order = bc.greedy_order(hits, len(pool), sub, True)
    return len(order), cand


def partition(node, A, gt, log, depth=0):
    members = node.pre_order()
    cost, cand = node_cost(members, A, gt)
    if node.is_leaf():
        return [(members, cand, cost)]
    lc, lcand = node_cost(node.left.pre_order(), A, gt)
    rc, rcand = node_cost(node.right.pre_order(), A, gt)
    log.append((depth, len(members), cost, lc + rc))
    if lc + rc <= cost:
        return (partition(node.left, A, gt, log, depth + 1) +
                partition(node.right, A, gt, log, depth + 1))
    return [(members, cand, cost)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('outdir')
    a = p.parse_args()
    od = os.path.join(a.outdir, 'p4')
    os.makedirs(od, exist_ok=True)
    des = bc.Targets(os.path.join(a.gene_dir, 'design'))
    pool_cons = []
    rows = []
    info = {}
    for g in bc.GENES:
        t0 = time.time()
        idx = [i for i, x in enumerate(des.gene) if x == g]
        gt = des.subset(idx)
        Wm, D = cs.pairwise_matrices(gt.seq, bc.L, True, processes=8)
        ref_i = int(D.sum(1).argmin())
        A = star_alignment(gt.seq[ref_i], gt.seq)
        tree = to_tree(linkage(squareform(D, checks=False), 'average'))
        log = []
        groups = partition(tree, A, gt, log)
        for k, (members, cand, cost) in enumerate(groups):
            pool_cons.extend((g, s) for s in cand)
            rows.append([g, k, len(members), cost, len(cand)])
        info[g] = {'members': gt.n, 'groups': len(groups),
                   'group_cost_sum': sum(c for _, _, c in groups),
                   'split_log': log, 'seconds': time.time() - t0}
        print(g, gt.n, 'groups', len(groups), 'cost',
              sum(c for _, _, c in groups), '%.0fs' % (time.time() - t0),
              flush=True)
    with open(os.path.join(od, 'partition.tsv'), 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['gene', 'group', 'members', 'probes_alone',
                    'consensus_windows'])
        w.writerows(rows)

    # Global selection
    t0 = time.time()
    real, rg = bc.candidates(des, STRIDE)
    seen = set(real)
    cons_seqs, cons_genes = [], []
    for g, s in pool_cons:
        if s not in seen:
            seen.add(s)
            cons_seqs.append(s)
            cons_genes.append(g)
    pool = real + cons_seqs
    pg = rg + cons_genes
    hits = bc.hit_map(pool, des, M, probe_genes=pg)
    for name, multi, dest in (
            ('P4', True, os.path.join(a.outdir, 'ordered', 'P4.fasta')),
            ('ourP4_m10', True, os.path.join(a.outdir, 'external',
                                             'ourP4_m10.fasta')),
            ('ourP4sc_m10', False, os.path.join(a.outdir, 'external',
                                                'ourP4sc_m10.fasta'))):
        if name == 'ourP4_m10':
            continue   # identical to P4; written below
        order = bc.greedy_order(hits, len(pool), des, multi)
        seqs = [pool[i] for i in order]
        bc.write_fasta(dest, seqs, name)
        n_cons = sum(1 for i in order if i >= len(real))
        info[name] = {'probes': len(order), 'from_consensus': n_cons}
        if name == 'P4':
            bc.write_fasta(os.path.join(a.outdir, 'external',
                                        'ourP4_m10.fasta'), seqs, name)
        print(name, len(order), 'consensus', n_cons, flush=True)
    info['pool'] = {'real': len(real), 'consensus': len(cons_seqs),
                    'seconds': time.time() - t0}
    with open(os.path.join(od, 'log.json'), 'w') as f:
        json.dump(info, f, indent=1)


if __name__ == '__main__':
    main()
