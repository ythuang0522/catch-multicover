#!/usr/bin/env python3
"""X1: ordered probe lists for the panel method and the baselines.

Writes one FASTA per method; the order of the probes is the order in which
the method adds them, so the first B probes are that method's design at
budget B.

  P1  greedy set cover, exact hit map (m = M)
  P2  greedy multicover, exact hit map (depth rpoB 4, groL 2, others 1)
  P3  P2 on candidates cut from center sequences (medoid, radius 0.10), then
      gap fill from all candidates; coverage is always booked on the members
  M0  naive tiling: design sequences in random order, stride 120, duplicates
      skipped
  M4  random order of the candidate pool
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_core as bc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('center_dir', help="select_centers.py output (radius 0.10)")
    p.add_argument('outdir')
    p.add_argument('-m', type=int, default=10)
    p.add_argument('--stride', type=int, default=30)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    out = os.path.join(a.outdir, 'ordered')
    os.makedirs(out, exist_ok=True)
    des = bc.Targets(os.path.join(a.gene_dir, 'design'))
    log = {}

    t0 = time.time()
    cand, cg = bc.candidates(des, a.stride)
    hits = bc.hit_map(cand, des, a.m, probe_genes=cg)
    log['candidates'] = len(cand)
    log['hitmap_seconds'] = time.time() - t0

    for name, multi in (('P1', False), ('P2', True)):
        t0 = time.time()
        order = bc.greedy_order(hits, len(cand), des, multi)
        log[name] = {'probes_full': len(order),
                     'seconds': time.time() - t0}
        bc.write_fasta(os.path.join(out, name + '.fasta'),
                       [cand[i] for i in order], name)
        print(name, len(order), flush=True)

    # P3: center candidates first, then gap fill from the full pool
    t0 = time.time()
    centers = []
    for g in bc.GENES:
        for n, s in bc.read_fasta(os.path.join(a.center_dir,
                                               g + '.centers.fasta')):
            centers.append((g, s))
    ct = bc.Targets.__new__(bc.Targets)
    ct.gene = [g for g, _ in centers]
    ct.seq = [s for _, s in centers]
    ct.name = ['c%d' % i for i in range(len(centers))]
    ct.species = ct.name
    ccand, ccg = bc.candidates(ct, a.stride)
    chits = bc.hit_map(ccand, des, a.m, probe_genes=ccg)
    o1, demand = bc.greedy_order(chits, len(ccand), des, True,
                                 return_demand=True)
    o2 = bc.greedy_order(hits, len(cand), des, True, demand=demand)
    seqs = [ccand[i] for i in o1] + [cand[i] for i in o2]
    log['P3'] = {'center_sequences': len(centers),
                 'center_candidates': len(ccand), 'from_centers': len(o1),
                 'gap_fill': len(o2), 'probes_full': len(seqs),
                 'seconds': time.time() - t0}
    bc.write_fasta(os.path.join(out, 'P3.fasta'), seqs, 'P3')
    print('P3', len(o1), '+', len(o2), flush=True)

    # M0 naive tiling
    rng = random.Random(a.seed)
    idx = list(range(des.n))
    rng.shuffle(idx)
    seen, tiles = set(), []
    for i in idx:
        s = des.seq[i]
        for st in range(0, len(s) - bc.L + 1, bc.L):
            w = s[st:st + bc.L]
            if 'N' in w or w in seen:
                continue
            seen.add(w)
            tiles.append(w)
    bc.write_fasta(os.path.join(out, 'M0.fasta'), tiles, 'M0')
    log['M0'] = {'probes_full': len(tiles)}

    # M4 random order of the candidate pool
    perm = list(range(len(cand)))
    rng.shuffle(perm)
    bc.write_fasta(os.path.join(out, 'M4.fasta'), [cand[i] for i in perm],
                   'M4')
    log['M4'] = {'probes_full': len(perm)}
    with open(os.path.join(out, 'log.json'), 'w') as f:
        json.dump(log, f, indent=1)
    print(json.dumps(log, indent=1))


if __name__ == '__main__':
    main()
