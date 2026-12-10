#!/usr/bin/env python3
"""X3: recall of CATCH's probe-cover search against an exhaustive search.

For each gene and m, the truth is every (candidate probe, target sequence)
pair with a full-length gapless hit of at most m mismatches (bench_core
exact hit map, probe strand). CATCH finds covers with its own k-mer map
(construct_kmer_probe_map_to_find_probe_covers, k = 20 as in design.py): a
pigeonhole map when 120 / (m + 1) >= 20, otherwise 20 random k-mers per
probe. Recall = pairs CATCH finds / true pairs; three random seeds.

Output: OUTDIR/x3/recall.tsv
"""

import argparse
import csv
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import bench_core as bc
from catch import probe as cprobe


def catch_pairs(cands, targets, m, k=20):
    probes = [cprobe.Probe.from_str(s) for s in cands]
    kmap = cprobe.SharedKmerProbeMap.construct(
        cprobe.construct_kmer_probe_map_to_find_probe_covers(
            probes, m, bc.L, min_k=k, k=k))
    fn = cprobe.probe_covers_sequence_by_longest_common_substring(m, bc.L)
    cprobe.open_probe_finding_pool(kmap, fn, num_processes=8)
    idx = {p: i for i, p in enumerate(probes)}
    pairs = set()
    for t, s in enumerate(targets.seq):
        for p, ranges in cprobe.find_probe_covers_in_sequence(s).items():
            if ranges:
                pairs.add((idx[p], t))
    cprobe.close_probe_finding_pool()
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('outdir')
    p.add_argument('--genes', nargs='+', default=['groL', 'sodA', 'ITS'])
    p.add_argument('--m', nargs='+', type=int, default=[3, 5, 8, 10, 15, 20])
    p.add_argument('--seeds', type=int, default=3)
    a = p.parse_args()
    od = os.path.join(a.outdir, 'x3')
    os.makedirs(od, exist_ok=True)
    des = bc.Targets(os.path.join(a.gene_dir, 'design'))
    with open(os.path.join(od, 'recall.tsv'), 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['gene', 'm', 'seed', 'catch_map', 'true_pairs',
                    'found_pairs', 'recall', 'false_pairs'])
        for g in a.genes:
            sub = des.subset([i for i, x in enumerate(des.gene) if x == g])
            cands, _ = bc.candidates(sub, 30)
            truth_hits = bc.hit_map(cands, sub, max(a.m))
            for m in a.m:
                keep = truth_hits['mm'] <= m
                truth = set(zip(truth_hits['probe'][keep].tolist(),
                                truth_hits['target'][keep].tolist()))
                kind = 'pigeonhole' if bc.L // (m + 1) >= 20 else 'random'
                for seed in range(a.seeds):
                    random.seed(seed)
                    np.random.seed(seed)
                    found = catch_pairs(cands, sub, m)
                    tp = len(found & truth)
                    w.writerow([g, m, seed, kind, len(truth), tp,
                                '%.4f' % (tp / max(1, len(truth))),
                                len(found - truth)])
                    f.flush()
                    print(g, m, seed, kind, len(truth), tp, flush=True)
                    if kind == 'pigeonhole':
                        break


if __name__ == '__main__':
    main()
