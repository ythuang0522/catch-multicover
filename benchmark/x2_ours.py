#!/usr/bin/env python3
"""X2 (panel method): full-cover designs across mismatch tolerances.

For m in 5, 10, 15, 20, 40: exact hit map of the candidate pool on the
design sequences, then greedy set cover (P1) and multicover (P2) to full
coverage. Designs go to OUTDIR/external/ourP1_m<m>.fasta and ourP2_m<m>.fasta
so eval_lists.py evaluates them with the published designers.
Run time and peak memory go to OUTDIR/x2/ours.tsv.
"""

import argparse
import csv
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_core as bc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('outdir')
    p.add_argument('--m', nargs='+', type=int, default=[5, 10, 15, 20, 40])
    a = p.parse_args()
    os.makedirs(os.path.join(a.outdir, 'x2'), exist_ok=True)
    des = bc.Targets(os.path.join(a.gene_dir, 'design'))
    cand, cg = bc.candidates(des, 30)
    with open(os.path.join(a.outdir, 'x2', 'ours.tsv'), 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['method', 'mismatches', 'probes', 'hits', 'seconds',
                    'peak_mem_mb'])
        for m in a.m:
            t0 = time.time()
            hits = bc.hit_map(cand, des, m, probe_genes=cg)
            th = time.time() - t0
            for name, multi in (('ourP1', False), ('ourP2', True)):
                t1 = time.time()
                order = bc.greedy_order(hits, len(cand), des, multi)
                sec = th + time.time() - t1
                bc.write_fasta(os.path.join(a.outdir, 'external',
                                            '%s_m%d.fasta' % (name, m)),
                               [cand[i] for i in order], name)
                mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                w.writerow([name, m, len(order), len(hits['probe']),
                            '%.1f' % sec, '%.0f' % mem])
                f.flush()
                print(name, m, len(order), '%.0fs' % sec, flush=True)
            del hits


if __name__ == '__main__':
    main()
