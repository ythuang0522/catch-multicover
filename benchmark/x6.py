#!/usr/bin/env python3
"""X6: specificity and probe quality of the full-cover designs at m = 10.

For each design: off-target sites in the avoid set (oral Actinomycetota),
per-probe sequence quality (GC fraction, longest homopolymer), redundancy
(probe pairs within 10 mismatches of each other), and the held-out coverage
lost when probes with an avoid-set site at <= K mismatches are removed
(K = 5, 10, 15).

Output: OUTDIR/x6/x6.tsv
"""

import argparse
import csv
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc

DESIGNS = ['ourP1_m10', 'ourP2_m10', 'ourP4sc_m10', 'ourP4_m10', 'catch_m10_c1.00', 'syotti_d10_c1.00',
           'olta_d10', 'catch_m5_c1.00']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir')
    p.add_argument('outdir')
    a = p.parse_args()
    od = os.path.join(a.outdir, 'x6')
    os.makedirs(od, exist_ok=True)
    held = bc.Targets(os.path.join(a.datadir, 'genes', 'heldout'))
    rows = []
    for d in DESIGNS:
        fa = os.path.join(a.outdir, 'external', d + '.fasta')
        if not os.path.exists(fa):
            print('missing', d)
            continue
        probes = [s for _, s in bc.read_fasta(fa) if len(s) == bc.L]
        ot = os.path.join(od, d + '.offtarget.tsv')
        if not os.path.exists(ot):
            subprocess.run([sys.executable, os.path.join(HERE, 'offtarget.py'),
                            fa, os.path.join(a.datadir, 'accessions.tsv'),
                            os.path.join(a.datadir, 'genomes'), '-o', ot],
                           check=True)
        mm = {}
        with open(ot) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                mm[r['probe']] = int(r['min_mismatches']) \
                    if r['min_mismatches'] else 99
        names = [n for n, s in bc.read_fasta(fa) if len(s) == bc.L]
        mmv = np.array([mm.get(n, 99) for n in names])
        gc = np.array([(s.count('G') + s.count('C')) / bc.L for s in probes])
        hp = np.array([max(len(x.group(0)) for x in
                           re.finditer(r'A+|C+|G+|T+', s)) for s in probes])
        # Redundancy: pairs of probes within 10 mismatches (same strand)
        P = bc.probe_matrix(probes, False)
        sim = P.T @ P
        close = (bc.L - sim) <= 10
        np.fill_diagonal(close, False)
        redundant_pairs = int(close.sum() // 2)
        # Coverage after masking
        hits = bc.hit_map(probes, held, 10, both_strands=True, chunk=3000)
        row = {'design': d, 'probes': len(probes),
               'offtarget_le5': int((mmv <= 5).sum()),
               'offtarget_le10': int((mmv <= 10).sum()),
               'offtarget_le15': int((mmv <= 15).sum()),
               'gc_mean': '%.3f' % gc.mean(),
               'gc_outside_30_70': int(((gc < 0.3) | (gc > 0.7)).sum()),
               'homopolymer_ge6': int((hp >= 6).sum()),
               'redundant_pairs_le10': redundant_pairs}
        for K in (None, 5, 10, 15):
            keep = np.ones(len(probes), bool) if K is None else mmv > K
            # renumber: keep hits of kept probes only
            sel = keep[hits['probe']]
            h = {k: v[sel] for k, v in hits.items()}
            r = bc.evaluate_budgets(h, held, [len(probes)], [10])[0]
            tag = 'none' if K is None else 'k%d' % K
            row['heldout_cov_mask_' + tag] = '%.4f' % bc.summarize(
                held, r['frac1'])[0]
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(od, 'x6.tsv'), 'w') as f:
        w = csv.DictWriter(f, delimiter='\t', fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
