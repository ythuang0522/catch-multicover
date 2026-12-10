#!/usr/bin/env python3
"""Evaluate probe lists on held-out (and design) sequences.

Ordered lists (OUTDIR/ordered/*.fasta) are evaluated at every budget in
BUDGETS up to their full length; published designs (OUTDIR/external/*.fasta)
at their own size. Hybridization to either strand with at most m mismatches
over the full probe (m = 5 and 10).

Output: OUTDIR/eval/curves.tsv, one row per list, budget, m and role.
"""

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_core as bc

BUDGETS = [100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500,
           3000, 3500, 4000]
M = [5, 10]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('outdir')
    p.add_argument('--roles', nargs='+', default=['heldout', 'design'])
    a = p.parse_args()
    od = os.path.join(a.outdir, 'eval')
    os.makedirs(od, exist_ok=True)
    tsv = os.path.join(od, 'curves.tsv')
    done = set()
    if os.path.exists(tsv):
        with open(tsv) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                done.add((r['list'], r['role']))
    lists = []
    for path in sorted(glob.glob(os.path.join(a.outdir, 'ordered',
                                              '*.fasta'))):
        lists.append((os.path.basename(path)[:-6], path, True))
    for path in sorted(glob.glob(os.path.join(a.outdir, 'external',
                                              '*_*.fasta'))):
        lists.append((os.path.basename(path)[:-6], path, False))
    targets = {r: bc.Targets(os.path.join(a.gene_dir, r)) for r in a.roles}
    new = not os.path.exists(tsv)
    with open(tsv, 'a') as f:
        w = csv.writer(f, delimiter='\t')
        if new:
            w.writerow(['list', 'ordered', 'role', 'budget', 'n_probes', 'm',
                        'cov_mean', 'cov_p10', 'cov_worst_species',
                        'depth_met_mean', 'rpoB_depth_met', 'groL_depth_met'])
        for name, path, ordered in lists:
            probes = [s for _, s in bc.read_fasta(path)
                      if len(s) == bc.L]
            if not probes:
                continue
            for role, t in targets.items():
                if (name, role) in done:
                    continue
                if ordered:
                    bud = [b for b in BUDGETS if b < len(probes)] + \
                        [len(probes)]
                    if name == 'M4':
                        bud = [b for b in BUDGETS if b <= len(probes)]
                    probes_eval = probes[:max(bud)]
                else:
                    bud = [len(probes)]
                    probes_eval = probes
                hits = bc.hit_map(probes_eval, t, max(M), both_strands=True,
                                  chunk=3000)
                for r in bc.evaluate_budgets(hits, t, bud, M):
                    mean_, p10, worst = bc.summarize(t, r['frac1'])
                    dm = bc.summarize(t, r['fract'])[0]
                    gene_dm = {}
                    for g in ('rpoB', 'groL'):
                        idx = [i for i, x in enumerate(t.gene) if x == g]
                        gene_dm[g] = bc.summarize(t.subset(idx),
                                                  r['fract'][idx])[0]
                    w.writerow([name, int(ordered), role, r['budget'],
                                min(r['budget'], len(probes)), r['m'],
                                '%.4f' % mean_, '%.4f' % p10,
                                '%.4f' % worst, '%.4f' % dm,
                                '%.4f' % gene_dm['rpoB'],
                                '%.4f' % gene_dm['groL']])
                f.flush()
                print('evaluated', name, role, len(bud), flush=True)


if __name__ == '__main__':
    main()
