#!/usr/bin/env python3
"""Summarize the benchmark: Table T1 (one row per arm).

Coverage values are species-balanced: the mean over sequences within a
species, then the mean over species (so species with many assemblies do not
dominate). 'worst species' is the lowest species mean.
"""

import argparse
import csv
import os
from collections import defaultdict

GENES = ['dnaJ', 'groL', 'sodA', 'sodC', 'secA1', 'rpoB', 'ITS']
ARM_ORDER = ['A0', 'A1', 'A2', 'A3', 'C1', 'C2', 'R00', 'R02', 'R05', 'R08',
             'A1', 'R12', 'R15', 'G10']
LABEL = {
    'A0': 'Vanilla CATCH, depth 1',
    'A1': 'Center selection (10%), depth 1',
    'A2': 'Vanilla CATCH + multicover',
    'A3': 'Center selection + multicover',
    'C1': 'Vanilla CATCH, -m 12',
    'C2': 'Vanilla CATCH, cluster-and-design-separately 0.15',
    'G10': 'Center selection (10%, greedy ball cover), depth 1',
}


def count_fasta(path):
    with open(path) as f:
        return sum(1 for line in f if line.startswith('>'))


def balanced(rows, key, gene=None, m=None):
    sp = defaultdict(list)
    for r in rows:
        if gene and r['gene'] != gene:
            continue
        if m is not None and int(r['mismatches']) != m:
            continue
        sp[r['species']].append(float(r[key]))
    means = {s: sum(v) / len(v) for s, v in sp.items()}
    if not means:
        return float('nan'), float('nan')
    return sum(means.values()) / len(means), min(means.values())


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter='\t'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('rundir')
    p.add_argument('-o', '--out', required=True)
    a = p.parse_args()
    arms = sorted(os.listdir(os.path.join(a.rundir, 'designs')))
    order = [x for x in dict.fromkeys(ARM_ORDER) if x in arms] + \
        [x for x in arms if x not in ARM_ORDER]
    out = []
    for arm in order:
        d = os.path.join(a.rundir, 'designs', arm)
        row = {'arm': arm, 'description': LABEL.get(
            arm, 'Center selection (%d%%), depth 1' % int(arm[1:])
            if arm.startswith('R') else arm)}
        per_gene = {g: count_fasta(os.path.join(d, g + '.probes.fasta'))
                    for g in GENES}
        row['probes'] = sum(per_gene.values())
        for g in GENES:
            row['probes_' + g] = per_gene[g]
        des = load(os.path.join(a.rundir, 'eval', arm + '.design.tsv'))
        held = load(os.path.join(a.rundir, 'eval', arm + '.heldout.tsv'))
        row['design_cov_m5'] = '%.4f' % balanced(des, 'frac_depth_ge1',
                                                 m=5)[0]
        for m in (3, 5, 8, 10, 12):
            mean_, worst = balanced(held, 'frac_depth_ge1', m=m)
            row['heldout_cov_m%d' % m] = '%.4f' % mean_
            row['heldout_worst_species_m%d' % m] = '%.4f' % worst
        for g in ('rpoB', 'groL'):
            row['heldout_%s_depth_met_m5' % g] = '%.4f' % balanced(
                held, 'frac_depth_ge_t', gene=g, m=5)[0]
        out.append(row)
    with open(a.out, 'w') as f:
        w = csv.DictWriter(f, delimiter='\t', fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r['arm'], r['probes'], r['heldout_cov_m5'],
              r['heldout_cov_m10'], r['heldout_rpoB_depth_met_m5'])


if __name__ == '__main__':
    main()
