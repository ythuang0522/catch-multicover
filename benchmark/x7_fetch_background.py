#!/usr/bin/env python3
"""X7 background genomes: the X6 avoid set plus respiratory and oral genera.

Writes OUTDIR/background.tsv (genus, accession, level, split) and downloads
the genomes into OUTDIR/genomes. Each genus's genomes alternate between the
'cost' split (used to score candidates during design) and the 'eval' split
(used only to evaluate designs).
"""
import argparse
import csv
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_genomes as fg

EXTRA = ['Nocardia', 'Gordonia', 'Rhodococcus', 'Streptomyces', 'Tsukamurella',
         'Streptococcus', 'Veillonella', 'Prevotella', 'Haemophilus',
         'Neisseria', 'Fusobacterium']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--threads', type=int, default=6)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rows = []
    with open(os.path.join(a.outdir, 'accessions.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['role'] == 'avoid':
                rows.append([r['species'], r['accession'], r['level']])
    for g in EXTRA:
        rs = fg.reports(g, reference_only=True) or fg.reports(g)
        for r in fg.pick(rs, a.n, rng):
            rows.append([g, r['accession'], r['level']])
        print(g, len(rs), flush=True)
    seen = {}
    for r in rows:
        k = seen.get(r[0], 0)
        r.append('cost' if k % 2 == 0 else 'eval')
        seen[r[0]] = k + 1
    with open(os.path.join(a.outdir, 'background.tsv'), 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['genus', 'accession', 'level', 'split'])
        w.writerows(rows)
    os.makedirs(os.path.join(a.outdir, 'genomes'), exist_ok=True)
    fg.fetch_all([(r[0], 'background', r[1]) for r in rows], a)


if __name__ == '__main__':
    main()
