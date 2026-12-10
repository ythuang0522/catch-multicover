#!/usr/bin/env python3
"""E4: cost of a looser specificity mask.

For each arm, probes whose closest avoid-set site has <= K mismatches are
removed (K = 5 is the production rule), and the remaining probes are
evaluated on the design and held-out sequences.

Output (OUTDIR/e4): <arm>.offtarget.tsv, <arm>.k<K>.<role>.tsv,
mask_sweep.tsv (one row per arm and K).
"""

import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GENES = ['dnaJ', 'groL', 'sodA', 'sodC', 'secA1', 'rpoB', 'ITS']
MULTI = {'rpoB': 4, 'groL': 2}
KS = [5, 8, 10, 15]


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
                buf.append(line)
    if name:
        seqs[name] = ''.join(buf)
    return seqs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir')
    p.add_argument('outdir', help="run_benchmark.py output directory")
    p.add_argument('--arms', nargs='+', default=['A0', 'A3'])
    a = p.parse_args()
    od = os.path.join(a.outdir, 'e4')
    os.makedirs(od, exist_ok=True)
    py = sys.executable
    rows = []
    for arm in a.arms:
        probes_fa = os.path.join(a.outdir, 'designs', arm, 'all.probes.fasta')
        ot = os.path.join(od, arm + '.offtarget.tsv')
        if not os.path.exists(ot):
            subprocess.run([py, os.path.join(HERE, 'offtarget.py'), probes_fa,
                            os.path.join(a.datadir, 'accessions.tsv'),
                            os.path.join(a.datadir, 'genomes'), '-o', ot],
                           check=True)
        with open(ot) as f:
            mm = {r['probe']: (int(r['min_mismatches'])
                               if r['min_mismatches'] else None, r['genus'])
                  for r in csv.DictReader(f, delimiter='\t')}
        probes = read_fasta(probes_fa)
        for k in [None] + KS:
            keep = {n: s for n, s in probes.items()
                    if k is None or mm[n][0] is None or mm[n][0] > k}
            tag = 'none' if k is None else 'k%d' % k
            fa = os.path.join(od, '%s.%s.probes.fasta' % (arm, tag))
            with open(fa, 'w') as f:
                for n, s in keep.items():
                    f.write('>%s\n%s\n' % (n, s))
            res = {}
            for role in ('design', 'heldout'):
                out = os.path.join(od, '%s.%s.%s.tsv' % (arm, tag, role))
                if not os.path.exists(out):
                    subprocess.run(
                        [py, os.path.join(HERE, 'evaluate.py'), fa] +
                        [os.path.join(a.datadir, 'genes', role, g + '.fasta')
                         for g in GENES] +
                        ['-o', out, '-m', '5', '10', '--depth'] +
                        ['%s=%d' % kv for kv in MULTI.items()], check=True)
                with open(out) as f:
                    for r in csv.DictReader(f, delimiter='\t'):
                        key = (role, r['mismatches'])
                        res.setdefault(key, []).append(
                            float(r['frac_depth_ge1']))
            n_hit = {kk: sum(1 for v in mm.values()
                             if v[0] is not None and v[0] <= kk)
                     for kk in KS}
            oral = sum(1 for v in mm.values() if v[0] is not None and
                       v[0] <= 15)
            rows.append({
                'arm': arm, 'mask_k': '' if k is None else k,
                'probes_kept': len(keep), 'probes_removed':
                    len(probes) - len(keep),
                'design_cov_m5': '%.4f' % mean(res[('design', '5')]),
                'heldout_cov_m5': '%.4f' % mean(res[('heldout', '5')]),
                'heldout_cov_m10': '%.4f' % mean(res[('heldout', '10')]),
                'probes_hit_le5': n_hit[5], 'probes_hit_le8': n_hit[8],
                'probes_hit_le10': n_hit[10], 'probes_hit_le15': oral,
            })
            print(rows[-1], flush=True)
    with open(os.path.join(od, 'mask_sweep.tsv'), 'w') as f:
        w = csv.DictWriter(f, delimiter='\t', fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean(x):
    return sum(x) / len(x) if x else float('nan')


if __name__ == '__main__':
    main()
