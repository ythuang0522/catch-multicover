#!/usr/bin/env python3
"""X7 sensitivity: does the ILP's lower off-target load depend on the weight
function or on which half of the background genomes sets the cost?

Inputs: an X7 run folder (candidates.fasta, hits_design.npz, blast.tsv with
all background genera). Settings as the panel method (author, 2026-12-04):
rpoB 4x only at WHO sites, groL 2x, other genes 1x; cost and screen on the 11
oral and respiratory genera.

Weight functions of the closest site per background genome (NM over 120 nt):
  step    1 (<= 10), 0.57 (11-15), 0.38 (16-20)   [the X7 default]
  le10    1 (<= 10), 0 otherwise
  linear  1 (<= 10), (21 - NM) / 11 for 11-20
  curve   observed median relative capture per NM (nm_mismatch_curve.csv),
          divided by its mean over NM 1-10, capped at 1; NM 0 uses NM 1
Folds: 'cost->eval' (design on the cost half, evaluate on the eval half) and
'eval->cost' (swapped). For each fold: rerun (greedy after the screen) and
the ILP (lowest load, then fewest probes within 0.5%).

Output: OUTDIR/x7_sens/sens.tsv
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x7
import ilp_cover as ic

AVOID = ['Actinomyces', 'Schaalia', 'Rothia', 'Corynebacterium', 'Cutibacterium', 'Streptococcus',
         'Veillonella', 'Prevotella', 'Haemophilus', 'Neisseria', 'Fusobacterium']
COMP = str.maketrans('ACGTN', 'TGCAN')


def schemes(curve_csv):
    rc = {}
    with open(curve_csv) as f:
        for r in csv.DictReader(f):
            rc[int(r['nm'])] = float(r['median_rc_over_smrn'])
    base = np.mean([rc[k] for k in range(1, 11)])
    curve = np.zeros(21)
    for k in range(21):
        curve[k] = min(1.0, rc.get(max(k, 1), 0.0) / base)
    out = {'step': np.array([1.0] * 11 + [0.57] * 5 + [0.38] * 5),
           'le10': np.array([1.0] * 11 + [0.0] * 10),
           'linear': np.array([1.0] * 11 + [(21 - k) / 11 for k in range(11, 21)]),
           'curve': curve}
    return out


def parse(run_dir, db_fasta, n_cand):
    cand = [s for i, s in enumerate(open(os.path.join(run_dir, 'candidates.fasta')).read().split()) if i % 2]
    seq, name, buf = {}, None, []
    for line in open(db_fasta):
        if line[0] == '>':
            if name:
                seq[name] = ''.join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    seq[name] = ''.join(buf)
    best, flag = {}, np.zeros((n_cand, 2), dtype=bool)
    with open(os.path.join(run_dir, 'blast.tsv')) as f:
        for line in f:
            q, s, ln, mm, qs, qe, ss, se = line.rstrip('\n').split('\t')
            split, genus, acc = s.split('|')
            if genus not in AVOID:
                continue
            p, j = int(q[1:]), 0 if split == 'cost' else 1
            if int(ln) >= 90 and int(mm) <= 10:
                flag[p, j] = True
            qs, ss, se = int(qs), int(ss), int(se)
            sub = seq[s]
            if ss <= se:
                a0 = ss - qs
                site = sub[a0:a0 + x7.L] if a0 >= 0 else ''
            else:
                a0 = ss + (qs - 1) - x7.L
                site = sub[a0:a0 + x7.L].translate(COMP)[::-1] if a0 >= 0 else ''
            if len(site) != x7.L:
                continue
            k = sum(1 for x, y in zip(cand[p], site) if x != y)
            if k <= 20:
                key = (p, j, acc.split(':')[0])
                if k < best.get(key, 99):
                    best[key] = k
    return cand, best, flag


def cost_matrix(best, n_cand, w):
    c = np.zeros((n_cand, 2))
    nm10 = np.zeros((n_cand, 2), dtype=int)
    for (p, j, _), k in best.items():
        c[p, j] += w[k]
        nm10[p, j] += k <= 10
    return c, nm10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datadir')
    ap.add_argument('outdir')
    ap.add_argument('--src', default='x7a', help='X7 run folder with candidates, hits and blast.tsv')
    ap.add_argument('--db-fasta', required=True)
    ap.add_argument('--curve', required=True)
    ap.add_argument('--ilp-time', type=float, default=300)
    a = ap.parse_args()
    x7.DEPTH.pop('rpoB', None)
    src = os.path.join(a.outdir, a.src)
    od = os.path.join(a.outdir, 'x7_sens')
    os.makedirs(od, exist_ok=True)
    des = x7.load_targets(a.datadir, 'design')
    held = x7.load_targets(a.datadir, 'heldout')
    hits = dict(np.load(os.path.join(src, 'hits_design.npz')))
    cand, best, flag = parse(src, a.db_fasta, len(open(os.path.join(src, 'candidates.fasta')).read().split()) // 2)
    n = len(cand)
    dsites = x7.load_sites(a.datadir, 'design', des)
    hsites = x7.load_sites(a.datadir, 'heldout', held)
    spairs = x7.site_hits(hits, dsites)
    protected = np.zeros(n, dtype=bool)
    protected[np.unique(spairs[:, 1])] = True
    W = schemes(a.curve)
    json.dump({k: v.round(3).tolist() for k, v in W.items()}, open(os.path.join(od, 'weights.json'), 'w'))
    costs = {k: cost_matrix(best, n, w) for k, w in W.items()}
    rows, evals = [], {}
    for fold, (dj, ej) in {'cost->eval': (0, 1), 'eval->cost': (1, 0)}.items():
        flagged = flag[:, dj] & ~protected
        allowed = ~flagged
        A, rhs, _ = ic.build(hits, des, allowed, spairs, x7.SITE_DEPTH, x7.L)
        zero = np.zeros(n)
        designs = {('rerun', '-'): x7.greedy(hits, n, des, spairs, len(dsites), zero, 0.0, flagged)}
        for sk, (c, _) in costs.items():
            sel, info = ic.solve(A, rhs, allowed, c[:, dj], 'load', time_limit=a.ilp_time)
            outside = np.ones(n, dtype=bool)
            outside[sel] = False
            designs[('ilp', sk)] = ic.order_set(sel, lambda s: x7.greedy(hits, n, des, spairs, len(dsites),
                                                                         zero, 0.0, outside))
            print(fold, sk, {k: v for k, v in info.items() if k != 'message'}, flush=True)
        for (d, sk), order in designs.items():
            key = tuple(order)
            if key not in evals:
                ot0 = {'cost': np.zeros((n, 2)), 'flag': flag, 'nm10': np.zeros((n, 2), dtype=int)}
                evals[key] = x7.evaluate(order, cand, held, hsites, ot0, [len(order)])[-1]
            r0 = evals[key]
            o = np.array(order)
            row = {'fold': fold, 'design': d, 'weights': sk, 'probes': len(order), 'cov_mean': r0['cov_mean'],
                   'site_depth_met': r0['site_depth_met'], 'rpoB_cov': r0['rpoB_depth_met'],
                   'eval_flagged': int(flag[o, ej].sum())}
            for ek, (c, nm10) in costs.items():
                row['eval_load_' + ek] = round(float(c[o, ej].sum()), 2)
            row['eval_nm10_genomes'] = int(costs['step'][1][o, ej].sum())
            rows.append(row)
            print(row, flush=True)
    with open(os.path.join(od, 'sens.tsv'), 'w') as f:
        w = csv.DictWriter(f, list(rows[0].keys()), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
