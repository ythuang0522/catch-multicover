#!/usr/bin/env python3
"""Evaluate the seeded CATCH designs (run_catch_seeded.py) as in x1x5_ilp.py.

X1: the merged greedy order of the X1 design is evaluated like the benchmark's
ordered lists: prefixes at x1x5_ilp.BUDGETS below the full size, plus the full
design, on held-out and design sequences (metrics at m = 5 and 10). Load: the
x7a cost table looked up by sequence (cost half, evaluation half), as for the
published designs in Figure 1c; probes missing from the table count 0.
X5b: each fold's full design on the left-out species (test sequences and sites
as in x1x5_ilp._fold).
X2 (--only x2): the m 15, 20, 40 designs evaluated by eval_lists.py (run as a
separate process, so the old depth rule rpoB 4x, groL 2x applies, as in the
Supplementary sweep table), at their full size on held-out and design sequences.
X4 (--only x4): probe counts of the seeded CATCH subset designs next to the other
methods' counts in RUN2DIR/x45/x4.tsv, and whether OLTA < set cover (ourP1) <
CATCH < Syotti holds in each draw.

Output (RUN2DIR/catch_seed<seed>/): curves.tsv (x1x5_ilp curves.tsv columns),
load.tsv, x5b.tsv (x1x5_ilp x5b.tsv columns; loads empty, as before),
x2_eval/eval/curves.tsv (eval_lists.py columns), x4_counts.tsv.

Usage: eval_catch_seeded.py DATADIR RUN2DIR [--seed 0] [--workers 4] [--only x1|x5|x2|x4]
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc  # noqa: E402
import x1x5_ilp as xi  # noqa: E402
import x7  # noqa: E402

NAME = 'catch_m10_s%d'


def x1(datadir, run2, out, seed):
    des = bc.Targets(os.path.join(datadir, 'genes', 'design'))
    held = bc.Targets(os.path.join(datadir, 'genes', 'heldout'))
    dsites = x7.load_sites(datadir, 'design', des)
    hsites = x7.load_sites(datadir, 'heldout', held)
    pr = [s for _, s in bc.read_fasta(os.path.join(out, 'x1', 'order.fasta')) if len(s) == xi.L]
    keys = ['list', 'role', 'n_probes', 'budget', 'm', 'cov_mean', 'cov_p10', 'cov_worst_species',
            'depth_met', 'groL_2x', 'site_4x']
    bud = [b for b in xi.BUDGETS if b < len(pr)] + [len(pr)]
    with open(os.path.join(out, 'curves.tsv'), 'w') as f:
        wr = csv.DictWriter(f, keys, delimiter='\t')
        wr.writeheader()
        for role, t, ts in (('heldout', held, hsites), ('design', des, dsites)):
            for r in xi.metrics(pr, t, ts, bud):
                r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                wr.writerow(dict(r, list=NAME % seed, role=role, n_probes=min(r['budget'], len(pr))))
    c, missing = xi.cost_of(pr, xi.load_cost(run2))
    with open(os.path.join(out, 'load.tsv'), 'w') as f:
        f.write('design\tprobes\tload_cost_half\tload_eval_half\tprobes_missing_from_table\n')
        f.write('%s\t%d\t%.1f\t%.1f\t%d\n' % (NAME % seed, len(pr), c[:, 0].sum(), c[:, 1].sum(), missing))
    print('x1', len(pr), 'load', round(c[:, 0].sum(), 1), round(c[:, 1].sum(), 1), 'missing', missing, flush=True)


def fold(args):
    datadir, out, sp, seed = args
    bc.DEPTH.clear()
    bc.DEPTH.update(xi.RULE)
    des = bc.Targets(os.path.join(datadir, 'genes', 'design'))
    held = bc.Targets(os.path.join(datadir, 'genes', 'heldout'))
    test = des.subset([i for i, x in enumerate(des.species) if x == sp])
    h2 = held.subset([i for i, x in enumerate(held.species) if x == sp])
    for k in ('gene', 'name', 'species', 'seq'):
        getattr(test, k).extend(getattr(h2, k))
    test = test.subset(list(range(len(test.seq))))
    tes = xi.sites_for(datadir, test)
    pr = [s for _, s in bc.read_fasta(os.path.join(out, 'x5_' + sp, 'catch.fasta')) if len(s) == xi.L]
    rows = []
    for r in xi.metrics(pr, test, tes, [len(pr)]):
        rows.append(dict(r, species=sp, method=NAME % seed, probes=len(pr), n_sequences=test.n,
                         n_sites=len(tes), load_cost_half='', load_eval_half=''))
    return rows


def x5(datadir, out, seed, workers):
    species = sorted(d[3:] for d in os.listdir(out) if d.startswith('x5_'))
    keys = ['species', 'method', 'probes', 'm', 'n_sequences', 'n_sites', 'cov_mean', 'cov_p10',
            'cov_worst_species', 'depth_met', 'groL_2x', 'site_4x', 'load_cost_half', 'load_eval_half']
    with open(os.path.join(out, 'x5b.tsv'), 'w') as f, ProcessPoolExecutor(workers) as ex:
        wr = csv.DictWriter(f, keys, delimiter='\t', extrasaction='ignore')
        wr.writeheader()
        for rows in ex.map(fold, [(datadir, out, sp, seed) for sp in species]):
            for r in rows:
                wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
            f.flush()
            print('x5', rows[0]['species'], rows[0]['probes'], flush=True)


def x2(datadir, out, seed):
    ext = os.path.join(out, 'x2_eval', 'external')
    os.makedirs(ext, exist_ok=True)
    for m in (15, 20, 40):
        src = os.path.join(out, 'x2_m%d' % m, 'order.fasta')
        with open(src) as f, open(os.path.join(ext, 'catch_m%d_s%d.fasta' % (m, seed)), 'w') as g:
            g.write(f.read())
    subprocess.run([sys.executable, os.path.join(HERE, 'eval_lists.py'), os.path.join(datadir, 'genes'),
                    os.path.join(out, 'x2_eval')], check=True)


def x4(run2, out, seed):
    old = {}
    with open(os.path.join(run2, 'x45', 'x4.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['genomes'] == 'genomes':
                continue
            old[(int(r['genomes']), int(r['draw']), r['method'])] = (int(r['sequences']), int(r['probes']))
    rows = []
    for n, d in sorted({(n, d) for n, d, _ in old}):
        fa = os.path.join(out, 'x4_n%d_d%d' % (n, d), 'order.fasta')
        new = sum(1 for x in open(fa) if x.startswith('>'))
        c = {m: old[(n, d, m)][1] for m in ('olta', 'ourP1', 'catch', 'syotti', 'ourP2') if (n, d, m) in old}
        holds = lambda k: c['olta'] < c['ourP1'] < k < c['syotti']
        rows.append([n, d, old[(n, d, 'catch')][0], c['olta'], c['ourP1'], c['catch'], new, c['syotti'],
                     c.get('ourP2', ''), int(holds(c['catch'])), int(holds(new))])
    with open(os.path.join(out, 'x4_counts.tsv'), 'w') as f:
        f.write('genomes\tdraw\tsequences\tolta\tset_cover_ourP1\tcatch_old\tcatch_s%d\tsyotti\tmulticover_ourP2'
                '\tranking_holds_old\tranking_holds_s%d\n' % (seed, seed))
        for r in rows:
            f.write('\t'.join(map(str, r)) + '\n')
    print('x4 ranking holds (old, seeded):', sum(r[-2] for r in rows), sum(r[-1] for r in rows), 'of', len(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir')
    p.add_argument('run2')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--only', choices=['x1', 'x5', 'x2', 'x4'])
    a = p.parse_args()
    out = os.path.join(a.run2, 'catch_seed%d' % a.seed)
    if a.only in (None, 'x1'):
        x1(a.datadir, a.run2, out, a.seed)
    if a.only in (None, 'x5'):
        x5(a.datadir, out, a.seed, a.workers)
    if a.only == 'x2':
        x2(a.datadir, out, a.seed)
    if a.only == 'x4':
        x4(a.run2, out, a.seed)


if __name__ == '__main__':
    main()
