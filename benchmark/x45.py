#!/usr/bin/env python3
"""X4 (scaling with diversity) and X5b (leave-one-species-out).

X4: random subsets of the design genomes (10, 30, 60, 120 genomes, three
draws each, plus all 181); each method designs to full coverage of the
subset at m = 10; output probe counts and run time.

X5b: for each species S, each method designs on all design sequences except
those of S (m = 10); coverage of S's own sequences (design and held-out) is
then evaluated at m = 5 and 10.

Methods: ourP1, ourP2 (exact hit map), CATCH (m 10), Syotti (d 10),
OLTA (d 10).
Output: OUTDIR/x45/x4.tsv, x5b.tsv
"""

import argparse
import csv
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc

CATCH = os.path.dirname(HERE)
TOOLS = os.path.join(os.path.dirname(CATCH), 'tools')
M = 10


def write_targets(t, path):
    with open(path, 'w') as f:
        for n, s in zip(t.name, t.seq):
            f.write('>%s\n%s\n' % (n, s))


def run_tool(tool, t, work):
    """Design with a published tool on Targets t; return (probes, seconds)."""
    os.makedirs(work, exist_ok=True)
    out = os.path.join(work, tool + '.fasta')
    t0 = time.time()
    if not os.path.exists(out):
        if tool == 'catch':
            files = []
            for g in bc.GENES:
                idx = [i for i, x in enumerate(t.gene) if x == g]
                if not idx:
                    continue
                fp = os.path.join(work, 'in_%s.fasta' % g)
                write_targets(t.subset(idx), fp)
                files.append(fp)
            subprocess.run([sys.executable, 'bin/design.py'] + files +
                           ['-pl', '120', '-ps', '30', '-m', str(M), '-l',
                            '120', '-e', '0', '--max-num-processes', '2',
                            '-o', out], cwd=CATCH, check=True,
                           capture_output=True,
                           env=dict(os.environ, PYTHONPATH=CATCH))
        else:
            fa = os.path.join(work, 'in_all.fasta')
            write_targets(t, fa)
            if tool == 'syotti':
                subprocess.run([os.path.join(TOOLS, 'syotti/bin/syotti'),
                                'design', '-L', '120', '-d', str(M), '-s', fa,
                                '-o', out[:-6]], check=True,
                               capture_output=True)
                os.replace(out[:-6] + '-baits.fna', out)
            elif tool == 'olta':
                clean = fa + '.olta.txt'
                subprocess.run([os.path.join(TOOLS, 'OLTA/dataCleaning'), fa,
                                clean, '-1'], check=True, capture_output=True)
                subprocess.run([os.path.join(TOOLS, 'OLTA/olta'), clean,
                                out[:-6] + '.txt', '120', str(M), '10', '4',
                                '10', '10', '10', '2', '-t', '3'],
                               check=True, capture_output=True)
                with open(out[:-6] + '.txt') as f, open(out, 'w') as g:
                    for i, line in enumerate(x.strip() for x in f):
                        if line:
                            g.write('>o%d\n%s\n' % (i, line))
    probes = [s for _, s in bc.read_fasta(out) if len(s) == bc.L]
    return probes, time.time() - t0


def run_ours(t):
    t0 = time.time()
    cand, cg = bc.candidates(t, 30)
    hits = bc.hit_map(cand, t, M, probe_genes=cg)
    res = {}
    for name, multi in (('ourP1', False), ('ourP2', True)):
        order = bc.greedy_order(hits, len(cand), t, multi)
        res[name] = ([cand[i] for i in order], time.time() - t0)
    return res


def design_all(t, work, parallel=3):
    res = run_ours(t)
    with ThreadPoolExecutor(parallel) as ex:
        futs = {tool: ex.submit(run_tool, tool, t, work)
                for tool in ('catch', 'syotti', 'olta')}
        for tool, fu in futs.items():
            res[tool] = fu.result()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir', help="directory with accessions.tsv and genes/")
    p.add_argument('outdir')
    p.add_argument('--skip-x4', action='store_true')
    p.add_argument('--skip-x5', action='store_true')
    a = p.parse_args()
    od = os.path.join(a.outdir, 'x45')
    os.makedirs(od, exist_ok=True)
    des = bc.Targets(os.path.join(a.datadir, 'genes', 'design'))
    held = bc.Targets(os.path.join(a.datadir, 'genes', 'heldout'))
    acc = sorted({n.split('|')[1] for n in des.name})

    if not a.skip_x4:
        rng = random.Random(1)
        draws = [(n, d) for n in (10, 30, 60, 120) for d in range(3)] + \
            [(len(acc), 0)]
        with open(os.path.join(od, 'x4.tsv'), 'a') as f:
            w = csv.writer(f, delimiter='\t')
            w.writerow(['genomes', 'draw', 'sequences', 'method', 'probes',
                        'seconds'])
            for n, d in draws:
                pick = set(rng.sample(acc, n))
                idx = [i for i, x in enumerate(des.name)
                       if x.split('|')[1] in pick]
                t = des.subset(idx)
                res = design_all(t, os.path.join(od, 'x4_n%d_d%d' % (n, d)))
                for meth, (pr, sec) in res.items():
                    w.writerow([n, d, t.n, meth, len(pr), '%.1f' % sec])
                f.flush()
                print('x4', n, d, {k: len(v[0]) for k, v in res.items()},
                      flush=True)

    if not a.skip_x5:
        species = sorted(set(des.species))
        with open(os.path.join(od, 'x5b.tsv'), 'a') as f:
            w = csv.writer(f, delimiter='\t')
            w.writerow(['species', 'method', 'probes', 'm', 'n_sequences',
                        'cov_mean', 'cov_min', 'depth_met_mean'])
            for sp in species:
                train = des.subset([i for i, x in enumerate(des.species)
                                    if x != sp])
                test_idx_d = [i for i, x in enumerate(des.species) if x == sp]
                test_idx_h = [i for i, x in enumerate(held.species)
                              if x == sp]
                test = des.subset(test_idx_d)
                h2 = held.subset(test_idx_h)
                for k in ('gene', 'name', 'species', 'seq'):
                    getattr(test, k).extend(getattr(h2, k))
                test = test.subset(list(range(len(test.seq))))
                res = design_all(train, os.path.join(od, 'x5_' + sp))
                for meth, (pr, sec) in res.items():
                    hits = bc.hit_map(pr, test, M, both_strands=True,
                                      chunk=3000)
                    for r in bc.evaluate_budgets(hits, test, [len(pr)],
                                                 [5, 10]):
                        w.writerow([sp, meth, len(pr), r['m'], test.n,
                                    '%.4f' % r['frac1'].mean(),
                                    '%.4f' % r['frac1'].min(),
                                    '%.4f' % r['fract'].mean()])
                f.flush()
                print('x5', sp, flush=True)


if __name__ == '__main__':
    main()
