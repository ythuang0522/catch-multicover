#!/usr/bin/env python3
"""Rerun the benchmark's CATCH designs with a fixed seed and record their order.

CATCH at m = 10 is not reproducible without a seed (see catch_ordered.py). This
reruns, with catch_ordered.py and the same settings as run_external.py and
x45.py (-pl 120 -ps 30 -m 10 -l 120 -e 0, full coverage):
  x1             the X1 design on all design sequences (DATADIR/genes/design)
  x5_<species>   each X5b leave-one-species-out design, on the training files
                 that x45.py wrote (RUN2DIR/x45/x5_<species>/in_<gene>.fasta)
  x2_m<m>        (--set x2) the X2 sweep designs at m 15, 20 and 40 on all
                 design sequences, as run_external.py
  x4_n<N>_d<d>   (--set x4) the X4 scaling designs on the subsets that x45.py
                 wrote (RUN2DIR/x45/x4_n<N>_d<d>/in_<gene>.fasta), m 10
Genes are passed in bench_core.GENES order, as before.

Output: RUN2DIR/catch_seed<seed>/<job>/catch.fasta (CATCH output),
order.fasta and order.tsv (merged greedy order), log; runs.tsv (seconds).

Usage: run_catch_seeded.py DATADIR RUN2DIR [--seed 0] [--parallel 5] [--set x1x5|x2|x4]
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc  # noqa: E402

M = 10


def jobs(datadir, run2, which='x1x5'):
    design = [os.path.join(datadir, 'genes', 'design', g + '.fasta') for g in bc.GENES]
    if which == 'x2':
        return [('x2_m%d' % m, design, m) for m in (15, 20, 40)]
    j = [('x1', design, M)] if which == 'x1x5' else []
    x45 = os.path.join(run2, 'x45')
    prefix = 'x5_' if which == 'x1x5' else 'x4_'
    for d in sorted(os.listdir(x45)):
        if d.startswith(prefix) and os.path.isdir(os.path.join(x45, d)):
            files = [os.path.join(x45, d, 'in_%s.fasta' % g) for g in bc.GENES]
            j.append((d, [f for f in files if os.path.exists(f)], M))
    return j


def run_one(job, out, seed):
    name, files, m = job
    wd = os.path.join(out, name)
    os.makedirs(wd, exist_ok=True)
    if os.path.exists(os.path.join(wd, 'order.fasta')):
        return None
    cmd = [sys.executable, os.path.join(HERE, 'catch_ordered.py'), '--seed', str(seed),
           '--order', os.path.join(wd, 'order.fasta'), '--tsv', os.path.join(wd, 'order.tsv'), '--'] + files + \
          ['-pl', '120', '-ps', '30', '-m', str(m), '-l', '120', '-e', '0', '--max-num-processes', '2',
           '-o', os.path.join(wd, 'catch.fasta')]
    t0 = time.time()
    with open(os.path.join(wd, 'log'), 'w') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    n = sum(1 for x in open(os.path.join(wd, 'order.fasta')) if x.startswith('>')) if r.returncode == 0 else ''
    return [name, 'ok' if r.returncode == 0 else 'error', n, '%.1f' % (time.time() - t0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir')
    p.add_argument('run2')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--parallel', type=int, default=5)
    p.add_argument('--set', default='x1x5', choices=['x1x5', 'x2', 'x4'])
    a = p.parse_args()
    out = os.path.join(a.run2, 'catch_seed%d' % a.seed)
    os.makedirs(out, exist_ok=True)
    tsv = os.path.join(out, 'runs.tsv')
    new = not os.path.exists(tsv)
    with open(tsv, 'a') as f, ThreadPoolExecutor(a.parallel) as ex:
        w = csv.writer(f, delimiter='\t')
        if new:
            w.writerow(['job', 'status', 'probes', 'seconds'])
        for row in ex.map(lambda j: run_one(j, out, a.seed), jobs(a.datadir, a.run2, a.set)):
            if row:
                w.writerow(row)
                f.flush()
                print(*row, flush=True)


if __name__ == '__main__':
    main()
