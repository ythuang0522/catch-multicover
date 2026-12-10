#!/usr/bin/env python3
"""Run the published designers on the design gene set.

CATCH (vanilla set cover), Syotti and OLTA, at the parameter settings used by
the cost-coverage (X1) and mismatch-sweep (X2) experiments. Each run writes a
probe FASTA and one row of run time and peak memory (from /usr/bin/time -l).

Output (OUTDIR/external): <tool>_<setting>.fasta, runs.tsv
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CATCH = os.path.dirname(HERE)
TOOLS = os.path.join(os.path.dirname(CATCH), 'tools')
GENES = ['dnaJ', 'groL', 'sodA', 'sodC', 'secA1', 'rpoB', 'ITS']
TIMEOUT = 3 * 3600


def jobs(gene_dir, out):
    design = [os.path.join(gene_dir, 'design', g + '.fasta') for g in GENES]
    allfa = os.path.join(out, 'design_all.fasta')
    j = []
    # CATCH: X1 frontier (m x coverage fraction) and X2 sweep
    for m in (0, 2, 5):
        for c in (0.5, 0.7, 0.85, 0.95, 1.0):
            j.append(('catch', 'm%d_c%.2f' % (m, c), m,
                      [sys.executable, 'bin/design.py'] + design +
                      ['-pl', '120', '-ps', '30', '-m', str(m), '-l', '120',
                       '-e', '0', '-c', str(c), '--max-num-processes', '2']))
    for m in (10, 15, 20, 40):
        j.append(('catch', 'm%d_c1.00' % m, m,
                  [sys.executable, 'bin/design.py'] + design +
                  ['-pl', '120', '-ps', '30', '-m', str(m), '-l', '120',
                   '-e', '0', '--max-num-processes', '2']))
    # Syotti: X1 frontier at d = 10 by coverage cutoff; X2 sweep
    for c in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0):
        j.append(('syotti', 'd10_c%.2f' % c, 10,
                  [os.path.join(TOOLS, 'syotti/bin/syotti'), 'design', '-L',
                   '120', '-d', '10', '-s', allfa, '-c', str(c)]))
    for d in (5, 15, 20, 40):
        j.append(('syotti', 'd%d_c1.00' % d, d,
                  [os.path.join(TOOLS, 'syotti/bin/syotti'), 'design', '-L',
                   '120', '-d', str(d), '-s', allfa]))
    # OLTA: recommended settings for L = 120 (b = 10, k = 4, K = 10 10 10 2)
    for d in (5, 10, 15, 20, 40):
        j.append(('olta', 'd%d' % d, d,
                  [os.path.join(TOOLS, 'OLTA/olta'),
                   os.path.join(out, 'design_all.olta.txt'), None, '120',
                   str(d), '10', '4', '10', '10', '10', '2', '-t', '2']))
    return allfa, design, j


def run_one(job, out):
    tool, setting, m, cmd = job
    fa = os.path.join(out, '%s_%s.fasta' % (tool, setting))
    if os.path.exists(fa):
        return None
    log = fa[:-6] + '.log'
    cwd = CATCH
    if tool == 'catch':
        cmd = cmd + ['-o', fa]
    elif tool == 'syotti':
        cmd = cmd + ['-o', fa[:-6]]
    elif tool == 'olta':
        cmd = list(cmd)
        cmd[2] = fa[:-6] + '.txt'
    t0 = time.time()
    status = 'ok'
    try:
        with open(log, 'w') as f:
            subprocess.run(['/usr/bin/time', '-l'] + cmd, stdout=f,
                           stderr=subprocess.STDOUT, cwd=cwd, check=True,
                           timeout=TIMEOUT,
                           env=dict(os.environ, PYTHONPATH=CATCH))
    except subprocess.TimeoutExpired:
        status = 'timeout'
    except subprocess.CalledProcessError:
        status = 'error'
    sec = time.time() - t0
    mem = ''
    with open(log) as f:
        mt = re.search(r'(\d+)\s+maximum resident set size', f.read())
        if mt:
            mem = '%.0f' % (int(mt.group(1)) / 1e6)
    if status == 'ok':
        if tool == 'syotti':
            # Syotti writes <prefix>-baits.fna
            src = fa[:-6] + '-baits.fna'
            if os.path.exists(src):
                os.replace(src, fa)
        elif tool == 'olta':
            with open(fa[:-6] + '.txt') as f, open(fa, 'w') as g:
                for i, line in enumerate(x.strip() for x in f):
                    if line:
                        g.write('>o%d\n%s\n' % (i, line))
    if not os.path.exists(fa):
        status = status if status != 'ok' else 'no output'
    return [tool, setting, m, status, '%.1f' % sec, mem]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gene_dir')
    p.add_argument('outdir')
    p.add_argument('--parallel', type=int, default=4)
    a = p.parse_args()
    out = os.path.join(a.outdir, 'external')
    os.makedirs(out, exist_ok=True)
    allfa, design, js = jobs(a.gene_dir, out)
    with open(allfa, 'w') as f:
        for path in design:
            with open(path) as g:
                f.write(g.read())
    olta_in = os.path.join(out, 'design_all.olta.txt')
    if not os.path.exists(olta_in):
        subprocess.run([os.path.join(TOOLS, 'OLTA/dataCleaning'), allfa,
                        olta_in, '-1'], check=True)
    tsv = os.path.join(out, 'runs.tsv')
    new = not os.path.exists(tsv)
    with open(tsv, 'a') as f, ThreadPoolExecutor(a.parallel) as ex:
        w = csv.writer(f, delimiter='\t')
        if new:
            w.writerow(['tool', 'setting', 'mismatches', 'status', 'seconds',
                        'peak_mem_mb'])
        # Slow CATCH runs at high m last
        js.sort(key=lambda j: (j[0] == 'catch' and j[2] >= 10, j[2]))
        for row in ex.map(lambda j: run_one(j, out), js):
            if row:
                w.writerow(row)
                f.flush()
                print(*row, flush=True)


if __name__ == '__main__':
    main()
