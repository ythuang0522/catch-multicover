#!/usr/bin/env python3
"""Run the center-selection and multicover benchmark against vanilla CATCH.

Steps (each skipped when its output exists):
  1. center selection of each design gene group, for every radius and strategy
  2. CATCH design per arm and gene (bin/design.py)
  3. predicted depth of design and held-out sequences per arm (evaluate.py)

Arms
  A0  vanilla CATCH: all design sequences, depth 1
  A1  center selection (radius 0.10, medoid) + CATCH, depth 1
  A2  all design sequences + multicover
  A3  center selection + multicover (full design)
  C1  vanilla CATCH with -m raised to the center radius
  C2  vanilla CATCH with --cluster-and-design-separately
  R<r>  center selection at radius r (E1 sweep), depth 1
  G10   greedy ball cover at radius 0.10, depth 1
"""

import argparse
import csv
import os
import subprocess
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CATCH = os.path.dirname(HERE)
PY = sys.executable
GENES = ['dnaJ', 'groL', 'sodA', 'sodC', 'secA1', 'rpoB', 'ITS']
MULTI = {'rpoB': 4, 'groL': 2}       # multicover arms; other genes 1
RADII = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15]
MAIN_R = 0.10
M_DESIGN = 5
PL, PS = 120, 30   # stride 30: up to 4 candidates per base, needed for depth 4
EVAL_M = [3, 5, 8, 10, 12]


def run(cmd, log):
    with open(log, 'w') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True,
                       cwd=CATCH, env=dict(os.environ, PYTHONPATH=CATCH))


def centers_job(a):
    gene_fa, outdir, r, strategy = a
    gene = os.path.basename(gene_fa)[:-6]
    out = os.path.join(outdir, gene + '.centers.fasta')
    if not os.path.exists(out):
        os.makedirs(outdir, exist_ok=True)
        run([PY, 'bin/select_centers.py', gene_fa, '-o', outdir, '-r',
             str(r), '--strategy', strategy, '--max-num-processes', '4'],
            os.path.join(outdir, gene + '.log'))
    return out


def read_fasta(path):
    seqs, name, buf = OrderedDict(), None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if name:
                    seqs[name] = ''.join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.upper())
    if name:
        seqs[name] = ''.join(buf)
    return seqs


def design_job(a):
    arm, gene, fasta, outdir, m, k, extra = a
    out = os.path.join(outdir, gene + '.probes.fasta')
    if not os.path.exists(out):
        os.makedirs(outdir, exist_ok=True)
        cmd = [PY, 'bin/design.py', fasta, '-pl', str(PL), '-ps', str(PS),
               '-m', str(m), '-l', str(PL), '-e', '0', '-o', out,
               '--max-num-processes', '2']
        if k > 1:
            cmd += ['--dataset-multiplicity', str(k)]
        cmd += extra
        run(cmd, os.path.join(outdir, gene + '.design.log'))
    return arm, gene, out


def eval_job(a):
    arm, probes, targets, out, depth = a
    if not os.path.exists(out):
        cmd = [PY, os.path.join(HERE, 'evaluate.py'), probes] + targets + \
              ['-o', out, '-m'] + [str(x) for x in EVAL_M]
        if depth:
            cmd += ['--depth'] + ['%s=%d' % kv for kv in depth.items()]
        run(cmd, out + '.log')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir', help="directory with genes/design, genes/heldout")
    p.add_argument('outdir')
    p.add_argument('--processes', type=int, default=5)
    a = p.parse_args()
    gdir = os.path.join(a.datadir, 'genes')
    design = {g: os.path.join(gdir, 'design', g + '.fasta') for g in GENES}
    held = {g: os.path.join(gdir, 'heldout', g + '.fasta') for g in GENES}
    out = a.outdir
    os.makedirs(out, exist_ok=True)

    # 1. Centers
    cjobs = []
    for r in RADII:
        for g in GENES:
            cjobs.append((design[g], os.path.join(out, 'centers',
                          'medoid_r%.2f' % r), r, 'medoid'))
    for g in GENES:
        cjobs.append((design[g], os.path.join(out, 'centers',
                      'greedy_r%.2f' % MAIN_R), MAIN_R, 'greedy'))
    with ProcessPoolExecutor(2) as ex:
        list(ex.map(centers_job, cjobs))
    cdir = lambda r, s='medoid': os.path.join(out, 'centers',
                                              '%s_r%.2f' % (s, r))
    print('centers done', flush=True)

    # 2. Designs: arm -> (input per gene, m, multicover?, extra args)
    cfa = lambda r, g, s='medoid': os.path.join(cdir(r, s),
                                                g + '.centers.fasta')
    arms = OrderedDict()
    arms['A0'] = ({g: design[g] for g in GENES}, M_DESIGN, False, [])
    arms['A1'] = ({g: cfa(MAIN_R, g) for g in GENES}, M_DESIGN, False, [])
    arms['A2'] = ({g: design[g] for g in GENES}, M_DESIGN, True, [])
    arms['A3'] = ({g: cfa(MAIN_R, g) for g in GENES}, M_DESIGN, True, [])
    arms['C1'] = ({g: design[g] for g in GENES}, int(MAIN_R * PL), False, [])
    arms['C2'] = ({g: design[g] for g in GENES}, M_DESIGN, False,
                  ['--cluster-and-design-separately', '0.15'])
    for r in RADII:
        if abs(r - MAIN_R) > 1e-9:
            arms['R%02d' % round(r * 100)] = (
                {g: cfa(r, g) for g in GENES}, M_DESIGN, False, [])
    arms['G10'] = ({g: cfa(MAIN_R, g, 'greedy') for g in GENES}, M_DESIGN,
                   False, [])
    djobs = []
    for arm, (inp, m, multi, extra) in arms.items():
        for g in GENES:
            k = MULTI.get(g, 1) if multi else 1
            djobs.append((arm, g, inp[g], os.path.join(out, 'designs', arm),
                          m, k, extra))
    # Large inputs first
    djobs.sort(key=lambda j: -os.path.getsize(j[2]))
    with ProcessPoolExecutor(a.processes) as ex:
        for arm, g, path in ex.map(design_job, djobs):
            print('designed', arm, g, flush=True)

    # Merge per arm
    for arm in arms:
        d = os.path.join(out, 'designs', arm)
        with open(os.path.join(d, 'all.probes.fasta'), 'w') as f:
            for g in GENES:
                for i, (k, v) in enumerate(read_fasta(os.path.join(
                        d, g + '.probes.fasta')).items()):
                    f.write('>%s|%d\n%s\n' % (g, i, v))

    # 3. Evaluation (each gene against its own probes and all probes give
    # the same depth unless probes of other genes cross-hybridize; use all)
    ejobs = []
    for arm, (inp, m, multi, extra) in arms.items():
        depth = MULTI       # required depth is the same target spec for all arms
        probes = os.path.join(out, 'designs', arm, 'all.probes.fasta')
        for role, targets in (('design', design), ('heldout', held)):
            ejobs.append((arm, probes, [targets[g] for g in GENES],
                          os.path.join(out, 'eval', '%s.%s.tsv' % (arm,
                                                                   role)),
                          depth))
    os.makedirs(os.path.join(out, 'eval'), exist_ok=True)
    with ProcessPoolExecutor(a.processes) as ex:
        for x in ex.map(eval_job, ejobs):
            print('evaluated', x, flush=True)


if __name__ == '__main__':
    main()
