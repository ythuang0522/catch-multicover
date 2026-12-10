#!/usr/bin/env python3
"""Run CATCH (bin/design.py) with a fixed random seed and record its greedy order.

Seed: with 120-nt probes and m >= 6 mismatches, CATCH finds probe hits through a
random k-mer map (probe._construct_rand_kmer_probe_map, unseeded numpy), so its
designs differ between runs. This wrapper seeds numpy and random, and requires
PYTHONHASHSEED (the k-mer lists come from sets of strings); it re-executes itself
with PYTHONHASHSEED=<seed> when the variable is unset.

Order: CATCH solves one set cover instance per input dataset (here one per gene)
and keeps each cover, and the merged design, in a set, so the output FASTA does
not follow the order of selection. The wrapper replaces
set_cover.approx_multiuniverse by the same source with two additions: it records
each selected set with the number of required elements it newly covers (its
gain), and it returns the cover as a dict {set_id: gain} in selection order,
which its callers iterate like the set they expect. The selection is unchanged:
with the same seed the design equals an unpatched run.

The per-gene orders are merged by gain, largest first (ties: gene in input order,
then step). In CATCH a candidate counts only toward the genomes of its own
dataset, and the gain never rises within one greedy run, so this is the order a
single greedy over all genes would take, as the benchmark's own greedy does.

Usage:
  catch_ordered.py --seed 0 --order ORDER.fasta [--tsv ORDER.tsv] -- \
      GENE1.fasta GENE2.fasta ... -pl 120 -ps 30 -m 10 -l 120 -e 0 -o DESIGN.fasta

Output: DESIGN.fasta (CATCH's own output), ORDER.fasta (the same probes in
merged greedy order), ORDER.tsv (rank, dataset, step, gain, sequence).
"""

import argparse
import inspect
import os
import random
import re
import runpy
import sys

CATCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTURE = []


def patch_set_cover():
    from catch.utils import set_cover
    src = inspect.getsource(set_cover.approx_multiuniverse)

    def sub_once(pattern, repl, text):
        out, n = re.subn(pattern, repl, text, flags=re.M)
        if n != 1:
            raise RuntimeError('patch anchor found %d times: %s' % (n, pattern))
        return out

    src = sub_once(r'^([ \t]*)set_ids_in_cover = set\(\)\n',
                   r'\g<0>\1_order_left = []\n', src)
    src = sub_once(r'^([ \t]*)set_ids_in_cover\.add\(id_min_ratio\)\n',
                   r'\g<0>\1_order_left.append((id_min_ratio, sum(num_left_to_cover.values())))\n', src)
    src = sub_once(r'^([ \t]*)return set_ids_in_cover[ \t]*$',
                   r'\1_left = [x for _, x in _order_left] + [sum(num_left_to_cover.values())]\n'
                   r'\1return {s: _left[i] - _left[i + 1] for i, (s, _) in enumerate(_order_left)}', src)
    exec(compile(src, set_cover.__file__, 'exec'), set_cover.__dict__)

    from catch.filter import set_cover_filter
    scf = set_cover_filter.SetCoverFilter
    orig = scf._parallelize_compute_set_cover

    def wrapped(self, input_paths, possible_probes_grouped, num_processes=None):
        sol = orig(self, input_paths, possible_probes_grouped, num_processes)
        for g in sorted(sol):
            cover = sol[g]
            if not isinstance(cover, dict):
                raise RuntimeError('set cover worker ran unpatched code (start method not fork?)')
            CAPTURE.append((g, [(possible_probes_grouped[g][s].seq_str, gain) for s, gain in cover.items()]))
        return sol

    scf._parallelize_compute_set_cover = wrapped


def read_fasta_seqs(path):
    return [x.strip() for x in open(path) if x.strip() and not x.startswith('>')]


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--order', required=True, help='probe FASTA in merged greedy order')
    p.add_argument('--tsv', help='rank, dataset, step, gain, sequence')
    p.add_argument('design_args', nargs=argparse.REMAINDER)
    a = p.parse_args()
    dargs = a.design_args[1:] if a.design_args[:1] == ['--'] else a.design_args
    if os.environ.get('PYTHONHASHSEED') != str(a.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(a.seed))
        os.execve(sys.executable, [sys.executable] + sys.argv, env)

    import numpy as np
    np.random.seed(a.seed)
    random.seed(a.seed)
    sys.path.insert(0, CATCH)
    patch_set_cover()

    datasets = []
    for x in dargs:
        if x.startswith('-'):
            break
        datasets.append(os.path.splitext(os.path.basename(x))[0])
    out = dargs[dargs.index('-o') + 1]
    design_py = os.path.join(CATCH, 'bin', 'design.py')
    sys.argv = [design_py] + dargs
    runpy.run_path(design_py, run_name='__main__')

    steps = []
    for g, cover in CAPTURE:
        gains = [x for _, x in cover]
        rises = sum(1 for i in range(1, len(gains)) if gains[i] > gains[i - 1])
        if rises:
            print('warning: gain rises %d times within dataset %s' % (rises, datasets[g]), file=sys.stderr)
        for i, (s, gain) in enumerate(cover):
            steps.append((-gain, g, i, s))
    steps.sort()
    seen, rows = set(), []
    for neg, g, i, s in steps:
        if s in seen:
            continue
        seen.add(s)
        rows.append((len(rows) + 1, datasets[g] if g < len(datasets) else g, i + 1, -neg, s))
    design = read_fasta_seqs(out)
    if set(design) != seen or len(design) != len(rows):
        raise RuntimeError('ordered probes differ from the CATCH design (%d vs %d)' % (len(rows), len(design)))
    with open(a.order, 'w') as f:
        for r in rows:
            f.write('>catch_s%d_%d_%s_%d\n%s\n' % (a.seed, r[0], r[1], r[2], r[4]))
    if a.tsv:
        with open(a.tsv, 'w') as f:
            f.write('rank\tdataset\tstep\tgain\tsequence\n')
            for r in rows:
                f.write('\t'.join(map(str, r)) + '\n')
    print('ordered %d probes from %d datasets' % (len(rows), len(CAPTURE)), flush=True)


if __name__ == '__main__':
    main()
