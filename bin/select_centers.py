#!/usr/bin/env python3
"""Reduce homologous groups to center sequences before probe design.

Each input FASTA is one homologous group (for example one housekeeping gene
across species). For each group, members are represented by center sequences
so that every member has at most RADIUS * WINDOW mismatches to its center in
every WINDOW-nt window. The centers are written as FASTA files that can be
given to design.py as datasets in place of the full groups; design.py itself
is unchanged.

Outputs, for each input <group>.fasta:
  OUTDIR/<group>.centers.fasta   center sequences
  OUTDIR/<group>.members.tsv     member, center, divergence,
                                 max_window_mismatches
"""

import argparse
import csv
import logging
import os

from catch.utils import center_select
from catch.utils import seq_io

__author__ = 'Asia Pathogenomics'


def main(args):
    logging.basicConfig(level=logging.INFO if args.verbose else
                        logging.WARNING,
                        format='%(asctime)s %(name)s %(message)s')
    os.makedirs(args.outdir, exist_ok=True)
    total_in, total_out = 0, 0
    for path in args.fasta:
        seqs = seq_io.read_fasta(path)
        group = os.path.basename(path)
        for ext in ('.fasta', '.fa', '.fna'):
            if group.endswith(ext):
                group = group[:-len(ext)]
        centers, rows = center_select.select_centers(
            seqs, radius=args.radius, window=args.window,
            count_indels=not args.ignore_indels, strategy=args.strategy,
            processes=args.max_num_processes)
        with open(os.path.join(args.outdir, group + '.centers.fasta'),
                  'w') as f:
            for name, s in centers.items():
                f.write('>%s\n%s\n' % (name, s))
        with open(os.path.join(args.outdir, group + '.members.tsv'),
                  'w') as f:
            w = csv.DictWriter(f, delimiter='\t', fieldnames=[
                'member', 'center', 'divergence', 'max_window_mismatches'])
            w.writeheader()
            w.writerows(rows)
        total_in += len(seqs)
        total_out += len(centers)
        print('%s\t%d sequences\t%d centers' % (group, len(seqs),
                                                 len(centers)))
    print('total\t%d sequences\t%d centers' % (total_in, total_out))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('fasta', nargs='+',
        help="FASTA files, one per homologous group")
    p.add_argument('-o', '--outdir', required=True,
        help="Directory for center FASTA files and membership tables")
    p.add_argument('-r', '--radius', type=float, default=0.10,
        help=("Largest fraction of mismatches between a member and its "
              "center in any WINDOW-nt window (default: 0.10)"))
    p.add_argument('-w', '--window', type=int, default=120,
        help="Window length in nt; normally the probe length (default: 120)")
    p.add_argument('--strategy', choices=['medoid', 'greedy'],
        default='medoid',
        help=("'medoid': repeatedly take the medoid of the members not yet "
              "represented; 'greedy': repeatedly take the member whose "
              "window ball holds the most unrepresented members "
              "(default: medoid)"))
    p.add_argument('--ignore-indels', action='store_true',
        help="Count substitutions only; by default indel bases also count")
    p.add_argument('--max-num-processes', type=int,
        help="Number of worker processes (default: all CPUs)")
    p.add_argument('--verbose', action='store_true')
    main(p.parse_args())
