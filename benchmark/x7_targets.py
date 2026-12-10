#!/usr/bin/env python3
"""X7 targets: M. tuberculosis rrs and rrl, and WHO 2023 grade 1-2 sites.

For every M. tuberculosis design and held-out assembly, rrs and rrl are found
by megablast with the H37Rv genes and extracted on the gene strand. WHO 2023
group 1-2 sites in rpoB, rrs and rrl (genomic H37Rv positions) are mapped to
each M. tuberculosis rpoB, rrs and rrl sequence through a global alignment to
the H37Rv gene.

Output in OUTDIR/x7:
  genes/{design,heldout}/{rrs,rrl}.fasta   headers <species>|<accession>|<gene>
  sites.tsv   role, name, gene, pos (0-based in that sequence), h37rv_pos
"""
import argparse
import csv
import gzip
import os
import subprocess
import sys
import tempfile

from Bio import Align

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc

COMP = str.maketrans('ACGTN', 'TGCAN')
SP = 'Mycobacterium_tuberculosis'


def read_any(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        out, name, buf = {}, None, []
        for line in f:
            line = line.rstrip()
            if line.startswith('>'):
                if name:
                    out[name] = ''.join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.upper())
        if name:
            out[name] = ''.join(buf)
    return out


def locate(gene_seq, genome):
    """Exact location of a gene in a genome dict -> (contig, start, strand)."""
    for c, s in genome.items():
        i = s.find(gene_seq)
        if i >= 0:
            return c, i, '+'
        i = s.find(gene_seq.translate(COMP)[::-1])
        if i >= 0:
            return c, i, '-'
    raise RuntimeError('gene not found in reference')


def extract(query, genome_path, tmp):
    fa = os.path.join(tmp, 'q.fa')
    with open(fa, 'w') as f:
        f.write('>q\n%s\n' % query)
    g = read_any(genome_path)
    db = os.path.join(tmp, 'g.fa')
    with open(db, 'w') as f:
        for k, v in g.items():
            f.write('>%s\n%s\n' % (k, v))
    out = subprocess.run(['blastn', '-task', 'megablast', '-query', fa, '-subject', db,
                          '-outfmt', '6 sseqid qstart qend sstart send bitscore', '-max_hsps', '1'],
                         capture_output=True, text=True, check=True).stdout.split('\n')
    best = max((l.split('\t') for l in out if l), key=lambda r: float(r[5]))
    s, qs, qe, ss, se = best[0], int(best[1]), int(best[2]), int(best[3]), int(best[4])
    n = len(query)
    if ss <= se:
        a = ss - qs
        return g[s][max(0, a):a + n]
    a = se - (n - qe) - 1
    return g[s][max(0, a):a + n].translate(COMP)[::-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir')
    p.add_argument('sites', help='WHO sites tsv (gene, variant, drug, min, max)')
    a = p.parse_args()
    od = os.path.join(a.datadir, 'x7')
    ref = dict(bc.read_fasta(os.path.join(a.datadir, 'reference_genes.fasta')))
    h37 = read_any(os.path.join(a.datadir, 'genomes', 'GCF_000195955.2.fna.gz'))
    loc = {g: locate(ref[g], h37) for g in ('rpoB', 'rrs', 'rrl')}
    for g, (c, i, st) in loc.items():
        assert st == '+', g
    sites = {}
    with open(a.sites) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            g = r['gene']
            for pos in range(int(r['min']), int(r['max']) + 1):
                rel = pos - 1 - loc[g][1]
                if 0 <= rel < len(ref[g]):
                    sites.setdefault(g, set()).add(rel)
    rows = []
    with open(os.path.join(a.datadir, 'accessions.tsv')) as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if r['species'] == 'Mycobacterium tuberculosis' and r['role'] in ('design', 'heldout')]
    aligner = Align.PairwiseAligner(mode='global', match_score=1, mismatch_score=-1,
                                    open_gap_score=-3, extend_gap_score=-1)
    seqs = {('design', 'rrs'): [], ('design', 'rrl'): [], ('heldout', 'rrs'): [], ('heldout', 'rrl'): []}
    out_sites = []
    tmp = tempfile.mkdtemp()
    for r in rows:
        gpath = os.path.join(a.datadir, 'genomes', r['accession'] + '.fna.gz')
        for g in ('rrs', 'rrl'):
            s = extract(ref[g], gpath, tmp)
            seqs[(r['role'], g)].append(('%s|%s|%s' % (SP, r['accession'], g), s))
    for role in ('design', 'heldout'):
        rp = [(n, s) for n, s in bc.read_fasta(os.path.join(a.datadir, 'genes', role, 'rpoB.fasta'))
              if n.startswith(SP + '|')]
        allg = [('rpoB', n, s) for n, s in rp] + [(g, n, s) for g in ('rrs', 'rrl') for n, s in seqs[(role, g)]]
        for g, n, s in allg:
            aln = aligner.align(ref[g], s)[0]
            m = {}
            for (r0, r1), (q0, q1) in zip(*aln.aligned):
                for k in range(r1 - r0):
                    m[r0 + k] = q0 + k
            for rel in sorted(sites[g]):
                if rel in m:
                    out_sites.append((role, n, g, m[rel], rel + 1 + loc[g][1]))
    for (role, g), v in seqs.items():
        d = os.path.join(od, 'genes', role)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, g + '.fasta'), 'w') as f:
            for n, s in v:
                f.write('>%s\n%s\n' % (n, s))
    with open(os.path.join(od, 'sites.tsv'), 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['role', 'name', 'gene', 'pos', 'h37rv_pos'])
        w.writerows(out_sites)
    print({k: len(v) for k, v in seqs.items()}, 'sites', len(out_sites),
          {g: len(v) for g, v in sites.items()})


if __name__ == '__main__':
    main()
