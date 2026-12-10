#!/usr/bin/env python3
"""Predicted off-target hybridization of probes to an avoid set.

Candidate sites come from ungapped blastn (word size 7, no masking); each site
is then extended to the full probe length and scored by its Hamming distance
(N counts as a mismatch). For each probe the output gives the smallest
number of mismatches to any avoid genome and the genus of that genome.
"""

import argparse
import csv
import gzip
import os
import subprocess
import tempfile

COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def read_fasta_any(path):
    op = gzip.open if path.endswith('.gz') else open
    seqs, name, buf = {}, None, []
    with op(path, 'rt') as f:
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


def hamming(a, b):
    if len(a) != len(b):
        return len(a)
    return sum(1 for x, y in zip(a, b) if x != y or x == 'N')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('probes')
    p.add_argument('avoid_tsv', help="accessions.tsv from fetch_genomes.py")
    p.add_argument('genome_dir')
    p.add_argument('-o', '--out', required=True)
    p.add_argument('--max-mismatches', type=int, default=20)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()

    probes = read_fasta_any(a.probes)
    genus, subj = {}, {}
    with open(a.avoid_tsv) as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t')
                if r['role'] == 'avoid']
    tmpdir = tempfile.mkdtemp()
    db = os.path.join(tmpdir, 'avoid.fna')
    with open(db, 'w') as out:
        for r in rows:
            for k, v in read_fasta_any(os.path.join(
                    a.genome_dir, r['accession'] + '.fna.gz')).items():
                key = r['accession'] + ':' + k
                genus[key] = r['species']
                subj[key] = v
                out.write('>%s\n%s\n' % (key, v))
    subprocess.run(['makeblastdb', '-in', db, '-dbtype', 'nucl', '-out', db],
                   check=True, capture_output=True)
    fmt = 'qseqid sseqid qstart qend sstart send'
    res = subprocess.run(
        ['blastn', '-task', 'blastn', '-word_size', '7', '-ungapped',
         '-dust', 'no', '-soft_masking', 'false', '-evalue', '10',
         '-max_target_seqs', '5000', '-num_threads', str(a.threads),
         '-query', a.probes, '-db', db, '-outfmt', '6 ' + fmt],
        capture_output=True, text=True, check=True).stdout
    best = {k: (len(v), '') for k, v in probes.items()}
    for line in res.splitlines():
        q, s, qs, qe, ss, se = line.split('\t')
        qs, qe, ss, se = int(qs), int(qe), int(ss), int(se)
        pr = probes[q]
        L = len(pr)
        sub = subj[s]
        if ss <= se:
            a0 = ss - qs
            site = sub[a0:a0 + L] if a0 >= 0 else ''
        else:
            # minus strand: probe position qs aligns to ss
            a0 = ss + (qs - 1) - L
            site = sub[a0:a0 + L].translate(COMP)[::-1] if a0 >= 0 else ''
        mm = hamming(pr, site)
        if mm < best[q][0]:
            best[q] = (mm, genus[s])
    with open(a.out, 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['probe', 'min_mismatches', 'genus'])
        for k, (mm, g) in best.items():
            w.writerow([k, mm if mm <= a.max_mismatches else '',
                        g if mm <= a.max_mismatches else ''])


if __name__ == '__main__':
    main()
