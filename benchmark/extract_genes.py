#!/usr/bin/env python3
"""Extract housekeeping genes from the benchmark genomes.

Query genes come from M. tuberculosis H37Rv (GCF_000195955.2). Each gene is
found in each genome by blastn (dc-megablast); the best hit with query
coverage >= MIN_QCOV is extended to the full query length and oriented to the
query strand. The 16S-23S ITS is the region between the rrs hit and the next
rrl hit downstream on the same strand (50-1,500 bp apart).

Output (in OUTDIR/genes):
  design/<gene>.fasta, heldout/<gene>.fasta; headers are
  <species>|<accession>|<gene>
  extraction.tsv: one row per genome and gene with the hit statistics
"""

import argparse
import csv
import gzip
import io
import os
import subprocess
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

UA = 'catch-center-benchmark/0.1'
REF = 'GCF_000195955.2'
# old_locus_tag (or gene name) in the H37Rv RefSeq annotation
GENES = [
    ('dnaJ', 'Rv0352'), ('groL', 'Rv0440'), ('sodA', 'Rv3846'),
    ('sodC', 'Rv0432'), ('secA1', 'Rv3240c'), ('rpoB', 'Rv0667'),
    ('rrs', 'rrs'), ('rrl', 'rrl'),
]
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def revcomp(s):
    return s.translate(COMP)[::-1]


def read_fasta(handle):
    seqs, name, buf = {}, None, []
    for line in handle:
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


def fetch_reference(outdir):
    """H37Rv genome and GFF; returns {gene: sequence}."""
    path = os.path.join(outdir, 'reference_genes.fasta')
    if os.path.exists(path):
        with open(path) as f:
            return read_fasta(f)
    url = ('https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/%s/'
           'download?include_annotation_type=GENOME_FASTA&'
           'include_annotation_type=GENOME_GFF' % REF)
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    fna = [x for x in z.namelist() if x.endswith('.fna')][0]
    gff = [x for x in z.namelist() if x.endswith('.gff')][0]
    genome = read_fasta(io.StringIO(z.read(fna).decode()))
    want = {tag: g for g, tag in GENES}
    out = {}
    for line in z.read(gff).decode().splitlines():
        if line.startswith('#'):
            continue
        f = line.split('\t')
        if len(f) < 9 or f[2] not in ('gene', 'rRNA'):
            continue
        attrs = dict(kv.split('=', 1) for kv in f[8].split(';') if '=' in kv)
        key = None
        for k in ('old_locus_tag', 'locus_tag', 'gene'):
            if attrs.get(k) in want:
                key = attrs[k]
                break
        if key in want and want[key] not in out:
            s = genome[f[0]][int(f[3]) - 1:int(f[4])]
            out[want[key]] = revcomp(s) if f[6] == '-' else s
    missing = [g for g, _ in GENES if g not in out]
    if missing:
        raise RuntimeError('reference genes not found: %s' % missing)
    with open(path, 'w') as f:
        for g, _ in GENES:
            f.write('>%s\n%s\n' % (g, out[g]))
    return out


def full_length_hit(h, contigs):
    """Extend an HSP to the full query length; return (contig, start, end,
    strand) in 0-based half-open subject coordinates."""
    qs, qe, ss, se, ql = h['qstart'], h['qend'], h['sstart'], h['send'], \
        h['qlen']
    clen = len(contigs[h['sseqid']])
    if ss <= se:
        start = ss - 1 - (qs - 1)
        end = se + (ql - qe)
        strand = '+'
    else:
        start = se - 1 - (ql - qe)
        end = ss + (qs - 1)
        strand = '-'
    return h['sseqid'], max(0, start), min(clen, end), strand


def process(args):
    acc, genome_path, ref_path, min_qcov = args
    with gzip.open(genome_path, 'rt') as f:
        contigs = read_fasta(f)
    with tempfile.NamedTemporaryFile('w', suffix='.fna', delete=False) as t:
        for k, v in contigs.items():
            t.write('>%s\n%s\n' % (k, v))
        tmp = t.name
    try:
        fmt = 'qseqid sseqid pident length qstart qend sstart send bitscore qlen'
        res = subprocess.run(
            ['blastn', '-task', 'dc-megablast', '-query', ref_path,
             '-subject', tmp, '-outfmt', '6 ' + fmt, '-evalue', '1e-10',
             '-max_target_seqs', '50'],
            capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(tmp)
    hits = {}
    for line in res.splitlines():
        v = line.split('\t')
        h = dict(zip(fmt.split(), v))
        for k in ('length', 'qstart', 'qend', 'sstart', 'send', 'qlen'):
            h[k] = int(h[k])
        h['pident'] = float(h['pident'])
        h['bitscore'] = float(h['bitscore'])
        h['qcov'] = (h['qend'] - h['qstart'] + 1) / h['qlen']
        hits.setdefault(h['qseqid'], []).append(h)
    out, rows = {}, []
    for g, _ in GENES:
        hs = sorted(hits.get(g, []), key=lambda h: -h['bitscore'])
        if not hs or hs[0]['qcov'] < min_qcov:
            rows.append((acc, g, 'not found', '', ''))
            continue
        h = hs[0]
        c, a, b, strand = full_length_hit(h, contigs)
        s = contigs[c][a:b]
        out[g] = revcomp(s) if strand == '-' else s
        rows.append((acc, g, 'found', '%.1f' % h['pident'],
                     '%.2f' % h['qcov']))
    # ITS: between the best rrs hit and the next rrl hit downstream
    its = None
    for r in sorted(hits.get('rrs', []), key=lambda h: -h['bitscore']):
        if r['qcov'] < min_qcov:
            continue
        c, a, b, strand = full_length_hit(r, contigs)
        for l in hits.get('rrl', []):
            if l['qcov'] < 0.5:
                continue
            c2, a2, b2, strand2 = full_length_hit(l, contigs)
            if c2 != c or strand2 != strand:
                continue
            if strand == '+' and 50 <= a2 - b <= 1500:
                its = contigs[c][b:a2]
            elif strand == '-' and 50 <= a - b2 <= 1500:
                its = revcomp(contigs[c][b2:a])
            if its:
                break
        if its:
            break
    if its:
        out['ITS'] = its
    rows.append((acc, 'ITS', 'found' if its else 'not found', '', ''))
    return acc, out, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datadir', help="directory from fetch_genomes.py")
    p.add_argument('--min-qcov', type=float, default=0.70)
    p.add_argument('--processes', type=int, default=8)
    a = p.parse_args()
    ref = fetch_reference(a.datadir)
    ref_path = os.path.join(a.datadir, 'reference_genes.fasta')
    with open(os.path.join(a.datadir, 'accessions.tsv')) as f:
        acc_rows = list(csv.DictReader(f, delimiter='\t'))
    acc_rows = [r for r in acc_rows if r['role'] in ('design', 'heldout')]
    species = {r['accession']: r for r in acc_rows}
    jobs = [(r['accession'], os.path.join(a.datadir, 'genomes',
             r['accession'] + '.fna.gz'), ref_path, a.min_qcov)
            for r in acc_rows]
    outdir = os.path.join(a.datadir, 'genes')
    keep = [g for g, _ in GENES if g not in ('rrs', 'rrl')] + ['ITS']
    files = {}
    for role in ('design', 'heldout'):
        os.makedirs(os.path.join(outdir, role), exist_ok=True)
        for g in keep:
            files[(role, g)] = open(os.path.join(outdir, role, g + '.fasta'),
                                    'w')
    with open(os.path.join(outdir, 'extraction.tsv'), 'w') as tsv, \
            ProcessPoolExecutor(a.processes) as ex:
        w = csv.writer(tsv, delimiter='\t')
        w.writerow(['accession', 'species', 'role', 'gene', 'status',
                    'pident', 'qcov'])
        for acc, out, rows in ex.map(process, jobs):
            r = species[acc]
            sp = r['species'].replace(' ', '_')
            for row in rows:
                w.writerow([row[0], sp, r['role']] + list(row[1:]))
            for g in keep:
                if g in out:
                    files[(r['role'], g)].write('>%s|%s|%s\n%s\n' % (
                        sp, acc, g, out[g]))
            print('done', acc, len(out), flush=True)
    for f in files.values():
        f.close()


if __name__ == '__main__':
    main()
