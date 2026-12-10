#!/usr/bin/env python3
"""Select and download public RefSeq genomes for the center-selection benchmark.

For each target species, assemblies released before CUTOFF form the design pool
and assemblies released on or after CUTOFF form the held-out pool. Where a
species has fewer than two held-out assemblies, a seeded random 20% (at least
one) of its assemblies is held out instead. The avoid set holds RefSeq
reference genomes of oral Actinomycetota genera.

Output (in OUTDIR):
  accessions.tsv   species, role (design|heldout|avoid), accession, level,
                   release date
  genomes/<acc>.fna.gz
"""

import argparse
import csv
import gzip
import io
import json
import os
import random
import time
import urllib.parse
import urllib.request
import zipfile

API = 'https://api.ncbi.nlm.nih.gov/datasets/v2'
UA = 'catch-center-benchmark/0.1'

TARGET_SPECIES = [
    'Mycobacterium tuberculosis', 'Mycobacterium asiaticum',
    'Mycobacterium avium', 'Mycobacterium gordonae',
    'Mycobacterium haemophilum', 'Mycobacterium intracellulare',
    'Mycobacterium kansasii', 'Mycobacterium lentiflavum',
    'Mycobacterium malmoense', 'Mycobacterium marinum',
    'Mycobacterium scrofulaceum', 'Mycobacterium shimoidei',
    'Mycobacterium simiae', 'Mycobacterium szulgai',
    'Mycobacterium ulcerans', 'Mycobacterium xenopi',
    'Mycobacteroides abscessus', 'Mycobacteroides chelonae',
    'Mycobacteroides immunogenum', 'Mycolicibacterium fortuitum',
    'Mycolicibacterium mucogenicum', 'Mycolicibacterium neoaurum',
    'Mycolicibacterium peregrinum', 'Mycolicibacterium smegmatis',
]
AVOID_GENERA = ['Schaalia', 'Actinomyces', 'Corynebacterium', 'Rothia',
                'Cutibacterium']
REFERENCE = ('Mycobacterium tuberculosis H37Rv', 'GCF_000195955.2')
LEVEL_RANK = {'Complete Genome': 0, 'Chromosome': 1, 'Scaffold': 2,
              'Contig': 3}


def get_json(url):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError('failed: ' + url)


def reports(taxon, reference_only=False):
    """All RefSeq assembly reports for a taxon (name), following pages."""
    out, token = [], None
    while True:
        q = {'filters.assembly_source': 'refseq', 'page_size': 1000,
             'filters.exclude_atypical': 'true'}
        if reference_only:
            q['filters.reference_only'] = 'true'
        if token:
            q['page_token'] = token
        url = '%s/genome/taxon/%s/dataset_report?%s' % (
            API, urllib.parse.quote(taxon), urllib.parse.urlencode(q))
        d = get_json(url)
        for r in d.get('reports', []):
            a = r.get('assembly_info', {})
            out.append({
                'accession': r['accession'],
                'level': a.get('assembly_level', ''),
                'date': a.get('release_date', ''),
                'organism': r.get('organism', {}).get('organism_name', ''),
            })
        token = d.get('next_page_token')
        time.sleep(0.4)
        if not token:
            return out


def pick(rs, n, rng):
    """Up to n assemblies, best assembly level first, random within level."""
    rs = sorted(rs, key=lambda r: (LEVEL_RANK.get(r['level'], 9),
                                   rng.random()))
    return rs[:n]


def download(acc, dest):
    if os.path.exists(dest):
        return
    url = ('%s/genome/accession/%s/download?include_annotation_type='
           'GENOME_FASTA' % (API, acc))
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=600) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            names = [x for x in z.namelist() if x.endswith('.fna')]
            if not names:
                raise RuntimeError('no fna')
            with gzip.open(dest + '.tmp', 'wb') as f:
                for x in names:
                    f.write(z.read(x))
            os.replace(dest + '.tmp', dest)
            return
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError('download failed: ' + acc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('--cutoff', default='2025-01-01')
    p.add_argument('--n-design', type=int, default=10)
    p.add_argument('--n-heldout', type=int, default=5)
    p.add_argument('--n-avoid', type=int, default=5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--download-only', action='store_true',
        help="download the accessions already listed in accessions.tsv")
    p.add_argument('--threads', type=int, default=6)
    a = p.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.outdir, 'genomes'), exist_ok=True)

    tsv = os.path.join(a.outdir, 'accessions.tsv')
    if a.download_only:
        with open(tsv) as f:
            rows = [tuple(r) for r in list(csv.reader(f, delimiter='\t'))[1:]]
        fetch_all(rows, a)
        return
    rows = [(REFERENCE[0], 'reference', REFERENCE[1], 'Complete Genome', '')]
    for sp in TARGET_SPECIES:
        rs = [r for r in reports(sp) if r['accession'] != REFERENCE[1]]
        old = [r for r in rs if r['date'] < a.cutoff]
        new = [r for r in rs if r['date'] >= a.cutoff]
        if len(new) < 2:
            rs2 = rs[:]
            rng.shuffle(rs2)
            k = max(1, round(0.2 * len(rs2))) if len(rs2) > 1 else 0
            new, old = rs2[:k], rs2[k:]
        for r in pick(old, a.n_design, rng):
            rows.append((sp, 'design', r['accession'], r['level'], r['date']))
        for r in pick(new, a.n_heldout, rng):
            rows.append((sp, 'heldout', r['accession'], r['level'],
                         r['date']))
        print(sp, len(rs), 'design', min(len(old), a.n_design), 'heldout',
              min(len(new), a.n_heldout), flush=True)
    for g in AVOID_GENERA:
        rs = reports(g, reference_only=True) or reports(g)
        for r in pick(rs, a.n_avoid, rng):
            rows.append((g, 'avoid', r['accession'], r['level'], r['date']))
        print(g, len(rs), flush=True)

    with open(tsv, 'w') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['species', 'role', 'accession', 'level', 'release_date'])
        w.writerows(rows)
    fetch_all(rows, a)


def fetch_all(rows, a):
    from concurrent.futures import ThreadPoolExecutor
    def one(r):
        download(r[2], os.path.join(a.outdir, 'genomes', r[2] + '.fna.gz'))
        return r[2]
    with ThreadPoolExecutor(a.threads) as ex:
        for i, acc in enumerate(ex.map(one, rows)):
            print('downloaded', i + 1, len(rows), acc, flush=True)


if __name__ == '__main__':
    main()
