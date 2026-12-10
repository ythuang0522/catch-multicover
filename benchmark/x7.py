#!/usr/bin/env python3
"""X7: off-target-aware multicover with shiftable resistance-site probes.

Targets: the seven benchmark genes (all species) plus M. tuberculosis rrs and
rrl. Required depth per base: rpoB 4, groL 2, other genes 1. Each WHO 2023
group 1-2 site in M. tuberculosis rpoB, rrs and rrl must lie inside >= 4
distinct hybridizing probes, at least MARGIN nt from either probe end.

Candidates: 120-nt windows every 30 nt, plus every window (stride 1) of the
M. tuberculosis design sequences that holds a site at least MARGIN nt from
both ends ("shift" candidates).

Off-target cost: background genomes (respiratory and oral bacteria) are split
per genus into a 'cost' half, used during design, and an 'eval' half, used
only to evaluate designs. Sites come from ungapped blastn (word size 11,
HSP >= 40 bp) extended to the full probe length. For each genome the closest
site (NM <= 20) contributes a weight w(NM) taken from the observed relative
capture of off-target loci (results/high_profile/nm_mismatch_curve.csv):
1 for NM <= 10, 0.57 for 11-15, 0.38 for 16-20. A probe is flagged by the
laboratory screen when an HSP of >= 90 bp has <= 10 mismatches.

Designs (all multicover on the same candidates and hit map, m = 10):
  base          greedy on unmet demand only (current selection)
  base_screen   base order, then flagged probes that cover no site removed,
                without refilling (current practice)
  rerun         flagged non-site candidates removed before selection
  cost_<lam>    as rerun, and greedy score = gain / (1 + lam * cost)
Site-covering probes are never removed.

  tol_<alpha>   as rerun, and greedy score = gain * (1 - alpha * c / c95),
                c95 the 95th percentile of positive costs (capped at 1): a
                probe gives up at most alpha of its gain for a lower cost
  ilp           lowest-load reference (ilp_cover.py; author decision
                2026-12-05: the panel method is the cost-aware greedy
                cost_<lam>): exact ILP on the rerun candidates, lowest
                cost-half load meeting every base depth and every site's 4
                probes, then the fewest probes within 0.5% of that load;
                ordered by a greedy restricted to the set for budget prefixes.
Site-covering probes are never removed.

Options: --stride (candidate step), --site-depth-only (rpoB 1x except at
sites), --avoid (genera used for cost, screen and evaluation; others ignored),
--tag (output subfolder).

Subcommands: prep (candidates and hit maps), blast (off-target table),
run (designs and evaluation).
"""

import argparse
import csv
import heapq
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc
import ilp_cover as ic

L = bc.L
MARGIN = 15
SITE_DEPTH = 4
SITE_WEIGHT = L
GENES7 = bc.GENES
EXTRA = ['rrs', 'rrl']
W_NM = [(10, 1.0), (15, 0.57), (20, 0.38)]
COMP = str.maketrans('ACGTN', 'TGCAN')


def weight(nm):
    for cut, w in W_NM:
        if nm <= cut:
            return w
    return 0.0


DEPTH = dict(bc.DEPTH)


def load_targets(datadir, role):
    t = bc.Targets(os.path.join(datadir, 'genes', role))
    for g in EXTRA:
        for n, s in bc.read_fasta(os.path.join(datadir, 'x7', 'genes', role, g + '.fasta')):
            t.gene.append(g)
            t.name.append(n)
            t.species.append(n.split('|')[0])
            t.seq.append(s)
    t.n = len(t.seq)
    t.length = np.array([len(s) for s in t.seq])
    t.offset = np.concatenate(([0], np.cumsum(t.length)))
    t.depth = np.array([DEPTH.get(g, 1) for g in t.gene])
    return t


def load_sites(datadir, role, targets):
    idx = {n: i for i, n in enumerate(targets.name)}
    out = []
    with open(os.path.join(datadir, 'x7', 'sites.tsv')) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['role'] == role and r['name'] in idx:
                out.append((idx[r['name']], int(r['pos']), int(r['h37rv_pos'])))
    return out


def site_hits(hits, sites):
    """(site index, probe) pairs: probe hits a window holding the site with margin."""
    by_t = {}
    for k, (t, pos, _) in enumerate(sites):
        by_t.setdefault(t, []).append((k, pos))
    pairs = []
    order = np.argsort(hits['target'], kind='stable')
    tt, st, pr = hits['target'][order], hits['start'][order], hits['probe'][order]
    b = np.searchsorted(tt, np.arange(tt.max() + 2 if len(tt) else 1))
    for t, lst in by_t.items():
        if t + 1 >= len(b):
            continue
        s, p = st[b[t]:b[t + 1]], pr[b[t]:b[t + 1]]
        for k, pos in lst:
            ok = (s + MARGIN <= pos) & (pos <= s + L - 1 - MARGIN)
            for q in np.unique(p[ok]):
                pairs.append((k, int(q)))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def prep(a):
    od = os.path.join(a.outdir, a.tag)
    os.makedirs(od, exist_ok=True)
    des = load_targets(a.datadir, 'design')
    cand, cg = bc.candidates(des, a.stride)
    seen = set(cand)
    shift = np.zeros(len(cand), dtype=bool)
    for t, pos, _ in load_sites(a.datadir, 'design', des):
        s = des.seq[t]
        for st in range(max(0, pos - (L - 1 - MARGIN)), min(len(s) - L, pos - MARGIN) + 1):
            w = s[st:st + L]
            if 'N' in w or w in seen:
                continue
            seen.add(w)
            cand.append(w)
            cg.append(des.gene[t])
    shift = np.concatenate([shift, np.ones(len(cand) - len(shift), dtype=bool)])
    with open(os.path.join(od, 'candidates.fasta'), 'w') as f:
        for i, s in enumerate(cand):
            f.write('>c%d\n%s\n' % (i, s))
    json.dump({'genes': cg, 'shift': shift.tolist()}, open(os.path.join(od, 'candidates.json'), 'w'))
    hits = bc.hit_map(cand, des, a.m, probe_genes=cg)
    np.savez_compressed(os.path.join(od, 'hits_design.npz'), **hits)
    print('candidates', len(cand), 'shift', int(shift.sum()), 'hits', len(hits['probe']), flush=True)


def blast(a):
    od = os.path.join(a.outdir, a.tag)
    raw = os.path.join(od, 'blast.tsv')
    if not os.path.exists(raw):
        cmd = ('blastn -task blastn -word_size 11 -ungapped -dust no -soft_masking false '
               '-evalue 1000 -max_target_seqs 100000 -num_threads %d -query %s -db %s '
               '-outfmt "6 qseqid sseqid length mismatch qstart qend sstart send" '
               '| awk -F"\\t" \'$3>=40\' > %s.tmp && mv %s.tmp %s') % (
                   a.threads, os.path.join(od, 'candidates.fasta'), a.db, raw, raw, raw)
        subprocess.run(cmd, shell=True, check=True)
    cand = [s for i, s in enumerate(open(os.path.join(od, 'candidates.fasta')).read().split()) if i % 2]
    seq, name, buf = {}, None, []
    for line in open(a.db_fasta):
        if line[0] == '>':
            if name:
                seq[name] = ''.join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    seq[name] = ''.join(buf)
    best, flag = {}, {}
    with open(raw) as f:
        for line in f:
            q, s, ln, mm, qs, qe, ss, se = line.rstrip('\n').split('\t')
            p = int(q[1:])
            split, genus, acc = s.split('|')
            if a.avoid and genus not in a.avoid:
                continue
            g = acc.split(':')[0]
            if int(ln) >= 90 and int(mm) <= 10:
                flag[(p, split)] = True
            qs, ss, se = int(qs), int(ss), int(se)
            sub = seq[s]
            if ss <= se:
                a0 = ss - qs
                site = sub[a0:a0 + L] if a0 >= 0 else ''
            else:
                a0 = ss + (qs - 1) - L
                site = sub[a0:a0 + L].translate(COMP)[::-1] if a0 >= 0 else ''
            if len(site) != L:
                continue
            k = sum(1 for x, y in zip(cand[p], site) if x != y)
            if k <= 20:
                key = (p, split, genus, g)
                if k < best.get(key, 99):
                    best[key] = k
    cost = np.zeros((len(cand), 2))
    nm10 = np.zeros((len(cand), 2), dtype=int)
    for (p, split, genus, g), k in best.items():
        j = 0 if split == 'cost' else 1
        cost[p, j] += weight(k)
        nm10[p, j] += k <= 10
    fl = np.zeros((len(cand), 2), dtype=bool)
    for (p, split) in flag:
        fl[p, 0 if split == 'cost' else 1] = True
    np.savez_compressed(os.path.join(od, 'offtarget.npz'), cost=cost, nm10=nm10, flag=fl)
    print('candidates with cost>0 (cost, eval):', (cost > 0).sum(0), 'flagged:', fl.sum(0), flush=True)


def greedy(hits, n_probes, targets, spairs, n_sites, cost, lam, forbid, alpha=None):
    demand = np.repeat(targets.depth, targets.length).astype(np.int16)
    sdem = np.full(n_sites, SITE_DEPTH, dtype=np.int16)
    gstart = targets.offset[hits['target']] + hits['start']
    o = np.argsort(hits['probe'], kind='stable')
    ps, gs = hits['probe'][o], gstart[o]
    bnd = np.searchsorted(ps, np.arange(n_probes + 1))
    so = np.argsort(spairs[:, 1], kind='stable')
    sp_site, sp_probe = spairs[so, 0], spairs[so, 1]
    sb = np.searchsorted(sp_probe, np.arange(n_probes + 1))
    ar = np.arange(L)
    if alpha is not None:
        pos = cost[cost > 0]
        c95 = np.percentile(pos, 95) if len(pos) else 1.0
        factor = 1 - alpha * np.minimum(cost / c95, 1.0)
    else:
        factor = 1 / (1 + lam * cost)

    def bases(p):
        st = gs[bnd[p]:bnd[p + 1]]
        return np.unique((st[:, None] + ar).ravel()) if len(st) else np.zeros(0, dtype=np.int64)

    def score(p):
        b = bases(p)
        ss = sp_site[sb[p]:sb[p + 1]]
        g = int((demand[b] > 0).sum()) + SITE_WEIGHT * int((sdem[ss] > 0).sum())
        return g, b, ss

    heap = []
    for p in range(n_probes):
        if forbid[p] or bnd[p + 1] == bnd[p]:
            continue
        ub = (bnd[p + 1] - bnd[p]) * L + SITE_WEIGHT * (sb[p + 1] - sb[p])
        heap.append((-ub * factor[p], p))
    heapq.heapify(heap)
    chosen = []
    while heap:
        _, p = heapq.heappop(heap)
        g, b, ss = score(p)
        if g <= 0:
            continue
        sc = g * factor[p]
        if heap and sc < -heap[0][0] - 1e-9:
            heapq.heappush(heap, (-sc, p))
            continue
        chosen.append(p)
        demand[b[demand[b] > 0]] -= 1
        ss = ss[sdem[ss] > 0]
        sdem[ss] -= 1
    return chosen


def evaluate(order, cand, held, hsites, ot, budgets, m=10):
    probes = [cand[p] for p in order]
    genes = [None] * len(probes)
    hits = bc.hit_map(probes, held, m)
    res = bc.evaluate_budgets(hits, held, budgets, [m])
    sp = site_hits(hits, hsites)
    is7 = np.array([g in GENES7 for g in held.gene])
    sp7 = [s for s, g in zip(held.species, held.gene) if g in GENES7]
    rp = np.array([g == 'rpoB' for g in held.gene])
    cov_site = np.zeros(len(probes), dtype=bool)
    if len(sp):
        cov_site[np.unique(sp[:, 1])] = True
    rows = []
    for r in res:
        B = r['budget']
        sel_sites = sp[sp[:, 1] < B] if len(sp) else sp
        cnt = np.bincount(sel_sites[:, 0], minlength=len(hsites)) if len(sel_sites) else np.zeros(len(hsites))
        o = np.array(order[:B])
        cov7 = bc.summarize(type('T', (), {'species': sp7})(), r['frac1'][is7])[0]
        rows.append({
            'budget': B,
            'cov_mean': round(cov7, 4),
            'rpoB_depth_met': round(float(np.average(r['fract'][rp], weights=held.length[rp])), 4),
            'site_depth_met': round(float((cnt >= SITE_DEPTH).mean()), 4),
            'eval_load': round(float(ot['cost'][o, 1].sum()), 2),
            'eval_load_site_probes': round(float(ot['cost'][o, 1][cov_site[:B]].sum()), 2),
            'eval_flagged': int(ot['flag'][o, 1].sum()),
            'eval_nm10_genomes': int(ot['nm10'][o, 1].sum()),
            'site_probes': int(cov_site[:B].sum()),
        })
    return rows


def run(a):
    od = os.path.join(a.outdir, a.tag)
    des = load_targets(a.datadir, 'design')
    held = load_targets(a.datadir, 'heldout')
    cand = [s for i, s in enumerate(open(os.path.join(od, 'candidates.fasta')).read().split()) if i % 2]
    hits = dict(np.load(os.path.join(od, 'hits_design.npz')))
    ot = dict(np.load(os.path.join(od, 'offtarget.npz')))
    dsites = load_sites(a.datadir, 'design', des)
    hsites = load_sites(a.datadir, 'heldout', held)
    spairs = site_hits(hits, dsites)
    protected = np.zeros(len(cand), dtype=bool)
    protected[np.unique(spairs[:, 1])] = True
    flagged = ot['flag'][:, 0] & ~protected
    none = np.zeros(len(cand), dtype=bool)
    designs = {}
    base = greedy(hits, len(cand), des, spairs, len(dsites), ot['cost'][:, 0], 0.0, none)
    designs['base'] = base
    designs['base_screen'] = [p for p in base if not flagged[p]]
    designs['rerun'] = greedy(hits, len(cand), des, spairs, len(dsites), ot['cost'][:, 0], 0.0, flagged)
    for lam in a.lams:
        designs['cost_%g' % lam] = greedy(hits, len(cand), des, spairs, len(dsites), ot['cost'][:, 0], lam, flagged)
    for al in a.alphas:
        designs['tol_%g' % al] = greedy(hits, len(cand), des, spairs, len(dsites), ot['cost'][:, 0], 0.0, flagged,
                                        alpha=al)
    ilp_info = None
    if not a.no_ilp:
        allowed = ~flagged
        A, rhs, _ = ic.build(hits, des, allowed, spairs, SITE_DEPTH, L)
        sel, ilp_info = ic.solve(A, rhs, allowed, ot['cost'][:, 0], 'load', time_limit=a.ilp_time)
        outside = np.ones(len(cand), dtype=bool)
        outside[sel] = False
        designs['ilp'] = ic.order_set(sel, lambda s: greedy(hits, len(cand), des, spairs, len(dsites),
                                                            ot['cost'][:, 0], 0.0, outside))
        print('ilp', {k: v for k, v in ilp_info.items() if k != 'message'}, flush=True)
    json.dump({k: [int(x) for x in v] for k, v in designs.items()}, open(os.path.join(od, 'orders.json'), 'w'))
    out = []
    for k, order in designs.items():
        budgets = sorted(set([b for b in range(250, len(order), 250)] + [len(order)]))
        for r in evaluate(order, cand, held, hsites, ot, budgets):
            r['design'] = k
            r['full'] = len(order)
            out.append(r)
        print(k, len(order), out[-1], flush=True)
    keys = ['design', 'full', 'budget', 'cov_mean', 'rpoB_depth_met', 'site_depth_met', 'eval_load',
            'eval_load_site_probes', 'eval_flagged', 'eval_nm10_genomes', 'site_probes']
    with open(os.path.join(od, 'x7.tsv'), 'w') as f:
        w = csv.DictWriter(f, keys, delimiter='\t')
        w.writeheader()
        w.writerows(out)
    meta = {'candidates': len(cand), 'protected_candidates': int(protected.sum()),
            'flagged_candidates_cost': int(ot['flag'][:, 0].sum()), 'flagged_removed': int(flagged.sum()),
            'design_sites': len(dsites), 'heldout_sites': len(hsites)}
    if ilp_info:
        meta['ilp'] = {k: v for k, v in ilp_info.items() if k != 'message'}
    json.dump(meta, open(os.path.join(od, 'x7_meta.json'), 'w'), indent=1)
    print(meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['prep', 'blast', 'run'])
    p.add_argument('datadir')
    p.add_argument('outdir')
    p.add_argument('--m', type=int, default=10)
    p.add_argument('--db')
    p.add_argument('--db-fasta')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--lams', type=float, nargs='*', default=[0.25, 1, 4])
    p.add_argument('--alphas', type=float, nargs='*', default=[])
    p.add_argument('--stride', type=int, default=30)
    p.add_argument('--site-depth-only', action='store_true')
    p.add_argument('--avoid', nargs='*', default=None)
    p.add_argument('--tag', default='x7')
    p.add_argument('--no-ilp', action='store_true', help='skip the ILP design (panel method)')
    p.add_argument('--ilp-time', type=float, default=600, help='time limit per ILP stage, seconds')
    a = p.parse_args()
    if a.site_depth_only:
        DEPTH.pop('rpoB', None)
    {'prep': prep, 'blast': blast, 'run': run}[a.cmd](a)


if __name__ == '__main__':
    main()
