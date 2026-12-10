#!/usr/bin/env python3
"""X1 and X5b with the ILP panel method and the 2026-12-04 depth rule.

Depth rule (author, 2026-12-04): rpoB 1x except at WHO 2023 group 1-2
resistance positions in M. tuberculosis rpoB, where each position needs 4
distinct probes holding it at least MARGIN nt from either end; groL 2x; other
genes 1x. Sites come from x7_targets.py (DATADIR/x7/sites.tsv).

Candidate pool (all our methods): 120-nt windows every 30 nt of the design
sequences plus every window that holds a design site with margin ("shift"
candidates, as in x7.py). Hit map: m = 10, same gene only.

Methods
  ILP      lowest-load reference (ilp_cover.solve, objective 'load'): full coverage at
           the lowest off-target load, then the fewest probes within 0.5% of
           it. Load per candidate = the cost half of the x7a background table
           (11 oral and respiratory genera; run2/x7a/offtarget.npz), looked up
           by sequence. Ordered for budget prefixes by the greedy restricted
           to the ILP set. With --betas, the objective adds beta / s_p per
           probe (s_p = number of design species the candidate matches): a
           fixed charge beta per probe shared among the species it serves
           (labels ILP for beta 0, ILPb<beta> otherwise). With --budget-ilp,
           each budget below the full size is solved directly
           (ilp_cover.solve_budget), started from the better of the G2 and
           ILP prefixes of that size (label ILPbudget).
  G2       greedy multicover with the same rule and pool (x7.greedy), ordered
  GL<lam>  panel method (author decision, 2026-12-05): the same greedy with the
           off-target cost, gain / (1 + lam * cost) (--lams), ordered
  P1, P4, M0           earlier ordered lists (run2/ordered), re-evaluated
  catch_m10_c1.00, syotti_d10_c1.00, olta_d10   published designs, re-evaluated

X5b: leave one species out; ILP (full coverage) and G2 designed on the
remaining design sequences (pool and sites without that species); P1 greedy
set cover; published tools reuse the designs in run2/x45/x5_<species>/.

Metrics (hybridization to either strand, m = 5 and 10): species-balanced mean
coverage, 10th percentile, worst species; share at required depth (mean over
sequences, species-balanced); groL at 2x; share of sites with >= 4 probes
holding the site with margin.

Usage: x1x5_ilp.py {x1,x5} DATADIR RUN2DIR [--workers 3] [--time 300]
       [--betas 0,0.1] [--lams 0.3,1] [--out DIR] [--ilp-only] [--budget-ilp]
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_core as bc  # noqa: E402
import ilp_cover as ic  # noqa: E402
import x7  # noqa: E402

RULE = {'groL': 2}
bc.DEPTH.clear()
bc.DEPTH.update(RULE)
L, MARGIN, SITE_DEPTH, M = bc.L, x7.MARGIN, x7.SITE_DEPTH, 10
BUDGETS = [100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000]
EXTERNAL = ['catch_m10_c1.00', 'syotti_d10_c1.00', 'olta_d10']
ORDERED = ['P1', 'P4', 'M0']


def load_cost(run2, tag='x7a'):
    d = os.path.join(run2, tag)
    seqs = [s for i, s in enumerate(open(os.path.join(d, 'candidates.fasta')).read().split()) if i % 2]
    c = np.load(os.path.join(d, 'offtarget.npz'))['cost']
    return {s: (float(a), float(b)) for s, (a, b) in zip(seqs, c)}


def cost_of(cand, cmap):
    c = np.array([cmap.get(s, (np.nan, np.nan)) for s in cand])
    missing = int(np.isnan(c[:, 0]).sum())
    return np.nan_to_num(c), missing


def ilp_design(hits, des, cand, spairs, dsites, cost, tl, beta=0.0):
    allowed = np.ones(len(cand), dtype=bool)
    A, rhs, _ = ic.build(hits, des, allowed, spairs, SITE_DEPTH, L)
    pen = None
    if beta:
        pen = beta / np.maximum(ic.species_breadth(hits, des, len(cand)), 1)
    sel, info = ic.solve(A, rhs, allowed, cost, 'load', penalty=pen, time_limit=tl)
    info['beta'] = beta
    info['mean_species_per_probe'] = round(float(ic.species_breadth(hits, des, len(cand))[sel].mean()), 3)
    outside = np.ones(len(cand), dtype=bool)
    outside[sel] = False
    order = ic.order_set(sel, lambda s: x7.greedy(hits, len(cand), des, spairs, len(dsites), cost, 0.0, outside))
    return order, {k: v for k, v in info.items() if k != 'message'}


def sites_for(datadir, targets, roles=('design', 'heldout')):
    out = []
    for r in roles:
        out += x7.load_sites(datadir, r, targets)
    return out


def pool(des, dsites, stride=30):
    cand, cg = bc.candidates(des, stride)
    seen = set(cand)
    for t, pos, _ in dsites:
        s = des.seq[t]
        for st in range(max(0, pos - (L - 1 - MARGIN)), min(len(s) - L, pos - MARGIN) + 1):
            w = s[st:st + L]
            if 'N' in w or w in seen:
                continue
            seen.add(w)
            cand.append(w)
            cg.append(des.gene[t])
    return cand, cg


def metrics(probes, test, tsites, budgets):
    """Rows of metrics for the first B probes, for each B and m in (5, 10)."""
    hits = bc.hit_map(probes[:max(budgets)], test, M, both_strands=True, chunk=3000)
    out = []
    g = [i for i, x in enumerate(test.gene) if x == 'groL']
    for r in bc.evaluate_budgets(hits, test, budgets, [5, 10]):
        keep = (hits['mm'] <= r['m']) & (hits['probe'] < r['budget'])
        sub = {k: v[keep] for k, v in hits.items()}
        site = np.nan
        if tsites:
            sp = x7.site_hits(sub, tsites)
            cnt = np.bincount(sp[:, 0], minlength=len(tsites)) if len(sp) else np.zeros(len(tsites))
            site = float((cnt >= SITE_DEPTH).mean())
        cov = bc.summarize(test, r['frac1'])
        out.append({'budget': r['budget'], 'm': r['m'], 'cov_mean': cov[0], 'cov_p10': cov[1],
                    'cov_worst_species': cov[2], 'depth_met': bc.summarize(test, r['fract'])[0],
                    'groL_2x': bc.summarize(test.subset(g), r['fract'][g])[0] if g else np.nan,
                    'site_4x': site})
    return out


def label(beta):
    return 'ILP' if not beta else 'ILPb%g' % beta


def _budget_job(args):
    A, rhs, w, n_base, allowed, B, x0, cost, tl = args
    return ic.solve_budget(A, rhs, w, n_base, allowed, B, x0=x0, cost=cost, time_limit=tl, gap=5e-3)


def x1(a):
    od = os.path.join(a.run2, a.out or 'x1_ilp')
    os.makedirs(od, exist_ok=True)
    des = bc.Targets(os.path.join(a.datadir, 'genes', 'design'))
    held = bc.Targets(os.path.join(a.datadir, 'genes', 'heldout'))
    dsites = x7.load_sites(a.datadir, 'design', des)
    hsites = x7.load_sites(a.datadir, 'heldout', held)
    t0 = time.time()
    cand, cg = pool(des, dsites)
    hits = bc.hit_map(cand, des, M, probe_genes=cg)
    spairs = x7.site_hits(hits, dsites)
    cost, missing = cost_of(cand, load_cost(a.run2))
    log = {'candidates': len(cand), 'cost_missing': missing, 'design_sites': len(dsites),
           'heldout_sites': len(hsites), 'prep_seconds': round(time.time() - t0, 1)}
    print(log, flush=True)
    orders = {}
    for beta in a.betas:
        orders[label(beta)], log[label(beta).lower()] = ilp_design(hits, des, cand, spairs, dsites, cost[:, 0],
                                                                   a.time, beta)
        print(label(beta), log[label(beta).lower()], flush=True)
    g2 = x7.greedy(hits, len(cand), des, spairs, len(dsites), np.zeros(len(cand)), 0.0,
                   np.zeros(len(cand), dtype=bool))
    orders['G2'] = g2
    for lam in a.lams:
        orders['GL%g' % lam] = x7.greedy(hits, len(cand), des, spairs, len(dsites), cost[:, 0], lam,
                                         np.zeros(len(cand), dtype=bool))
        print('GL%g' % lam, len(orders['GL%g' % lam]), flush=True)
    sb = ic.species_breadth(hits, des, len(cand))
    for nm, o in orders.items():
        log[nm + '_full'] = {'probes': len(o), 'load_cost_half': round(float(cost[o, 0].sum()), 1),
                             'load_eval_half': round(float(cost[o, 1].sum()), 1),
                             'mean_species_per_probe': round(float(sb[o].mean()), 3)}
    print(log, flush=True)
    lists = [(nm, None, [cand[i] for i in o], True) for nm, o in orders.items()]
    if a.budget_ilp:
        allowed = np.ones(len(cand), dtype=bool)
        A, rhs, n_base, w = ic.build(hits, des, allowed, spairs, SITE_DEPTH, L, weights=True)
        wt = w.copy()
        wt[n_base:] = L
        ref = orders[label(a.betas[0])]

        def units(idx):
            x = np.zeros(len(cand))
            x[idx] = 1
            return float(wt @ np.minimum(A @ x, rhs))

        jobs = []
        for B in [B for B in BUDGETS if B < len(ref)]:
            x0 = max((g2[:B], ref[:B]), key=units)
            jobs.append((A, rhs, w, n_base, allowed, B, np.array(x0), cost[:, 0], a.time))
        with ProcessPoolExecutor(a.workers) as ex:
            for job, (sel, inf) in zip(jobs, ex.map(_budget_job, jobs)):
                B = job[5]
                inf['units_G2_prefix'], inf['units_ILP_prefix'] = units(g2[:B]), units(ref[:B])
                log['ilp_B%d' % B] = inf
                print('budget', B, inf, flush=True)
                o = ic.order_set(sel, lambda s: x7.greedy(hits, len(cand), des, spairs, len(dsites), cost[:, 0],
                                                          0.0, ~np.isin(np.arange(len(cand)), s)))
                lists.append(('ILPbudget', B, [cand[i] for i in o], False))
    for nm, B, pr, _ in lists:
        bc.write_fasta(os.path.join(od, '%s%s.fasta' % (nm, '' if B is None else '_B%d' % B)), pr, nm)
    json.dump(log, open(os.path.join(od, 'log.json'), 'w'), indent=1, default=str)
    for nm in ([] if a.ilp_only else ORDERED):
        lists.append((nm, None, [s for _, s in bc.read_fasta(os.path.join(a.run2, 'ordered', nm + '.fasta'))], True))
    for nm in ([] if a.ilp_only else EXTERNAL):
        lists.append((nm, None, [s for _, s in bc.read_fasta(os.path.join(a.run2, 'external', nm + '.fasta'))
                                 if len(s) == L], False))
    keys = ['list', 'role', 'n_probes', 'budget', 'm', 'cov_mean', 'cov_p10', 'cov_worst_species',
            'depth_met', 'groL_2x', 'site_4x']
    with open(os.path.join(od, 'curves.tsv'), 'w') as f:
        wr = csv.DictWriter(f, keys, delimiter='\t')
        wr.writeheader()
        for nm, B, pr, ordered in lists:
            for role, t, ts in (('heldout', held, hsites), ('design', des, dsites)):
                bud = ([b for b in BUDGETS if b < len(pr)] + [len(pr)]) if ordered else [len(pr)]
                for r in metrics(pr, t, ts, bud):
                    r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                    wr.writerow(dict(r, list=nm, role=role, n_probes=min(r['budget'], len(pr))))
                f.flush()
            print('evaluated', nm, B, len(pr), flush=True)


def _fold(args):
    datadir, run2, sp, tl, betas, ilp_only, lams = args
    bc.DEPTH.clear()
    bc.DEPTH.update(RULE)
    des = bc.Targets(os.path.join(datadir, 'genes', 'design'))
    held = bc.Targets(os.path.join(datadir, 'genes', 'heldout'))
    train = des.subset([i for i, x in enumerate(des.species) if x != sp])
    test = des.subset([i for i, x in enumerate(des.species) if x == sp])
    h2 = held.subset([i for i, x in enumerate(held.species) if x == sp])
    for k in ('gene', 'name', 'species', 'seq'):
        getattr(test, k).extend(getattr(h2, k))
    test = test.subset(list(range(len(test.seq))))
    trs = x7.load_sites(datadir, 'design', train)
    tes = sites_for(datadir, test)
    cand, cg = pool(train, trs)
    hits = bc.hit_map(cand, train, M, probe_genes=cg)
    spairs = x7.site_hits(hits, trs)
    cost, missing = cost_of(cand, load_cost(run2))
    designs, info, loads = {}, {}, {}
    for beta in betas:
        order, info[label(beta)] = ilp_design(hits, train, cand, spairs, trs, cost[:, 0], tl, beta)
        info[label(beta)]['cost_missing'] = missing
        designs[label(beta)] = [cand[i] for i in order]
        loads[label(beta)] = (float(cost[order, 0].sum()), float(cost[order, 1].sum()))
    for lam in lams:
        o = x7.greedy(hits, len(cand), train, spairs, len(trs), cost[:, 0], lam, np.zeros(len(cand), dtype=bool))
        designs['GL%g' % lam] = [cand[i] for i in o]
        loads['GL%g' % lam] = (float(cost[o, 0].sum()), float(cost[o, 1].sum()))
    if not ilp_only:
        g2 = x7.greedy(hits, len(cand), train, spairs, len(trs), np.zeros(len(cand)), 0.0,
                       np.zeros(len(cand), dtype=bool))
        designs['G2'] = [cand[i] for i in g2]
        loads['G2'] = (float(cost[g2, 0].sum()), float(cost[g2, 1].sum()))
        designs['P1'] = [cand[i] for i in bc.greedy_order(hits, len(cand), train, False)]
    for tool in (() if ilp_only else ('catch', 'syotti', 'olta')):
        fp = os.path.join(run2, 'x45', 'x5_' + sp, tool + '.fasta')
        if os.path.exists(fp):
            designs[tool] = [s for _, s in bc.read_fasta(fp) if len(s) == L]
    rows = []
    for meth, pr in designs.items():
        for r in metrics(pr, test, tes, [len(pr)]):
            ld = loads.get(meth, (np.nan, np.nan))
            rows.append(dict(r, species=sp, method=meth, probes=len(pr), n_sequences=test.n,
                             n_sites=len(tes), load_cost_half=ld[0], load_eval_half=ld[1]))
    return sp, rows, info


def x5(a):
    od = os.path.join(a.run2, a.out or 'x5_ilp')
    os.makedirs(od, exist_ok=True)
    des = bc.Targets(os.path.join(a.datadir, 'genes', 'design'))
    species = sorted(set(des.species))
    keys = ['species', 'method', 'probes', 'm', 'n_sequences', 'n_sites', 'cov_mean', 'cov_p10',
            'cov_worst_species', 'depth_met', 'groL_2x', 'site_4x', 'load_cost_half', 'load_eval_half']
    log = {}
    with open(os.path.join(od, 'x5b.tsv'), 'w') as f, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(f, keys, delimiter='\t', extrasaction='ignore')
        wr.writeheader()
        for sp, rows, info in ex.map(_fold, [(a.datadir, a.run2, s, a.time, a.betas, a.ilp_only, a.lams)
                                             for s in species]):
            for r in rows:
                wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
            f.flush()
            log[sp] = info
            print('x5', sp, {k: (v.get('probes'), v.get('optimal'), v.get('stage2_optimal')) for k, v in info.items()},
                  flush=True)
    json.dump(log, open(os.path.join(od, 'log.json'), 'w'), indent=1, default=str)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['x1', 'x5'])
    p.add_argument('datadir')
    p.add_argument('run2')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--time', type=float, default=300, help='ILP time limit per solve, seconds')
    p.add_argument('--budget-ilp', action='store_true', help='also solve each X1 budget directly')
    p.add_argument('--betas', type=lambda v: [float(x) for x in v.split(',') if x], default=[0.0],
                   help="breadth weights beta (comma-separated); 0 = load only; '' = no ILP design")
    p.add_argument('--lams', type=lambda v: [float(x) for x in v.split(',') if x], default=[],
                   help='off-target weights lambda of the cost-aware greedy (comma-separated)')
    p.add_argument('--out', help='output subdirectory of RUN2DIR (default x1_ilp / x5_ilp)')
    p.add_argument('--ilp-only', action='store_true',
                   help='skip the reference designs (G2 is kept in x1; GL designs are kept)')
    a = p.parse_args()
    {'x1': x1, 'x5': x5}[a.cmd](a)


if __name__ == '__main__':
    main()
