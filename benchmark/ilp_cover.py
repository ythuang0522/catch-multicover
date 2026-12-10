#!/usr/bin/env python3
"""Exact multicover probe selection by integer linear programming (ILP).

Support for the panel method (author decision, 2026-12-05): the panel selects
probes with the cost-aware greedy (x7.greedy); this ILP gives the lowest-load
reference design and bounds the greedy at fixed probe budgets.

Constraints
  Base rows: each target is cut into maximal segments that share one set of
  covering candidates (hits at <= m mismatches, after removing forbidden
  candidates). Identical (depth, candidate set) rows are merged. A row needs
  min(required depth of the target, number of covering candidates) distinct
  selected probes, so a base that no candidate can reach to full depth is
  covered as deeply as the pool allows (the greedy did the same).
  Site rows: each resistance site needs min(site_depth, number of candidates
  that hold the site with margin) distinct selected probes.

Objectives (x_p in {0, 1})
  'load'    minimize sum((cost_p + penalty_p) x_p) + eps * sum(x_p): lowest
            off-target load, plus an optional per-probe penalty (e.g. the
            breadth term beta / s_p, s_p = number of design species the probe
            matches; see species_breadth); optional sum(x_p) <= budget. Then
            (lexicographic, default) the fewest probes whose objective stays
            within load_tol (0.5%) of that optimum, started from the stage-1
            solution.
  'probes'  minimize sum(x_p) + eps * sum(cost_p x_p): fewest probes, ties
            broken towards lower load.
  solve_budget: at most B probes, maximum multicover (the greedy's gain,
            optimized jointly), started from a given feasible selection
            (e.g. the greedy's first B probes), so it is never worse than it.

Solved with HiGHS through highspy (warm starts); the LP relaxation is a lower
bound and is reported with each solution.
"""

import time

import numpy as np
import scipy.sparse as sps
from scipy.optimize import linprog

L = 120


def _highs(c, A, lo, hi, ub, integer, maximize=False, x0=None, time_limit=600, gap=1e-3, lb=None):
    """min (or max) c.x subject to lo <= A x <= hi, lb (default 0) <= x <= ub, with HiGHS.

    x0: a feasible start (warm start). Returns (x or None, info).
    """
    import highspy
    A = sps.csc_matrix(A)
    n, m = A.shape[1], A.shape[0]
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_ = np.zeros(n) if lb is None else np.asarray(lb, dtype=float)
    lp.col_upper_ = np.asarray(ub, dtype=float)
    lp.row_lower_ = np.where(np.isfinite(lo), lo, -highspy.kHighsInf).astype(float)
    lp.row_upper_ = np.where(np.isfinite(hi), hi, highspy.kHighsInf).astype(float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous
                       for i in integer]
    lp.sense_ = highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('time_limit', float(time_limit))
    h.setOptionValue('mip_rel_gap', float(gap))
    h.passModel(lp)
    if x0 is not None:
        sol = highspy.HighsSolution()
        sol.col_value = list(np.asarray(x0, dtype=float))
        sol.value_valid = True
        h.setSolution(sol)
    t0 = time.time()
    h.run()
    st = h.getModelStatus()
    inf = h.getInfo()
    ok = inf.primal_solution_status == 2
    x = np.array(h.getSolution().col_value) if ok else None
    return x, {'seconds': round(time.time() - t0, 1), 'status': h.modelStatusToString(st),
               'optimal': st == highspy.HighsModelStatus.kOptimal, 'mip_gap': float(inf.mip_gap),
               'obj_value': float(inf.objective_function_value) if ok else None,
               'dual_bound': float(inf.mip_dual_bound)}


def build(hits, targets, allowed, spairs=None, site_depth=4, length=L, weights=False):
    """Constraint matrix A (rows x candidates) and right-hand side.

    With weights=True also returns the number of target bases merged into each
    base row (site rows get 0), for the budgeted objective in solve_budget.
    """
    keep = allowed[hits['probe']]
    T, S, P = hits['target'][keep], hits['start'][keep], hits['probe'][keep]
    o = np.lexsort((S, T))
    T, S, P = T[o], S[o], P[o]
    bnd = np.searchsorted(T, np.arange(targets.n + 1))
    rows, nb = {}, {}
    for t in range(targets.n):
        s, p = S[bnd[t]:bnd[t + 1]], P[bnd[t]:bnd[t + 1]]
        if not len(s):
            continue
        br = np.unique(np.concatenate([s, np.minimum(s + length, targets.length[t])]))
        for x, x1 in zip(br[:-1], br[1:]):
            cov = np.unique(p[(s <= x) & (s + length > x)])
            if len(cov):
                key = (min(int(targets.depth[t]), len(cov)), cov.tobytes())
                rows.setdefault(key, cov)
                nb[key] = nb.get(key, 0) + int(x1 - x)
    ri, rj, rhs, w = [], [], [], []
    for k, (key, cov) in enumerate(rows.items()):
        ri += [k] * len(cov)
        rj += cov.tolist()
        rhs.append(key[0])
        w.append(nb[key])
    n_base = len(rhs)
    if spairs is not None and len(spairs):
        by_site = {}
        for k, q in spairs:
            if allowed[q]:
                by_site.setdefault(int(k), set()).add(int(q))
        for k, qs in enumerate(by_site.values()):
            ri += [n_base + k] * len(qs)
            rj += sorted(qs)
            rhs.append(min(site_depth, len(qs)))
            w.append(0)
    A = sps.csr_matrix((np.ones(len(ri)), (ri, rj)), shape=(len(rhs), len(allowed)))
    A.sum_duplicates()
    A.data[:] = 1
    if weights:
        return A, np.array(rhs, dtype=float), n_base, np.array(w, dtype=float)
    return A, np.array(rhs, dtype=float), n_base


def solve_budget(A, rhs, w, n_base, allowed, budget, x0=None, cost=None, mu=1.0, site_weight=L,
                 time_limit=600, gap=1e-3):
    """Best coverage with at most `budget` probes (maximum multicover).

    Maximizes sum over base rows of w_r * y_r plus site_weight * y_s over site
    rows, with y_r <= (selected probes covering row r) and y_r <= required depth:
    the greedy's gain (one unit per base and unmet depth, a site unit worth
    site_weight bases), optimized jointly instead of one probe at a time; minus
    mu * off-target load (a tie-break: one load unit is worth mu bases).
    x0: indices of a feasible start with <= budget probes (e.g. the greedy's
    first `budget` probes), so the result covers at least as much.
    """
    n, R = A.shape[1], A.shape[0]
    wt = np.asarray(w, dtype=float).copy()
    wt[n_base:] = site_weight
    cost = np.zeros(n) if cost is None else np.asarray(cost, dtype=float)
    c = np.concatenate([-mu * cost, wt])
    M = sps.vstack([sps.hstack([-A, sps.identity(R, format='csr')]),
                    sps.csr_matrix(np.concatenate([np.ones(n), np.zeros(R)]).reshape(1, -1))], format='csr')
    lo = np.full(R + 1, -np.inf)
    hi = np.concatenate([np.zeros(R), [budget]])
    ub = np.concatenate([allowed.astype(float), rhs])
    start = None
    if x0 is not None:
        xs = np.zeros(n)
        xs[np.asarray(x0, dtype=int)] = 1
        start = np.concatenate([xs, np.minimum(A @ xs, rhs)])
        start_units = float(wt @ start[n:])
    x, info = _highs(c, M, lo, hi, ub, np.r_[np.ones(n), np.zeros(R)], maximize=True, x0=start,
                     time_limit=time_limit, gap=gap)
    if x is None:
        raise RuntimeError('budget ILP found no solution: %s' % info['status'])
    sel = np.where(np.round(x[:n]) > 0)[0]
    info.update(budget=budget, probes=int(len(sel)), covered_units=float(wt @ np.minimum(A @ np.round(x[:n]), rhs)),
                total_units=float(wt @ rhs), load=float(cost[sel].sum()))
    if x0 is not None:
        info['start_units'] = start_units
        info['start_load'] = float(cost[np.asarray(x0, dtype=int)].sum())
    return sel, info


def solve(A, rhs, allowed, cost=None, objective='load', budget=None, eps=1e-3, penalty=None,
          time_limit=600, gap=1e-3, lp_bound=True, lexicographic=True, load_tol=0.005):
    """Selected candidate indices and solver information.

    penalty: optional per-candidate term added to the 'load' objective (e.g.
    beta / s_p); info reports the load and the penalty separately.
    """
    n = A.shape[1]
    cost = np.zeros(n) if cost is None else np.asarray(cost, dtype=float)
    pen = np.zeros(n) if penalty is None else np.asarray(penalty, dtype=float)
    obj = cost + pen
    c = obj + eps if objective == 'load' else 1 + eps * cost
    rows, lo, hi = A, rhs, np.full(len(rhs), np.inf)
    if budget is not None:
        rows = sps.vstack([A, sps.csr_matrix(np.ones((1, n)))], format='csr')
        lo, hi = np.r_[rhs, 0], np.r_[hi, budget]
    ub = allowed.astype(float)
    info = {'objective': objective, 'budget': budget}
    if lp_bound:
        Aub = -A if budget is None else sps.vstack([-A, sps.csr_matrix(np.ones((1, n)))])
        bub = -rhs if budget is None else np.concatenate([-rhs, [budget]])
        lp = linprog(c, A_ub=Aub, b_ub=bub, bounds=np.column_stack([np.zeros(n), ub]), method='highs')
        info['lp_bound'] = float(lp.fun) if lp.status == 0 else None
    x, i1 = _highs(c, rows, lo, hi, ub, np.ones(n), time_limit=time_limit, gap=gap)
    info.update(i1)
    if x is None:
        raise RuntimeError('ILP found no solution: %s' % i1['status'])
    sel = np.where(np.round(x) > 0)[0]
    info.update(probes=int(len(sel)), load=float(cost[sel].sum()), penalty=float(pen[sel].sum()))
    if objective == 'load' and lexicographic:
        # Stage 2: fewest probes whose objective stays within load_tol of the stage-1 optimum,
        # started from the stage-1 solution. The eps tie-break alone is weaker than the MIP gap.
        cap = float(obj[sel].sum()) * (1 + load_tol) + 1e-6
        rows2 = sps.vstack([rows, sps.csr_matrix(obj.reshape(1, -1))], format='csr')
        x0 = np.zeros(n)
        x0[sel] = 1
        x2, i2 = _highs(1 + eps * obj, rows2, np.r_[lo, -np.inf], np.r_[hi, cap], ub, np.ones(n), x0=x0,
                        time_limit=time_limit, gap=gap)
        if x2 is not None:
            sel2 = np.where(np.round(x2) > 0)[0]
            if len(sel2) <= len(sel):
                sel = sel2
        info.update(stage2_seconds=i2['seconds'], stage2_optimal=i2['optimal'], stage2_gap=i2['mip_gap'],
                    probes=int(len(sel)), load=float(cost[sel].sum()), penalty=float(pen[sel].sum()),
                    load_tol=load_tol)
    return sel, info


def species_breadth(hits, targets, n):
    """Number of distinct species of `targets` each candidate matches (in the hit map)."""
    sp = {s: i for i, s in enumerate(sorted(set(targets.species)))}
    tsp = np.array([sp[s] for s in targets.species])
    pairs = np.unique(np.column_stack([hits['probe'], tsp[hits['target']]]), axis=0)
    return np.bincount(pairs[:, 0], minlength=n)


def order_set(selected, greedy_fn):
    """Order an ILP set for prefix (budget) evaluation: greedy restricted to the set."""
    order = greedy_fn(selected)
    seen = set(int(p) for p in order)
    rest = [int(p) for p in selected if int(p) not in seen]
    return [int(p) for p in order] + rest
