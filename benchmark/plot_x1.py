#!/usr/bin/env python3
"""Figure B1 draft: held-out coverage and required depth against probe budget.

Ordered lists (tiling, random, P1, P4) are drawn as lines over budgets;
published designers as points at each setting, joined along their Pareto
front (largest value at no more probes). Evaluation: held-out sequences,
hybridization at m = 10.
"""

import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, MUTED, GRID, SURF = '#1d1d1b', '#6b6a63', '#e6e5df', '#fcfcfb'
SERIES = [  # key, label, color, marker
    ('M0', 'Naive tiling', '#2a78d6', 'o'),
    ('catch', 'CATCH', '#eb6834', 's'),
    ('syotti', 'Syotti', '#1baf7a', '^'),
    ('olta', 'OLTA', '#eda100', 'D'),
    ('P1', 'Set cover, exact hit map', '#e87ba4', 'v'),
    ('P4', 'Panel method (consensus + multicover)', '#6250d6', 'P'),
]
PANEL_BUDGET = 2228


def load(path, m=10, role='heldout'):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['role'] == role and int(r['m']) == m:
                rows.append(r)
    return rows


def pareto(pts):
    pts = sorted(pts)
    out, best = [], -1
    for x, y in pts:
        if y > best:
            out.append((x, y))
            best = y
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('curves')
    p.add_argument('-o', '--out', required=True)
    a = p.parse_args()
    rows = load(a.curves)
    plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURF)
    panels = (('cov_mean', 'a  Held-out coverage at a fixed probe budget',
               'Share of held-out bases covered (≥1 probe)'),
              ('rpoB_depth_met', 'b  rpoB bases at the required depth (4x)',
               'Share of rpoB bases with ≥4 probes'))
    for ax, (col, title, ylab) in zip(axes, panels):
        ax.set_facecolor(SURF)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        # random-order control as a recessive reference
        rr = sorted((int(r['n_probes']), float(r[col])) for r in rows
                    if r['list'] == 'M4')
        ax.plot(*zip(*rr), color=MUTED, lw=1.2, ls=(0, (2, 2)),
                label='Random candidates (control)')
        for key, lab, c, mk in SERIES:
            if key in ('M0', 'P1', 'P4'):
                pts = sorted((int(r['n_probes']), float(r[col])) for r in rows
                             if r['list'] == key)
                ax.plot(*zip(*pts), color=c, lw=2, marker=mk, ms=4.5,
                        label=lab, mec=SURF, mew=0.8)
            else:
                pts = [(int(r['n_probes']), float(r[col])) for r in rows
                       if r['list'].startswith(key + '_')]
                ax.scatter(*zip(*pts), color=c, marker=mk, s=28, zorder=3,
                           edgecolor=SURF, linewidth=0.8, label=lab)
                pf = pareto(pts)
                ax.plot(*zip(*pf), color=c, lw=1.2, alpha=0.8)
        ax.axvline(PANEL_BUDGET, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(PANEL_BUDGET + 40, 0.03, 'panel housekeeping\nprobes (2,228)',
                color=MUTED, fontsize=8)
        ax.set_xlim(0, 4500)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('Probe budget (number of probes)')
        ax.set_ylabel(ylab)
        ax.set_title(title, loc='left', color=INK, fontsize=10.5,
                     fontweight='bold')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.text(0.995, 0.99, 'DRAFT — 7 housekeeping genes, 24 species, '
             'held-out assemblies, m = 10', ha='right', va='top',
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(a.out, dpi=180, facecolor=SURF)


if __name__ == '__main__':
    main()
