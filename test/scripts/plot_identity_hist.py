#!/usr/bin/env python3
"""Overlaid identity histograms in the same style as slorado test/scripts/plot_identity.py.
Values outside --xlim are left out of the bars (n, mean and median still use all values).
usage: plot_identity_hist.py scores1 [scores2 ...] --labels L1 [L2 ...] --out out.png [--xlim 0 1] [--bin 0.005]"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 14
matplotlib.rcParams['axes.titlesize'] = 16
matplotlib.rcParams['axes.labelsize'] = 15
matplotlib.rcParams['xtick.labelsize'] = 13
matplotlib.rcParams['ytick.labelsize'] = 13
matplotlib.rcParams['legend.fontsize'] = 12
import matplotlib.pyplot as plt


def read_scores(path):
    s = []
    with open(path) as fh:
        for line in fh:
            try:
                s.append(float(line.strip().split('\t')[-1]))
            except ValueError:
                continue
    return np.array(s)


ap = argparse.ArgumentParser()
ap.add_argument('inputs', nargs='+')
ap.add_argument('--labels', nargs='+')
ap.add_argument('--out', required=True)
ap.add_argument('--xlim', nargs=2, type=float, default=[0.0, 1.0])
ap.add_argument('--bin', type=float, default=0.005)
ap.add_argument('--title', default='Read identity score distribution')
a = ap.parse_args()
labels = a.labels or [os.path.basename(p) for p in a.inputs]

fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
lo, hi = a.xlim
bins = np.arange(lo, hi + a.bin / 2, a.bin)
for i, (p, label) in enumerate(zip(a.inputs, labels)):
    c = colors[i % len(colors)]
    s = read_scores(p)
    ax.hist(s, bins=bins, color=c, alpha=0.35, label=f'{label} (n={len(s):,})')
    ax.hist(s, bins=bins, color=c, histtype='step', linewidth=1.5)
    ax.axvline(s.mean(), color=c, linestyle='--', linewidth=1.5, label=f'{label} mean={s.mean():.4f}')
    ax.axvline(np.median(s), color=c, linestyle=':', linewidth=1.5, label=f'{label} median={np.median(s):.4f}')

ax.set_xlabel('Identity score (matches / alignment block length)')
ax.set_ylabel('Alignments')
ax.set_title(a.title)
ax.set_xlim(lo, hi)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(a.out, dpi=150)
print(f'Saved to {a.out}')
