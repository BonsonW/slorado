#!/usr/bin/env python3
"""Paired per-read identity comparison of fq_sweep.sh runs.

For every run in <sweep dir> (a subdirectory with identity.tsv, reads.paf, reads.fastq), compare each read's
identity (longest primary alignment, PAF col 10 / col 11) with the same read in the baseline run (default:
<sweep dir>/none). Prints and writes <sweep dir>/paired_summary.tsv with the mean paired difference and its
bootstrap 95% CI, the number of paired reads and the fraction of reads with a byte-identical basecall.

usage: fq_paired.py <sweep dir> [--base <run dir>] [--pairs <runA>:<runB> ...] [--boot 2000]
  --pairs  extra direct comparisons between two run dirs (A minus B), e.g. GPTQ vs RTN of the same setting
"""
import argparse
import os

import numpy as np


def ident(path):
    best = {}
    with open(path) as f:
        for line in f:
            c = line.split('\t', 12)
            m, b = int(c[9]), int(c[10])
            if c[0] not in best or b > best[c[0]][1]:
                best[c[0]] = (m / b, b)
    return {k: v[0] for k, v in best.items()}


def seqs(path):
    d = {}
    with open(path) as f:
        for i, line in enumerate(f):
            if i % 4 == 0:
                rid = line[1:].split()[0]
            elif i % 4 == 1:
                d[rid] = hash(line)
    return d


def compare(a, b, sa, sb, n_boot):
    ks = sorted(a.keys() & b.keys())
    d = np.array([a[k] - b[k] for k in ks])
    rng = np.random.default_rng(0)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    same = sum(sa.get(k) == v for k, v in sb.items()) / len(sb)
    return len(d), d.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975), same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--base')
    ap.add_argument('--pairs', nargs='*', default=[])
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    base = a.base or f'{a.dir}/none'
    cache = {}

    def load(r):
        if r not in cache:
            cache[r] = (ident(f'{r}/reads.paf'), seqs(f'{r}/reads.fastq'))
        return cache[r]

    rows = []
    bi, bs = load(base)
    print(f'baseline {base}: {len(bi)} aligned reads, mean identity {np.mean(list(bi.values())):.6f}')
    runs = sorted(r for r in os.listdir(a.dir)
                  if os.path.isfile(f'{a.dir}/{r}/identity.tsv') and os.path.realpath(f'{a.dir}/{r}') != os.path.realpath(base))
    for r in runs:
        ri, rs = load(f'{a.dir}/{r}')
        rows.append((r, 'fp16') + compare(ri, bi, rs, bs, a.boot))
    for p in a.pairs:
        x, y = p.split(':')
        xi, xs = load(x)
        yi, ys = load(y)
        rows.append((os.path.basename(x.rstrip('/')), os.path.basename(y.rstrip('/'))) + compare(xi, yi, xs, ys, a.boot))

    with open(f'{a.dir}/paired_summary.tsv', 'w') as f:
        f.write('run\tvs\tn_paired\tmean_diff\tci_lo\tci_hi\tfrac_seq_identical\n')
        for r in rows:
            f.write('\t'.join([r[0], r[1], str(r[2])] + [f'{x:.7f}' for x in r[3:]]) + '\n')
    print(f"{'run':34s} {'vs':28s} {'n':>7s} {'mean diff [95% CI]':>34s} {'same seq':>8s}")
    for r, vs, n, m, lo, hi, same in rows:
        print(f'{r:34s} {vs:28s} {n:7d} {m:+.7f} [{lo:+.7f},{hi:+.7f}] {same:8.3f}')


if __name__ == '__main__':
    main()
