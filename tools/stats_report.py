"""Paired statistics for the multi-seed tables (R3-1/R3-2).

Reads the per-seed CSV produced by run_p0.py / run_ablation.py and reports, for
every variant against a reference variant on the identical seeds:

    mean +- sd of both, paired difference, bootstrap 95% CI of the difference,
    paired t-test, Wilcoxon signed-rank, Cohen's dz, wins/n, and a Holm-corrected
    p within the metric family.

    python tools/stats_report.py --csv result/p0/per_seed_p0_mosi.csv --ref dlf
    python tools/stats_report.py --csv result/p0/per_seed_p0_mosi.csv --ref dlf \\
        --primary acc_7 MAE --out result/p0/stats_mosi.md

Accuracies are stored as fractions (metricsTop convention) and reported in
percent; Corr / MAE are reported as-is. Output is plain ASCII on purpose.
"""
import argparse
import csv
import math
import os
from collections import OrderedDict

import numpy as np

PCT = {'acc_7', 'acc_5', 'acc_2', 'F1_score', 'Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5'}
LOWER_BETTER = {'MAE', 'Loss'}
SKIP = {'variant', 'model', 'seed', 'bs', 'patience', 'alpha_mean', 'alpha_max',
        'pred_shift_impute', 'pred_shift_swap'}


def read_rows(path):
    with open(path, encoding='utf-8-sig') as f:   # tolerate an Excel-exported BOM
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit('empty csv: %s' % path)
    return rows


def collect(rows, metrics):
    """variant -> {seed: {metric: value}}, first occurrence of a seed wins."""
    data = OrderedDict()
    for r in rows:
        v = r['variant']
        s = int(float(r['seed']))
        d = data.setdefault(v, {})
        if s in d:
            continue
        d[s] = {m: float(r[m]) for m in metrics if r.get(m) not in (None, '')}
    return data


def paired_t(a, b):
    from scipy import stats
    if len(a) < 2 or np.allclose(a, b):
        return float('nan')
    return float(stats.ttest_rel(a, b).pvalue)


def wilcoxon_p(a, b):
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 3 or np.allclose(d, 0):
        return float('nan')
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except Exception:
        return float('nan')


def holm(pvals):
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvals[i])
    out = list(pvals)
    m = len(order)
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, adj)
        out[i] = prev
    return out


def boot_ci(diff, n=10000, alpha=0.05, seed=0):
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def f_num(x, pct=False, signed=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'n/a'
    v = x * 100.0 if pct else x
    return ('%+.2f' % v) if signed else ('%.2f' % v)


def star(p):
    if math.isnan(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def pf(p):
    return 'n/a' if math.isnan(p) else '%.4f %s' % (p, star(p))


def part(x, y):
    """One metric row: paired statistics between variant x and reference y."""
    diff = np.asarray(x) - np.asarray(y)
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else float('nan')
    dz = float(diff.mean() / sd) if sd and not math.isnan(sd) and sd > 0 else float('nan')
    lo, hi = boot_ci(diff)
    return dict(diff=float(diff.mean()), sd=sd, dz=dz, lo=lo, hi=hi,
                pt=paired_t(x, y), pw=wilcoxon_p(x, y),
                wins=int((diff < 0).sum() if False else 0), n=len(diff), raw=diff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--ref', default='dlf')
    ap.add_argument('--metrics', nargs='+', default=None)
    ap.add_argument('--primary', nargs='+', default=None,
                    help='pre-specified primary endpoints; Holm family is restricted to them')
    ap.add_argument('--out', default='')
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()

    rows = read_rows(a.csv)
    header = list(rows[0].keys())
    metrics = a.metrics or [k for k in header if k not in SKIP]
    data = collect(rows, metrics)
    if a.ref not in data:
        raise SystemExit('reference %r not found (have: %s)' % (a.ref, ', '.join(data)))
    ref = data[a.ref]

    out = ['# Paired multi-seed report', '',
           '- file: `%s`' % a.csv,
           '- reference: `%s` (%d seeds)' % (a.ref, len(ref)),
           '- paired t-test + Wilcoxon signed-rank on identical seeds; bootstrap 95% CI of the',
           '  mean paired difference; Holm correction within the metric family;',
           "  Cohen's dz = mean(diff) / sd(diff). Accuracies in percent.", '']

    for variant, d in data.items():
        if variant == a.ref:
            continue
        common = sorted(set(d) & set(ref))
        if not common:
            print('WARNING: %s shares no seed with %s' % (variant, a.ref))
            continue
        out.append('## %s vs %s (n=%d seeds: %s)'
                   % (variant, a.ref, len(common), ','.join(map(str, common))))
        out.append('')
        out.append('| metric | %s | %s | diff | 95%% CI | dz | wins | p (t) | p (W) | p (Holm) |'
                   % (a.ref, variant))
        out.append('|---|---|---|---|---|---|---|---|---|---|')

        recs = []
        for m in metrics:
            xs, ys = [], []
            for s in common:
                if m not in d[s] or m not in ref[s]:
                    continue
                xs.append(d[s][m])
                ys.append(ref[s][m])
            if len(xs) < 2:
                continue
            x, y = np.array(xs), np.array(ys)
            diff = x - y
            sd = float(diff.std(ddof=1))
            dz = float(diff.mean() / sd) if sd > 0 else float('nan')
            lo, hi = boot_ci(diff, n=a.boot)
            wins = int((diff < 0).sum()) if m in LOWER_BETTER else int((diff > 0).sum())
            recs.append(dict(metric=m, x=x, y=y, diff=float(diff.mean()), dz=dz,
                             lo=lo, hi=hi, pt=paired_t(x, y), pw=wilcoxon_p(x, y),
                             wins=wins, n=len(x), ph=float('nan')))
        fam = [i for i, r in enumerate(recs)
               if a.primary is None or r['metric'] in a.primary]
        adj = holm([recs[i]['pt'] for i in fam])
        for j, i in enumerate(fam):
            recs[i]['ph'] = adj[j]

        for r in recs:
            pct = r['metric'] in PCT
            out.append('| %s | %s +- %s | %s +- %s | %s | [%s, %s] | %s | %d/%d | %s | %s | %s |'
                       % (r['metric'],
                          f_num(float(r['y'].mean()), pct), f_num(float(r['y'].std(ddof=1)), pct),
                          f_num(float(r['x'].mean()), pct), f_num(float(r['x'].std(ddof=1)), pct),
                          f_num(r['diff'], pct, signed=True),
                          f_num(r['lo'], pct, signed=True), f_num(r['hi'], pct, signed=True),
                          'n/a' if math.isnan(r['dz']) else '%.2f' % r['dz'],
                          r['wins'], r['n'], pf(r['pt']), pf(r['pw']), pf(r['ph'])))
        out.append('')
        if 'alpha_mean' in header:
            al = [float(d[s]['alpha_mean']) for s in common if d[s].get('alpha_mean')]
            sr = [float(d[s]['pred_shift_swap']) for s in common if d[s].get('pred_shift_swap')]
            im = [float(d[s]['pred_shift_impute']) for s in common if d[s].get('pred_shift_impute')]
            if al:
                out.append('- router activation |alpha|: mean %.4f (min %.4f, max %.4f)'
                           % (np.mean(al), np.min(al), np.max(al)))
            if sr:
                out.append('- prediction shift, same-class modality swap: %.4f' % np.mean(sr))
            if im:
                out.append('- prediction shift, audio+video imputed: %.4f' % np.mean(im))
            out.append('')

    text = '\n'.join(out)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print('\nwrote', a.out)


if __name__ == '__main__':
    main()
