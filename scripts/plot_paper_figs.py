"""Paper figures for the v2 (measurement-study) manuscript.

Reads the per-seed and probe CSVs produced by run_p0.py / run_probe_battery.py and
writes vector PDFs (Type-42 embedded TrueType) into the manuscript folder.

    python scripts/plot_paper_figs.py                       # all figures -> figs/
    python scripts/plot_paper_figs.py --outdir figs
    python scripts/plot_paper_figs.py --png                 # also write PNG previews
    python scripts/plot_paper_figs.py --only probe deletion # subset

Figures
  probe    : branch MAE before/after destroying audio+video, per head, vs the
             constant baseline (MOSI + CH-SIMS)          -> Fig. 5 in the paper
  deletion : full vs non-verbal-deleted, three datasets    -> Fig. 6
  spread   : per-seed Acc-7 of every MOSI configuration    -> Fig. 7
  repairs  : five repairs against the seed-spread band     -> Fig. 4 (replaces the
             legacy single-seed ablation bar chart)
  cross    : the 2x2 interaction on CH-SIMS                -> Fig. 8
"""
import argparse
import csv
import os
import statistics as st

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- style ----
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8.5,
    'legend.fontsize': 7,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

C = dict(dlf='#8c8c8c', dlfplus='#9ec3e6', gclf='#2f5d8a', repair='#1a7f6b',
         dele='#d1650a', light='#cfd8e3', ink='#222222')

VAR_LABEL = {
    'dlf': 'DLF (backbone)', 'dlf-textonly': 'DLF, deletion',
    'dlf-plus': 'DLF + parameters', 'gclf-legacy': 'GCLF (v1)',
    'gclf-new': 'GCLF repaired', 'gclf-new-textonly': 'GCLF repaired, deletion',
    'fix-alpha': 'router activation', 'fix-cl': 'soft contrastive',
    'fix-cf': 'nearest-pair swap', 'fix-graph': 'dilated graph',
    'fix-moddrop': 'modality dropout',
}
VAR_COLOR = {
    'dlf': C['dlf'], 'dlf-textonly': C['dele'], 'dlf-plus': C['dlfplus'],
    'gclf-legacy': C['gclf'], 'gclf-new': C['repair'], 'gclf-new-textonly': C['dele'],
}
PCT = {'acc_7', 'acc_5', 'acc_2', 'F1_score', 'Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5'}


# ---------------------------------------------------------------- io -------
def load_perseed(path):
    """variant -> {seed: {...}}, first occurrence of a (variant, seed) wins."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            v, s = r['variant'], r['seed']
            out.setdefault(v, {})
            if s not in out[v]:
                out[v][s] = r
    return out


def load_probe(path):
    """variant -> head -> condition -> [mae ...]"""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            out.setdefault(r['variant'], {}).setdefault(r['head'], {}) \
               .setdefault(r['condition'], []).append(float(r['mae']))
    return out


def metric(data, variant, m):
    """list of values for one variant/metric, in seed order."""
    rows = data.get(variant, {})
    vals = []
    for s in sorted(rows):
        raw = rows[s].get(m)
        if raw in (None, ''):
            continue
        val = float(raw)
        vals.append(val * 100 if m in PCT else val)
    return vals


def save(fig, outdir, name, png=False):
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, name + '.pdf')
    fig.savefig(pdf)
    if png:
        fig.savefig(os.path.join(outdir, name + '.png'), dpi=300)
    plt.close(fig)
    print('wrote', pdf)


def jitter(n, width=0.12):
    if n == 1:
        return np.array([0.0])
    return np.linspace(-width, width, n)


# ---------------------------------------------------------------- figures --
def fig_probe(outdir, root, png=False):
    """Branch MAE: clean vs destroyed, against the constant baseline.

    Two panels (MOSI, CH-SIMS); the orange note sits *below* the axes so that it
    can never be covered by the bars or the legend.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45))
    specs = [('mosi', 'CMU-MOSI', 1.4644), ('sims', 'CH-SIMS', 0.5892)]
    heads = ['language', 'audio', 'video', 'shared', 'fused']

    for k, (ax, (ds, title, const)) in enumerate(zip(axes, specs)):
        probe = load_probe(os.path.join(root, 'result', 'p0', 'probes',
                                       'branch_dependence_%s.csv' % ds))
        if not probe:
            ax.set_visible(False)
            continue
        var = 'gclf-new' if 'gclf-new' in probe else list(probe)[0]
        x = np.arange(len(heads))
        clean = [st.mean(probe[var][h]['clean']) for h in heads]
        destr = [st.mean(probe[var][h]['both_destroyed']) for h in heads]
        ax.bar(x - 0.19, clean, width=0.36, color=C['gclf'], label='clean',
               zorder=3)
        ax.bar(x + 0.19, destr, width=0.36, color=C['dele'],
               label='audio+video destroyed', zorder=3)
        ax.axhline(const, ls=(0, (4, 2)), lw=0.9, color=C['ink'], zorder=2)
        ax.annotate('constant baseline %.2f' % const,
                    xy=(len(heads) - 0.48, const), xytext=(0, 3),
                    textcoords='offset points', ha='right', fontsize=6.5,
                    color=C['ink'], zorder=6)
        ax.set_xticks(x)
        ax.set_xticklabels(heads)
        ax.set_ylabel('test MAE')
        ax.set_title('(%s) %s: GCLF repaired' % ('ab'[k], title))
        ax.set_ylim(0, max(max(clean), max(destr), const) * 1.26)
        ax.grid(axis='y', lw=0.4, color='0.9', zorder=0)

    # notes and legend live outside the axes: impossible to occlude
    axes[0].annotate('bars do not move:  $|\\Delta|\\leq 0.001$',
                     xy=(0.5, -0.17), xycoords='axes fraction',
                     ha='center', va='top', fontsize=7, color=C['dele'],
                     annotation_clip=False)
    axes[1].annotate('$\\Delta\\leq 0.006$ as well',
                     xy=(0.5, -0.17), xycoords='axes fraction',
                     ha='center', va='top', fontsize=7, color=C['dele'],
                     annotation_clip=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C['gclf']),
               plt.Rectangle((0, 0), 1, 1, color=C['dele'])]
    fig.legend(handles, ['clean', 'audio+video destroyed'],
               loc='lower center', ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.6)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.035, 1, 1))
    save(fig, outdir, 'fig_probe', png)


def fig_deletion(outdir, root, png=False):
    """Dumbbell: full vs deleted, three datasets, per-seed dots."""
    specs = [('mosi', 'CMU-MOSI', 'acc_7', 'Acc-7 (%)'),
             ('mosei', 'CMU-MOSEI', 'acc_7', 'Acc-7 (%)'),
             ('sims', 'CH-SIMS', 'Mult_acc_5', 'Acc-5 (%)')]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.35))
    for ax, (ds, title, m, ylabel) in zip(axes, specs):
        data = load_perseed(os.path.join(root, 'result', 'p0',
                                         'per_seed_p0_%s.csv' % ds))
        if not data:
            ax.set_visible(False)
            continue
        rows = [('dlf', 'DLF'), ('dlf-textonly', 'DLF')]
        pairs = [('dlf', 'dlf-textonly', 'DLF'),
                 ('gclf-new', 'gclf-new-textonly', 'GCLF repaired')]
        ys = [1, 0]
        for y, (full, dele, label) in zip(ys, pairs):
            a, b = metric(data, full, m), metric(data, dele, m)
            if not a or not b:
                continue
            ax.plot([st.mean(a), st.mean(b)], [y, y], '-', lw=1.6,
                    color=C['ink'], zorder=2)
            ax.plot([st.mean(a)], [y], 'o', ms=6, color=C['gclf'], zorder=4)
            ax.plot([st.mean(b)], [y], 's', ms=5.5, color=C['dele'], zorder=4)
            ax.plot([st.mean(a)] * len(a), y + jitter(len(a), 0.10), '.',
                    ms=2.5, color=C['gclf'], alpha=0.55, zorder=3)
            ax.plot([st.mean(b)] * len(b), y + jitter(len(b), 0.10), '.',
                    ms=2.5, color=C['dele'], alpha=0.55, zorder=3)
            d = st.mean(b) - st.mean(a)
            ax.annotate('%+.2f' % d, xy=(max(st.mean(a), st.mean(b)), y),
                        xytext=(4, 0), textcoords='offset points',
                        va='center', fontsize=7, color=C['ink'])
        ax.set_yticks(ys)
        ax.set_yticklabels([p[2] for p in pairs])
        ax.set_ylim(-0.6, 1.6)
        ax.margins(x=0.16)
        ax.set_xlabel(ylabel)
        ax.set_title('%s (n=%d)' % (title, len(metric(data, 'dlf', m) or [])))
        ax.grid(axis='x', lw=0.4, color='0.9', zorder=0)
    handles = [Line2D([], [], marker='o', ls='', color=C['gclf'], label='full'),
               Line2D([], [], marker='s', ls='', color=C['dele'],
                      label='non-verbal inputs deleted')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.06, 1, 1))
    save(fig, outdir, 'fig_deletion', png)


def fig_spread(outdir, root, png=False):
    """Per-seed Acc-7 of every MOSI configuration; the seed band is the point."""
    data = load_perseed(os.path.join(root, 'result', 'p0', 'per_seed_p0_mosi.csv'))
    if not data:
        return
    order = ['dlf', 'dlf-plus', 'gclf-legacy', 'gclf-new', 'gclf-new-textonly']
    label = ['DLF', 'DLF\n+params', 'GCLF\n(v1)', 'GCLF\nrepaired',
             'GCLF repaired\n+ deletion']
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    allv = [v for k in order for v in metric(data, k, 'acc_7')]
    band = st.stdev(metric(data, 'dlf', 'acc_7'))
    base = st.mean(metric(data, 'dlf', 'acc_7'))
    ax.axhspan(base - band, base + band, color=C['light'], zorder=0)
    ax.annotate('$\\pm1$ sd of DLF\n($\\pm%.1f$ Acc-7)' % band,
                xy=(0.02, base + band), xycoords=('axes fraction', 'data'),
                xytext=(0, 2), textcoords='offset points', fontsize=6.5,
                color='0.35')
    for i, (v, lab) in enumerate(zip(order, label)):
        vals = metric(data, v, 'acc_7')
        if not vals:
            continue
        ax.plot(np.full(len(vals), i) + jitter(len(vals), 0.14), vals, 'o',
                ms=3.2, color=VAR_COLOR.get(v, C['ink']), alpha=0.75, zorder=3)
        mu = st.mean(vals)
        ax.plot([i - 0.26, i + 0.26], [mu, mu], '-', lw=1.8,
                color=VAR_COLOR.get(v, C['ink']), zorder=4)
        ax.annotate('%.2f' % mu, xy=(i + 0.30, mu), ha='left', va='center',
                    fontsize=6.8, color=VAR_COLOR.get(v, C['ink']))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(label, fontsize=7)
    ax.set_ylabel('Acc-7 (%)')
    ax.set_xlim(-0.6, len(order) - 0.1)
    ax.grid(axis='y', lw=0.4, color='0.92', zorder=0)
    ax.set_title('CMU-MOSI, five seeds: no configuration leaves the band')
    fig.tight_layout()
    save(fig, outdir, 'fig_spread', png)


def fig_repairs(outdir, root, png=False):
    """The five repairs against the seed-spread band of the original model."""
    data = load_perseed(os.path.join(root, 'result', 'p0', 'per_seed_p0_mosi.csv'))
    if not data:
        return
    repairs = ['fix-alpha', 'fix-cl', 'fix-cf', 'fix-graph', 'fix-moddrop']
    # the repairs were run on three seeds; use the same seeds for the baseline so
    # that this figure and Table 11 quote identical deltas
    repair_seeds = set()
    for v in repairs:
        repair_seeds |= {s for s in data.get(v, {})}
    base = []
    for seed, row in data.get('gclf-legacy', {}).items():
        if not repair_seeds or seed in repair_seeds:
            raw = row.get('acc_7')
            if raw not in (None, ''):
                base.append(float(raw) * 100)
    if not base:
        return
    mu, sd = st.mean(base), st.stdev(base)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.axhspan(mu - sd, mu + sd, color=C['light'], zorder=0)
    ax.axhline(mu, color=C['gclf'], lw=1.2, zorder=2)
    ax.annotate('GCLF (v1), mean $\\pm$ sd', xy=(0.02, mu + sd),
                xycoords=('axes fraction', 'data'), xytext=(0, 2),
                textcoords='offset points', fontsize=6.5, color=C['gclf'])
    for i, v in enumerate(repairs, start=1):
        vals = [v for v in metric(data, v, 'acc_7')]
        if not vals:
            continue
        ax.plot(np.full(len(vals), i) + jitter(len(vals), 0.13), vals, 'o',
                ms=3.2, color=C['repair'], alpha=0.8, zorder=3)
        ax.plot([i - 0.24, i + 0.24], [st.mean(vals)] * 2, '-', lw=1.6,
                color=C['repair'], zorder=4)
        ax.annotate('%+.2f' % (st.mean(vals) - mu), xy=(i, max(vals)),
                    xytext=(0, 5), textcoords='offset points', ha='center',
                    fontsize=6.5, color=C['repair'])
    ax.set_xticks(range(1, len(repairs) + 1))
    ax.set_xticklabels([VAR_LABEL.get(v, v).replace(' ', '\n') for v in repairs],
                       fontsize=6.8)
    ax.set_xlim(0.5, len(repairs) + 0.5)
    ax.set_ylabel('Acc-7 (%)')
    ax.grid(axis='y', lw=0.4, color='0.92', zorder=0)
    ax.set_title('CMU-MOSI, three seeds: repairs stay inside the band')
    fig.tight_layout()
    save(fig, outdir, 'fig_repairs', png)


def fig_cross(outdir, root, png=False):
    """2x2 interaction on CH-SIMS: the inputs matter only with the aux losses."""
    data = load_perseed(os.path.join(root, 'result', 'p0', 'per_seed_p0_sims.csv'))
    if not data:
        return
    cells = [('dlf', 'dlf-textonly', 'auxiliary losses off', C['dlf']),
             ('gclf-new', 'gclf-new-textonly', 'auxiliary losses on', C['repair'])]
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for full, dele, lab, col in cells:
        a, b = metric(data, full, 'F1_score'), metric(data, dele, 'F1_score')
        if not a or not b:
            continue
        ax.plot([0, 1], [st.mean(a), st.mean(b)], '-o', ms=4.5, lw=1.4,
                color=col, label=lab, zorder=3)
        ax.plot(np.zeros(len(a)) + jitter(len(a), 0.05), a, '.', ms=3,
                color=col, alpha=0.5, zorder=2)
        ax.plot(np.ones(len(b)) + jitter(len(b), 0.05), b, '.', ms=3,
                color=col, alpha=0.5, zorder=2)
        ax.annotate('%+.2f' % (st.mean(b) - st.mean(a)), xy=(1, st.mean(b)),
                    xytext=(6, 0), textcoords='offset points', va='center',
                    fontsize=6.8, color=col)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['non-verbal\ninputs kept', 'inputs\ndeleted'], fontsize=7)
    ax.set_xlim(-0.25, 1.45)
    ax.set_ylabel('CH-SIMS weighted F1 (%)')
    ax.legend(frameon=False, loc='upper right', fontsize=6.8)
    ax.grid(axis='y', lw=0.4, color='0.92', zorder=0)
    ax.set_title('Inputs matter only with the auxiliary losses')
    fig.tight_layout()
    save(fig, outdir, 'fig_cross', png)


# ---------------------------------------------------------------- main -----
FIGURES = {'probe': fig_probe, 'deletion': fig_deletion, 'spread': fig_spread,
           'repairs': fig_repairs, 'cross': fig_cross}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.', help='repository root with result/p0')
    ap.add_argument('--outdir', default=os.path.join('figs'))
    ap.add_argument('--only', nargs='+', choices=sorted(FIGURES), default=None)
    ap.add_argument('--png', action='store_true')
    a = ap.parse_args()
    for name in (a.only or sorted(FIGURES)):
        FIGURES[name](a.outdir, a.root, a.png)


if __name__ == '__main__':
    main()
