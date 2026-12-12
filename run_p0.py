"""P0 experiment driver for the Applied Intelligence resubmission.

One registry for every P0 condition, so each reviewer objection maps to a named
runnable variant. Results are appended per (variant, seed) to
    result/p0/per_seed_p0_<dataset>.csv
together with the two diagnostics that decide go/no-go:
    alpha_mean / alpha_max   -> is the router actually activated? (R2-3)
    pred_shift_*             -> does the model react to non-verbal input? (R1-1/2)

Typical use on the cloud box (conda env DLF):

    python run_p0.py --list                                  # show variants
    python run_p0.py mosi --group main --seeds 1111 --probe   # smoke, 1 seed
    python run_p0.py mosi --group main --seeds 1111 1112 1113 --probe
    python run_p0.py mosei --group main --seeds 1111 1112 1113
    python run_p0.py mosi --group ablate --seeds 1111 1112 1113
    python run_p0.py --dataset mosi --group main --seeds 1111 --emit scripts/p0_mosi.sh

Every variant keeps the protocol identical (same features, same evaluation
pipeline, batch size 16, --workers 0); only the listed overrides change.
"""
import argparse
import csv
import importlib
import json
import os
import sys

import numpy as np
import torch

from config import get_config_regression
from run import DLF_run
from trains.singleTask.misc import get_ckpt_path

CONFIG = os.path.join('config', 'config.json')
OUT_DIR = os.path.join('result', 'p0')

METRICS = {
    'mosi': ['acc_7', 'acc_5', 'acc_2', 'F1_score', 'Corr', 'MAE', 'Loss'],
    'mosei': ['acc_7', 'acc_5', 'acc_2', 'F1_score', 'Corr', 'MAE', 'Loss'],
    'sims': ['Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5', 'F1_score', 'Corr', 'MAE', 'Loss'],
}

# ----------------------------------------------------------------------------
# variant registry: name -> (model, overrides)
# ----------------------------------------------------------------------------
def M(*dicts, **over):
    """Merge config dicts left-to-right, then apply keyword overrides."""
    out = {}
    for d in dicts:
        out.update(d)
    out.update(over)
    return out


FINAL = dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
             use_counterfactual=True, use_proto=False,
             cl_weight=0.05, gate_weight=0.01, cf_weight=0.05)

# MOSEI uses the lower auxiliary weights of the original paper protocol
DATASET_W = {
    'mosei': dict(cl_weight=0.01, cf_weight=0.01, gate_weight=0.001),
}

# the four P0 fixes, one per reviewer objection
FIX_ALPHA = dict(graph_alpha_init=0.1, graph_alpha_min=0.1, graph_use_loss_weight=0.1)
FIX_CL = dict(cl_soft=True, cl_sigma=0.5, cl_queue=True)
FIX_CF = dict(cf_pair='nn', cf_max_dy=0.8, cf_pred_weight=1.0, cf_repr_weight=1.0)
FIX_GRAPH = dict(graph_dilations=[2, 4], graph_shared_mode='proto', graph_shared_protos=8)
FIX_ALL = M(FIX_ALPHA, FIX_CL, FIX_CF, FIX_GRAPH)

NO_MODULES = dict(use_cig=False, use_graph=False, use_dual_contrastive=False,
                  use_counterfactual=False, use_proto=False)

# group -> ordered {name: (model, overrides)}; dataset weights are merged in later
GROUPS = {
    # ---- main comparison + module ablation (the table that replaces Tables 3/4)
    'main': {
        'dlf':          ('DLF', {}),
        'dlf-plus':     ('GCLF', M(NO_MODULES, capacity_extra_layers=3)),
        'gclf-legacy':  ('GCLF', FINAL),
        'gclf-new':     ('GCLF', M(FINAL, FIX_ALL)),
    },
    # ---- one-fix-at-a-time: which objection does each fix answer
    'fix': {
        'dlf':          ('DLF', {}),
        'gclf-legacy':  ('GCLF', FINAL),
        'fix-alpha':    ('GCLF', M(FINAL, FIX_ALPHA)),
        'fix-cl':       ('GCLF', M(FINAL, FIX_CL)),
        'fix-cf':       ('GCLF', M(FINAL, FIX_CF)),
        'fix-graph':    ('GCLF', M(FINAL, FIX_GRAPH)),
        'fix-moddrop':  ('GCLF', M(FINAL, modality_dropout=0.3)),
        'gclf-new':     ('GCLF', M(FINAL, FIX_ALL)),
    },
    # ---- ablations of the *new* model (leave-one-out on the fixed stack)
    'ablate': {
        'gclf-new':       ('GCLF', M(FINAL, FIX_ALL)),
        'new-no-graph':   ('GCLF', M(FINAL, FIX_ALL, use_graph=False)),
        'new-no-cl':      ('GCLF', M(FINAL, FIX_ALL, use_dual_contrastive=False)),
        'new-no-cf':      ('GCLF', M(FINAL, FIX_ALL, use_counterfactual=False)),
        'new-cf-pred':    ('GCLF', M(FINAL, FIX_ALL, cf_pred_weight=1.0, cf_repr_weight=0.0)),
        'new-cf-repr':    ('GCLF', M(FINAL, FIX_ALL, cf_pred_weight=0.0, cf_repr_weight=1.0)),
        'new-no-use':     ('GCLF', M(FINAL, FIX_ALL, graph_alpha_min=0.0)),
        'new-no-queue':   ('GCLF', M(FINAL, FIX_ALL, cl_queue=False)),
        'new-no-softcl':  ('GCLF', M(FINAL, FIX_ALL, cl_soft=False)),
        'new-cycle-cf':   ('GCLF', M(FINAL, FIX_ALL, cf_pair='cycle')),
        'new-summary':    ('GCLF', M(FINAL, FIX_ALL, graph_shared_mode='summary')),
        'new-window1':    ('GCLF', M(FINAL, FIX_ALL, graph_dilations=[])),
    },
    # ---- ReZero initialisation study (R2-3)
    'rezero': {
        'rz0':        ('GCLF', dict(FINAL, graph_alpha_init=0.0)),
        'rz0-use':    ('GCLF', dict(FINAL, graph_alpha_init=0.0, graph_alpha_min=0.1,
                                    graph_use_loss_weight=0.1)),
        'rz01':       ('GCLF', dict(FINAL, graph_alpha_init=0.1)),
        'rz05':       ('GCLF', dict(FINAL, graph_alpha_init=0.5)),
        'rz1':        ('GCLF', dict(FINAL, graph_alpha_init=1.0)),
    },
    # ---- hyper-parameter sensitivity (R1-7/R1-8/R2-2)
    'sweep': {
        'k3':        ('GCLF', dict(FINAL, graph_top_k=3)),
        'k5':        ('GCLF', dict(FINAL, graph_top_k=5)),
        'k8':        ('GCLF', dict(FINAL, graph_top_k=8)),
        'k16':       ('GCLF', dict(FINAL, graph_top_k=16)),
        'layers1':   ('GCLF', dict(FINAL, graph_layers=1)),
        'layers3':   ('GCLF', dict(FINAL, graph_layers=3)),
        'tau005':    ('GCLF', dict(FINAL, cl_temperature=0.05)),
        'tau02':     ('GCLF', dict(FINAL, cl_temperature=0.2)),
        'langw1':    ('GCLF', dict(FINAL, task_lang_weight=1.0)),
        'langw5':    ('GCLF', dict(FINAL, task_lang_weight=5.0)),
        'thr005':    ('GCLF', dict(FINAL, cl_label_threshold=0.05)),
        'thr02':     ('GCLF', dict(FINAL, cl_label_threshold=0.2)),
    },
    # ---- text-only controls: is the non-verbal pipeline needed at all?
    'textonly': {
        'dlf':               ('DLF', {}),
        'dlf-textonly':      ('DLF', dict(nonverbal_mode='zero')),
        'gclf-new':          ('GCLF', M(FINAL, FIX_ALL)),
        'gclf-new-textonly': ('GCLF', M(FINAL, FIX_ALL, nonverbal_mode='zero')),
    },
    # ---- language-side counterfactual (MOSEI; R1-3/R1-4/R3-6)
    'langcf': {
        'nocf':        ('GCLF', dict(FINAL, use_lang_cf=False)),
        'langcf-rnd':  ('GCLF', dict(FINAL, use_lang_cf=True, lang_cf_mode='random',
                                     lang_cf_mask_prob=0.3, lang_cf_weight=0.01)),
        'langcf-span': ('GCLF', dict(FINAL, use_lang_cf=True, lang_cf_mode='span',
                                     lang_cf_mask_prob=0.3, lang_cf_weight=0.01)),
        'langcf-sal':  ('GCLF', dict(FINAL, use_lang_cf=True, lang_cf_mode='salient',
                                     lang_cf_mask_prob=0.3, lang_cf_weight=0.01)),
        'langcf-p01':  ('GCLF', dict(FINAL, use_lang_cf=True, lang_cf_mode='random',
                                     lang_cf_mask_prob=0.1, lang_cf_weight=0.01)),
        'langcf-p05':  ('GCLF', dict(FINAL, use_lang_cf=True, lang_cf_mode='random',
                                     lang_cf_mask_prob=0.5, lang_cf_weight=0.01)),
    },
}
# the comprehensive set is 'main' + 'fix' + 'ablate'
GROUPS['all'] = {}
for g in ('main', 'fix', 'ablate'):
    GROUPS['all'].update(GROUPS[g])
GROUPS['p0'] = dict(GROUPS['all'])
GROUPS['p0'].update(GROUPS['rezero'])


def variant_cfg(dataset, name):
    model, over = GROUPS_ALL[name]
    cfg = dict(DATASET_W.get(dataset, {}))
    cfg.update(over)
    cfg['ckpt_tag'] = name
    return model, cfg


GROUPS_ALL = {}
for _g in GROUPS.values():
    GROUPS_ALL.update(_g)


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def read_alphas(ckpt):
    """ReZero scales stored in a checkpoint (empty dict for DLF)."""
    if not os.path.exists(ckpt):
        return {}
    sd = torch.load(ckpt, map_location='cpu')
    out = {}
    for k, v in sd.items():
        if 'graph_router' in k and 'alpha' in k:
            out[k.split('graph_router.')[-1]] = float(v.float().reshape(-1)[0])
    return out


def run_probe(dataset, model_name, cfg, seed, args_out):
    """Clean / imputed / swapped test-set predictions for one checkpoint.

    Returns (acc_7_like, pred_shift_impute, pred_shift_swap). Reuses the
    prediction code of eval_robustness.py so the numbers match that report.
    """
    from torch.utils.data import DataLoader
    import eval_robustness as er
    from data_loader import MMDataLoader

    a = get_config_regression(model_name, dataset, CONFIG)
    a.update(cfg)
    a['train_mode'] = 'regression'
    a['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for k in ('feature_T', 'feature_A', 'feature_V'):
        a[k] = ''
    ckpt = get_ckpt_path(a, seed)
    if not os.path.exists(ckpt):
        return None, None, None
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    model = getattr(mod, model_name)(a).to(a['device'])
    model.load_state_dict(torch.load(ckpt, map_location=a['device']), strict=False)
    model.eval()

    raw = MMDataLoader(a, 0)['test']
    loader = DataLoader(raw.dataset, batch_size=a['batch_size'], shuffle=False, num_workers=0)
    mu_a, mu_v = er.feature_mean(loader, a['device'])
    means = (mu_a, mu_v, mu_a.abs().clamp(min=1e-6), mu_v.abs().clamp(min=1e-6))
    with torch.no_grad():
        clean, _ = er.predict(model, loader, a, 'clean')
        imp, _ = er.predict(model, loader, a, 'impute_both', means=means)
    with torch.no_grad():
        swp, _ = er.predict(model, loader, a, 'swap_sameclass', means=means)
    d_imp = float((imp - clean).abs().mean())
    d_swp = float((swp - clean).abs().mean())
    del model
    torch.cuda.empty_cache()
    return None, d_imp, d_swp


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------
def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding='utf-8-sig') as f:   # tolerate an Excel-exported BOM
            for row in csv.DictReader(f):
                done.add((row['variant'], int(float(row['seed']))))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset_pos', nargs='?', default='mosi')
    ap.add_argument('--dataset', dest='dataset_opt', default='')
    ap.add_argument('--group', default='main', choices=sorted(GROUPS.keys()))
    ap.add_argument('--only', nargs='+', default=None, help='subset of variant names')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1111, 1112, 1113])
    ap.add_argument('--bs', type=int, default=0)
    ap.add_argument('--patience', type=int, default=0)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--probe', action='store_true',
                    help='run the modality sensitivity probe after each seed (no retraining)')
    ap.add_argument('--no-resume', action='store_true', help='re-run pairs already in the CSV')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--emit', default='', help='write one shell command per (variant, seed)')
    a = ap.parse_args()

    dataset = (a.dataset_opt or a.dataset_pos).lower()
    if a.list:
        for g in sorted(GROUPS):
            print('[%s]  %s' % (g, ' '.join(GROUPS[g].keys())))
        return
    names = list(GROUPS[a.group].keys())
    if a.only:
        names = [n for n in names if n in a.only]
        unknown = [n for n in a.only if n not in GROUPS_ALL]
        if unknown:
            raise SystemExit('unknown variant(s): %s' % unknown)

    if a.emit:
        lines = ['#!/usr/bin/env bash',
                 '# generated by run_p0.py --emit ; one process per (variant, seed)',
                 'set -e',
                 'cd "$(dirname "$0")/.."',
                 '']
        for name in names:
            for s in a.seeds:
                cmd = ('CUDA_VISIBLE_DEVICES=${GPU:-0} python run_p0.py %s --group %s '
                       '--only %s --seeds %d --workers %d' % (dataset, a.group, name, s, a.workers))
                if a.probe:
                    cmd += ' --probe'
                lines.append(cmd)
        os.makedirs(os.path.dirname(a.emit) or '.', exist_ok=True)
        with open(a.emit, 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(lines) + '\n')
        print('wrote %s (%d runs)' % (a.emit, len(names) * len(a.seeds)))
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    per_seed = os.path.join(OUT_DIR, 'per_seed_p0_%s.csv' % dataset)
    metrics = METRICS[dataset]
    header = (['variant', 'model', 'seed', 'bs', 'patience', 'alpha_mean', 'alpha_max',
               'pred_shift_impute', 'pred_shift_swap'] + metrics)
    done = set() if a.no_resume else load_done(per_seed)
    if done:
        print('resume: %d (variant, seed) rows already in %s' % (len(done), per_seed))

    rows = []
    for name in names:
        model_name, cfg = variant_cfg(dataset, name)
        if a.bs:
            cfg['batch_size'] = a.bs
        if a.patience:
            cfg['early_stop'] = a.patience
        with open(CONFIG, encoding='utf-8') as f:
            cfg_all = json.load(f)
        bs = cfg.get('batch_size', cfg_all['GCLF']['datasetParams'][dataset]['batch_size'])
        pat = cfg.get('early_stop', cfg_all['GCLF']['commonParams']['early_stop'])
        for seed in a.seeds:
            if (name, seed) in done:
                print('skip %s seed %d (already done)' % (name, seed))
                continue
            print('\n===== %s | %s | seed %d | bs %d =====' % (dataset, name, seed, bs))
            r = DLF_run(model_name=model_name, dataset_name=dataset, config=cfg,
                        seeds=[seed], model_save_dir='./pt', res_save_dir='./result',
                        log_dir='./log', mode='train', is_training=True,
                        num_workers=a.workers, gpu_ids=[a.gpu])[0]
            ckpt = os.path.join('pt', '%s%s_s%d_%s.pth'
                                % (model_name, dataset, seed, cfg['ckpt_tag']))
            al = [abs(v) for v in read_alphas(ckpt).values()]
            d_imp = d_swp = None
            if a.probe:
                _, d_imp, d_swp = run_probe(dataset, model_name, cfg, seed, r)
            row = [name, model_name, seed, bs, pat,
                   ('%.4f' % float(np.mean(al))) if al else '',
                   ('%.4f' % float(np.max(al))) if al else '',
                   ('%.4f' % d_imp) if d_imp is not None else '',
                   ('%.4f' % d_swp) if d_swp is not None else '']
            row += ['%.4f' % r[m] for m in metrics]
            rows.append(row)
            new = not os.path.exists(per_seed) or os.path.getsize(per_seed) == 0
            with open(per_seed, 'a', encoding='utf-8', newline='') as f:
                if new:
                    f.write(','.join(header) + '\n')
                f.write(','.join(str(x) for x in row) + '\n')
            print('%s seed %d done | %s | alpha_mean=%s impute_shift=%s swap_shift=%s'
                  % (name, seed, ' '.join('%s=%.4f' % (m, r[m]) for m in metrics[:4]),
                     row[5] or 'n/a', row[7] or 'n/a', row[8] or 'n/a'))

    print('\nper-seed rows written to %s' % per_seed)
    print('summarise with:  python tools/stats_report.py --csv %s --ref dlf' % per_seed)


if __name__ == '__main__':
    main()
