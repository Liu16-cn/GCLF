"""Test-time robustness of DLF vs GCLF under missing / corrupted / swapped
non-verbal modalities.

No retraining: loads the existing checkpoints from ./pt and only runs inference
on the test split.  This is the experiment that decides whether DMGR has a
mechanistic reason to exist (it should only matter when audio/video are
unreliable or carry sample-specific shortcuts).

Run from the repository root:

    python eval_robustness.py --dataset mosi
    python eval_robustness.py --dataset mosei
    python eval_robustness.py --dataset sims

Writes result/normal/robustness_<dataset>.csv
"""
import argparse
import copy
import csv
import os
import sys

import numpy as np
import torch

from config import get_config_regression
from data_loader import MMDataLoader
from trains import ATIO
from trains.singleTask.misc import get_ckpt_path
from utils import setup_seed


def build(args, model_name):
    import importlib
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    return getattr(mod, model_name)(args)


def batch_to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def feature_mean(loader, device):
    """Per-dimension mean of audio / vision over a split (missing-modality imputation)."""
    n = 0
    sa = sv = None
    with torch.no_grad():
        for batch in loader:
            a = batch['audio'].to(device).float()
            v = batch['vision'].to(device).float()
            sa = a.sum(0) if sa is None else sa + a.sum(0)
            sv = v.sum(0) if sv is None else sv + v.sum(0)
            n += a.size(0)
    return sa / n, sv / n


def same_class_perm(labels, thr=0.1):
    """Within-polarity cyclic permutation (the paper's counterfactual pairing)."""
    lab = labels.view(-1)
    cls = torch.ones_like(lab, dtype=torch.long)
    cls[lab < -thr] = 0
    cls[lab > thr] = 2
    perm = torch.arange(lab.size(0), device=lab.device)
    for c in (0, 1, 2):
        idx = (cls == c).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() >= 2:
            perm[idx] = torch.cat([idx[-1:], idx[:-1]])
    return perm


def predict(model, loader, args, cond, means=None, rng=None):
    """Run one condition, return (pred, true, delta_vs_clean_if_swapped)."""
    dev = args.device
    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            text = batch['text'].to(dev)
            audio = batch['audio'].to(dev).float()
            vision = batch['vision'].to(dev).float()
            labels = batch['labels']['M'].to(dev).float().view(-1, 1)

            if cond == 'impute_audio':
                audio = means[0].unsqueeze(0).expand_as(audio).contiguous()
            elif cond == 'impute_video':
                vision = means[1].unsqueeze(0).expand_as(vision).contiguous()
            elif cond == 'impute_both':
                audio = means[0].unsqueeze(0).expand_as(audio).contiguous()
                vision = means[1].unsqueeze(0).expand_as(vision).contiguous()
            elif cond == 'noise_audio':
                audio = audio + 0.5 * means[2] * torch.randn_like(audio)
            elif cond == 'noise_video':
                vision = vision + 0.5 * means[3] * torch.randn_like(vision)
            elif cond == 'shuffle_audio':
                audio = audio[torch.randperm(audio.size(0), device=dev)]
            elif cond == 'shuffle_video':
                vision = vision[torch.randperm(vision.size(0), device=dev)]
            elif cond == 'swap_sameclass':
                perm = same_class_perm(labels.view(-1))
                audio, vision = audio[perm], vision[perm]
            elif cond == 'identity_audio':      # null control: must equal clean
                audio = audio[torch.arange(audio.size(0), device=dev)]
            elif cond == 'scale_audio':         # magnitude control
                audio = 0.5 * audio
            elif cond == 'zeros_audio':
                audio = torch.zeros_like(audio)

            out = model(text, audio, vision)
            preds.append(out['output_logit'].detach().cpu())
            trues.append(labels.detach().cpu())

    return torch.cat(preds), torch.cat(trues)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mosi', choices=['mosi', 'mosei', 'sims'])
    ap.add_argument('--seeds', default='1111')
    ap.add_argument('--config', default=os.path.join('config', 'config.json'))
    ap.add_argument('--out', default=os.path.join('result', 'normal'))
    ap.add_argument('--conds', default='')
    ap.add_argument('--models', default='DLF,GCLF')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(',')]
    conds = ['clean', 'impute_audio', 'impute_video', 'impute_both',
             'noise_audio', 'noise_video', 'shuffle_audio', 'shuffle_video',
             'swap_sameclass']
    if a.conds:
        conds = a.conds.split(',')
    models = a.models.split(',')

    rows = []
    for model_name in models:
        args = get_config_regression(model_name, a.dataset, a.config)
        args['train_mode'] = 'regression'
        args['is_training'] = False
        args['mode'] = 'test'
        args['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        args['gpu_ids'] = [0]
        for k in ('feature_T', 'feature_A', 'feature_V'):
            args[k] = ''
        if a.tag:
            args['ckpt_tag'] = a.tag

        for seed in seeds:
            args['cur_seed_val'] = seed
            ckpt = get_ckpt_path(args, seed)
            if not os.path.exists(ckpt):
                print('MISSING ckpt:', ckpt)
                continue
            setup_seed(seed)
            torch.manual_seed(seed)

            model = build(args, model_name).to(args.device)
            model.load_state_dict(torch.load(ckpt, map_location=args.device), strict=False)
            trainer = ATIO().getTrain(args)
            raw_loader = MMDataLoader(args, 0)['test']
            # NOTE: MMDataLoader sets shuffle=True even for 'test'. That is fine for
            # single-pass metrics but breaks any per-sample (paired) analysis, so we
            # rebuild the test loader deterministically here.
            from torch.utils.data import DataLoader
            loader = DataLoader(raw_loader.dataset, batch_size=args['batch_size'],
                                shuffle=False, num_workers=0)

            mu_a, mu_v = feature_mean(loader, args.device)
            std_a = mu_a.abs().clamp(min=1e-6)
            std_v = mu_v.abs().clamp(min=1e-6)
            means = (mu_a, mu_v, std_a, std_v)

            clean_pred, true = predict(model, loader, args, 'clean')
            res = {}
            for cond in conds:
                if cond == 'clean':
                    p, t = clean_pred, true
                else:
                    p, t = predict(model, loader, args, cond, means=means)
                m = trainer.metrics(p, t)
                m['pred_shift'] = float((p - clean_pred).abs().mean())
                m['pred_std'] = float(p.std())
                m['pred_mean'] = float(p.mean())
                res[cond] = m

            keep = [k for k in res['clean'].keys()]
            print('\n=== %s / %s / seed %d ===' % (model_name, a.dataset, seed))
            hdr = '%-16s ' % 'condition' + ' '.join('%10s' % k for k in keep)
            print(hdr)
            for cond in conds:
                print('%-16s ' % cond + ' '.join('%10.4f' % res[cond][k] for k in keep))
                row = {'model': model_name, 'dataset': a.dataset, 'seed': seed,
                       'condition': cond}
                row.update({k: res[cond][k] for k in keep})
                rows.append(row)

            del model, trainer
            torch.cuda.empty_cache()

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'robustness_%s.csv' % a.dataset)
    keys = ['model', 'dataset', 'seed', 'condition'] + keep
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('\nwrote', path)


if __name__ == '__main__':
    main()
