"""
Case study for the GCLF paper.

Runs the trained GCLF and DLF models on the MOSI/MOSEI test set, prints a
sanity-check of the test metrics (so you can confirm the checkpoint matches
the paper), and dumps a few representative samples with their true / DLF /
GCLF sentiment scores.

Only READS the checkpoints and data; nothing is modified or retrained.

Copy this file to the project root (F:\\projects\\DLF) and run from there:

    python case_study.py mosi \
        --gclf-ckpt pt/GCLFmosi_s1111_GCLF-final.pth \
        --dlf-ckpt  pt/DLFmosi_s1111_DLF.pth

    python case_study.py mosei \
        --gclf-ckpt pt/GCLFmosei_s1111.pth \
        --dlf-ckpt  pt/DLFmosei_s1111.pth

Check the printed sanity metric:
  * MOSI: GCLF Acc-7 should be ~47.23, DLF ~45.19.
  * MOSEI: GCLF Acc-7 should be ~53.85, DLF ~53.08.
If the numbers are off, the checkpoint is not the one reported in the paper
(pick the correct file; checkpoints are overwritten between runs).

Output: result/normal/case_study_<dataset>.csv  (one row per test sample).
"""
import argparse
import importlib
import os

import numpy as np
import torch

from config import get_config_regression
from data_loader import MMDataset


def build_model(model_name, args, ckpt_path):
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    model = getattr(mod, model_name)(args)
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def predict(model, text, audio, vision):
    with torch.no_grad():
        out = model(text, audio, vision)
    return float(out['output_logit'].cpu().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['mosi', 'mosei'])
    ap.add_argument('--gclf-ckpt', required=True)
    ap.add_argument('--dlf-ckpt', required=True)
    ap.add_argument('--topk', type=int, default=8, help='samples printed per group')
    args = ap.parse_args()

    cfg = os.path.join('config', 'config.json')
    g_args = get_config_regression('GCLF', args.dataset, cfg)
    d_args = get_config_regression('DLF', args.dataset, cfg)
    for a in (g_args, d_args):
        a['feature_T'] = ''
        a['feature_A'] = ''
        a['feature_V'] = ''
        a['train_mode'] = 'regression'

    ds = MMDataset(g_args, mode='test')
    print(f'Test samples: {len(ds)}')

    gclf = build_model('GCLF', g_args, args.gclf_ckpt)
    dlf = build_model('DLF', d_args, args.dlf_ckpt)
    print('Models loaded.')

    rows = []  # (id, raw_text, true, dlf, gclf)
    preds_d, preds_g, trues = [], [], []
    for i in range(len(ds)):
        s = ds[i]
        text = s['text'].unsqueeze(0)
        audio = s['audio'].unsqueeze(0)
        vision = s['vision'].unsqueeze(0)
        if torch.cuda.is_available():
            text, audio, vision = text.cuda(), audio.cuda(), vision.cuda()
        y = float(s['labels']['M'].item())
        pg = predict(gclf, text, audio, vision)
        pd = predict(dlf, text, audio, vision)
        trues.append(y)
        preds_g.append(pg)
        preds_d.append(pd)
        rows.append((str(s['id']), str(s['raw_text']), y, pd, pg))

    # sanity check: should reproduce the paper's test metrics
    for name, preds in (('DLF', preds_d), ('GCLF', preds_g)):
        p = np.clip(np.array(preds), -3.0, 3.0)
        t = np.clip(np.array(trues), -3.0, 3.0)
        acc7 = np.mean(np.round(p) == np.round(t)) * 100
        mae = np.mean(np.abs(p - t))
        corr = np.corrcoef(p, t)[0, 1]
        print(f'[{name}] Acc-7={acc7:.2f}  MAE={mae:.4f}  Corr={corr:.4f}')

    def err(p, y):
        return abs(p - y)

    # group 1: GCLF closest to truth than DLF (biggest improvement)
    better = sorted(rows, key=lambda r: err(r[3], r[2]) - err(r[4], r[2]), reverse=True)
    # group 2: both models far from truth (honest failure cases)
    both = sorted(rows, key=lambda r: err(r[3], r[2]) + err(r[4], r[2]), reverse=True)

    print('\n===== GCLF helps most (DLF error - GCLF error, largest first) =====')
    for sid, txt, y, pd, pg in better[:args.topk]:
        print(f'[{sid}] true={y:+.2f}  DLF={pd:+.2f}  GCLF={pg:+.2f}')
        print(f'    "{txt}"')

    print('\n===== both wrong (failure cases, largest error first) =====')
    for sid, txt, y, pd, pg in both[:args.topk]:
        print(f'[{sid}] true={y:+.2f}  DLF={pd:+.2f}  GCLF={pg:+.2f}')
        print(f'    "{txt}"')

    out = os.path.join('result', 'normal', f'case_study_{args.dataset}.csv')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('id,raw_text,true,DLF,GCLF\n')
        for sid, txt, y, pd, pg in rows:
            txt = txt.replace('"', '""').replace('\n', ' ').replace('\r', ' ')
            f.write(f'"{sid}","{txt}",{y:.4f},{pd:.4f},{pg:.4f}\n')
    print(f'\nFull per-sample predictions written to {out}')


if __name__ == '__main__':
    main()
