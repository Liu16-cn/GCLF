"""
Model complexity for the GCLF paper: parameter counts (and a quick
inference-time estimate) of DLF vs GCLF, including the BERT / non-BERT
breakdown and the GCLF-only overhead (DMGR + contrastive + counterfactual).

Only constructs the models in memory; nothing is modified or retrained.

Copy this file to the project root (F:\\projects\\DLF) and run from there:

    python complexity.py mosi
    python complexity.py mosei
"""
import argparse
import importlib
import os
import time

import torch

from config import get_config_regression


def build(model_name, args):
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    return getattr(mod, model_name)(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['mosi', 'mosei'])
    args = ap.parse_args()

    cfg = os.path.join('config', 'config.json')
    results = []
    for name in ('DLF', 'GCLF'):
        a = get_config_regression(name, args.dataset, cfg)
        model = build(name, a)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        bert = sum(p.numel() for p in model.text_model.parameters())
        non_bert = total - bert
        print(f'{name}: total={total:,}  trainable={trainable:,}  '
              f'BERT={bert:,}  non-BERT={non_bert:,}')
        results.append((name, total, trainable, non_bert))

        # quick per-sample inference time on a dummy batch
        if torch.cuda.is_available():
            model = model.cuda()
        feat = a.feature_dims  # [text, audio, vision]
        T = 50  # aligned sequence length of MOSI / MOSEI
        text = torch.zeros(1, 3, T).long()
        audio = torch.randn(1, T, feat[1])
        vision = torch.randn(1, T, feat[2])
        if torch.cuda.is_available():
            text, audio, vision = text.cuda(), audio.cuda(), vision.cuda()
        with torch.no_grad():
            for _ in range(2):  # warm-up
                model(text, audio, vision)
            t0 = time.time()
            for _ in range(10):
                model(text, audio, vision)
            dt = (time.time() - t0) / 10 * 1000
        print(f'  inference ~{dt:.1f} ms/sample')

    d_total, g_total = results[0][1], results[1][1]
    print(f'\nGCLF - DLF overhead = {g_total - d_total:,} params '
          f'({(g_total - d_total) / d_total * 100:.2f}% of DLF)')


if __name__ == '__main__':
    main()
