"""Regression check: with the legacy config the refactored model must reproduce
the published numbers of a stored checkpoint.

The published MOSI GCLF-final numbers come from
    pt/GCLFmosi_s1111_GCLF-final.pth
      acc_7 47.23 | acc_5 53.94 | acc_2 84.76 | F1 84.78 | Corr 0.7816 | MAE 0.7417
If this script prints those values, the P0 refactor is numerically neutral for
the old configuration (all new switches default to their legacy values).

    python tools/check_legacy_ckpt.py [--dataset mosi] [--model GCLF]
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config_regression  # noqa: E402
from data_loader import MMDataLoader  # noqa: E402
from trains import ATIO  # noqa: E402
from trains.singleTask.misc import get_ckpt_path  # noqa: E402

REF = {
    'acc_7': 47.23, 'acc_5': 53.94, 'acc_2': 84.76,
    'F1_score': 84.78, 'Corr': 0.7816, 'MAE': 0.7417,
}
# metricsTop returns accuracies in [0, 1]; run.py rescales them by 100
PCT = {'acc_7', 'acc_5', 'acc_2', 'F1_score'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mosi')
    ap.add_argument('--model', default='GCLF')
    ap.add_argument('--seed', type=int, default=1111)
    ap.add_argument('--tag', default='GCLF-final')
    ap.add_argument('--config', default=os.path.join('config', 'config.json'))
    a = ap.parse_args()

    args = get_config_regression(a.model, a.dataset, a.config)
    args['train_mode'] = 'regression'
    args['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args['ckpt_tag'] = a.tag
    for k in ('feature_T', 'feature_A', 'feature_V'):
        args[k] = ''
    ckpt = get_ckpt_path(args, a.seed)
    if not os.path.exists(ckpt):
        raise SystemExit('checkpoint not found: %s' % ckpt)

    mod = importlib.import_module('trains.singleTask.model.' + a.model)
    model = getattr(mod, a.model)(args).to(args.device)
    sd = torch.load(ckpt, map_location=args.device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('missing keys   :', [k for k in missing])
    print('unexpected keys:', [k for k in unexpected])
    model.eval()

    loader = MMDataLoader(args, 0)['test']
    trainer = ATIO().getTrain(args)
    res = trainer.do_test(model, loader, mode='TEST')
    if getattr(model, 'graph_router', None) is not None:
        print('alphas:', model.graph_router.get_alphas())

    print('\n%-10s %10s %10s %s' % ('metric', 'checkpoint', 'ref', 'delta'))
    ok = True
    for k, v in REF.items():
        if k not in res:
            continue
        cur = res[k] * 100.0 if k in PCT else res[k]
        d = cur - v
        flag = '' if abs(d) < 0.05 else '  <-- MISMATCH'
        ok = ok and abs(d) < 0.05
        print('%-10s %10.4f %10.4f %+10.4f%s' % (k, cur, v, d, flag))
    print('\nREGRESSION:', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
