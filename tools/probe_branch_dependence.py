"""Which branch actually depends on its own modality? (single checkpoint CLI)

Each prediction head is evaluated under clean / audio destroyed / video destroyed
/ both destroyed. A head whose MAE barely moves when its own modality is
destroyed is reading language, not that modality.

    python tools/probe_branch_dependence.py --dataset mosi --variant gclf-new --seed 1111
    python tools/probe_branch_dependence.py --dataset mosi --variant dlf --seeds 1111 1112 1113
    python tools/probe_branch_dependence.py --dataset mosi --model GCLF --seed 1111 --tag GCLF-final

For the whole battery (all variants x seeds, CSV output) use
tools/run_probe_battery.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import probe_lib as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mosi')
    ap.add_argument('--model', default='GCLF')
    ap.add_argument('--variant', default='', help='variant name from run_p0.py')
    ap.add_argument('--seed', type=int, default=1111)
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--config', default=P.DEFAULT_CONFIG)
    a = ap.parse_args()

    seeds = a.seeds or [a.seed]
    if a.variant:
        args, model_name = P.args_for_variant(a.dataset, a.variant, a.config)
    else:
        model_name = a.model
        args = P.build_args(model_name, a.dataset, a.tag, a.config)

    for seed in seeds:
        try:
            model, ckpt = P.load_model(args, model_name, seed)
        except FileNotFoundError as e:
            print('MISSING checkpoint: %s' % e)
            continue
        except P.ArchMismatch as e:
            print('ARCH-MISMATCH %s seed %d\n%s' % (a.variant or model_name, seed, e))
            continue
        loaders = P.get_loaders(args)
        res, _ = P.branch_dependence(model, args, loaders)
        letter, d = P.verdict_branch(res)
        print('\n%s / %s / seed %d\ncheckpoint: %s' % (model_name, a.dataset, seed, ckpt))
        print('%-10s %12s %18s %18s %18s %12s' % ('head', 'clean', *P.CONDS[1:], 'delta(both)'))
        for name, _ in P.HEADS:
            if name not in res['clean']:
                continue
            row = [res[c][name]['mae'] for c in P.CONDS]
            print('%-10s %12.4f %18.4f %18.4f %18.4f %+12.4f'
                  % (name, *row, row[3] - row[0]))
        print('verdict %s | deltas: %s' % (letter, {k: round(v, 4) for k, v in d.items()}))
        if letter == 'B':
            print('  -> non-verbal branches are language copies (fix = architecture)')
        elif letter == 'A':
            print('  -> branch reads its modality, fusion ignores it (fix = fusion)')
        del model


if __name__ == '__main__':
    main()
