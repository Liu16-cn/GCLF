"""How much sentiment information does each branch carry? (single checkpoint CLI)

Reports MAE / Pearson r / binary accuracy of every head the model already
produces, plus the constant baseline (always predict the train label mean).
If the audio head sits at the same accuracy as the language head, the two heads
are reading the same signal.

    python tools/probe_modality_heads.py --dataset mosi --variant gclf-new --seed 1111
    python tools/probe_modality_heads.py --dataset mosi --variant dlf --seeds 1111 1112 1113
    python tools/probe_modality_heads.py --dataset mosi --model DLF --seed 1111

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
        res = P.head_quality(model, args, loaders)
        cb = res['const_baseline']
        print('\n%s / %s / seed %d\ncheckpoint: %s' % (model_name, a.dataset, seed, ckpt))
        print('constant baseline (train mean %+.3f): MAE %.4f' % (cb['value'], cb['mae']))
        print('%-10s %8s %8s %8s %8s %10s' % ('head', 'MAE', 'Corr', 'std(pred)', 'Acc-2*', 'vs const'))
        for name in ('fused', 'language', 'audio', 'video', 'shared'):
            if name not in res:
                continue
            r = res[name]
            print('%-10s %8.4f %8.3f %8.3f %8.3f %+10.4f'
                  % (name, r['mae'], r['corr'], r['std'], r['acc2'], cb['mae'] - r['mae']))
        del model


if __name__ == '__main__':
    main()
