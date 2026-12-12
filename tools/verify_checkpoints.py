"""Is every checkpoint in pt/ actually the model its file name claims?

Checks (variant, seed) against the run_p0.py registry: builds the model from that
variant's config and compares key sets and shapes with the stored state dict.
No forward pass, a couple of seconds per checkpoint.

Use it before any probe battery, and after a crashed / parallel run, because
`load_state_dict(..., strict=False)` would silently accept a wrong
architecture (missing parameters stay at random init) and every number
computed from it would be meaningless.

    python tools/verify_checkpoints.py --dataset mosi --group main
    python tools/verify_checkpoints.py --dataset mosi --variants dlf gclf-legacy \
        --seeds 1111 1112 1113

Exit code 0 when every checkpoint is consistent, 1 otherwise.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import probe_lib as P  # noqa: E402
from trains.singleTask.misc import get_ckpt_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mosi')
    ap.add_argument('--group', default='',
                    help='take the variant list from this run_p0.py group (e.g. main, fix)')
    ap.add_argument('--variants', nargs='+', default=['dlf', 'dlf-plus', 'gclf-legacy', 'gclf-new'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1111, 1112, 1113])
    ap.add_argument('--config', default=P.DEFAULT_CONFIG)
    a = ap.parse_args()

    if a.group:
        from run_p0 import GROUPS
        a.variants = list(GROUPS[a.group].keys())

    print('%-14s %6s %-10s %s' % ('variant', 'seed', 'status', 'detail'))
    print('-' * 78)
    bad = 0
    for variant in a.variants:
        try:
            args, model_name = P.args_for_variant(a.dataset, variant, a.config)
        except KeyError:
            print('%-14s %6s %-10s %s' % (variant, '-', 'UNKNOWN', 'not in run_p0.py registry'))
            bad += 1
            continue
        for seed in a.seeds:
            path = get_ckpt_path(args, seed)
            if not os.path.exists(path):
                print('%-14s %6d %-10s %s' % (variant, seed, 'NOFILE', path))
                bad += 1
                continue
            try:
                _, _ = P.load_model(args, model_name, seed, ckpt=path, verify_only=True)
                print('%-14s %6d %-10s %s' % (variant, seed, 'OK',
                                              '%s (%.1f MB)' % (path, os.path.getsize(path) / 1e6)))
            except P.ArchMismatch as e:
                detail = []
                for k, a_shape, b_shape in e.shapes[:3]:
                    detail.append('%s %s vs %s' % (k.split('.')[-2], a_shape, b_shape))
                if e.missing:
                    detail.append('missing %d: %s' % (len(e.missing), ', '.join(e.missing[:3])))
                if e.unexpected:
                    detail.append('unexpected %d: %s' % (len(e.unexpected), ', '.join(e.unexpected[:3])))
                print('%-14s %6d %-10s %s' % (variant, seed, 'MISMATCH', '; '.join(detail)))
                bad += 1

    print('-' * 78)
    if bad:
        print('%d checkpoint(s) inconsistent with their variant config.' % bad)
        print('Retrain the affected pairs, e.g.  python run_p0.py %s --group %s --only <variant> '
              '--seeds <seed> --no-resume' % (a.dataset, a.group or 'main'))
        return 1
    print('all checkpoints consistent with their variant config')
    return 0


if __name__ == '__main__':
    sys.exit(main())
