"""Run the checkpoint probes over every (variant, seed) and write paper-ready CSVs.

Inference only: it loads the checkpoints already produced by run_p0.py, so it
takes minutes, not GPU-hours. No retraining, no shell loop.

    # the P0 main comparison (dlf / dlf-plus / gclf-legacy / gclf-new), 3 seeds
    python tools/run_probe_battery.py --dataset mosi

    # write your own selection
    python tools/run_probe_battery.py --dataset mosi --variants gclf-legacy gclf-new \
        --seeds 1111 1112 1113

    # MOSEI, one seed (the checkpoints must exist)
    python tools/run_probe_battery.py --dataset mosei --seeds 1111

Outputs (fit for the paper tables):
    result/p0/probes/branch_dependence_<dataset>.csv   one row per head x condition
    result/p0/probes/head_quality_<dataset>.csv        one row per head, clean inputs
    result/p0/probes/summary_<dataset>.md              aggregated over seeds
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import probe_lib as P  # noqa: E402

OUT = os.path.join('result', 'p0', 'probes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mosi')
    ap.add_argument('--variants', nargs='+', default=['dlf', 'dlf-plus', 'gclf-legacy', 'gclf-new'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1111, 1112, 1113])
    ap.add_argument('--config', default=P.DEFAULT_CONFIG)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--strict', action='store_true',
                    help='abort when a checkpoint is missing (default: skip and report)')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    branch_rows, head_rows, agree_rows, summary = [], [], [], []
    missing = []

    for variant in a.variants:
        try:
            vargs, model_name = P.args_for_variant(a.dataset, variant, a.config)
        except KeyError:
            print('unknown variant %r (see python run_p0.py --list)' % variant)
            continue
        for seed in a.seeds:
            try:
                model, ckpt = P.load_model(vargs, model_name, seed)
            except FileNotFoundError as e:
                msg = '%s seed %d: missing %s' % (variant, seed, e)
                missing.append(msg)
                print('MISSING ' + msg)
                if a.strict:
                    raise SystemExit('abort: ' + msg)
                continue
            except P.ArchMismatch as e:
                msg = '%s seed %d: ARCH-MISMATCH %s' % (variant, seed, e.path)
                missing.append(msg)
                print('\n' + str(e) + '\n')
                if a.strict:
                    raise SystemExit('abort: ' + msg)
                continue
            print('probing %-12s seed %d ...' % (variant, seed), end='', flush=True)
            loaders = P.get_loaders(vargs)
            bres, _ = P.branch_dependence(model, vargs, loaders)
            hres = P.head_quality(model, vargs, loaders)
            agres = P.head_agreement(model, vargs, loaders)
            for head, r in agres.items():
                agree_rows.append(dict(variant=variant, model=model_name, seed=seed, head=head,
                                       mae_vs_language='%.4f' % r['mae_vs_language'],
                                       corr_vs_language='%.4f' % r['corr_vs_language']))
            for cond in P.CONDS:
                for head, _ in P.HEADS:
                    if head in bres[cond]:
                        branch_rows.append(dict(variant=variant, model=model_name, seed=seed,
                                                head=head, condition=cond,
                                                mae='%.4f' % bres[cond][head]['mae'],
                                                corr='%.4f' % bres[cond][head]['corr']))
            for head, _ in P.HEADS:
                if head in hres:
                    head_rows.append(dict(variant=variant, model=model_name, seed=seed, head=head,
                                          mae='%.4f' % hres[head]['mae'],
                                          corr='%.4f' % hres[head]['corr'],
                                          acc2='%.4f' % hres[head]['acc2'],
                                          std='%.4f' % hres[head]['std']))
            summary.append(dict(variant=variant, model=model_name, seed=seed,
                                audio_delta=bres['both_destroyed']['audio']['mae']
                                - bres['clean']['audio']['mae'],
                                video_delta=bres['both_destroyed']['video']['mae']
                                - bres['clean']['video']['mae'],
                                fused_delta=bres['both_destroyed']['fused']['mae']
                                - bres['clean']['fused']['mae'],
                                audio_mae=bres['clean']['audio']['mae'],
                                language_mae=bres['clean']['language']['mae'],
                                audio_corr=bres['clean']['audio']['corr'],
                                const_mae=hres['const_baseline']['mae']))
            print(' done')
            del model

    def write(name, rows):
        if not rows:
            return
        path = os.path.join(a.out, name)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('wrote', path)

    write('branch_dependence_%s.csv' % a.dataset, branch_rows)
    write('head_quality_%s.csv' % a.dataset, head_rows)
    write('head_agreement_%s.csv' % a.dataset, agree_rows)
    write('delta_summary_%s.csv' % a.dataset, summary)

    # aggregated markdown, one line per variant
    if summary:
        lines = ['# Probe summary (%s, seeds %s)' % (a.dataset, ','.join(map(str, a.seeds))), '',
                 'audio_delta = MAE change of the audio head when audio and video are',
                 'replaced by their test-set per-dimension mean. A head that needs its',
                 'modality shows a large positive delta; ~0 means it reads language.', '',
                 '| variant | seeds | audio head MAE (clean) | audio_delta | video_delta | fused_delta | const MAE |',
                 '|---|---|---|---|---|---|---|']
        for v in a.variants:
            rows = [r for r in summary if r['variant'] == v]
            if not rows:
                continue
            n = len(rows)
            lines.append('| %s | %d | %.4f | %+.4f | %+.4f | %+.4f | %.4f |'
                         % (v, n,
                            sum(r['audio_mae'] for r in rows) / n,
                            sum(r['audio_delta'] for r in rows) / n,
                            sum(r['video_delta'] for r in rows) / n,
                            sum(r['fused_delta'] for r in rows) / n,
                            sum(r['const_mae'] for r in rows) / n))
        path = os.path.join(a.out, 'summary_%s.md' % a.dataset)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print('\n' + '\n'.join(lines))
        print('\nwrote', path)

    if missing:
        print('\n%d checkpoint(s) missing:' % len(missing))
        for m in missing:
            print('  ' + m)


if __name__ == '__main__':
    main()
