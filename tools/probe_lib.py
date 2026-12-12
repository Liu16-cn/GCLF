"""Shared helpers for the checkpoint probes (no argparse, no printing).

Used by tools/probe_branch_dependence.py, tools/probe_modality_heads.py,
tools/run_probe_battery.py and tools/verify_checkpoints.py. Inference only.

Two rules that matter for correctness:

* the model is always built with the *variant's full config* (not just the
  ckpt tag), otherwise a variant whose architecture differs from config.json
  defaults is probed with the wrong graph/size;
* loading is architecture-strict. `strict=False` silently leaves missing
  parameters at their random init, which produces plausible-looking but
  meaningless probe numbers, so any missing / unexpected / shape-mismatched
  key is reported as an error instead.
"""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config_regression  # noqa: E402
from data_loader import MMDataLoader  # noqa: E402
from trains.singleTask.misc import get_ckpt_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# (readable name, key in the model's forward output)
HEADS = [('fused', 'output_logit'),
         ('language', 'logits_l_hetero'),
         ('audio', 'logits_a_hetero'),
         ('video', 'logits_v_hetero'),
         ('shared', 'logits_c')]
CONDS = ['clean', 'audio_destroyed', 'video_destroyed', 'both_destroyed']
DEFAULT_CONFIG = os.path.join(str(ROOT), 'config', 'config.json')


class ArchMismatch(RuntimeError):
    """The checkpoint was trained with a different variant configuration."""

    def __init__(self, path, shapes, missing, unexpected):
        self.path = path
        self.shapes = shapes
        self.missing = missing
        self.unexpected = unexpected
        msg = ['checkpoint does not match the model built from this variant config:',
               '  %s' % path]
        for k, a, b in shapes[:8]:
            msg.append('  shape mismatch %s: checkpoint %s vs model %s' % (k, a, b))
        if len(shapes) > 8:
            msg.append('  ... %d more shape mismatches' % (len(shapes) - 8))
        if missing:
            msg.append('  missing in checkpoint (%d): %s' % (len(missing), ', '.join(missing[:8])))
        if unexpected:
            msg.append('  unexpected in checkpoint (%d): %s'
                       % (len(unexpected), ', '.join(unexpected[:8])))
        msg.append('  -> this file was produced by a different variant; retrain that '
                   '(variant, seed) pair or pass the right --variant')
        super().__init__('\n'.join(msg))


def resolve_variant(dataset, variant):
    """(model_name, cfg) for a variant of the run_p0.py registry."""
    from run_p0 import variant_cfg
    return variant_cfg(dataset, variant)


def build_args(model_name, dataset, tag='', config=DEFAULT_CONFIG, overrides=None):
    """Config with the variant overrides applied, exactly as run_p0 does it."""
    args = get_config_regression(model_name, dataset, config)
    if overrides:
        args.update(overrides)
    args['train_mode'] = 'regression'
    args['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for k in ('feature_T', 'feature_A', 'feature_V'):
        args[k] = ''
    if tag:
        args['ckpt_tag'] = tag
    return args


def args_for_variant(dataset, variant, config=DEFAULT_CONFIG):
    """(args, model_name, ckpt_path_for_seed) for one registry variant."""
    model_name, cfg = resolve_variant(dataset, variant)
    args = build_args(model_name, dataset, cfg.get('ckpt_tag', variant), config, overrides=cfg)
    return args, model_name


def load_model(args, model_name, seed, ckpt=None, verify_only=False):
    """Build the model for `args` and load the checkpoint, architecture-strict."""
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    model = getattr(mod, model_name)(args).to(args['device'])
    path = ckpt or get_ckpt_path(args, seed)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    sd = torch.load(path, map_location=args['device'])
    msd = model.state_dict()
    shapes = [(k, tuple(sd[k].shape), tuple(msd[k].shape))
              for k in msd if k in sd and tuple(sd[k].shape) != tuple(msd[k].shape)]
    missing = [k for k in msd if k not in sd]
    unexpected = [k for k in sd if k not in msd]
    if shapes or missing or unexpected:
        raise ArchMismatch(path, shapes, missing, unexpected)
    if verify_only:
        return model, path
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, path


def get_loaders(args):
    return MMDataLoader(args, 0)


def train_label_mean(loaders):
    ys = np.concatenate([b['labels']['M'].numpy() for b in loaders['train']]).reshape(-1)
    return float(ys.mean())


def _pearson(p, y):
    if p.std() < 1e-8:
        return float('nan')
    return float(np.corrcoef(p, y)[0, 1])


def _acc2(p, y, thr=0.1):
    nz = np.abs(y) > thr
    if not nz.any():
        return float('nan')
    return float(((p[nz] * y[nz]) > 0).mean())


def _collect(model, args, loader, conds, destroy=None):
    out = {c: {k: [] for k, _ in HEADS} for c in conds}
    ys = []
    with torch.no_grad():
        for batch in loader:
            text = batch['text'].to(args['device'])
            audio = batch['audio'].float().to(args['device'])
            video = batch['vision'].float().to(args['device'])
            y = batch['labels']['M'].to(args['device']).view(-1, 1)
            ys.append(y.cpu().numpy().reshape(-1))
            for cond in conds:
                au, vi = audio, video
                if destroy is not None:
                    if cond in ('audio_destroyed', 'both_destroyed'):
                        au = destroy[0].unsqueeze(0).expand_as(audio).contiguous()
                    if cond in ('video_destroyed', 'both_destroyed'):
                        vi = destroy[1].unsqueeze(0).expand_as(video).contiguous()
                res = model(text, au, vi)
                for name, key in HEADS:
                    if key in res:
                        out[cond][name].append(res[key].detach().cpu().numpy().reshape(-1))
    return out, np.concatenate(ys)


def branch_dependence(model, args, loaders):
    """MAE / Corr of every head with audio and/or video replaced by the test-set
    per-dimension mean (content destroyed, distribution preserved)."""
    n, sa, sv = 0, None, None
    with torch.no_grad():
        for b in loaders['test']:
            au = b['audio'].float()
            vi = b['vision'].float()
            sa = au.sum(0) if sa is None else sa + au.sum(0)
            sv = vi.sum(0) if sv is None else sv + vi.sum(0)
            n += au.size(0)
    destroy = ((sa / n).to(args['device']), (sv / n).to(args['device']))
    out, y = _collect(model, args, loaders['test'], CONDS, destroy=destroy)
    res = {}
    for cond in CONDS:
        res[cond] = {}
        for name, _ in HEADS:
            if not out[cond][name]:
                continue
            p = np.concatenate(out[cond][name])
            res[cond][name] = dict(mae=float(np.abs(p - y).mean()), corr=_pearson(p, y))
    return res, y


def head_quality(model, args, loaders):
    """Accuracy of every head on clean inputs, plus the constant baseline."""
    out, y = _collect(model, args, loaders['test'], ['clean'])
    const = train_label_mean(loaders)
    res = {'const_baseline': dict(mae=float(np.abs(y - const).mean()), value=const)}
    for name, _ in HEADS:
        if not out['clean'][name]:
            continue
        p = np.concatenate(out['clean'][name])
        res[name] = dict(mae=float(np.abs(p - y).mean()), corr=_pearson(p, y),
                         acc2=_acc2(p, y), std=float(p.std()))
    return res


def head_agreement(model, args, loaders):
    """How far every head is from the language head, in label units.

    If the "audio" and "video" heads were reading their own modality their
    predictions would differ from the language head by far more than the label
    noise; near-identical predictions mean the branches are copies.
    """
    out, y = _collect(model, args, loaders['test'], ['clean'])
    heads = {name: np.concatenate(v) for name, v in out['clean'].items() if v}
    res = {}
    if 'language' not in heads:
        return res
    ref = heads['language']
    for name, p in heads.items():
        if name == 'language':
            continue
        res[name] = dict(mae_vs_language=float(np.abs(p - ref).mean()),
                         corr_vs_language=_pearson(p, ref))
    return res


def verdict_branch(res):
    """(verdict letter, deltas) for the branch-dependence table."""
    d = {}
    for name in ('audio', 'language', 'fused'):
        if name in res['clean'] and name in res['both_destroyed']:
            d[name] = res['both_destroyed'][name]['mae'] - res['clean'][name]['mae']
    if d.get('audio', 1.0) < 0.05 and d.get('language', 1.0) < 0.05:
        return 'B', d
    if d.get('audio', 0.0) >= 0.10 and d.get('fused', 1.0) < 0.05:
        return 'A', d
    return 'mixed', d
