"""Shape / wiring smoke test for the P0 model + trainer changes.

Runs on CPU with BERT disabled (random features), so it exercises every new
code path without touching the GPUs or the datasets:

    python tools/smoke_test_p0.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config_regression  # noqa: E402
import importlib  # noqa: E402


def build(cfg_over, model_name='GCLF', dataset='mosi'):
    args = get_config_regression(model_name, dataset, 'config/config.json')
    args.update(cfg_over)
    args['use_bert'] = False
    args['device'] = torch.device('cpu')
    args['train_mode'] = 'regression'
    mod = importlib.import_module('trains.singleTask.model.' + model_name)
    return getattr(mod, model_name)(args), args


def n_params(m):
    return sum(p.numel() for p in m.parameters())


BASE = dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
            use_counterfactual=True, use_proto=False,
            cl_weight=0.05, gate_weight=0.01, cf_weight=0.05)

LEGACY = dict(BASE, graph_alpha_init=0.0)
FIXED = dict(BASE, graph_alpha_init=0.0, graph_alpha_min=0.1,
             graph_window=1, graph_dilations=[2, 4],
             graph_shared_mode='proto', graph_shared_protos=8,
             cl_soft=True, cl_sigma=0.5, cl_queue=True,
             cf_pair='nn', cf_max_dy=0.8, modality_dropout=0.3,
             task_lang_weight=3.0, lang_cf_mode='span')


def run(tag, cfg, model_name='GCLF'):
    torch.manual_seed(0)
    model, args = build(cfg, model_name)
    model.train()
    B, T = 4, 50
    text = torch.randn(B, T, 768)
    audio = torch.randn(B, T, 5)
    video = torch.randn(B, T, 20)
    perm = torch.tensor([1, 0, 3, 2])
    out = model(text, audio, video)
    assert out['output_logit'].shape == (B, 1), out['output_logit'].shape
    assert 'c_pool' in out and len(out['c_pool']) == 3
    # counterfactual re-run through the exposed method
    out_cf, lfa_cf = model.counterfactual_forward(out, perm)
    assert out_cf.shape == (B, 1)
    # old in-forward path must still work
    out2 = model(text, audio, video, cf_perm=perm)
    if cfg.get('use_counterfactual', True):
        assert 'output_logit_cf' in out2
    al = model.graph_router.get_alphas() if getattr(model, 'graph_router', None) else {}
    print(f'{tag:14s} params={n_params(model)/1e6:.3f}M  alphas={al}  OK')
    return model


def main():
    dlf, _ = build({}, model_name='DLF')
    print(f'{"DLF":14s} params={n_params(dlf)/1e6:.3f}M')
    plus = run('dlf-plus', dict(BASE, use_graph=False, use_dual_contrastive=False,
                                use_counterfactual=False, capacity_extra_layers=3))
    legacy = run('gclf-legacy', LEGACY)
    fixed = run('gclf-fixed', FIXED)
    # ablations that must not crash on missing edge types
    run('graph-dense', dict(LEGACY, graph_semantic_mode='dense'))
    run('graph-notemporal', dict(LEGACY, graph_edge_temporal=False))
    run('graph-noshared', dict(LEGACY, graph_edge_shared=False))
    run('graph-alpha1', dict(LEGACY, graph_alpha_init=1.0))
    print('\nparam delta vs DLF:')
    print(f'  dlf-plus  +{(n_params(plus) - n_params(dlf)) / 1e6:.4f}M')
    print(f'  gclf-leg  +{(n_params(legacy) - n_params(dlf)) / 1e6:.4f}M')
    print(f'  gclf-fix  +{(n_params(fixed) - n_params(dlf)) / 1e6:.4f}M')

    # ---- trainer-level loss paths (no data needed) ----
    from trains.singleTask.GCLF import GCLF as Trainer
    _, args = build(FIXED)
    tr = Trainer(args)
    lab = torch.tensor([[-2.0], [0.0], [1.5], [2.5]])
    cls = tr._class_ids(lab)
    perm, mask = tr._build_cf_perm_nn(torch.randn(4, 150), lab)
    assert perm.shape == (4,) and mask.shape == (4,)
    perm2, mask2 = tr._build_cf_perm(cls)
    a = torch.nn.functional.normalize(torch.randn(4, 50), dim=-1)
    loss = tr._supcon(a, cls, 0.1, pos_mask=tr._pos_mask(cls), labels=lab,
                      soft=True, sigma=0.5)
    assert loss.dim() == 0
    print(f'trainer losses    supcon(soft)={float(loss):.4f}  cf_pair_nn={perm.tolist()}  OK')


if __name__ == '__main__':
    main()
