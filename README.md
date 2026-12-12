# GCLF — Measuring and Regularising Modality Dependence in Language-Focused Multimodal Sentiment Analysis

Official code for the paper

> **Measuring and Regularising Modality Dependence in Language-Focused Multimodal Sentiment Analysis**
> Boting Liu, Jiean Mo

This repository contains (i) **GCLF**, a graph-augmented, counterfactually regularised
extension of the disentangled language-focused (DLF) backbone, and (ii) the **measurement
protocol** used in the paper to test whether the acoustic and visual branches of a
language-focused fusion model actually use their nominal modalities.

The protocol has three parts, applied to CMU-MOSI, CMU-MOSEI and CH-SIMS:

- **M1 — modality-destruction probe** (inference only): replaces audio and video by their
  per-dimension mean and reports how far every prediction head's error moves toward the
  constant-prediction baseline. `tools/run_probe_battery.py`
- **M2 — training-time deletion control**: zeroes the non-verbal inputs during training while
  keeping every parameter, isolating information from capacity. (`nonverbal_mode = "zero"`,
  run via `run_p0.py --group textonly`)
- **M3 — parameter-matched control**: spends the same parameter budget on plain language-side
  capacity instead of the GCLF modules. (the `dlf-plus` variant)

The headline finding: on MOSI and MOSEI the non-verbal branches are functionally inert, and
removing the non-verbal inputs during training **improves** the full model by 1.28 Acc-7
(5/5 seeds, p = 0.003); on CH-SIMS the inputs help only when the auxiliary losses are active,
i.e. they act as a training-time regulariser rather than as evidence at inference.

---

## Requirements

- Python 3.9, PyTorch 1.13 with CUDA 11.7 (see `requirements.txt` for the other packages)
- `pip install -r requirements.txt`

## Data

Place the processed feature files under `dataset/` exactly as produced by the standard MSA
toolkits:

```
dataset/MOSI/Processed/aligned_50.pkl
dataset/MOSEI/Processed/aligned_50.pkl
dataset/CH-SIMS/Processed/unaligned_39.pkl
```

- CMU-MOSI / CMU-MOSEI: CMU-MultimodalSDK (https://github.com/A2Zadeh/CMU-MultimodalSDK)
- CH-SIMS: MMSA repository (https://github.com/thuiar/MMSA)

Pretrained text encoders: `bert-base-uncased` (MOSI/MOSEI) is auto-downloaded by
`transformers`; CH-SIMS uses `bert-base-chinese` (set `pretrained` in `config/config.json`,
default `./bert-base-chinese`).

## Quick start

```bash
python train.py mosi      # train GCLF on CMU-MOSI (single seed)
python test.py  mosei     # evaluate a saved checkpoint on CMU-MOSEI
```

## Reproducing the paper

All numbers in the paper come from `run_p0.py`, which trains every configuration over seeds
and appends per-seed results to `result/p0/`. Use `python run_p0.py --list` to see the
variants and groups.

```bash
# main comparison + the two controls (5 seeds; --probe also runs the M1 probe per seed)
python run_p0.py mosi --group main --seeds 1111 1112 1113 1114 1115 --probe

# deletion control (M2)
python run_p0.py mosi --group textonly --seeds 1111 1112 1113 1114 1115 --probe

# the five repairs, one objection at a time (3 seeds)
python run_p0.py mosi --group fix --seeds 1111 1112 1113

# MOSEI (3 seeds, cost reasons) and CH-SIMS (5 seeds)
python run_p0.py mosei --group main --seeds 1111 1112 1113
python run_p0.py sims  --group textonly --seeds 1111 1112 1113 1114 1115
```

Other groups: `ablate` (leave-one-out on the repaired model), `rezero` (ReZero
initialisation study), `sweep` (hyper-parameter sensitivity), `langcf` (language-side
counterfactual, MOSEI).

### Paired statistics

```bash
python tools/stats_report.py --csv result/p0/per_seed_p0_mosi.csv \
       --ref dlf --primary acc_7 MAE --out result/p0/stats_mosi.md
```

### The modality-destruction probe (M1) on existing checkpoints

```bash
python tools/run_probe_battery.py --dataset mosi   # dlf / dlf-plus / gclf-legacy / gclf-new
python tools/run_probe_battery.py --dataset sims
python tools/verify_checkpoints.py --dataset mosi --group main   # architecture sanity check
```

### Figures

```bash
python scripts/plot_paper_figs.py --outdir figs --png
```

## The GCLF model

When `use_cig / use_graph / use_dual_contrastive / use_counterfactual` are all `False`, the
forward pass is exactly the DLF backbone. Key switches (see `config/config.json`, section
`GCLF`): `graph_alpha_init` / `graph_alpha_min` / `graph_use_loss_weight` (router
activation), `cl_soft` / `cl_sigma` / `cl_queue` (contrastive objective), `cf_pair` /
`cf_max_dy` (counterfactual pairing), `graph_dilations` / `graph_shared_mode` (graph
structure), `nonverbal_mode` (`"keep"` or `"zero"`), `capacity_extra_layers` (M3 control).

## Released results

`result/p0/per_seed_p0_{mosi,mosei,sims}.csv` and `result/p0/probes/*.csv` contain every
number behind the paper's tables (Tables 5, 6, 11–15 and the probe tables).

## License

MIT, inherited from the DLF code base (AAAI 2025). See `LICENSE`.

## Citation

```bibtex
@article{liu2026gclf,
  title   = {Measuring and Regularising Modality Dependence in Language-Focused Multimodal Sentiment Analysis},
  author  = {Liu, Boting and Mo, Jiean},
  journal = {Applied Intelligence},
  year    = {2026},
  note    = {under review}
}
```
