"""Run GCLF hyper-parameter sweeps on a dataset and print a comparison table.

Sweeps (each keeps the GCLF-final config, only the swept key changes):
    wcl   : cl_weight in {0.01, 0.05, 0.1}    (cf_weight fixed 0.05)
    wcf   : cf_weight in {0.01, 0.05, 0.1}    (cl_weight fixed 0.05)
    topk  : graph_top_k in {3, 5, 8}          (DMGR sparse-attention neighbors)
    layers: graph_layers in {1, 2, 3}         (DMGR message-passing depth)

Usage (from the project root):
    python run_sweep.py mosi --seeds 2026 2027 --workers 0            # 全量 12 组
    python run_sweep.py mosi --only wcl --seeds 2026 2027 --workers 0 # 只跑 w_cl 扫描
    python run_sweep.py mosi --only topk layers --seeds 2026 2027     # 只跑 top-k 与层数
    python run_sweep.py mosi --n-seeds 3 --workers 0                  # 随机抽 3 个种子

Results:
    result/normal/sweep_mosi.csv        (每个变体 mean±std 汇总)
    result/normal/per_seed_sweep_mosi.csv (逐 seed 明细，边跑边写)
"""
import argparse
import json
import os
import random

import numpy as np

from run import DLF_run


METRICS = {
    "mosi": ["acc_7", "acc_5", "acc_2", "F1_score", "Corr", "MAE", "Loss"],
    "mosei": ["acc_7", "acc_5", "acc_2", "F1_score", "Corr", "MAE", "Loss"],
    "sims": ["Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "F1_score", "Corr", "MAE", "Loss"],
}

# GCLF-final 基线（与 config.json 的 GCLF 默认一致），保证扫描时只动一个变量
BASE_CFG = dict(
    use_cig=False, use_graph=True, use_dual_contrastive=True,
    use_counterfactual=True, use_proto=False,
    cl_weight=0.05, gate_weight=0.01, cf_weight=0.05,
)

SWEEPS = [
    # w_cl 扫描（w_cf 固定 0.05）
    # ("wcl-0.01", dict(cl_weight=0.01)),
    # ("wcl-0.05", dict(cl_weight=0.05)),
    # ("wcl-0.10", dict(cl_weight=0.10)),
    # # w_cf 扫描（w_cl 固定 0.05）
    # ("wcf-0.01", dict(cf_weight=0.01)),
    # ("wcf-0.05", dict(cf_weight=0.05)),
    # ("wcf-0.10", dict(cf_weight=0.10)),
    # ("topk-3", dict(graph_top_k=3)),
    # ("topk-5", dict(graph_top_k=5)),
    # ("topk-8", dict(graph_top_k=8)),
    # # DMGR 层数
    # ("layers-1", dict(graph_layers=1)),
    # ("layers-2", dict(graph_layers=2)),
    ("layers-3", dict(graph_layers=3)),
]


def summarize(results, metrics):
    row = {}
    for m in metrics:
        vals = [r[m] for r in results]
        row[m] = (float(np.mean(vals)), float(np.std(vals)))
    return row


def run_one(variant, cfg, dataset, seeds, args, metrics):
    cfg = dict(BASE_CFG, **cfg)
    cfg['ckpt_tag'] = variant  # 权重文件名带变体后缀，互不覆盖
    if args.bs:
        cfg['batch_size'] = args.bs
    if args.patience:
        cfg['early_stop'] = args.patience
    # 记录实际生效的 batch_size / early_stop（未覆盖时取 config.json 默认值）
    with open(os.path.join("config", "config.json"), encoding="utf-8") as f:
        cfg_all = json.load(f)
    batch_size = cfg.get('batch_size', cfg_all["GCLF"]["datasetParams"][dataset]["batch_size"])
    patience = cfg.get('early_stop', cfg_all["GCLF"]["commonParams"]["early_stop"])
    os.makedirs(os.path.join("result", "normal"), exist_ok=True)
    per_seed_path = os.path.join("result", "normal", f"per_seed_sweep_{dataset}.csv")
    results = []
    for seed in seeds:
        r = DLF_run(model_name="GCLF", dataset_name=dataset, config=cfg, seeds=[seed],
                    model_save_dir="./pt", res_save_dir="./result", log_dir="./log",
                    mode="train", is_training=True, num_workers=args.workers,
                    gpu_ids=[args.gpu])[0]
        results.append(r)
        # 每个 seed 跑完立即落盘，防止中途崩溃丢失已完成结果
        header = "variant,seed,bs,patience," + ",".join(metrics)
        with open(per_seed_path, "a", encoding="utf-8") as f:
            if os.path.getsize(per_seed_path) == 0:
                f.write(header + "\n")
            f.write(",".join([variant, str(seed), str(batch_size), str(patience)]
                             + [f"{r[m]:.4f}" for m in metrics]) + "\n")
        detail = " ".join(f"{m}={r[m]:.4f}" for m in metrics[:4])
        print(f"{variant} seed {seed} done | {detail}")
    return summarize(results, metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="mosi")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027])
    parser.add_argument("--n-seeds", type=int, default=0,
                        help="随机抽 N 个种子运行（覆盖 --seeds）；抽到的种子会打印并记录到 per_seed CSV")
    parser.add_argument("--only", nargs="+", default=None,
                        help="只跑名字包含这些关键字的扫描（如 wcl / wcf / topk / layers）")
    parser.add_argument("--bs", type=int, default=0, help="覆盖 batch_size")
    parser.add_argument("--patience", type=int, default=0, help="覆盖 early_stop 早停耐心")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader 进程数，0 可提高跨运行可复现性（默认 0）")
    parser.add_argument("--gpu", type=int, default=0, help="使用的 GPU id（传给 DLF_run 的 gpu_ids）")
    args = parser.parse_args()

    seeds = args.seeds
    if args.n_seeds > 0:
        seeds = sorted(random.sample(range(1, 10000), args.n_seeds))
        print(f"随机抽取 {args.n_seeds} 个种子: {seeds}")

    metrics = METRICS[args.dataset]
    rows = []
    for name, cfg in SWEEPS:
        if args.only and not any(k in name for k in args.only):
            continue
        rows.append((name, run_one(name, cfg, args.dataset, seeds, args, metrics)))
        print(name, "done")

    header = "variant," + ",".join(f"{m}(mean±std)" for m in metrics)
    print("\n" + header)
    for name, row in rows:
        print(",".join([name] + [f"{row[m][0]:.2f}±{row[m][1]:.2f}" for m in metrics]))

    os.makedirs(os.path.join("result", "normal"), exist_ok=True)
    with open(os.path.join("result", "normal", f"sweep_{args.dataset}.csv"), "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for name, row in rows:
            f.write(",".join([name] + [f"{row[m][0]:.4f}" for m in metrics]) + "\n")
    print(f"\nsaved to result/normal/sweep_{args.dataset}.csv "
          f"(per-seed rows appended to result/normal/per_seed_sweep_{args.dataset}.csv)")


if __name__ == "__main__":
    main()
