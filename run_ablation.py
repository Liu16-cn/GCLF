"""Run GCLF formal ablation variants and print a comparison table.

Usage (from the project root, after preparing data & env):
    python run_ablation.py mosi --dlf --seeds 1111 1112 1113 1114 1115 --workers 0
    python run_ablation.py mosei --only mosei-final --bs 128 --seeds 1111 1115 --workers 0
    python run_ablation.py sims --only sims --dlf --seeds 1111 1112 1113 --workers 0
    python run_ablation.py mosi --dlf --n-seeds 3 --workers 0   # 随机抽 3 个种子跑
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

# 变体定义：只列出与 GCLF 全开不同的覆盖项，其余用 config.json 里的默认值。
# 说明：DMGR（use_graph=true）为最终配置的互补路由模块；CIG 消融表明跨 seed
# 不稳定，已从最终配置移除。以下为论文用的正规消融变体。
VARIANTS = [
    # MOSI/SIMS 最终配置：DMGR + 样本级 SupCon + 反事实，去掉类别原型
    ("GCLF-final",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False, cl_weight=0.05,
          gate_weight=0.01, cf_weight=0.05)),
    # DMGR 消融：最终配置去掉 DMGR（无 CIG 无图）
    ("GCLF-no-graph",
     dict(use_cig=False, use_graph=False, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False, cl_weight=0.05,
          gate_weight=0.01, cf_weight=0.05)),
    # DMGR 单独效果：只开图，关对比/反事实（对比纯 DLF）
    ("GCLF-graph-only",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=False,
          use_counterfactual=False)),
    # Leave-one-out：final 去掉 CF（DMGR + SupCon），评估 CF 边际贡献
    ("GCLF-mosi-nocf",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=False, use_proto=False, cl_weight=0.05,
          gate_weight=0.01, cf_weight=0.05)),
    # Leave-one-out：final 去掉 SupCon（DMGR + CF），评估 SupCon 边际贡献
    ("GCLF-mosi-nocl",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=False,
          use_counterfactual=True, use_proto=False, cl_weight=0.05,
          gate_weight=0.01, cf_weight=0.05)),
    # MOSEI 最终配置及无图对照（低权重 cl/cf=0.01）。
    # MOSEI 协议：GCLF 用 --bs 128（大 batch 下 SupCon 正样本对更充分）；
    # DLF 基线引用原论文（acc_7=53.9 / acc_5=55.7 / acc_2=85.42 / F1=85.27 /
    # Corr=76.36 / MAE=53.61）。bs=16 结果仅作消融表。
    ("GCLF-mosei-final",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False, cl_weight=0.01,
          gate_weight=0.001, cf_weight=0.01)),
    ("GCLF-mosei-no-graph",
     dict(use_cig=False, use_graph=False, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False, cl_weight=0.01,
          gate_weight=0.001, cf_weight=0.01)),
    # Leave-one-out：mosei-final 去掉 CF（DMGR + SupCon）
    ("GCLF-mosei-nocf",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=False, use_proto=False, cl_weight=0.01,
          gate_weight=0.001, cf_weight=0.01)),
    # Leave-one-out：mosei-final 去掉 SupCon（DMGR + CF）
    ("GCLF-mosei-nocl",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=False,
          use_counterfactual=True, use_proto=False, cl_weight=0.01,
          gate_weight=0.001, cf_weight=0.01)),
    # 方案C：语言侧反事实（mosei-final 基础上加语言掩码反事实，对抗语言主导）
    ("GCLF-mosei-langcf",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False, cl_weight=0.01,
          gate_weight=0.001, cf_weight=0.01,
          use_lang_cf=True, lang_cf_mask_prob=0.3, lang_cf_weight=0.01)),
    # 方案C对照：关掉语言锚定 SupCon（它与语言擦除反事实方向相反，可能压制方案C）
    ("GCLF-mosei-langcf-nocl",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=False,
          use_counterfactual=True, use_proto=False, gate_weight=0.001,
          cf_weight=0.01, use_lang_cf=True, lang_cf_mask_prob=0.3,
          lang_cf_weight=0.01)),
    # SIMS 最终配置及无图对照（默认权重 0.05）
    ("GCLF-sims-final",
     dict(use_cig=False, use_graph=True, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False)),
    ("GCLF-sims-no-graph",
     dict(use_cig=False, use_graph=False, use_dual_contrastive=True,
          use_counterfactual=True, use_proto=False)),
]


def summarize(results, metrics):
    row = {}
    for m in metrics:
        vals = [r[m] for r in results]
        row[m] = (float(np.mean(vals)), float(np.std(vals)))
    return row


def run_one(variant, model_name, dataset, cfg, seeds, args, metrics):
    cfg = dict(cfg)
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
    per_seed_path = os.path.join("result", "normal", f"per_seed_{dataset}.csv")
    results = []
    for seed in seeds:
        r = DLF_run(model_name=model_name, dataset_name=dataset, config=cfg, seeds=[seed],
                    model_save_dir="./pt", res_save_dir="./result", log_dir="./log",
                    mode="train", is_training=True, num_workers=args.workers)[0]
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
                        help="只跑名字包含这些关键字的变体")
    parser.add_argument("--dlf", action="store_true", help="同时跑 DLF 基线")
    parser.add_argument("--dlf-only", action="store_true", help="只跑 DLF 基线（配合多实例并行拆分）")
    parser.add_argument("--bs", type=int, default=0, help="覆盖 batch_size（两个模型一致）")
    parser.add_argument("--patience", type=int, default=0, help="覆盖 early_stop 早停耐心（两个模型一致）")
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader 进程数，0 可提高跨运行可复现性（默认 0）")
    args = parser.parse_args()

    seeds = args.seeds
    if args.n_seeds > 0:
        seeds = sorted(random.sample(range(1, 10000), args.n_seeds))
        print(f"随机抽取 {args.n_seeds} 个种子: {seeds}")

    metrics = METRICS[args.dataset]
    rows = []
    if args.dlf or args.dlf_only:
        rows.append(("DLF", run_one("DLF", "DLF", args.dataset, {}, seeds, args, metrics)))
        print("DLF done")

    if not args.dlf_only:
        for name, cfg in VARIANTS:
            if args.only and not any(k in name for k in args.only):
                continue
            rows.append((name, run_one(name, "GCLF", args.dataset, cfg, seeds, args, metrics)))
            print(name, "done")

    header = "variant," + ",".join(f"{m}(mean±std)" for m in metrics)
    print("\n" + header)
    for name, row in rows:
        print(",".join([name] + [f"{row[m][0]:.2f}±{row[m][1]:.2f}" for m in metrics]))

    os.makedirs(os.path.join("result", "normal"), exist_ok=True)
    with open(os.path.join("result", "normal", f"ablation_{args.dataset}.csv"), "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for name, row in rows:
            f.write(",".join([name] + [f"{row[m][0]:.4f}" for m in metrics]) + "\n")
    print(f"\nsaved to result/normal/ablation_{args.dataset}.csv "
          f"(per-seed rows appended to result/normal/per_seed_{args.dataset}.csv)")


if __name__ == "__main__":
    main()
