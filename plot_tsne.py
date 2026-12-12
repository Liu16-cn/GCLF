"""t-SNE 对比 GCLF vs DLF 在 MOSI 上的融合表征（seed=1111, bs=16）。

原理：在 model.out_layer（两个模型共有的最后一层 Linear）的输入端挂 forward hook，
抓取融合前的 penultimate 表征（MOSI 下为 300 维 last_hs_proj），在测试集上做 t-SNE，
按真实情感类别（neg/neu/pos，阈值 0.1）着色，左右并排对比。
不改动任何模型源码，DLF 与 GCLF 提取的是完全对等的特征。

依赖：torch / numpy / scikit-learn（requirements.txt 已含），matplotlib（如缺请安装）。

用法（项目根目录，conda activate DLF 后）：
    python plot_tsne.py
    python plot_tsne.py --seeds 1111 --bs 16 --gpu 0
    python plot_tsne.py --n-classes 7                     # 7 分类着色（acc_7 口径）
    python plot_tsne.py --n-classes 5                     # 5 分类着色（acc_5 口径）
    python plot_tsne.py --seeds 1111 1112 --split test --perplexity 30
    python plot_tsne.py --ckpt-tag wcl-0.01                 # 所有模型共用一个变体后缀
    python plot_tsne.py --ckpt-tag GCLF-final DLF           # 按模型分别指定（与 --models 对齐）
    python plot_tsne.py --max-samples 500   # 抽 500 个样本加速

输出：imgs/tsne_GCLF_vs_DLF_mosi_s{seed}.png（dpi=300），并在终端打印各模型
测试 acc_7 / acc_5 / acc_2 / Corr / MAE / 表征 Silhouette（越高说明三类分得越开，
是 GCLF 优于 DLF 的量化证据）。
"""
import argparse
import importlib
import os

import numpy as np
import torch

from config import get_config_regression
from data_loader import MMDataLoader
from utils import assign_gpu, setup_seed
from trains.utils import MetricsTop

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

CLASS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
CLASS_COLORS = {0: "#d62728", 1: "#8c8c8c", 2: "#2ca02c"}


def class_ids(labels, thr, n_classes=3):
    """把连续情感标签映射为离散类别，支持 3 / 5 / 7 分类。

    - 7 类：round(labels) 裁剪到 [-3, 3]（与 acc_7 口径一致）
    - 5 类：round(labels) 裁剪到 [-2, 2]（与 acc_5 口径一致）
    - 3 类：阈值划分，负/中性/正（默认 thr=0.1，与 GCLF cl_label_threshold 一致）
    """
    if n_classes == 7:
        return np.clip(np.round(labels), -3, 3).astype(int) + 3  # 0..6
    if n_classes == 5:
        return np.clip(np.round(labels), -2, 2).astype(int) + 2  # 0..4
    cls = np.zeros(labels.shape[0], dtype=int)
    cls[labels < -thr] = 0
    cls[(labels >= -thr) & (labels <= thr)] = 1
    cls[labels > thr] = 2
    return cls


def class_style(n_classes):
    """按分类数返回 {类别: (名字, 颜色)}，颜色从红(负)到绿(正)。"""
    if n_classes == 3:
        return CLASS_NAMES, CLASS_COLORS
    vals = list(range(-(n_classes // 2), n_classes // 2 + 1))  # 5->-2..2, 7->-3..3
    names = {i: str(v) for i, v in enumerate(vals)}
    cmap = plt.cm.RdYlGn(np.linspace(0, 1, n_classes))
    colors = {i: tuple(cmap[i]) for i in range(n_classes)}  # (r,g,b,a)
    return names, colors


def safe_silhouette(rep, cls):
    """轮廓系数，类太少时返回 nan 避免报错。"""
    uniq, counts = np.unique(cls, return_counts=True)
    if len(uniq) < 2 or (counts < 2).any():
        return float('nan')
    return float(silhouette_score(rep, cls))


def build_model(model_name, dataset, seed, ckpt_dir, gpu, config_file, ckpt_tag=""):
    args = get_config_regression(model_name, dataset, config_file)
    args['device'] = assign_gpu([gpu])
    args['feature_T'] = args['feature_A'] = args['feature_V'] = ""
    args['train_mode'] = 'regression'

    model_module = importlib.import_module("trains.singleTask.model." + model_name)
    model_class = getattr(model_module, model_name)
    model = model_class(args)
    ckpt = os.path.join(ckpt_dir, f"{model_name}{dataset}_s{seed}"
                        + (f"_{ckpt_tag}" if ckpt_tag else "") + ".pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    state = torch.load(ckpt, map_location=args['device'])
    model.load_state_dict(state, strict=False)  # 与 run.py 测试阶段一致
    model.to(args['device']).eval()
    return model, args


def extract_features(model, loader, device, max_samples=0):
    """前向一次，抓 out_layer 输入（penultimate 表征）与标签/预测。"""
    captured = {}

    def hook(module, inp, out):
        captured['rep'] = inp[0].detach().cpu()

    handle = model.out_layer.register_forward_hook(hook)
    reps, labels, preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            text = batch['text'].to(device)
            audio = batch['audio'].to(device)
            vision = batch['vision'].to(device)
            lab = batch['labels']['M'].to(device).view(-1)
            out = model(text, audio, vision)
            reps.append(captured['rep'])
            labels.append(lab.cpu())
            preds.append(out['output_logit'].cpu().view(-1))
            if max_samples and sum(l.shape[0] for l in labels) >= max_samples:
                break
    handle.remove()

    rep = torch.cat(reps).numpy()
    label = torch.cat(labels).numpy()
    pred = torch.cat(preds).numpy()
    if max_samples and len(rep) > max_samples:
        idx = np.random.RandomState(0).choice(len(rep), max_samples, replace=False)
        rep, label, pred = rep[idx], label[idx], pred[idx]
    return rep, label, pred


def run_tsne(rep, perplexity, random_state=0):
    return TSNE(n_components=2, perplexity=perplexity, n_iter=1000,
                init="pca", random_state=random_state).fit_transform(rep)


def normalize_embed(emb):
    lo, hi = emb.min(0), emb.max(0)
    return (emb - lo) / (hi - lo + 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["GCLF", "DLF"],
                        help="对比的模型（默认 GCLF DLF，第一个画在右侧）")
    parser.add_argument("--dataset", default="mosi")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1111])
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--label-thr", type=float, default=0.1,
                        help="三分类阈值（与 GCLF cl_label_threshold 一致）；仅 --n-classes 3 时生效")
    parser.add_argument("--n-classes", type=int, default=3, choices=[3, 5, 7],
                        help="着色分类数：3=阈值三分类，5=round裁剪到[-2,2]（acc_5口径），"
                             "7=round裁剪到[-3,3]（acc_7口径）")
    parser.add_argument("--perplexity", type=int, default=30)
    parser.add_argument("--max-samples", type=int, default=0, help="0=全部样本")
    parser.add_argument("--ckpt-dir", default="./pt")
    parser.add_argument("--out-dir", default="./imgs")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--ckpt-tag", nargs="+", default=[""],
                        help="变体后缀，加载如 GCLFmosi_s1111_<tag>.pth（扫描/消融跑的权重）。"
                             "可给多个值，与 --models 一一对应（如 --models GCLF DLF "
                             "--ckpt-tag GCLF-final DLF）；只给 1 个则所有模型共用。")
    args = parser.parse_args()

    # 每个模型对应的 tag：多 tag 与 --models 对齐，单 tag 则所有模型共用
    if len(args.ckpt_tag) == len(args.models):
        tags = dict(zip(args.models, args.ckpt_tag))
    elif len(args.ckpt_tag) == 1:
        tags = {m: args.ckpt_tag[0] for m in args.models}
    else:
        raise SystemExit(f"--ckpt-tag 数量({len(args.ckpt_tag)})必须为 1 或与 "
                         f"--models 数量({len(args.models)})一致")

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_fn = MetricsTop('regression').getMetics(args.dataset)
    class_names, class_colors = class_style(args.n_classes)

    # 数据只需按第一个模型加载一次（两模型共用同一数据/配置）
    _, data_args = build_model(args.models[0], args.dataset, args.seeds[0],
                               args.ckpt_dir, args.gpu, "config/config.json",
                               tags[args.models[0]])
    data_args['batch_size'] = args.bs
    loader = MMDataLoader(data_args, args.workers)[args.split]
    device = data_args['device']
    print(f"split={args.split} device={device} bs={args.bs} "
          f"samples≈{len(loader.dataset)}")

    for seed in args.seeds:
        setup_seed(seed)
        results = {}
        for name in args.models:
            model, _ = build_model(name, args.dataset, seed, args.ckpt_dir,
                                   args.gpu, "config/config.json", tags[name])
            rep, label, pred = extract_features(model, loader, device,
                                                args.max_samples)
            del model
            torch.cuda.empty_cache()

            cls = class_ids(label, args.label_thr, args.n_classes)
            m = metrics_fn(torch.from_numpy(pred), torch.from_numpy(label))
            sil_raw = safe_silhouette(rep, cls)
            emb = normalize_embed(run_tsne(rep, args.perplexity, random_state=0))
            sil_2d = safe_silhouette(emb, cls)
            results[name] = dict(rep=rep, label=label, pred=pred, cls=cls,
                                 emb=emb, m=m, sil_raw=sil_raw, sil_2d=sil_2d)
            print(f"[{name}] seed={seed} "
                  f"acc_7={m['acc_7']:.4f} acc_5={m['acc_5']:.4f} "
                  f"acc_2={m['acc_2']:.4f} corr={m['Corr']:.4f} "
                  f"MAE={m['MAE']:.4f} silhouette(raw)={sil_raw:.4f} "
                  f"silhouette(2d)={sil_2d:.4f} n={len(label)}")

        # 并排图：第一个模型放右侧（GCLF 默认在右，作为"更好"的一侧）
        fig, axes = plt.subplots(1, len(args.models), figsize=(6.6 * len(args.models), 6))
        order = list(reversed(args.models))
        for ax, name in zip(axes, order):
            r = results[name]
            for c in class_colors:
                msk = r['cls'] == c
                if msk.any():
                    ax.scatter(r['emb'][msk, 0], r['emb'][msk, 1],
                               s=18, alpha=0.75, color=class_colors[c],
                               label=f"{class_names[c]} (n={msk.sum()})",
                               edgecolors="none")
            tag_str = f" [{tags[name]}]" if tags[name] else ""
            ax.set_title(f"{name}{tag_str}  (seed {seed})\n"
                         f"Acc7={r['m']['acc_7']:.2f}  Acc5={r['m']['acc_5']:.2f}  "
                         f"Acc2={r['m']['acc_2']:.2f}  Corr={r['m']['Corr']:.2f}  "
                         f"MAE={r['m']['MAE']:.2f}\n"
                         f"Silhouette={r['sil_raw']:.3f}  "
                         f"(n_classes={args.n_classes})",
                         fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            if args.n_classes >= 5:
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1),
                          ncol=args.n_classes, fontsize=8, frameon=False,
                          handletextpad=0.3, columnspacing=1.0)
            else:
                ax.legend(loc="best", fontsize=9, frameon=False)
        fig.suptitle(f"t-SNE of fusion representations on MOSI "
                     f"({args.split}, {args.n_classes}-class)", fontsize=13)
        fig.tight_layout(rect=[0, 0.06 if args.n_classes >= 5 else 0, 1, 0.95])
        parts = [f"{m}_{tags[m]}" if tags[m] else m for m in args.models]
        out_path = os.path.join(args.out_dir,
                                f"tsne_{'_vs_'.join(parts)}_{args.dataset}_s{seed}"
                                + (f"_c{args.n_classes}" if args.n_classes != 3 else "")
                                + ".png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"saved -> {out_path}")

    print("\n结论参考：Silhouette（原始表征）越高，各类在融合表征中分得越开，"
          "通常对应分类/回归指标越好。5/7 分类与 acc_5/acc_7 口径一致，"
          "可观察模型在细粒度情感上的表征结构差异。")


if __name__ == "__main__":
    main()
