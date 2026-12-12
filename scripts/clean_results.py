"""整理 GCLF 消融实验的 per-seed CSV，输出论文可用的干净表格。

规则：
  1. 每个 (variant, seed, bs) 只保留最后一次出现的行（CSV 是追加写入的）。
  2. 只保留论文用到的变体，并按固定顺序排列。
  3. 每个数据集按组固定 batch size 与 seed 集；MOSEI 有两组：
     bs=16 正规消融表 + bs=128 最终对比（DLF 基线引用原论文 acc_7=53.9）。
  4. 输出：
       result/normal/clean_per_seed_<dataset>.csv   干净 per-seed 表
       result/normal/summary_<dataset>.csv          mean±std 汇总表

用法（无需 GPU，可用 CPU 环境）：
    python scripts/clean_results.py
"""
import csv
import os
import re
import statistics
from collections import OrderedDict


RESULT_DIR = os.path.join("result", "normal")

# 每个数据集：若干组，每组含目标 batch、目标 seed 集、论文变体（顺序即输出顺序）
DATASETS = {
    "mosi": [
        {"bs": "16",
         "seeds": ["1111", "1112", "1113", "1114", "1115"],
         "variants": ["DLF", "GCLF-graph-only", "GCLF-no-graph", "GCLF-final"]},
    ],
    "mosei": [
        # 正规消融（与 MOSI/SIMS 同协议）
        {"bs": "16",
         "seeds": ["1111", "1112", "1113"],
         "variants": ["DLF", "GCLF-graph-only", "GCLF-mosei-no-graph", "GCLF-mosei-final"]},
        # 最终对比协议：GCLF bs=128，DLF 引用原论文（acc_7=53.9 / acc_5=55.7 /
        # acc_2=85.42 / F1=85.27 / Corr=76.36 / MAE=53.61）
        {"bs": "128",
         "seeds": ["1111", "1115"],
         "variants": ["GCLF-mosei-final", "GCLF-mosei-no-graph"]},
    ],
    "sims": [
        {"bs": "16",
         "seeds": ["1111", "1112", "1113", "1114", "1115"],
         "variants": ["DLF", "GCLF-graph-only", "GCLF-sims-no-graph", "GCLF-sims-final"]},
    ],
}

MAIN_METRICS = {
    "mosi": ["acc_7", "acc_5", "acc_2", "F1_score", "Corr", "MAE"],
    "mosei": ["acc_7", "acc_5", "acc_2", "F1_score", "Corr", "MAE"],
    "sims": ["Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "F1_score", "Corr", "MAE"],
}

# 准确率/F1 是 0~1 的分数，汇总时乘 100；Corr/MAE 保持原量纲（小数）。
PERCENT_METRICS = {"acc_7", "acc_5", "acc_2", "Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "F1_score"}


def read_rows(dataset):
    path = os.path.join(RESULT_DIR, f"per_seed_{dataset}.csv")
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    # 修复历史写入时缺换行导致的“两行黏在一行”问题：
    # 在非行首出现的变体名（DLF, 或 GCLF-）前面补一个换行。
    text = re.sub(r"(?<=[^\n])(DLF,|GCLF-)", r"\n\1", text)
    return list(csv.DictReader(text.splitlines()))


def dedup_latest(rows):
    """每个 (variant, seed, bs) 取最后一次出现的行。"""
    seen = OrderedDict()
    for r in rows:
        key = (r["variant"], r["seed"], r["bs"])
        seen[key] = r
    return list(seen.values())


def fmt_val(metric, v):
    if metric in PERCENT_METRICS:
        return f"{v * 100:.2f}"
    return f"{v:.4f}"


def process(dataset):
    groups = DATASETS[dataset]
    rows = dedup_latest(read_rows(dataset))
    metrics = MAIN_METRICS[dataset]
    all_metrics = [k for k in rows[0].keys() if k not in ("variant", "seed", "bs", "patience")]

    kept = []
    summary = []
    for g in groups:
        gk = [r for r in rows
              if r["variant"] in g["variants"] and r["bs"] == g["bs"] and r["seed"] in g["seeds"]]
        for v in g["variants"]:
            for s in g["seeds"]:
                for r in gk:
                    if r["variant"] == v and r["seed"] == s:
                        kept.append(r)
                        break
        for v in g["variants"]:
            grp = [r for r in gk if r["variant"] == v]
            have = {r["seed"] for r in grp}
            missing = [s for s in g["seeds"] if s not in have]
            summary.append((v, g["bs"], grp, missing))

    # 写干净 per-seed 表
    per_seed_out = os.path.join(RESULT_DIR, f"clean_per_seed_{dataset}.csv")
    with open(per_seed_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "bs", "patience"] + all_metrics)
        for r in kept:
            w.writerow([r["variant"], r["seed"], r["bs"], r["patience"]]
                       + [r[m] for m in all_metrics])

    # 汇总
    summary_out = os.path.join(RESULT_DIR, f"summary_{dataset}.csv")
    with open(summary_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "bs", "n_seeds", "missing_seeds"]
                   + [m + "_mean" for m in metrics] + [m + "_std" for m in metrics])
        for v, bs, grp, missing in summary:
            row = [v, bs, str(len(grp)), ",".join(missing)]
            for m in metrics:
                mu = statistics.mean([float(r[m]) for r in grp]) if grp else None
                row.append(fmt_val(m, mu) if mu is not None else "")
            for m in metrics:
                sd = statistics.stdev([float(r[m]) for r in grp]) if len(grp) > 1 else 0.0
                row.append(fmt_val(m, sd))
            w.writerow(row)

    return summary, metrics


def print_markdown(dataset, summary, metrics):
    print(f"\n### {dataset.upper()}")
    header = ["model", "bs", "n"] + metrics + ["missing"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for v, bs, grp, missing in summary:
        cells = [v, bs, str(len(grp))]
        for m in metrics:
            if grp:
                vals = [float(r[m]) for r in grp]
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{fmt_val(m, mu)}±{fmt_val(m, sd)}")
            else:
                cells.append("-")
        cells.append(",".join(missing) if missing else "-")
        print("| " + " | ".join(cells) + " |")


def main():
    for ds in DATASETS:
        summary, metrics = process(ds)
        print_markdown(ds, summary, metrics)
        n = sum(len(grp) for _, _, grp, _ in summary)
        print(f"\n[done] clean_per_seed_{ds}.csv / summary_{ds}.csv (kept {n} rows)")


if __name__ == "__main__":
    main()
