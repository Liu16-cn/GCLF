#!/usr/bin/env bash
# =============================================================================
# P0 一键实验脚本（Applied Intelligence 转投）
#
# 用法（在仓库根目录、conda 环境 DLF 下）：
#     bash scripts/run_p0_all.sh                 # 全部阶段，串行
#     bash scripts/run_p0_all.sh --check-only    # 只做环境/代码自检，不训练（先跑这个！）
#     bash scripts/run_p0_all.sh --dry-run       # 只打印要跑什么
#     STAGES="main fix" bash scripts/run_p0_all.sh
#     SEEDS="1111 1112 1113 1114 1115" bash scripts/run_p0_all.sh
#
# 特点：
#   * 预检失败会直接中止（不会白跑到各阶段才报错）
#   * 串行、断点续跑：每个 (变体, 种子) 跑完立即落盘，重跑同一命令自动跳过已完成
#   * 单次失败不中断整体：失败的阶段记录在最后汇总里，重跑脚本即可补上
#   * 全部输出写日志（不进终端），终端只打印阶段进度
#
# 默认 7 个阶段，按"能最快产出论文主表"排序：
#   main(mosi) → fix(mosi) → mosei → ablate(mosi) → rezero(mosi) → langcf(mosei) → sweep(mosi)
# =============================================================================
set -uo pipefail

PY=${PYTHON:-python}
GPU=${GPU:-0}
SEEDS=${SEEDS:-"1111 1112 1113"}
MOSEI_SEEDS=${MOSEI_SEEDS:-"1111 1112 1113"}
STAGES=${STAGES:-"main fix mosei ablate rezero langcf sweep"}
MOSI_MIN=${MOSI_MIN:-50}       # 单次 MOSI 训练估计分钟数（用于打印预算）
MOSEI_MIN=${MOSEI_MIN:-300}    # 单次 MOSEI 训练估计分钟数
LOGDIR=${LOGDIR:-log/p0}
DRY=0
CHECK_ONLY=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 1
mkdir -p "$LOGDIR" result/p0

say()  { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
hr()   { printf '%s\n' "------------------------------------------------------------------------"; }

FAILS=0
FAILED_STEPS=""
run_stage() {   # run_stage <name> <cmd...> ; returns non-zero on failure
  local name="$1"; shift
  local log="$LOGDIR/${name}.log"
  if [ "$DRY" = "1" ]; then
    say "DRY-RUN [$name] $*"
    return 0
  fi
  say "START  $name"
  printf 'cmd: %s\n' "$*" >> "$log"
  local t0=$(date +%s)
  if "$@" >> "$log" 2>&1; then
    say "DONE   $name ($(( $(date +%s) - t0 ))s)"
    return 0
  fi
  say "FAILED $name ($(( $(date +%s) - t0 ))s) -- 见 $log"
  FAILS=$((FAILS + 1))
  FAILED_STEPS="$FAILED_STEPS $name"
  return 1
}

# ---------------------------------------------------------------- 预检
preflight() {
  hr; say "0/8 预检"
  local plog="$LOGDIR/preflight.log"
  : > "$plog"

  # 1) 依赖：列表来自仓库实际的第三方 import
  if ! "$PY" - <<'PYEOF' 2>&1 | tee -a "$plog"
import importlib, os, sys
print('executable :', sys.executable)
print('prefix     :', sys.prefix)
print('conda env  :', os.environ.get('CONDA_DEFAULT_ENV', '(not activated)'))
print('cwd        :', os.getcwd())
need = ['torch', 'numpy', 'scipy', 'sklearn', 'pandas', 'easydict',
        'tqdm', 'transformers', 'pynvml']
optional = ['matplotlib']
missing = []
for m in need:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append('%s (%s)' % (m, type(e).__name__))
if missing:
    print('MISSING DEPENDENCIES:', ', '.join(missing))
    sys.exit(1)
for m in optional:
    try:
        importlib.import_module(m)
    except Exception:
        print('OPTIONAL MISSING (only needed by plot_tsne.py):', m)
import torch
print('torch %s | cuda %s | gpus %d'
      % (torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()))
if not torch.cuda.is_available():
    print('WARNING: no GPU visible; training would take weeks')
PYEOF
  then
    say "依赖不完整，已中止。修复："
    printf '    conda activate DLF          # 或你实际的环境名\n'
    printf '    pip install -r requirements.txt\n'
    printf '    pip install easydict pandas tqdm matplotlib pynvml   # 缺哪个装哪个\n'
    printf '  详见 %s\n' "$plog"
    [ "$DRY" = "0" ] && exit 1
  fi

  # 2) 项目自身的 import 链（config/data_loader/trains）
  if ! "$PY" -c "import config, data_loader, trains" >> "$plog" 2>&1; then
    say "项目自身 import 失败（缺依赖或路径不对），见 $plog："
    tail -n 6 "$plog" 2>/dev/null || true
    [ "$DRY" = "0" ] && exit 1
  fi

  # 3) 数据
  for f in dataset/MOSI/Processed/aligned_50.pkl \
           dataset/MOSEI/Processed/aligned_50.pkl config/config.json; do
    [ -f "$f" ] || { say "缺少 $f，已中止"; [ "$DRY" = "0" ] && exit 1; }
  done
  say "依赖、数据、配置就位"

  # 4) 形状自检：失败则后面的阶段必然全错，直接中止
  if ! run_stage smoke "$PY" tools/smoke_test_p0.py; then
    say "smoke 自检失败 —— 后面的阶段必然失败，已中止。看 $LOGDIR/smoke.log"
    [ "$DRY" = "0" ] && exit 1
  fi

  # 5) 旧检查点复现（可选）
  if [ -f pt/GCLFmosi_s1111_GCLF-final.pth ]; then
    run_stage legacy "$PY" tools/check_legacy_ckpt.py --dataset mosi || true
    say "旧检查点复现结果见 $LOGDIR/legacy.log（要看到 REGRESSION: PASS）"
  else
    say "跳过 legacy 检查：pt/GCLFmosi_s1111_GCLF-final.pth 不存在（可忽略）"
  fi
}

# ---------------------------------------------------------------- 阶段
stage_main() {
  hr; say "1/8 门控：MOSI main（dlf / dlf-plus / gclf-legacy / gclf-new + 探针）"
  run_stage main "$PY" run_p0.py mosi --group main --seeds $SEEDS --probe --gpu $GPU
  gate_check
}

stage_fix() {
  hr; say "2/8 一改一验：MOSI fix（每个修复单独一行）"
  run_stage fix "$PY" run_p0.py mosi --group fix --seeds $SEEDS --probe --gpu $GPU
}

stage_mosei() {
  hr; say "3/8 MOSEI main"
  run_stage mosei "$PY" run_p0.py mosei --group main --seeds $MOSEI_SEEDS --probe --gpu $GPU
}

stage_ablate() {
  hr; say "4/8 MOSI 消融（新模型 leave-one-out）"
  run_stage ablate "$PY" run_p0.py mosi --group ablate --seeds $SEEDS --gpu $GPU
}

stage_rezero() {
  hr; say "5/8 MOSI ReZero 初始化研究"
  run_stage rezero "$PY" run_p0.py mosi --group rezero --seeds $SEEDS --gpu $GPU
}

stage_langcf() {
  hr; say "6/8 MOSEI LangCF 与擦除策略"
  run_stage langcf "$PY" run_p0.py mosei --group langcf --seeds $MOSEI_SEEDS --gpu $GPU
}

stage_sweep() {
  hr; say "7/8 MOSI 超参扫描"
  run_stage sweep "$PY" run_p0.py mosi --group sweep --seeds $SEEDS --gpu $GPU
}

# ---------------------------------------------------------------- 判据
gate_check() {
  [ "$DRY" = "1" ] && return 0
  [ -f result/p0/per_seed_p0_mosi.csv ] || { say "没有 per_seed CSV，跳过判据"; return 0; }
  "$PY" - <<'PYEOF'
import csv, statistics
rows = list(csv.DictReader(open('result/p0/per_seed_p0_mosi.csv', encoding='utf-8-sig')))
agg = {}
for r in rows:
    e = agg.setdefault(r['variant'], {'alpha': [], 'imp': [], 'swp': [], 'acc7': []})
    if r.get('alpha_mean'):
        e['alpha'].append(float(r['alpha_mean']))
    if r.get('pred_shift_impute'):
        e['imp'].append(float(r['pred_shift_impute']))
    if r.get('pred_shift_swap'):
        e['swp'].append(float(r['pred_shift_swap']))
    if r.get('acc_7'):
        e['acc7'].append(float(r['acc_7']) * 100)

def m(v, k):
    return statistics.mean(v) if v else float('nan')

print('\n  %-12s %8s %10s %10s %9s %5s' % ('variant', 'alpha', 'shift_imp', 'shift_swp', 'acc_7', 'n'))
for v in ('dlf', 'dlf-plus', 'gclf-legacy', 'gclf-new'):
    if v not in agg:
        continue
    e = agg[v]
    print('  %-12s %8s %10s %10s %9s %5d'
          % (v, ('%.4f' % m(e['alpha'], 0)) if e['alpha'] else '-',
             ('%.4f' % m(e['imp'], 0)) if e['imp'] else '-',
             ('%.4f' % m(e['swp'], 0)) if e['swp'] else '-',
             ('%.2f' % m(e['acc7'], 0)) if e['acc7'] else '-', len(e['acc7'])))

a_new = m(agg.get('gclf-new', {}).get('alpha', []), 0)
i_new = m(agg.get('gclf-new', {}).get('imp', []), 0)
r_new = m(agg.get('gclf-new', {}).get('acc7', []), 0)
r_old = m(agg.get('gclf-legacy', {}).get('acc7', []), 0)
print('\n  --- go / no-go ---')
ok = True
if a_new == a_new:
    print('  router activation  alpha_mean = %.4f   %s (>=0.08)'
          % (a_new, 'PASS' if a_new >= 0.08 else 'FAIL'))
    ok &= a_new >= 0.08
if i_new == i_new:
    print('  non-verbal usage   shift_imp  = %.4f   %s (>=0.10)'
          % (i_new, 'PASS' if i_new >= 0.10 else 'FAIL'))
    ok &= i_new >= 0.10
if r_new == r_new and r_old == r_old:
    print('  accuracy           acc_7 new  = %.2f vs legacy %.2f   %s'
          % (r_new, r_old, 'PASS' if r_new >= r_old - 0.05 else 'LOSS'))
print('  verdict: %s' % ('GO（继续按脚本跑完）' if ok else
                         'NO-GO（先把 log/p0/main.log 发回来，先别急着跑后续阶段的判断）'))
PYEOF
}

# ---------------------------------------------------------------- 统计
stats() {
  hr; say "8/8 生成统计表"
  local ok=0
  if [ -f result/p0/per_seed_p0_mosi.csv ]; then
    run_stage stats_mosi "$PY" tools/stats_report.py --csv result/p0/per_seed_p0_mosi.csv --ref dlf --primary acc_7 MAE --out result/p0/stats_mosi.md
    run_stage stats_mosi_vs_legacy "$PY" tools/stats_report.py --csv result/p0/per_seed_p0_mosi.csv --ref gclf-legacy --primary acc_7 MAE --out result/p0/stats_mosi_new_vs_legacy.md
    ok=1
  fi
  if [ -f result/p0/per_seed_p0_mosei.csv ]; then
    run_stage stats_mosei "$PY" tools/stats_report.py --csv result/p0/per_seed_p0_mosei.csv --ref dlf --primary acc_7 MAE --out result/p0/stats_mosei.md
    ok=1
  fi
  [ "$ok" = "0" ] && say "没有可用的 per_seed CSV"
  return 0
}

# ---------------------------------------------------------------- 主流程
hr
say "P0 全流程启动"
printf '  PYTHON      = %s\n' "$PY"
printf '  GPU         = %s\n' "$GPU"
printf '  SEEDS(mosi) = %s\n' "$SEEDS"
printf '  SEEDS(mosei)= %s\n' "$MOSEI_SEEDS"
printf '  STAGES      = %s\n' "$STAGES"
printf '  LOGDIR      = %s\n' "$LOGDIR"

n_mosi=$(echo $SEEDS | wc -w)
n_mosei=$(echo $MOSEI_SEEDS | wc -w)
est=0
for s in $STAGES; do
  case "$s" in
    main)    est=$((est + 4 * n_mosi  * MOSI_MIN)) ;;
    fix)     est=$((est + 6 * n_mosi  * MOSI_MIN)) ;;
    ablate)  est=$((est + 11 * n_mosi * MOSI_MIN)) ;;
    rezero)  est=$((est + 5 * n_mosi  * MOSI_MIN)) ;;
    sweep)   est=$((est + 12 * n_mosi * MOSI_MIN)) ;;
    mosei)   est=$((est + 4 * n_mosei * MOSEI_MIN)) ;;
    langcf)  est=$((est + 6 * n_mosei * MOSEI_MIN)) ;;
  esac
done
if [ "$DRY" = "0" ]; then
  printf '  预计机时    = %d 分钟（约 %.1f 小时，串行；按 MOSI %d min / MOSEI %d min 估）\n' \
         "$est" "$(echo "$est 60" | awk '{print $1/$2}')" "$MOSI_MIN" "$MOSEI_MIN"
  printf '  提示        = 建议放进 tmux/screen；中断后直接重跑本脚本即可续跑\n'
fi

preflight
if [ "$CHECK_ONLY" = "1" ]; then
  hr; say "仅自检模式（--check-only），不启动训练"; exit 0
fi
for s in $STAGES; do
  case "$s" in
    main)   stage_main ;;
    fix)    stage_fix ;;
    mosei)  stage_mosei ;;
    ablate) stage_ablate ;;
    rezero) stage_rezero ;;
    langcf) stage_langcf ;;
    sweep)  stage_sweep ;;
    *) say "未知阶段: $s（可用: main fix mosei ablate rezero langcf sweep）" ;;
  esac
done
stats

hr
say "全部结束"
[ "$FAILS" != "0" ] && say "有 $FAILS 个阶段失败:$FAILED_STEPS  —— 直接重跑本脚本即可只补缺失部分"
say "回传这四类文件给作者："
printf '  result/p0/per_seed_p0_mosi.csv\n'
printf '  result/p0/per_seed_p0_mosei.csv\n'
printf '  result/p0/stats_*.md\n'
printf '  %s/main.log 与 %s/mosei.log（确认 alpha 曲线与损失量级）\n' "$LOGDIR" "$LOGDIR"
hr
exit 0
