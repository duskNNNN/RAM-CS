#!/usr/bin/env bash
# ==============================================================================
# eval_3dcsr.sh -- 单独评估 3DCSR 跨源基准（不依赖 eval_all_w_real.sh）
#
# 两阶段：
#   [test]  test_scene.py 生成 3DCSR-L / 3DCSR-S 的 cache npz
#   [eval]  eval_scene_w_3dcsr.py 计算 IR / RR / RR@0.1m / RRE / RTE
#   [table] 汇总成 repro_3dcsr_table.md
#
# 用法：
#   ./w_eval_3dcsr.sh                 # 全流程（已有 cache 自动跳过）
#   ./w_eval_3dcsr.sh test           # 只生成 cache
#   ./w_eval_3dcsr.sh eval           # 只评估（要求 cache 已存在）
#   ./w_eval_3dcsr.sh table          # 只重新汇总
#   FORCE_TEST=1 ./w_eval_3dcsr.sh   # 强制重跑推理
#   STRICT=1 ./w_eval_3dcsr.sh eval  # 主 RR 也用统一严格口径 (RRE<5, RTE<0.1m)
#   CUDA_VISIBLE_DEVICES=1 ./w_eval_3dcsr.sh
#   CKPT=/abs/path/to/xxx.pth ./w_eval_3dcsr.sh
#   METHOD=ransac ./w_eval_3dcsr.sh eval
#   NUM_CORRS=5000 ./w_eval_3dcsr.sh eval
#
# 注意：--checkpoint 必须是绝对路径（BaseTester 会把它拼到 cfg.exp.checkpoint_dir 上）。
# 所有写入落在 output/ 下（已被 .gitignore 忽略），不碰 data/，也不改 eval_all_w_real.sh。
# ==============================================================================

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EXP_DIR"
ROOT="$(cd "$EXP_DIR/../.." && pwd)"

# ---- 环境 -------------------------------------------------------------------
# conda 的 cuda-nvcc activate.d 脚本无条件引用未定义的 NVCC_PREPEND_FLAGS，
# 在 set -u 下会报错退出；激活阶段临时关闭 nounset。
set +u
source /data/wangcheng/Programs/miniconda3/etc/profile.d/conda.sh
conda activate register_anything
set -u
[ "$(command -v python)" = "$CONDA_PREFIX/bin/python" ] || { echo "ERROR: conda env not activated"; exit 1; }
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---- 可覆盖参数 -------------------------------------------------------------
CKPT="${CKPT:-$ROOT/weights/register_anything.pth}"
METHOD="${METHOD:-lgr}"
TEST_EPOCH="${TEST_EPOCH:-0}"
NUM_CORRS="${NUM_CORRS:-}"
PHASE="${1:-all}"
FORCE_TEST="${FORCE_TEST:-0}"
STRICT="${STRICT:-0}"
NUM_CORRS_ARGS=()
[ -n "$NUM_CORRS" ] && NUM_CORRS_ARGS=("--num_corrs=$NUM_CORRS")
STRICT_ARGS=()
[ "$STRICT" = "1" ] && STRICT_ARGS=("--strict")

EXP_NAME="$(basename "$EXP_DIR")"
OUT="$ROOT/output/$EXP_NAME"
LOG="$OUT/logs"
CACHE="$OUT/cache"
BENCHMARKS=(3DCSR-L 3DCSR-S)
mkdir -p "$LOG"

echo "=============================================================="
echo " 3DCSR cross-source evaluation"
echo " exp   : $EXP_NAME"
echo " ckpt  : $CKPT"
echo " method: $METHOD  phase: $PHASE  strict: $STRICT"
echo " gpu   : $CUDA_VISIBLE_DEVICES  out: $OUT"
echo "=============================================================="

[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT"; exit 1; }

run_test() {
  local b="$1"
  local dir="$CACHE/$b"
  if [ "$FORCE_TEST" != "1" ] && [ -d "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then
    echo "[test] skip $b (cache exists, FORCE_TEST=1 to overwrite)"
    return 0
  fi
  echo "[test] $b"
  python test_scene.py --benchmark="$b" --checkpoint="$CKPT" 2>&1 | tee "$LOG/repro_3dcsr_$b.log"
}

run_eval() {
  local b="$1"
  local dir="$CACHE/$b"
  [ -d "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ] || {
    echo "ERROR: cache missing for $b, run '$0 test' first"; return 1;
  }
  echo "[eval] $b"
  python eval_scene_w_3dcsr.py --benchmark="$b" --test_epoch="$TEST_EPOCH" --method="$METHOD" \
    "${NUM_CORRS_ARGS[@]}" "${STRICT_ARGS[@]}" 2>&1 | tee "$LOG/repro_3dcsr_eval_$b.log"
}

do_table() {
  OUT="$OUT" python - <<'PY'
import os, re
out = os.environ["OUT"]
log = os.path.join(out, "logs")
ansi = re.compile(r"\x1b\[[0-9;]*m")

# arXiv:2610.28821v1 Table 10 (appendix): IR / RR in percent
PAPER = {
    "GeoTrans":  {"3DCSR-S": (40.2, 84.4), "3DCSR-L": (3.4, 9.1)},
    "Cross-PCR": {"3DCSR-S": (89.4, 93.8), "3DCSR-L": (35.5, 66.7)},
    "RAM":       {"3DCSR-S": (44.9, 90.6), "3DCSR-L": (13.3, 42.9)},
}
SUBSET = {"3DCSR-L": ("kinect_lidar_inv", 154, "LiDAR"),
          "3DCSR-S": ("kinect_sfm_inv", 32, "SfM")}

def text(p):
    return ansi.sub("", open(p, errors="ignore").read()) if os.path.isfile(p) else ""

def last(s, key):
    hits = re.findall(r"(?<![A-Za-z])%s:\s*([0-9]*\.?[0-9]+)" % re.escape(key), s)
    return float(hits[-1]) if hits else None

repro = {}
for b in ("3DCSR-L", "3DCSR-S"):
    s = text(os.path.join(log, "repro_3dcsr_eval_%s.log" % b))
    repro[b] = {k: last(s, k) for k in ("IR", "RR", "RR@0.1m", "RRE", "RTE")}

def pct(x):
    return None if x is None else x * 100

def f(x, nd=1):
    return "-" if x is None else ("%.*f" % (nd, x))

lines = [
    "# 3DCSR cross-source evaluation: paper Table 10 vs reproduction",
    "",
    "Checkpoint: `weights/register_anything.pth` (official hybrid weights); "
    "evaluation: `eval_scene_w_3dcsr.py` (LGR, official 3DCSR thresholds).",
    "",
    "## 1. Reproduction detail",
    "",
    "| Benchmark | subset | #pairs | IR (%) | RR (%) | RR@0.1m (%) | RRE (deg) | RTE (m) |",
    "| :-- | :-- | --: | --: | --: | --: | --: | --: |",
]
for b, (subset, n, _) in SUBSET.items():
    r = repro[b]
    lines.append("| %s | %s | %d | %s | %s | %s | %s | %s |" %
                 (b, subset, n, f(pct(r["IR"])), f(pct(r["RR"])), f(pct(r["RR@0.1m"])),
                  f(r["RRE"], 3), f(r["RTE"], 3)))
lines += [
    "",
    "## 2. RAM: paper Table 10 vs reproduced",
    "",
    "| Subset (paper column) | IR paper (%) | IR repro (%) | delta | RR paper (%) | RR repro (%) | delta |",
    "| :-- | --: | --: | --: | --: | --: | --: |",
]
for b, (_, _, col) in SUBSET.items():
    pir, prr = PAPER["RAM"][b]
    rir, rrr = pct(repro[b]["IR"]), pct(repro[b]["RR"])
    lines.append("| %s (%s) | %.1f | %s | %+.1f | %.1f | %s | %+.1f |" %
                 (col, b, pir, f(rir), (rir - pir) if rir is not None else 0.0,
                  prr, f(rrr), (rrr - prr) if rrr is not None else 0.0))
lines += [
    "",
    "## 3. Paper Table 10 (full; baselines are paper numbers, not reproduced here)",
    "",
    "| Model | SfM IR (%) | SfM RR (%) | LiDAR IR (%) | LiDAR RR (%) |",
    "| :-- | --: | --: | --: | --: |",
]
for m in ("GeoTrans", "Cross-PCR", "RAM"):
    s_ir, s_rr = PAPER[m]["3DCSR-S"]
    l_ir, l_rr = PAPER[m]["3DCSR-L"]
    lines.append("| %s | %.1f | %.1f | %.1f | %.1f |" % (m, s_ir, s_rr, l_ir, l_rr))
lines.append("| RAM (reproduced) | %s | %s | %s | %s |" %
             (f(pct(repro["3DCSR-S"]["IR"])), f(pct(repro["3DCSR-S"]["RR"])),
              f(pct(repro["3DCSR-L"]["IR"])), f(pct(repro["3DCSR-L"]["RR"]))))
lines += [
    "",
    "Thresholds: IR radius 0.1 m; main RR: RRE<15 deg & RTE<0.3 m (official config / 3DCSR community);",
    "RR@0.1m: RRE<5 deg & RTE<0.1 m (unified strict metric). STRICT=1 switches main RR to strict.",
    "Paper values: arXiv:2610.28821v1 Table 10 (appendix), RAM row; GeoTrans/Cross-PCR rows are",
    "quoted from the 3DCSR community and were not re-run here.",
    "",
]
p = os.path.join(out, "repro_3dcsr_table.md")
open(p, "w").write("\n".join(lines))
print("\n".join(lines))
print("table written to:", p)
PY
}

case "$PHASE" in
  all)   for b in "${BENCHMARKS[@]}"; do run_test "$b"; done
         for b in "${BENCHMARKS[@]}"; do run_eval "$b"; done
         do_table ;;
  test)  for b in "${BENCHMARKS[@]}"; do run_test "$b"; done ;;
  eval)  for b in "${BENCHMARKS[@]}"; do run_eval "$b"; done; do_table ;;
  table) do_table ;;
  *)     echo "unknown phase: $PHASE (use all|test|eval|table)"; exit 1 ;;
esac
echo "DONE $(date +%H:%M:%S)"
