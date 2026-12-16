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
#   ./eval_3dcsr.sh                 # 全流程（已有 cache 自动跳过）
#   ./eval_3dcsr.sh test           # 只生成 cache
#   ./eval_3dcsr.sh eval           # 只评估（要求 cache 已存在）
#   ./eval_3dcsr.sh table          # 只重新汇总
#   FORCE_TEST=1 ./eval_3dcsr.sh   # 强制重跑推理
#   STRICT=1 ./eval_3dcsr.sh eval  # 主 RR 也用统一严格口径 (RRE<5, RTE<0.1m)
#   CUDA_VISIBLE_DEVICES=1 ./eval_3dcsr.sh
#   CKPT=/abs/path/to/xxx.pth ./eval_3dcsr.sh
#   METHOD=ransac ./eval_3dcsr.sh eval
#   NUM_CORRS=5000 ./eval_3dcsr.sh eval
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
ref = {"3DCSR-L": ("kinect_lidar_inv", 154), "3DCSR-S": ("kinect_sfm_inv", 32)}

def text(p):
    return ansi.sub("", open(p, errors="ignore").read()) if os.path.isfile(p) else ""

def last(s, key):
    hits = re.findall(r"(?<![A-Za-z])%s:\s*([0-9]*\.?[0-9]+)" % re.escape(key), s)
    return float(hits[-1]) if hits else None

lines = [
    "# 3DCSR cross-source evaluation",
    "",
    "| Benchmark | subset | #pairs | IR (%) | RR (%) | RR@0.1m (%) | RRE (deg) | RTE (m) |",
    "| :-- | :-- | --: | --: | --: | --: | --: | --: |",
]
for b, (subset, n) in ref.items():
    s = text(os.path.join(log, "repro_3dcsr_eval_%s.log" % b))
    ir, rr, rr01, rre, rte = (last(s, k) for k in ("IR", "RR", "RR@0.1m", "RRE", "RTE"))
    def f(x, pct=False):
        return "-" if x is None else ("%.1f" % (x * 100) if pct else "%.3f" % x)
    lines.append("| %s | %s | %d | %s | %s | %s | %s | %s |" %
                 (b, subset, n, f(ir, True), f(rr, True), f(rr01, True), f(rre), f(rte)))
lines += ["", "Thresholds: IR radius 0.1 m; main RR: RRE<15 deg & RTE<0.3 m (official config);",
          "RR@0.1m: RRE<5 deg & RTE<0.1 m (unified strict metric). STRICT=1 switches main RR to strict.", ""]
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
