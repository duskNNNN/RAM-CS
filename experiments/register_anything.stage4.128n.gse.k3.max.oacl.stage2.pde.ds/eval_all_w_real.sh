#!/usr/bin/env bash
# ==============================================================================
# eval_all_w_real.sh -- 用官方预训练权重完整复现 RAM 主表 (README "Results")
#
# 官方 eval_all.sh 只做第 1 步：把每对点云的 correspondence / transform 缓存成 npz，
# 并不会产出主表的 IR / RR。完整复现分 3 个阶段：
#   [test]  12 个 benchmark 的 cache 生成 (test_scene.py / test_object.py)
#   [eval]  3DMatch / 3DLoMatch 走 eval_3dmatch.py（3DMatch 标准协议），
#           其余 8 个 scene 走 eval_scene.py（DGR 设置，RR over all pairs），
#           ModelNet / ShapeNet 的 IR、RR 直接取 test_object.py 的 summary
#   [table] 汇总成主表并与 README 数值对照
#
# 所有写入都落在 output/ 下（已被 .gitignore 忽略），不会碰 data/。
#
# 用法：
#   ./eval_all_w_real.sh                  # 全流程（已有 cache 自动跳过）
#   ./eval_all_w_real.sh test            # 只生成 cache
#   ./eval_all_w_real.sh eval            # 只评估（要求 cache 已存在）
#   ./eval_all_w_real.sh table           # 只重新汇总主表
#   FORCE_TEST=1 ./eval_all_w_real.sh    # 强制重跑推理（覆盖已有 cache）
#   CUDA_VISIBLE_DEVICES=1 ./eval_all_w_real.sh
#   CKPT=/path/to/xxx.pth ./eval_all_w_real.sh
#   METHOD=ransac ./eval_all_w_real.sh eval      # 位姿估计消融 (lgr/ransac/svd)
#   NUM_CORRS=5000 ./eval_all_w_real.sh eval    # correspondence 数量消融
#
# 注意：eval_3dmatch.py / eval_scene.py 的 --test_epoch 是必填参数，但只用于日志
# 标记，不影响读取哪份 cache；这里固定为 0。权重用绝对路径，因为 BaseTester 会
# 把 --checkpoint 拼到 cfg.exp.checkpoint_dir 上（相对路径会被误解）。
# ==============================================================================

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EXP_DIR"
ROOT="$(cd "$EXP_DIR/../.." && pwd)"

# ---- 环境 -------------------------------------------------------------------
# conda 的 cuda-nvcc activate.d 脚本第 48 行无条件引用未定义的 NVCC_PREPEND_FLAGS，
# 在 set -u 下会直接报错退出；激活阶段临时关闭 nounset，完成后恢复。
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
NUM_CORRS_ARGS=()
[ -n "$NUM_CORRS" ] && NUM_CORRS_ARGS=("--num_corrs=$NUM_CORRS")

# ---- 路径 -------------------------------------------------------------------
EXP_NAME="$(basename "$EXP_DIR")"
OUT="$ROOT/output/$EXP_NAME"
CACHE="$OUT/cache"
LOG="$OUT/logs"
RESULT="$OUT/results"
mkdir -p "$CACHE" "$LOG" "$RESULT"

SCENE_BENCHMARKS=(3DMatch 3DLoMatch "ScanNet++i" TIERS odometryKitti nuScenes ETH WOD MIT Oxford)
DGR_BENCHMARKS=("ScanNet++i" TIERS odometryKitti nuScenes ETH WOD MIT Oxford)
STD_BENCHMARKS=(3DMatch 3DLoMatch)
OBJECT_BENCHMARKS=(ModelNet ShapeNet)

echo "=============================================================="
echo " RAM main-table reproduction"
echo " exp dir : $EXP_DIR"
echo " ckpt    : $CKPT"
echo " method  : $METHOD   test_epoch: $TEST_EPOCH   num_corrs: ${NUM_CORRS:-all}"
echo " GPU     : $CUDA_VISIBLE_DEVICES   phase: $PHASE"
echo " cache   : $CACHE"
echo " logs    : $LOG"
echo "=============================================================="
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT"; exit 1; }

# ---- [test] 生成 cache -------------------------------------------------------
run_test() {
  local b="$1" script="$2"
  if [ "$FORCE_TEST" != "1" ] && [ -f "$CACHE/$b.npz" ] && [ -d "$CACHE/$b" ]; then
    echo "[test][skip] $b (cache exists; FORCE_TEST=1 to rerun)"
    return 0
  fi
  echo "[test] $b  ($script)  $(date +%H:%M:%S)"
  python "$script" --benchmark="$b" --checkpoint="$CKPT" 2>&1 | tee "$LOG/repro_$b.log"
}

do_test() {
  local b
  for b in "${SCENE_BENCHMARKS[@]}"; do run_test "$b" test_scene.py; done
  for b in "${OBJECT_BENCHMARKS[@]}"; do
    # test_object.py 不写 cache，只把 IR/RR 打到 summary 日志里，因此单独判断日志文件
    if [ "$FORCE_TEST" != "1" ] && [ -s "$LOG/repro_$b.log" ] && grep -q "RR:" "$LOG/repro_$b.log"; then
      echo "[test][skip] $b (log exists; FORCE_TEST=1 to rerun)"
      continue
    fi
    echo "[test] $b  (test_object.py)  $(date +%H:%M:%S)"
    python test_object.py --benchmark="$b" --checkpoint="$CKPT" 2>&1 | tee "$LOG/repro_$b.log"
  done
}

# ---- [eval] 计算主表指标 -----------------------------------------------------
do_eval() {
  local b
  for b in "${STD_BENCHMARKS[@]}"; do
    [ -d "$CACHE/$b" ] || { echo "ERROR: missing cache for $b, run phase 'test' first"; exit 1; }
    echo "[eval] $b (eval_3dmatch.py, standard 3DMatch protocol)  $(date +%H:%M:%S)"
    python eval_3dmatch.py --benchmark="$b" --test_epoch="$TEST_EPOCH" --method="$METHOD" \
      "${NUM_CORRS_ARGS[@]}" 2>&1 | tee "$LOG/repro_eval_$b.log"
  done
  for b in "${DGR_BENCHMARKS[@]}"; do
    [ -d "$CACHE/$b" ] || { echo "ERROR: missing cache for $b, run phase 'test' first"; exit 1; }
    echo "[eval] $b (eval_scene.py, DGR / RR over all pairs)  $(date +%H:%M:%S)"
    python eval_scene.py --benchmark="$b" --test_epoch="$TEST_EPOCH" --method="$METHOD" \
      "${NUM_CORRS_ARGS[@]}" 2>&1 | tee "$LOG/repro_eval_$b.log"
  done
  echo "[eval] ModelNet / ShapeNet: IR & RR come from test_object.py summary logs (no eval script)."
}

# ---- [table] 汇总主表 --------------------------------------------------------
do_table() {
  OUT="$OUT" python - <<'PY'
import json, os, re

out = os.environ["OUT"]
log = os.path.join(out, "logs")
ansi = re.compile(r"\x1b\[[0-9;]*m")

readme = {
    "3DMatch": (79.7, 93.3), "3DLoMatch": (53.7, 81.1),
    "ScanNet++i": (70.6, 90.0), "TIERS": (66.0, 90.0),
    "odometryKitti": (90.7, 99.5), "nuScenes": (70.5, 97.4),
    "ETH": (97.5, 100.0), "WOD": (91.2, 100.0),
    "MIT": (74.2, 100.0), "Oxford": (82.0, 99.3),
    "ModelNet": (65.6, 94.2), "ShapeNet": (65.9, 79.6),
}
std = {"3DMatch", "3DLoMatch"}
obj = {"ModelNet", "ShapeNet"}
order = ["3DMatch", "3DLoMatch", "ScanNet++i", "TIERS", "odometryKitti",
         "nuScenes", "ETH", "WOD", "MIT", "Oxford", "ModelNet", "ShapeNet"]


def text(path):
    if not os.path.isfile(path):
        return ""
    with open(path, errors="ignore") as f:
        return ansi.sub("", f.read())


def last_float(s, key):
    hits = re.findall(r"(?<![A-Za-z])%s:\s*([0-9]*\.?[0-9]+)" % key, s, re.M)
    return float(hits[-1]) if hits else None


def measure(b):
    if b in std:
        p = os.path.join(log, b + ".json")           # eval_3dmatch.py 追加写入
        lines = [l for l in text(p).splitlines() if l.strip()]
        if not lines:
            return None, None, "missing " + p
        d = json.loads(lines[-1])
        return d["IR"] * 100, d["RR"] * 100, os.path.basename(p) + " (last line)"
    if b in obj:
        s = text(os.path.join(log, "repro_%s.log" % b))
        # tqdm 的进度条描述也含 IR/RR（单对数值），只取 logger.success 的整epoch汇总行
        rows = [l for l in s.splitlines() if "| SUCCESS |" in l and "IR:" in l and "RR:" in l]
        hits = [re.search(r"(?<![A-Za-z])IR:\s*([0-9]*\.?[0-9]+)[^\n]*?RR:\s*([0-9]*\.?[0-9]+)", l) for l in rows]
        hits = [m.groups() for m in hits if m]
        if not hits:
            return None, None, "missing summary in repro_%s.log" % b
        ir, rr = map(float, hits[-1])
        return ir * 100, rr * 100, "repro_%s.log (summary)" % b
    s = text(os.path.join(log, "repro_eval_%s.log" % b))
    ir, rr = last_float(s, "IR"), last_float(s, "RR")
    return ir * 100 if ir is not None else None, rr * 100 if rr is not None else None, \
        "repro_eval_%s.log" % b


lines = ["| Benchmark | IR (repro) | IR (README) | dIR | RR (repro) | RR (README) | dRR | source |",
         "| :-- | --: | --: | --: | --: | --: | --: | :-- |"]
print("\n%-14s %10s %10s %8s %10s %10s %8s" %
      ("benchmark", "IR_repro", "IR_paper", "dIR", "RR_repro", "RR_paper", "dRR"))
print("-" * 78)
ok = True
for b in order:
    ir, rr, src = measure(b)
    pir, prr = readme[b]
    if ir is None or rr is None:
        ok = False
        lines.append("| %s | - | %.1f | - | - | %.1f | - | %s |" % (b, pir, prr, src))
        print("%-14s %10s %10.1f %8s %10s %10.1f %8s" % (b, "N/A", pir, "-", "N/A", prr, "-"))
    else:
        lines.append("| %s | %.1f | %.1f | %+.1f | %.1f | %.1f | %+.1f | %s |" %
                     (b, ir, pir, ir - pir, rr, prr, rr - prr, src))
        print("%-14s %10.1f %10.1f %+8.1f %10.1f %10.1f %+8.1f" %
              (b, ir, pir, ir - pir, rr, prr, rr - prr))
table = "\n".join(lines) + "\n"
p = os.path.join(out, "repro_table.md")
with open(p, "w") as f:
    f.write("# RAM main table reproduction (official pretrained weights)\n\n")
    f.write(table)
print("-" * 78)
print("table written to:", p)
if not ok:
    print("NOTE: some benchmarks are missing results; run the missing phase(s) first.")
PY
}

case "$PHASE" in
  all)   do_test; do_eval; do_table ;;
  test)  do_test ;;
  eval)  do_eval; do_table ;;
  table) do_table ;;
  *)     echo "unknown phase: $PHASE (use all|test|eval|table)"; exit 1 ;;
esac
echo "DONE $(date +%H:%M:%S)"
