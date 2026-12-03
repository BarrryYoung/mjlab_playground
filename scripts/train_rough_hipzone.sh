#!/usr/bin/env bash
# rough straight-h6 lownoise ht0003 en5e4（= 10100 那个 run 的配方）+ 髋角安全区 hip_splay_zone（11-26）。
# 从 flat en5e4 @7999 热启动，6000 iter，默认 4096 env。
# 用法: bash scripts/train_rough_hipzone.sh <cyl|mesh|cyl0|mesh0> [gpu] [num_envs]
#   cyl  = HipZone task（cylinder 轮）
#   mesh = HipZone-HullWheel task（wheel.stl 凸包轮）
#   cyl0 / mesh0 = HipZone0：同 cyl / mesh，髋角安全区 inward_tol 0（往里往外都罚，11-27）
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:?cyl or mesh}" in
  cyl)
    TASK=Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone-Unitree-Go2W
    EXP=playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone_velocity
    RUN=straight-h6-lownoise-ht0003-en5e4-hipzone-n4096-ws-flaten5e4n4096
    ;;
  mesh)
    TASK=Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone-HullWheel-Unitree-Go2W
    EXP=playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_velocity
    RUN=straight-h6-lownoise-ht0003-en5e4-hipzone-hullwheel-n4096-ws-flaten5e4n4096
    ;;
  cyl0)
    TASK=Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone0-Unitree-Go2W
    EXP=playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_velocity
    RUN=straight-h6-lownoise-ht0003-en5e4-hipzone0-n4096-ws-flaten5e4n4096
    ;;
  mesh0)
    TASK=Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone0-HullWheel-Unitree-Go2W
    EXP=playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_velocity
    RUN=straight-h6-lownoise-ht0003-en5e4-hipzone0-hullwheel-n4096-ws-flaten5e4n4096
    ;;
  *) echo "cyl, mesh, cyl0 or mesh0"; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES="${2:-0}"
N="${3:-4096}"
RUN="${RUN/-n4096-ws-/-n${N}-ws-}"

FLAT_CK=logs/rsl_rl/playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_velocity/2026-11-24_10-24-57_ht0003push10-m22-lownoise-en5e4-n4096/model_7999.pt
WS=warmstart_flat_en5e4_n4096
OUT=logs/rsl_rl/$EXP/$WS/model_7999.pt
[ -f "$FLAT_CK" ] || { echo "missing $FLAT_CK"; exit 1; }
if [ ! -f "$OUT" ]; then
  mkdir -p "$(dirname "$OUT")"
  # flat actor 57 维 -> rough 342 维，必须用 warmstart_ckpt.py 转，不能直接 cp
  .venv/bin/python tools/warmstart_ckpt.py "$FLAT_CK" --task "$TASK" --out "$OUT"
fi

ROUGH_TASK="$TASK" exec bash scripts/train_rough_ht0003_en.sh -5e-4 "$RUN" "$N" "$WS" model_7999.pt
