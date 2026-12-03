#!/usr/bin/env bash
# 凹台系列（11-27）通用续训：从 playground_go2w_pit_velocity 下某个 run 的 ckpt 热启动（观测相同）。
#   V2 = 高度奖励按左右对称质量打折；V3 = V2 + 开关区内左右对称动作投影；V4 = V3 + 区内 pitch 惩罚；V5 = V4 + pitch 容忍角随台高变化、权重 -20；V6 = V5 + 高度奖励按 pitch 打折；V7 = V6 + 轮子过度上甩惩罚；V8 = V7 两个惩罚 x2.5；V9 = V8 但台高只到 47.5cm；V10 = V8 + "高台"开关位（台高>47.5cm 时随爬台开关置 1），需先用 tools/warmstart_ckpt.py 转换 ckpt；V11 = V10 + 凹台一半重置随机行；V12 = V11 + 俯仰容忍角收紧为 65°/m×台高；V13 = V12 + 58°/m、熵 0.0025；V14 = V12 + 训练时高台开关阈值每回合 U(40,55cm)、熵 0.0025；V15 = V13 + V14 的随机阈值；V16Y = V13 + 出生偏角 ±35°（对照）；V16 = V16Y + 台边自己转正（区内转正奖励、去掉区内角速度跟踪、航向漂移允许转正），critic 加一维，需先转换 ckpt；V17A = V16 + 转正奖励 std 0.2→0.5、权重 1→2；V17 = V17A + 高度奖励按车头偏角打折（偏 28° 只给 0.3），观测同 V16；V18A = V17A + 一半回合出生偏角 |yaw| U(20°,35°)；V18 = V17 + 同样的偏角混合 + 偏角折扣下限 0.3→0；V19 = V18 + 偏角折扣 yaw_std 0.25→0.15；V20 = V19 + 台边区速度目标按车头偏角打折（偏 30° 只要 0.11 倍）；V21 = V19 + 偏角折扣 yaw_std 0.15→0.10；V22 = V21 + 凹台前进指令 U(0.3,0.8)→U(0.2,0.8)；V22B = V19 + 同样的指令改动。
# 用法: bash scripts/train_pit_ws.sh <V2|V3|...> <run_name> <load_run> <load_ckpt> [gpu] [num_envs] [iters]
set -euo pipefail
cd "$(dirname "$0")/.."
VER="${1:?task version, e.g. V3}"
RUN="${2:?run name}"
LOAD_RUN="${3:?load run dir under logs/rsl_rl/playground_go2w_pit_velocity}"
LOAD_CKPT="${4:?e.g. model_14600.pt}"
export CUDA_VISIBLE_DEVICES="${5:-0}"
exec .venv/bin/train "Playground-Velocity-Pit-${VER}-Unitree-Go2W" \
  --env.scene.num-envs "${6:-2048}" \
  --agent.max-iterations "${7:-2000}" \
  --agent.resume True \
  --agent.load-run "$LOAD_RUN" \
  --agent.load-checkpoint "$LOAD_CKPT" \
  --agent.run-name "$RUN"
