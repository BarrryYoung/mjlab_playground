#!/usr/bin/env bash
# 条带系列（11-27 晚）通用续训：从 playground_go2w_bar_velocity 下某个 run 的 ckpt 热启动（观测相同）。
#   V1 = 凹台 V22 搬到条带环上（爬上去再下来，条带 35–45 cm 深，台高 25–70 cm），出生偏角 ±45°（一半 |yaw| U(25°,45°)），出生点按偏角挪到正对条带中段；
#        台高按行号算（rise_h），偏角按相对 +x 算（heading_err_x）。
#   V2 = V1 + 偏着爬要扣分：高度奖励乘 fp·fy − 0.5·clip((|偏角|−12°)/15°,0,1)，偏 27° 以上爬上去扣一半。
#        起点：把凹台 ckpt 复制到 logs/rsl_rl/playground_go2w_bar_velocity/warmstart_*/ 下。
# 用法: bash scripts/train_bar_ws.sh <V1|...> <run_name> <load_run> <load_ckpt> [gpu] [num_envs] [iters]
set -euo pipefail
cd "$(dirname "$0")/.."
VER="${1:?task version, e.g. V1}"
RUN="${2:?run name}"
LOAD_RUN="${3:?load run dir under logs/rsl_rl/playground_go2w_bar_velocity}"
LOAD_CKPT="${4:?e.g. model_26550.pt}"
export CUDA_VISIBLE_DEVICES="${5:-0}"
exec .venv/bin/train "Playground-Velocity-Bar-${VER}-Unitree-Go2W" \
  --env.scene.num-envs "${6:-2048}" \
  --agent.max-iterations "${7:-2000}" \
  --agent.resume True \
  --agent.load-run "$LOAD_RUN" \
  --agent.load-checkpoint "$LOAD_CKPT" \
  --agent.run-name "$RUN"
