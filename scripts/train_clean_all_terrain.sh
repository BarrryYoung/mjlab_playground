#!/usr/bin/env bash
# Clean Two-Stage Go2W All-Terrain Pipeline:
#   Stage 1 (8,000 iters): Flat-Clean (12 orthogonal rewards, en5e4 base + Real-ID/L2 curriculum)
#   Stage 2 (+8,000 iters): Rough-Clean-Anchor (14 non-conflicting rewards + height-scan KL flat anchor)
#
# Usage:
#   bash scripts/train_clean_all_terrain.sh [NUM_ENVS=2048] [SEED=42] [S1_ITERS=8000] [S2_ITERS=8000] [ANCHOR_COEFF=0.24]
set -euo pipefail
cd "$(dirname "$0")/.."

N="${1:-2048}"
SEED="${2:-42}"
S1="${3:-8000}"
S2="${4:-8000}"
ANCHOR="${5:-0.24}"

FLAT_TASK="Playground-Velocity-Flat-Clean-Unitree-Go2W"
ROUGH_TASK="Playground-Velocity-Rough-Clean-Anchor-Unitree-Go2W"
FLAT_EXP="logs/rsl_rl/playground_go2w_flat_clean_velocity"
ROUGH_EXP="logs/rsl_rl/playground_go2w_rough_clean_velocity"

echo "=== [Stage 1/2] ${FLAT_TASK} (N=$N, seed=$SEED, iters=$S1) at $(date) ==="
.venv/bin/train "$FLAT_TASK" \
  --agent.run-name "flat_clean_s${SEED}" \
  --agent.max-iterations "$S1" \
  --agent.save-interval 500 \
  --agent.seed "$SEED" \
  --env.seed "$SEED" \
  --env.scene.num-envs "$N" \
  --env.scene.terrain.num-envs "$N"

S1_DIR="$(ls -dt "${FLAT_EXP}"/*_flat_clean_s"${SEED}" | head -n 1)"
S1_CKPT="$(ls -1v "${S1_DIR}"/model_*.pt | tail -n 1)"
CKPT_NAME="$(basename "$S1_CKPT")"
WS_RUN="warmstart_clean_s${SEED}"
WS_OUT="${ROUGH_EXP}/${WS_RUN}/${CKPT_NAME}"

echo "=== [Bridge] Warm-starting ${S1_CKPT} -> ${WS_OUT} ==="
.venv/bin/python tools/warmstart_ckpt.py "$S1_CKPT" --task "$ROUGH_TASK" --out "$WS_OUT"

echo "=== [Stage 2/2] ${ROUGH_TASK} (anchor=${ANCHOR}, N=$N, seed=$SEED, +$S2 iters) at $(date) ==="
.venv/bin/train "$ROUGH_TASK" \
  --agent.run-name "rough_clean_anchor${ANCHOR}_s${SEED}" \
  --agent.resume True \
  --agent.load-run "$WS_RUN" \
  --agent.load-checkpoint "$CKPT_NAME" \
  --agent.max-iterations "$S2" \
  --agent.save-interval 500 \
  --agent.seed "$SEED" \
  --env.seed "$SEED" \
  --env.scene.num-envs "$N" \
  --env.scene.terrain.num-envs "$N" \
  --agent.algorithm.teacher-ckpt "$S1_CKPT" \
  --agent.algorithm.anchor-coeff "$ANCHOR" \
  --agent.algorithm.flat-std 0.006
echo "=== Clean All-Terrain Pipeline Complete at $(date) ==="
