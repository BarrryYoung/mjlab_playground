#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [ -n "$(git status --porcelain)" ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  echo "ERROR: dirty git tree; commit before running ./run_exp.sh (or set ALLOW_DIRTY=1)" >&2
  exit 1
fi

EXP_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
EXP_COMMIT="$(git rev-parse --short HEAD)"
EXP_COMMIT_FULL="$(git rev-parse HEAD)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
MODE="${1:-all}"

FLAT_TASK="Playground-Velocity-Flat-Clean-Unitree-Go2W"
ROUGH_TASK="Playground-Velocity-Rough-Clean-Anchor-Unitree-Go2W"
SEED="${SEED:-42}"
NUM_ENVS="${NUM_ENVS:-2048}"
STAGE1_ITERS="${STAGE1_ITERS:-8001}"
STAGE2_ITERS="${STAGE2_ITERS:-7001}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"

write_provenance() {
  local run_dir="$1"
  local mode="$2"
  mkdir -p "$run_dir"
  cat > "${run_dir}/exp_provenance.json" <<EOF
{
  "branch": "${EXP_BRANCH}",
  "commit": "${EXP_COMMIT}",
  "commit_full": "${EXP_COMMIT_FULL}",
  "entrypoint": "./run_exp.sh",
  "mode": "${mode}",
  "started_at": "${STARTED_AT}"
}
EOF
}

case "$MODE" in
  stage1)
    RUN_NAME="${RUN_NAME:-v13d_repro_s1_${EXP_COMMIT}}"
    PROV_FILE="/tmp/${RUN_NAME}_provenance.json"
    mkdir -p /tmp
    cat > "$PROV_FILE" <<EOF
{
  "branch": "${EXP_BRANCH}",
  "commit": "${EXP_COMMIT}",
  "commit_full": "${EXP_COMMIT_FULL}",
  "entrypoint": "./run_exp.sh",
  "mode": "stage1",
  "run_name": "${RUN_NAME}",
  "started_at": "${STARTED_AT}"
}
EOF
    echo "[run_exp] branch=${EXP_BRANCH} commit=${EXP_COMMIT} mode=stage1 run_name=${RUN_NAME}"
    .venv/bin/train "$FLAT_TASK" \
      --agent.run-name "$RUN_NAME" \
      --agent.max-iterations "$STAGE1_ITERS" \
      --agent.save-interval "$SAVE_INTERVAL" \
      --agent.seed "$SEED" \
      --agent.resume False \
      --env.seed "$SEED" \
      --env.scene.num-envs "$NUM_ENVS" \
      --env.scene.terrain.num-envs "$NUM_ENVS"
    LATEST_DIR="$(ls -td "logs/rsl_rl/playground_go2w_flat_clean_velocity/"*"${RUN_NAME}"* 2>/dev/null | head -n 1 || true)"
    if [ -n "$LATEST_DIR" ]; then
      write_provenance "$LATEST_DIR" "stage1"
    fi
    ;;

  stage2)
    STAGE1_CKPT="${2:-}"
    if [ -z "$STAGE1_CKPT" ] || [ ! -f "$STAGE1_CKPT" ]; then
      echo "ERROR: usage: ./run_exp.sh stage2 <stage1_ckpt_pt>" >&2
      exit 1
    fi
    RUN_NAME="${RUN_NAME:-v13d_repro_s2_${EXP_COMMIT}}"
    WS_DIR="${REPO_ROOT}/logs/rsl_rl/playground_go2w_rough_clean_velocity/warmstart_${RUN_NAME}"
    mkdir -p "$WS_DIR"
    .venv/bin/python -c "
from pathlib import Path
from tools.run_go2w_clean_2stage import _expand_stage1_ckpt_critic
_expand_stage1_ckpt_critic(Path('${STAGE1_CKPT}'), Path('${WS_DIR}/model_stage1_ws.pt'))
"
    write_provenance "$WS_DIR" "stage2"
    echo "[run_exp] branch=${EXP_BRANCH} commit=${EXP_COMMIT} mode=stage2 run_name=${RUN_NAME} teacher=${STAGE1_CKPT}"
    .venv/bin/train "$ROUGH_TASK" \
      --agent.run-name "$RUN_NAME" \
      --agent.max-iterations "$STAGE2_ITERS" \
      --agent.save-interval "$SAVE_INTERVAL" \
      --agent.seed "$SEED" \
      --agent.resume True \
      --agent.load-run "warmstart_${RUN_NAME}" \
      --agent.load-checkpoint "model_stage1_ws.pt" \
      --agent.algorithm.teacher-ckpt "$STAGE1_CKPT" \
      --env.seed "$SEED" \
      --env.scene.num-envs "$NUM_ENVS" \
      --env.scene.terrain.num-envs "$NUM_ENVS"
    LATEST_DIR="$(ls -td "logs/rsl_rl/playground_go2w_rough_clean_velocity/"*"${RUN_NAME}"* 2>/dev/null | head -n 1 || true)"
    if [ -n "$LATEST_DIR" ]; then
      write_provenance "$LATEST_DIR" "stage2"
    fi
    ;;

  all)
    echo "[run_exp] branch=${EXP_BRANCH} commit=${EXP_COMMIT} mode=all"
    .venv/bin/python tools/run_go2w_clean_2stage.py \
      --tag "v13d_repro_${EXP_COMMIT}" \
      --num-envs "$NUM_ENVS" \
      --stage1-iters "$STAGE1_ITERS" \
      --stage2-iters "$STAGE2_ITERS" \
      --seed "$SEED"
    ;;

  *)
    echo "ERROR: unknown mode '$MODE'. Use: ./run_exp.sh [stage1 | stage2 <ckpt> | all]" >&2
    exit 1
    ;;
esac
