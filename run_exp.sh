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
  local resume_from="${3:-}"
  local teacher_ckpt="${4:-}"
  mkdir -p "$run_dir"
  RESUME_FROM="$resume_from" TEACHER_INFO="$teacher_ckpt" .venv/bin/python - "$run_dir" "$mode" "$EXP_BRANCH" "$EXP_COMMIT" "$EXP_COMMIT_FULL" "$STARTED_AT" <<'PY'
import json, os, sys
from pathlib import Path

run_dir, mode, branch, commit, commit_full, started_at = sys.argv[1:7]
payload = {
    "branch": branch,
    "commit": commit,
    "commit_full": commit_full,
    "entrypoint": "./run_exp.sh",
    "mode": mode,
    "started_at": started_at,
}
if os.environ.get("RESUME_FROM"):
    payload["resume_from"] = os.environ["RESUME_FROM"]
if os.environ.get("TEACHER_INFO"):
    payload["teacher_ckpt"] = os.environ["TEACHER_INFO"]
(Path(run_dir) / "exp_provenance.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
PY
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
      write_provenance "$LATEST_DIR" "stage2" "" "$STAGE1_CKPT"
    fi
    ;;

  resume)
    RESUME_CKPT="${2:-}"
    RESUME_ITERS="${3:-${RESUME_ITERS:-2000}}"
    if [ -z "$RESUME_CKPT" ] || [ ! -f "$RESUME_CKPT" ]; then
      echo "ERROR: usage: ./run_exp.sh resume <ckpt_pt> [additional_iters=2000]" >&2
      exit 1
    fi
    RESUME_CKPT_ABS="$(realpath "$RESUME_CKPT")"
    mapfile -t _META < <(.venv/bin/python - "$RESUME_CKPT_ABS" "$FLAT_TASK" "$ROUGH_TASK" <<'PY'
import re, sys, torch
from pathlib import Path

ckpt = Path(sys.argv[1])
flat_task, rough_task = sys.argv[2], sys.argv[3]
agent_yaml = ckpt.parent / "params" / "agent.yaml"
exp_name = ""
teacher_ckpt = ""
if agent_yaml.is_file():
    txt = agent_yaml.read_text(encoding="utf-8", errors="ignore")
    m_exp = re.search(r"^experiment_name:\s*(\S+)", txt, re.M)
    if m_exp:
        exp_name = m_exp.group(1).strip("\"'")
    m_tch = re.search(r"^\s*teacher_ckpt:\s*(\S+)", txt, re.M)
    if m_tch:
        val = m_tch.group(1).strip("\"'")
        if val not in ("null", "None", "~", ""):
            teacher_ckpt = val

if not exp_name:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("critic_state_dict") or ck.get("model_state_dict") or {}
    w = sd.get("mlp.0.weight") if "mlp.0.weight" in sd else sd.get("critic.mlp.0.weight")
    critic_dim = int(w.shape[1]) if w is not None else 0
    exp_name = "playground_go2w_rough_clean_velocity" if critic_dim > 150 else "playground_go2w_flat_clean_velocity"

task = rough_task if "rough" in exp_name else flat_task
print(task)
print(exp_name)
print(teacher_ckpt)
PY
)
    TARGET_TASK="${_META[0]}"
    TARGET_EXP="${_META[1]}"
    INHERITED_TEACHER="${TEACHER_CKPT:-${_META[2]:-}}"
    CKPT_STEM="$(basename "$RESUME_CKPT_ABS" .pt)"
    RUN_NAME="${RUN_NAME:-resume_${CKPT_STEM}_${EXP_COMMIT}}"

    EXP_LOG_ROOT="${REPO_ROOT}/logs/rsl_rl/${TARGET_EXP}"
    if [ "$(dirname "$(dirname "$RESUME_CKPT_ABS")")" = "$EXP_LOG_ROOT" ]; then
      LOAD_RUN_DIR="$(basename "$(dirname "$RESUME_CKPT_ABS")")"
      LOAD_CKPT_FILE="$(basename "$RESUME_CKPT_ABS")"
    else
      LOAD_RUN_DIR="resume_src_${RUN_NAME}"
      LOAD_CKPT_FILE="$(basename "$RESUME_CKPT_ABS")"
      mkdir -p "${EXP_LOG_ROOT}/${LOAD_RUN_DIR}"
      ln -sfn "$RESUME_CKPT_ABS" "${EXP_LOG_ROOT}/${LOAD_RUN_DIR}/${LOAD_CKPT_FILE}"
    fi

    LOAD_RUN_REGEX="^$(printf '%s' "$LOAD_RUN_DIR" | sed 's/[.[\*^$()+?{|]/\\&/g')$"
    LOAD_CKPT_REGEX="^$(printf '%s' "$LOAD_CKPT_FILE" | sed 's/[.[\*^$()+?{|]/\\&/g')$"

    EXTRA_ARGS=()
    if [ "$TARGET_TASK" = "$ROUGH_TASK" ] && [ -n "$INHERITED_TEACHER" ]; then
      EXTRA_ARGS+=(--agent.algorithm.teacher-ckpt "$INHERITED_TEACHER")
    fi

    echo "[run_exp] branch=${EXP_BRANCH} commit=${EXP_COMMIT} mode=resume task=${TARGET_TASK} run_name=${RUN_NAME} from=${RESUME_CKPT_ABS} +iters=${RESUME_ITERS} teacher=${INHERITED_TEACHER:-none}"
    if [ "${DRY_RUN:-0}" = "1" ]; then
      echo "[run_exp] DRY_RUN=1: .venv/bin/train $TARGET_TASK --agent.run-name $RUN_NAME --agent.max-iterations $RESUME_ITERS --agent.resume True --agent.load-run $LOAD_RUN_REGEX --agent.load-checkpoint $LOAD_CKPT_REGEX ${EXTRA_ARGS[*]}"
      exit 0
    fi

    .venv/bin/train "$TARGET_TASK" \
      --agent.run-name "$RUN_NAME" \
      --agent.max-iterations "$RESUME_ITERS" \
      --agent.save-interval "$SAVE_INTERVAL" \
      --agent.seed "$SEED" \
      --agent.resume True \
      --agent.load-run "$LOAD_RUN_REGEX" \
      --agent.load-checkpoint "$LOAD_CKPT_REGEX" \
      "${EXTRA_ARGS[@]}" \
      --env.seed "$SEED" \
      --env.scene.num-envs "$NUM_ENVS" \
      --env.scene.terrain.num-envs "$NUM_ENVS"
    LATEST_DIR="$(ls -td "${EXP_LOG_ROOT}/"*"${RUN_NAME}"* 2>/dev/null | head -n 1 || true)"
    if [ -n "$LATEST_DIR" ]; then
      write_provenance "$LATEST_DIR" "resume" "$RESUME_CKPT_ABS" "$INHERITED_TEACHER"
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
    echo "ERROR: unknown mode '$MODE'. Use: ./run_exp.sh [stage1 | stage2 <ckpt> | resume <ckpt> [iters] | all]" >&2
    exit 1
    ;;
esac
