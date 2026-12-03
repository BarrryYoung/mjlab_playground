#!/usr/bin/env bash
# 平地步态一键评测（12-03 的口径）：
#   基础  vx 0.5/1.0/1.5 × 8 环境、μ 0.6 -> gscore 打分 + burst 抬脚爆发
#   鲁棒  外八 0°/1°、左右外八不对称、μ 0.3、凸包轮，六个变体（vx 0.5/1.0 × 6）
#   响应  转向/横移/起步/停车阶跃（resp_eval）
# 用法: bash tools/gait_eval/eval.sh <model_N.pt> <tag> [task] [gpu]
# 输出: gait_eval_out/<tag>/{base,rob_*}.npz、scores.txt、burst.txt、resp.json
set -euo pipefail
cd "$(dirname "$0")/../.."
CK=${1:?ckpt}; TAG=${2:?tag}
TK=${3:-Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise-Lift-ToeR-HipZone0-Straight-Long-Cyl-Trig-Thigh}
export CUDA_VISIBLE_DEVICES=${4:-0}
O=gait_eval_out/$TAG; mkdir -p $O
PY=".venv/bin/python"; D=tools/gait_eval
run() { # run <name> <diag args...>
  local n=$1; shift
  $PY $D/diag.py $CK $O/$n.npz --task $TK "$@" > $O/$n.log 2>&1
  echo "== $n" >> $O/scores.txt; $PY $D/gscore.py $O/$n.npz | tail -1 >> $O/scores.txt
}
run base --mu 0.6 --vx 0.5,1.0,1.5 --rep 8
(cd $D && ../../$PY burst.py -l ../../$O/base.npz) > $O/burst.txt
for v in toe0 toe1 asymL asymR mu03 hull; do
  case $v in
    toe0) A="--mod toe_r-0.25 --mu 0.6";; toe1) A="--mod toe_r0.75 --mu 0.6";;
    asymL) A="--mod toe_RL0.5 --mu 0.6";; asymR) A="--mod toe_RR0.5 --mu 0.6";;
    mu03) A="--mu 0.3";; hull) A="--mod hull --mu 0.6";;
  esac
  run rob_$v --vx 0.5,1.0 --rep 6 $A
done
$PY $D/resp_eval.py $CK $TK $O/resp.json > $O/resp.txt 2>&1
cat $O/scores.txt $O/burst.txt $O/resp.txt
