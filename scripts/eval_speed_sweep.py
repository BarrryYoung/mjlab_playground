"""高速基线（11-30）：现有策略给纯 vx 1.0 / 1.5 / 2.0 / 2.5 能跑多快。

平地、去掉 push / 拉力 / 打滑，指令从开局就恒定（阶跃）。每档 64 个环境，热身 4 s，统计 6 s。
输出每档：实际 vx 均值 / p10、横向和偏航漂移、轮速（rad/s，均值和最大）、轮力矩 |τ|（N·m，均值和 p99）、
腿关节速度 RMS、机身俯仰角均值（°，正 = 低头）、摔倒数。
轮半径约 0.086 m，所以 2 m/s ≈ 23 rad/s；真机电机 13.5 rad/s 后力矩线性下降，30 rad/s 归零。

usage: uv run python -I scripts/eval_speed_sweep.py <run_dir | model_xxx.pt> [--task T] [--vx 1,1.5,2,2.5]
"""

import contextlib
import io
import math
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_playground  # noqa: F401
from mjlab_playground.reward_lab import _resolve_path

args = sys.argv[1:]
task_arg = None
vxs = [1.0, 1.5, 2.0, 2.5]
if "--task" in args:
  i = args.index("--task"); task_arg = args[i + 1]; del args[i:i + 2]
if "--vx" in args:
  i = args.index("--vx"); vxs = [float(v) for v in args[i + 1].split(",")]; del args[i:i + 2]
task, ckpt = _resolve_path(args[0], task_arg)
G = 64
N = G * len(vxs)
WARM, REC = 4.0, 6.0

cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = N
cfg.episode_length_s = 1e4
for k in list(cfg.events):
  if k in ("push_robot", "lateral_wheel_pull", "wheel_slip"):
    cfg.events.pop(k)
if getattr(cfg.scene, "terrain", None) is not None:
  with contextlib.suppress(Exception):
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

u = env.unwrapped
dev, dt = u.device, u.step_dt
robot = u.scene["robot"]
names = list(robot.joint_names)
leg = [i for i, n in enumerate(names) if any(s in n for s in ("hip", "thigh", "calf"))]
whl = [i for i, n in enumerate(names) if i not in leg]
cmd = u.command_manager.get_term("twist")
target = torch.tensor(vxs, device=dev).repeat_interleave(G)


def set_cmd():
  cmd.vel_command_b[:] = 0.0
  cmd.vel_command_b[:, 0] = target
  for a in ("is_heading_env",):
    if hasattr(cmd, a):
      getattr(cmd, a)[:] = False
  if hasattr(cmd, "is_standing_env"):
    cmd.is_standing_env[:] = False


obs, _ = env.reset()
set_cmd()
obs = env.get_observations()
fell = torch.zeros(N, dtype=torch.bool, device=dev)
VX, VY, WZ, WD, TQ, QD, PIT = [], [], [], [], [], [], []
for k in range(int((WARM + REC) / dt)):
  set_cmd()
  with torch.no_grad():
    obs, _, dones, _ = env.step(policy(obs))
  fell |= dones.bool()
  if k * dt < WARM:
    continue
  v = robot.data.root_link_lin_vel_b
  VX.append(v[:, 0].clone()); VY.append(v[:, 1].clone())
  WZ.append(robot.data.root_link_ang_vel_b[:, 2].clone())
  WD.append(robot.data.joint_vel[:, whl].abs().clone())
  TQ.append(robot.data.qfrc_actuator[:, whl].abs().clone())
  QD.append(robot.data.joint_vel[:, leg].clone())
  g = robot.data.projected_gravity_b
  PIT.append(torch.atan2(g[:, 0], -g[:, 2]).clone())  # 低头为正：机头朝下时重力在机身 x 上分量为正

VX, VY, WZ, PIT = (torch.stack(x) for x in (VX, VY, WZ, PIT))
WD, TQ, QD = (torch.stack(x) for x in (WD, TQ, QD))
d = 180 / math.pi
print(f"{task}\n{ckpt}")
print("指令vx | 实际vx 均值 p10 | vy RMS | 偏航 °/s RMS | 轮速 均/最大 rad/s | 轮力矩 均/p99 N·m | 腿速RMS | 俯仰° | 摔")
for j, vx in enumerate(vxs):
  s = slice(j * G, (j + 1) * G)
  ok = ~fell[s]
  if ok.sum() == 0:
    print(f"{vx:4.1f} | 全摔 ({G}/{G})"); continue
  vxe = VX[:, s][:, ok].mean(0)  # 每环境平均实际 vx
  wd, tq = WD[:, s][:, ok], TQ[:, s][:, ok]
  print(
    f"{vx:4.1f} | {vxe.mean().item():.2f} {vxe.quantile(.1).item():.2f} | "
    f"{VY[:, s][:, ok].square().mean().sqrt().item():.2f} | "
    f"{WZ[:, s][:, ok].square().mean().sqrt().item() * d:5.1f} | "
    f"{wd.mean().item():5.1f} / {wd.max().item():5.1f} | "
    f"{tq.mean().item():4.1f} / {tq.flatten().quantile(.99).item():4.1f} | "
    f"{QD[:, s][:, ok].square().mean().sqrt().item():.2f} | "
    f"{PIT[:, s][:, ok].mean().item() * d:5.1f} | {int((~ok).sum())}"
  )
