"""抬腿时大腿 / 小腿各转多少（11-30）：回答「为什么后来变成抬大腿」。

平地，三组固定指令各 32 个环境：直行 vx 0.5、横移 vy 0.3、转向 wz 1.0。热身 2 s，统计 10 s。
每次抬腿（轮子离地 >= 2 帧）记录：离地时长、轮心最高抬起（相对离地那一刻）、大腿和小腿关节
相对离地那一刻的最大偏移（带符号，取绝对值最大的那一刻）。

usage: uv run python -I scripts/eval_swing_joints.py <run_dir | model_xxx.pt> [--task T]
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
if "--task" in args:
  i = args.index("--task"); task_arg = args[i + 1]; del args[i:i + 2]
task, ckpt = _resolve_path(args[0], task_arg)
G, NG = 32, 3
N = G * NG
WARM, REC = 2.0, 10.0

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
cs = u.scene["feet_ground_contact"]
order = [s.primary_name.split("_")[0] for s in cs._slots if s.field_name == "found"]
bids = robot.find_bodies([f"{l}_wheel_link" for l in order], preserve_order=True)[0]
thj = robot.find_joints([f"{l}_thigh_joint" for l in order], preserve_order=True)[0]
caj = robot.find_joints([f"{l}_calf_joint" for l in order], preserve_order=True)[0]
cmd = u.command_manager.get_term("twist")
target = torch.zeros(N, 3, device=dev)
target[0:G, 0] = 0.5
target[G:2 * G, 1] = 0.3
target[2 * G:, 2] = 1.0


def set_cmd():
  cmd.vel_command_b[:] = target
  # rough 的 TerrainAwareBucketVelocityCommand 在「直行地形」上每步把 wz 清零；换成平地后
  # 所有 env 都会被当成直行地形，不关掉的话转向指令喂不进去。
  for a in ("is_heading_env", "is_standing_env", "straight"):
    if hasattr(cmd, a):
      getattr(cmd, a)[:] = False


obs, _ = env.reset()
set_cmd()
obs = env.get_observations()
inair = torch.zeros(N, 4, dtype=torch.bool, device=dev)
air = torch.zeros(N, 4, device=dev)
q0t = torch.zeros(N, 4, device=dev); q0c = torch.zeros(N, 4, device=dev); z0 = torch.zeros(N, 4, device=dev)
pkt = torch.zeros(N, 4, device=dev); pkc = torch.zeros(N, 4, device=dev); pkz = torch.zeros(N, 4, device=dev)
ev = []  # (group, leg, air, dz, dthigh, dcalf)
falls = 0
verr = []
steps_rec = 0
for k in range(int((WARM + REC) / dt)):
  set_cmd()
  with torch.no_grad():
    obs, _, dones, _ = env.step(policy(obs))
  rec = k * dt >= WARM
  falls += int(dones.sum()) if rec else 0
  down = cs.data.found > 0
  qt = robot.data.joint_pos[:, thj]; qc = robot.data.joint_pos[:, caj]
  z = robot.data.body_link_pos_w[:, bids, 2]
  lift = inair.logical_not() & ~down
  q0t = torch.where(lift, qt, q0t); q0c = torch.where(lift, qc, q0c); z0 = torch.where(lift, z, z0)
  for buf in (pkt, pkc, pkz, air):
    buf[lift] = 0.0
  inair = ~down
  dtq, dcq = qt - q0t, qc - q0c
  pkt = torch.where(inair & (dtq.abs() > pkt.abs()), dtq, pkt)
  pkc = torch.where(inair & (dcq.abs() > pkc.abs()), dcq, pkc)
  pkz = torch.where(inair, torch.maximum(pkz, z - z0), pkz)
  air = torch.where(inair, air + dt, air)
  land = (air > 0) & down
  if rec:
    steps_rec += 1
    lin = robot.data.root_link_lin_vel_b[:, :2]; yaw = robot.data.root_link_ang_vel_b[:, 2]
    verr.append(torch.cat([lin, yaw[:, None]], 1) - target)
    m = land & (air >= 2 * dt - 1e-6)
    if m.any():
      e, l = m.nonzero(as_tuple=True)
      ev.append(torch.stack([(e // G).float(), l.float(), air[e, l], pkz[e, l], pkt[e, l], pkc[e, l]], 1))
  air = torch.where(down, torch.zeros_like(air), air)

E = torch.cat(ev) if ev else torch.zeros(0, 6, device=dev)
V = torch.stack(verr)  # (T, N, 3)
d = 180 / math.pi
print(f"{task}\n{ckpt}\n摔 {falls}")
for g, name in enumerate(("直行 vx0.5", "横移 vy0.3", "转向 wz1.0")):
  x = E[E[:, 0] == g]
  err = V[:, g * G:(g + 1) * G].abs().mean().item()
  rate = len(x) / (G * 4 * REC)
  if len(x) == 0:
    print(f"{name}: 抬腿 0 次 | 速度误差 {err:.2f}"); continue
  med = x.median(0).values
  at, ac = x[:, 4].abs() * d, x[:, 5].abs() * d
  print(f"{name}: 每腿 {rate:.2f} 次/s | 离地 {med[2]:.2f}s | 抬高 中位 {med[3]*100:.1f}cm p90 {x[:,3].quantile(.9)*100:.1f} | "
        f"大腿 |Δ| 中位 {at.median():.1f}° | 小腿 |Δ| 中位 {ac.median():.1f}° | 小腿/大腿 {(ac.median()/at.median().clamp(min=1e-3)):.2f} | "
        f"大腿Δ符号+ {(x[:,4]>0).float().mean()*100:.0f}% 小腿Δ符号+ {(x[:,5]>0).float().mean()*100:.0f}% | 速度误差 {err:.2f}")
