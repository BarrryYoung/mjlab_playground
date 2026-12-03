"""零指令站立时抖不抖（11-30）：viser 里看 hipzone0 mesh 零指令有点抖，量化对比。

平地、去掉 push / 拉力 / 打滑，指令恒为 0。64 个环境，热身 3 s，统计 10 s。
输出（都是环境平均）：
  腿关节速度 RMS（rad/s）、腿动作变化 |Δa| 均值（每步）、轮关节速度 RMS（rad/s）、
  机身横滚/俯仰角速度 RMS（deg/s）、偏航角速度 RMS、机身水平漂移速度 RMS（cm/s）、
  机身高度标准差（mm）、腿关节位置的主频（Hz，去均值后 FFT 取峰）和 >3 Hz 的能量占比。

usage: uv run python -I scripts/eval_zero_cmd_jitter.py <run_dir | model_xxx.pt> [--task T]
  --task 可以把策略放进另一个环境（比如 mesh 策略放进圆柱轮环境）。
  --terrain 保留 play 的地形（默认换成平地）。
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
keep_terrain = "--terrain" in args
if keep_terrain:
  args.remove("--terrain")
if "--task" in args:
  i = args.index("--task"); task_arg = args[i + 1]; del args[i:i + 2]
task, ckpt = _resolve_path(args[0], task_arg)
N = 64
WARM, REC = 3.0, 10.0

cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = N
cfg.episode_length_s = 1e4
for k in list(cfg.events):
  if k in ("push_robot", "lateral_wheel_pull", "wheel_slip"):
    cfg.events.pop(k)
if not keep_terrain and getattr(cfg.scene, "terrain", None) is not None:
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


def set_cmd():
  cmd.vel_command_b[:] = 0.0
  for a in ("is_heading_env", "straight"):
    if hasattr(cmd, a):
      getattr(cmd, a)[:] = False
  if hasattr(cmd, "is_standing_env"):
    cmd.is_standing_env[:] = True


obs, _ = env.reset()
set_cmd()
obs = env.get_observations()
a_prev = None
falls = 0
Q, QD, WD, DA, ANG, LIN, Z = [], [], [], [], [], [], []
for k in range(int((WARM + REC) / dt)):
  set_cmd()
  with torch.no_grad():
    a = policy(obs)
    obs, _, dones, _ = env.step(a)
  if k * dt < WARM:
    a_prev = a.clone(); continue
  falls += int(dones.sum())
  Q.append(robot.data.joint_pos[:, leg].clone())
  QD.append(robot.data.joint_vel[:, leg].clone())
  WD.append(robot.data.joint_vel[:, whl].clone())
  am = [j for j in range(a.shape[1]) if j < len(names) and j in leg] if a.shape[1] == len(names) else list(range(a.shape[1]))
  DA.append((a - a_prev)[:, am].abs().mean(1))
  a_prev = a.clone()
  ANG.append(robot.data.root_link_ang_vel_b.clone())
  LIN.append(robot.data.root_link_lin_vel_b[:, :2].clone())
  Z.append(robot.data.root_link_pos_w[:, 2].clone())

Q, QD, WD = torch.stack(Q), torch.stack(QD), torch.stack(WD)  # (T, N, J)
DA, ANG, LIN, Z = torch.stack(DA), torch.stack(ANG), torch.stack(LIN), torch.stack(Z)
rms = lambda x: x.square().mean().sqrt().item()  # noqa: E731
d = 180 / math.pi
x = Q - Q.mean(0, keepdim=True)
P = torch.fft.rfft(x, dim=0).abs().square().sum((1, 2))  # (F,)
f = torch.fft.rfftfreq(x.shape[0], dt).to(dev)
P[0] = 0
peak = f[P.argmax()].item()
hi = (P[f > 3.0].sum() / P.sum().clamp(min=1e-12)).item()
qv = QD.square().mean((0, 2)).sqrt()  # 每个环境的腿关节速度 RMS
da = DA.mean(0)
pc = lambda v: f"均{v.mean().item():.3f} p90 {v.quantile(.9).item():.3f} 最大 {v.max().item():.3f}"  # noqa: E731
print(f"{task}\n{ckpt}{'  [play 地形]' if keep_terrain else ''}")
print(f"每环境 腿关节速度RMS {pc(qv)} | 腿|Δa|/步 {pc(da)}")
print(f"摔 {falls} | 腿关节速度RMS {rms(QD):.3f} rad/s | 腿 |Δa|/步 {DA.mean().item():.4f} | 轮速RMS {rms(WD):.3f} rad/s | "
      f"横滚/俯仰角速度RMS {rms(ANG[..., :2]) * d:.2f} °/s | 偏航 {rms(ANG[..., 2]) * d:.2f} °/s | "
      f"水平漂移RMS {rms(LIN) * 100:.2f} cm/s | 高度std {Z.std(0).mean().item() * 1000:.2f} mm | "
      f"主频 {peak:.2f} Hz | >3Hz能量 {hi * 100:.0f}%")
