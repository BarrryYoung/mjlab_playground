"""踩滑地（wheel_pair_slip，先滑后锁）外劈量测试（11-30）。

纯 vx 指令（0.5 / 1.0 m/s 各一半），跑 SECONDS 秒，每次事件记录被选中那对轮子的外劈量：
轮心在机身航向坐标系里的横向位置（朝外为正）减去事件开始时的值，两个轮子取平均。
记录三个时刻：滑完（摩擦降到底）、锁完（摩擦恢复原值）、恢复后 1 s。

usage: uv run python -I scripts/eval_wheel_slip.py <task> <model_xxx.pt> [ramp_s slip_s]
"""

import contextlib
import io
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

import mjlab_playground  # noqa: F401

task, ckpt = sys.argv[1:3]
N, SECONDS = 256, 40.0
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = N
cfg.episode_length_s = 1e4
cfg.events.pop("push_robot", None)
ws = cfg.events["wheel_slip"].params
if len(sys.argv) > 3:
  ws["ramp_s"] = float(sys.argv[3])
  ws["slip_s"] = (float(sys.argv[4]),) * 2
print(f"ramp_s={ws['ramp_s']} slip_s={ws['slip_s']} slip_mu={ws['slip_mu']} "
      f"lock_mu={ws['lock_mu']} lock_s={ws['lock_s']}")
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

u = env.unwrapped
dev, dt = u.device, u.step_dt
robot = u.scene["robot"]
cs = u.scene["feet_ground_contact"]
order = [s.primary_name.split("_")[0] for s in cs._slots if s.field_name == "found"]
sids = robot.find_sites([f"{l}_wheel" for l in order], preserve_order=True)[0]
side = torch.tensor([1.0 if l[1] == "L" else -1.0 for l in order], device=dev)
term = [c.func for c in u.event_manager._mode_class_term_cfgs["step"]
        if type(c.func).__name__ == "wheel_pair_slip"][0]

obs, _ = env.reset()
cmd = u.command_manager.get_term("twist")
vx = torch.where(torch.arange(N, device=dev) % 2 == 0, 0.5, 1.0)


def set_cmd():
  cmd.vel_command_b[:] = 0.0
  cmd.vel_command_b[:, 0] = vx
  for a in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, a):
      getattr(cmd, a)[:] = False


def lateral():  # (N, 4) outward lateral wheel position in the heading frame
  rel = robot.data.site_pos_w[:, sids] - robot.data.root_link_pos_w[:, None]
  q = yaw_quat(robot.data.root_link_quat_w)[:, None].expand(-1, len(sids), -1)
  return quat_apply_inverse(q, rel)[..., 1] * side


rows = torch.arange(N, device=dev)
set_cmd()
obs = env.get_observations()
prev = term.active.clone()
phase = torch.zeros(N, dtype=torch.long, device=dev)
base = torch.zeros(N, device=dev)
timer = torch.zeros(N, device=dev)
rec = {"slip": [], "lock": [], "after": []}
pairs = {"slip": [], "lock": [], "after": []}
falls = 0
for _ in range(int(SECONDS / dt)):
  set_cmd()
  with torch.no_grad():
    obs, _, dones, _ = env.step(policy(obs))
  lat = lateral()[rows[:, None], term.pair_w[term.pair]].mean(1)
  d = dones.bool()
  falls += int(d.sum())
  phase[d] = 0
  start = term.active & ~prev
  base = torch.where(start, lat, base)
  phase[start] = 1
  locked = (phase == 1) & term.active & (term.t + dt > term.dur + 1e-6)
  ended = (phase == 2) & ~term.active & prev
  after = (phase == 3) & (timer - dt <= 0)
  for name, m in (("slip", locked), ("lock", ended), ("after", after)):
    if m.any():
      rec[name].append((lat - base)[m])
      pairs[name].append(term.pair[m])
  phase[locked] = 2
  phase[ended] = 3
  timer = torch.where(ended, torch.full_like(timer, 1.0), timer - dt)
  phase[after] = 0
  prev = term.active.clone()

print(f"envs {N} x {SECONDS:.0f}s, falls {falls}")
for name, label in (("slip", "滑完"), ("lock", "锁完"), ("after", "恢复后 1 s")):
  if not rec[name]:
    print(label, "无"); continue
  x = torch.cat(rec[name]) * 100
  p = torch.cat(pairs[name])
  s = f"{label:8s} n={len(x):4d} | 中位 {x.median():.1f} cm  p90 {x.quantile(0.9):.1f} cm"
  for k, nm in ((0, "前"), (1, "后")):
    xs = x[p == k]
    if len(xs):
      s += f" | {nm}对 中位 {xs.median():.1f} p90 {xs.quantile(0.9):.1f}"
  print(s)
