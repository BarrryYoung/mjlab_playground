"""直行诊断（步态评测的数据源）：站 3 s -> 纯 vx 直行 20 s -> 停 5 s，记录到 npz，gscore.py / burst.py 读它。

网格：mu x vx x REP。记录和实机同口径（腿序 FR FL RR RL）：
  tau  髋力矩，往里为正（N·m）
  q    髋角（相对默认），往里为正（rad）
  qd   髋目标角，往里为正（rad）
  fy   地面对轮子的横向力（机身航向系），朝外为正（N）
  fz   竖直力（N）

usage: uv run --no-sync python tools/gait_eval/diag.py <run_dir|ckpt> <out.npz> [--task T] [--mu 0.3,0.6,1.0]
       [--vx 0.5,1.0,1.5] [--rep 16] [--mod NAME]
"""

import contextlib
import io
import os
import sys
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_playground  # noqa: F401
from mjlab_playground.reward_lab import _resolve_path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mods  # noqa: E402

args = sys.argv[1:]


def opt(name, default, conv=str):
  if name in args:
    i = args.index(name)
    v = args[i + 1]
    del args[i : i + 2]
    return conv(v)
  return default


task_arg = opt("--task", None)
MUS = opt("--mu", [0.3, 0.6, 1.0], lambda s: [float(x) for x in s.split(",")])
VXS = opt("--vx", [0.5, 1.0, 1.5], lambda s: [float(x) for x in s.split(",")])
REP = opt("--rep", 16, int)
MOD = opt("--mod", "", str)
T_STAND0, T_RUN, T_STAND1 = 3.0, 20.0, 5.0
if task_arg and args[0].endswith(".pt"):  # 指定任务直接用（跨实验目录评测，如 ToeR run 用无 toe 的基础任务）
  task, ckpt = task_arg, os.path.abspath(args[0])
else:
  task, ckpt = _resolve_path(args[0], task_arg)
out_path = args[1]

grid = [(m, v) for m in MUS for v in VXS]
N = len(grid) * REP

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
mod_step = mods.apply(MOD, cfg) if MOD else None
for kv in filter(None, os.environ.get("CLOCK_PARAMS", "").split(",")):  # e.g. CLOCK_PARAMS=lead=0.15,thr_deg=1.0
  k, v = kv.split("=")
  for g in ("actor", "critic"):
    cfg.observations[g].terms["gait_clock"].params[k] = float(v)

agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

u = env.unwrapped
dev, dt = u.device, u.step_dt
robot = u.scene["robot"]
jn = list(robot.joint_names)
LEGS = ("FR", "FL", "RR", "RL")
hip = [jn.index(f"{lg}_hip_joint") for lg in LEGS]
side_in = torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev)  # +q 脚往 +y：右腿往里，左腿往外
default_q = robot.data.default_joint_pos[:, hip].clone()
WB = [robot.find_bodies(f"{lg}_wheel_link")[0][0] for lg in LEGS]
JL = [jn.index(f"{lg}_{k}_joint") for lg in LEGS for k in ("hip","thigh","calf","wheel")]

sensor = u.scene["feet_ground_contact"]
snames = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
sidx = [snames.index(lg) for lg in LEGS]

import mujoco  # noqa: E402

m = u.sim.mj_model
wheel_g = [
  i for i in range(m.ngeom)
  if "wheel_collision" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
]
assert len(wheel_g) == 4, wheel_g
mu_env = torch.tensor([g[0] for g in grid], device=dev).repeat_interleave(REP)
vx_env = torch.tensor([g[1] for g in grid], device=dev).repeat_interleave(REP)
gf = u.sim.model.geom_friction


def set_mu():
  if gf.dim() == 3:
    for g in wheel_g:
      gf[:, g, 0] = mu_env
  else:
    raise RuntimeError(f"geom_friction not per-env: {tuple(gf.shape)}")


cmd = u.command_manager.get_term("twist")
import os as _os
HEADK = float(_os.environ.get('HEADK', '0'))


def set_cmd(v):
  cmd.vel_command_b[:] = 0.0
  cmd.vel_command_b[:, 0] = v
  for a in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, a):
      getattr(cmd, a)[:] = False


mjm = u.sim.mj_model
WAX = torch.tensor(mjm.jnt_axis[mjm.jnt_bodyid.tolist().index(robot.indexing.body_ids[WB[0]].item()) if False else 0], device=dev, dtype=torch.float32)
_wj = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, n) for n in [x for x in [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(mjm.njnt)] if x and x.endswith("FR_wheel_joint")]]
WAX = torch.tensor(mjm.jnt_axis[_wj[0]], device=dev, dtype=torch.float32)
print("wheel axis local", WAX)
obs, _ = env.reset()
set_mu()
set_cmd(0.0)
obs = env.get_observations()
fell = torch.zeros(N, dtype=torch.bool, device=dev)
keys = ("toe", "wv", "cmd", "vx", "tau", "q", "qd", "fy", "fz", "found", "jall", "jtau", "vy", "wz", "pz", "wh", "rp")
rec = {k: [] for k in keys}
ts = []
T = int((T_STAND0 + T_RUN + T_STAND1) / dt)
for k in range(T):
  t = k * dt
  v = vx_env if T_STAND0 <= t < T_STAND0 + T_RUN else torch.zeros_like(vx_env)
  set_cmd(v)
  if HEADK > 0:
    w_, x_, y_, z_ = robot.data.root_link_quat_w.unbind(-1)
    yaw_now = torch.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))
    if k == int(T_STAND0 / dt):
      yaw_ref = yaw_now.clone()
    if T_STAND0 <= t < T_STAND0 + T_RUN:
      e = torch.atan2(torch.sin(yaw_ref - yaw_now), torch.cos(yaw_ref - yaw_now))
      cmd.vel_command_b[:, 2] = (HEADK * e).clamp(-0.5, 0.5)
  if mod_step is not None:
    mod_step(u, t, v)
  with torch.no_grad():
    obs, _, dones, _ = env.step(policy(obs))
  fell |= dones.bool()
  w, x, y, z = robot.data.root_link_quat_w.unbind(-1)
  yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  f = sensor.data.force[:, sidx, :]  # (N,4,3) global (netforce)
  lat = -torch.sin(yaw)[:, None] * f[..., 0] + torch.cos(yaw)[:, None] * f[..., 1]
  ts.append(t)
  rec["cmd"].append(v.clone())
  rec["vx"].append(robot.data.root_link_lin_vel_b[:, 0].clone())
  rec["tau"].append(robot.data.qfrc_actuator[:, hip] * side_in)
  rec["q"].append((robot.data.joint_pos[:, hip] - default_q) * side_in)
  rec["qd"].append((robot.data.joint_pos_target[:, hip] - default_q) * side_in)
  rec["fy"].append(lat * side_in)  # sensor 是轮对地：取反后朝外为正
  rec["fz"].append(-f[..., 2])
  rec["found"].append(sensor.data.found[:, sidx].float())
  rec["jall"].append((robot.data.joint_pos - robot.data.default_joint_pos)[:, JL].clone() if "wheel" not in "" else None)
  # 轮轴(世界系)相对机身航向的 toe：轮子前进方向 = z_world x axis
  qw = robot.data.body_link_quat_w[:, WB]  # N,4,4 wxyz
  from mjlab.utils.lab_api.math import quat_apply
  ax = quat_apply(qw.reshape(-1, 4), WAX.expand(N * 4, 3).contiguous()).reshape(N, 4, 3)
  fwd = torch.stack([ax[..., 1], -ax[..., 0]], -1)  # (ay, -ax) = 轴绕 z 转 -90°
  hd = torch.atan2(fwd[..., 1], fwd[..., 0])
  dpsi = torch.atan2(torch.sin(hd - yaw[:, None]), torch.cos(hd - yaw[:, None]))
  dpsi = torch.where(dpsi.abs() > 1.57, dpsi - torch.sign(dpsi) * 3.14159265, dpsi)
  rec["toe"].append(dpsi * torch.tensor([-1.0, 1.0, -1.0, 1.0], device=dev))  # 外八为正
  rec["wv"].append(robot.data.joint_vel[:, [jn.index(f"{lg}_wheel_joint") for lg in LEGS]].clone())
  rec["jtau"].append(robot.data.qfrc_actuator[:, JL].clone())
  rec["vy"].append(robot.data.root_link_lin_vel_b[:, 1].clone())
  rec["wz"].append(robot.data.root_link_ang_vel_b[:, 2].clone())
  rec["pz"].append(robot.data.root_link_pos_w[:, 2].clone())
  rec["wh"].append(robot.data.body_link_pos_w[:, WB, 2].clone())  # 轮心高度（世界 z）
  roll_ = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
  pitch_ = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
  rec["rp"].append(torch.stack([roll_, pitch_], -1))

out = {"t": np.array(ts)}
for k in keys:
  out[k] = torch.stack(rec[k]).float().cpu().numpy()
out.update(
  mu=mu_env.cpu().numpy(), vxc=vx_env.cpu().numpy(), fell=fell.cpu().numpy(),
  task=np.array(task), ckpt=np.array(str(ckpt)), mod=np.array(MOD),
)
np.savez_compressed(out_path, **out)
