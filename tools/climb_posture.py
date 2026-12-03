"""Posture metrics while climbing (the "ugly climb" baseline).

Same setup as climb_eval.py (every env on the climbing column, E per row, fixed
vx / heading), but records, per step until the robot reaches the top:

  roll / pitch       |deg| of the base
  hip_out            hip abduction, + = outward (FL/RL: +q, FR/RR: -q), rad
  asym_front/rear    |thigh_L - thigh_R| + |calf_L - calf_R| of the front / rear
                     pair (rad): 0 = the pair moves together
  wz_front/rear      |z_wheel_L - z_wheel_R| of the front / rear pair (m)
  g_y^2              squared lateral gravity component (the roll term's input)

Only steps inside the ledge zone count: base centre within ZONE (-0.40, +0.45 m)
of a riser, i.e. Chebyshev distance from the tile centre in [1.6, 2.45] or
[2.6, 3.45] (risers at 2.0 and 3.0 m), and before the top / a fall.
  tau%               |torque| / effort limit, per group (hip, thigh, calf)
  arate              ||a_t - a_{t-1}||^2 of the leg actions

Reported per height band: mean / p95 (and max for tau%), plus top% and fall%.

usage: python tools/climb_posture.py <task> <run_glob>@<iter> [...]
env:   VX (0.5) T (15) E (16) YAW_DEG (5) ANGLE_DEG (0) BANDS ("0,0.2,0.35,0.5,0.66")
"""

import contextlib
import io
import math
import os
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gait_bench as gb  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers import TerminationTermCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab_playground.velocity import mdp  # noqa: E402

D = "cuda:0"
gb.DEVICE = D
VX = float(os.environ.get("VX", "0.5"))
T = float(os.environ.get("T", "15"))
E = int(os.environ.get("E", "16"))
YAW = math.radians(float(os.environ.get("YAW_DEG", "5")))
ANGLE = math.radians(float(os.environ.get("ANGLE_DEG", "0")))
BANDS = [float(x) for x in os.environ.get("BANDS", "0,0.2,0.35,0.5,0.66").split(",")]
CLIMB = "high_platform"
LOGDIR = {
  "Blind": "playground_go2w_climb_blind_velocity",
}

task = sys.argv[1]
cfg = load_env_cfg(task, play=True)
rows = cfg.scene.terrain.terrain_generator.num_rows
cfg.scene.num_envs = rows * E
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D)
N = env.num_envs
terrain = env.scene.terrain
robot = env.scene["robot"]
col = list(cfg.scene.terrain.terrain_generator.sub_terrains).index(CLIMB)
row_of = torch.arange(N, device=D) // E
term = env.command_manager.get_term("twist")


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = VX
  self.vel_command_b[ids, 1:] = 0.0
  self.heading_target[ids] = ANGLE
  self.is_heading_env[ids] = True
  self.is_standing_env[ids] = False
  self.is_world_env[ids] = False
  self.is_forward_env[ids] = False
  if hasattr(self, "_climb"):
    self._climb[ids] = True
    self._axis_pending[ids] = False


term._resample_command = types.MethodType(_fixed, term)

jn = list(robot.joint_names)
J = {n: jn.index(n) for n in jn}
an = list(robot.actuator_names) if hasattr(robot, "actuator_names") else jn


def jid(name):
  return J[name]


HIP = {leg: jid(f"{leg}_hip_joint") for leg in ("FL", "FR", "RL", "RR")}
WB = {leg: robot.body_names.index(f"{leg}_wheel_link") for leg in ("FL", "FR", "RL", "RR")}
ZONE = (0.40, 0.45)
RISERS = (2.0, 3.0)
TH = {leg: jid(f"{leg}_thigh_joint") for leg in ("FL", "FR", "RL", "RR")}
CA = {leg: jid(f"{leg}_calf_joint") for leg in ("FL", "FR", "RL", "RR")}
LIM = {"hip": 23.5, "thigh": 23.5, "calf": 35.55}


def joint_torque():
  # Actuator force mapped to joints via names (actuators share joint names).
  f = robot.data.actuator_force
  names = list(robot.actuator_names)
  out = {}
  for g in ("hip", "thigh", "calf"):
    ids = [i for i, n in enumerate(names) if f"_{g}_" in n]
    out[g] = f[:, ids].abs() / LIM[g]
  return out


def place():
  env.reset()
  terrain.terrain_types[:] = col
  terrain.terrain_levels[:] = row_of
  terrain.env_origins[:] = terrain.terrain_origins[row_of, col]
  st = robot.data.default_root_state.clone()
  st[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, 0.42], device=D)
  yaw = ANGLE + (torch.rand(N, device=D) * 2 - 1) * YAW
  z = torch.zeros_like(yaw)
  st[:, 3:7] = torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], 1)
  st[:, 7:] = 0.0
  robot.write_root_state_to_sim(st)
  robot.write_joint_state_to_sim(
    robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
  )
  term._resample_command(torch.arange(N, device=D))
  obs, *_ = env.step(torch.zeros(N, env.action_manager.total_action_dim, device=D))
  return obs


def run(policy):
  obs = place()
  o = terrain.env_origins.clone()
  h = -o[:, 2] / 2
  steps = int(T / env.step_dt)
  top = torch.zeros(N, dtype=torch.bool, device=D)
  fell = torch.zeros_like(top)
  rec = {k: [] for k in ("roll", "pitch", "gy2", "hip_out", "hip_pen", "asym_f", "asym_r", "wz_f", "wz_r", "wz_pen", "hip", "thigh", "calf", "arate")}
  masks = []
  prev = None
  with torch.no_grad():
    for _ in range(steps):
      a = policy(obs["actor"])
      obs, *_ = env.step(a)
      p = robot.data.root_link_pos_w
      d = torch.maximum((p[:, 0] - o[:, 0]).abs(), (p[:, 1] - o[:, 1]).abs())
      zz = p[:, 2] - o[:, 2]
      g = robot.data.projected_gravity_b
      tilt = torch.acos((-g[:, 2]).clamp(-1, 1))
      fell |= (tilt > math.radians(80)) & ~top
      top |= (d > 3.15) & (zz > 2 * h + 0.15) & ~fell
      inzone = torch.zeros_like(top)
      for r in RISERS:
        inzone |= (d >= r - ZONE[0]) & (d <= r + ZONE[1])
      active = ~top & ~fell & inzone
      q = robot.data.joint_pos
      roll = torch.atan2(g[:, 1], -g[:, 2]).abs()
      pitch = torch.atan2(-g[:, 0], -g[:, 2]).abs()
      hip_out = torch.stack(
        [q[:, HIP["FL"]], -q[:, HIP["FR"]], q[:, HIP["RL"]], -q[:, HIP["RR"]]], 1
      )
      asym_f = (q[:, TH["FL"]] - q[:, TH["FR"]]).abs() + (q[:, CA["FL"]] - q[:, CA["FR"]]).abs()
      asym_r = (q[:, TH["RL"]] - q[:, TH["RR"]]).abs() + (q[:, CA["RL"]] - q[:, CA["RR"]]).abs()
      tq = joint_torque()
      bz = robot.data.body_link_pos_w[:, :, 2]
      wz_f = (bz[:, WB["FL"]] - bz[:, WB["FR"]]).abs()
      wz_r = (bz[:, WB["RL"]] - bz[:, WB["RR"]]).abs()
      hip_pen = (hip_out.clamp(min=0) ** 2 + (-(hip_out + 0.15)).clamp(min=0) ** 2).sum(1)
      legs_a = a[:, :12]
      ar = torch.zeros(N, device=D) if prev is None else ((legs_a - prev) ** 2).sum(1)
      prev = legs_a.clone()
      rec["roll"].append(torch.rad2deg(roll))
      rec["pitch"].append(torch.rad2deg(pitch))
      rec["gy2"].append(g[:, 1] ** 2)
      rec["hip_out"].append(hip_out.max(1).values)
      rec["hip_pen"].append(hip_pen)
      rec["wz_f"].append(wz_f)
      rec["wz_r"].append(wz_r)
      rec["wz_pen"].append(wz_f**2 + wz_r**2)
      rec["asym_f"].append(asym_f)
      rec["asym_r"].append(asym_r)
      for k in ("hip", "thigh", "calf"):
        rec[k].append(tq[k].max(1).values)
      rec["arate"].append(ar)
      masks.append(active)
  M = torch.stack(masks)  # [T, N]
  R = {k: torch.stack(v) for k, v in rec.items()}
  return h, top, fell, M, R


base = Path("logs/rsl_rl") / LOGDIR["Blind"]
for spec in sys.argv[2:]:
  gl, it = spec.split("@")
  ck = sorted(base.glob(gl))[-1] / f"model_{it}.pt"
  h, top, fell, M, R = run(gb._load_policy(ck))
  print(f"\n{ck.parent.name} @ {it}  VX {VX} angle {math.degrees(ANGLE):.0f}  (stats over steps before top / fall)")
  print("  band(m)    top% fall% steps | roll mean/p95 | hip_out p95/max | wz_front mean/p95 | wz_rear mean/p95 | asymF p95 asymR p95 | tau% p95 h/t/c | INPUTS mean/p95: gy2 | hip_pen | wz_pen")
  for lo, hi in zip(BANDS[:-1], BANDS[1:]):
    s = (h >= lo) & (h < hi)
    if not s.any():
      continue
    m = M[:, s]

    def v(k):
      return R[k][:, s][m]

    def mp(k, f=1.0, fmt="{:.2f}"):
      x = v(k) * f
      return fmt.format(x.mean().item()) + "/" + fmt.format(torch.quantile(x, 0.95).item())

    hp = v("hip_out")
    tqs = "/".join(f"{100 * torch.quantile(v(k), 0.95).item():.0f}" for k in ("hip", "thigh", "calf"))
    print(
      f"  {lo:.2f}-{hi:.2f}  {100 * top[s].float().mean():4.0f} {100 * fell[s].float().mean():4.0f} {int(m.sum()):6d} |"
      f" {mp('roll', fmt='{:.1f}')} | {torch.quantile(hp, 0.95).item():.2f}/{hp.max().item():.2f} |"
      f" {mp('wz_f', fmt='{:.3f}')} | {mp('wz_r', fmt='{:.3f}')} |"
      f" {torch.quantile(v('asym_f'), 0.95).item():.2f} {torch.quantile(v('asym_r'), 0.95).item():.2f} | {tqs} |"
      f" {mp('gy2', fmt='{:.4f}')} | {mp('hip_pen', fmt='{:.4f}')} | {mp('wz_pen', fmt='{:.4f}')}"
    )
  allm = M
  def q(k):
    x = R[k][allm]
    return f"{x.mean().item():.4f}/{torch.quantile(x, 0.95).item():.4f}"
  print(f"  ALL zone steps {int(allm.sum())}: gy2 {q('gy2')}  hip_pen {q('hip_pen')}  wz_pen {q('wz_pen')}")
