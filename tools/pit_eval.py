"""Climb order + posture on the pit (Playground-Velocity-Pit-Unitree-Go2W, 11-27).

Every env on the pit column, E per row (rows = heights 25 ... 70 cm), at the
pit centre facing +x (+- YAW_DEG), command vx = VX, vy = wz = 0, deterministic
policy, no pushes, no noise, no terminations but the time-out.

The pit: floor at the env origin (z = -2h), rise 1 at x = +2.0 m up to -h,
rise 2 at x = +3.0 m up to 0. A wheel is "up" on rise k the first step its
centre is past the riser (x > x_k) and above the tread (z > top_k + R - 3 cm).

Per rise, per env that got all four wheels up:
  order%   both front wheels up before either rear wheel (the wanted climb)
  dtF/dtR  |t_FL - t_FR|, |t_RL - t_RR| (s): each pair together
  lfF/lfR  the same for the lift-off: the first step a wheel is 5 cm above the
           tread it climbs from while still short of the riser (s, median)
  gap      first rear up - last front up (s)
Posture, over the steps with the base within -0.40 / +0.45 m of a riser, before
the top or a fall:
  roll / pitch     |deg|, p95 / max
  hip              max |hip - default| over the 4 hips (deg), p95
  thA / caA        |L - R| of the thigh / calf angle, front and rear pair (deg), p95
  trunk%           steps with the trunk on the terrain
top% = all four wheels on the top (rise 2); fall% = tilt > 80 deg.

usage: python tools/pit_eval.py <task> <ckpt.pt> [...]
env:   VX (0.5) T (15) E (16) YAW_DEG (5) NO_REW (unset; 1: drop the reward terms)
       YAW_FIXED (unset; 1: yaw exactly +-YAW_DEG instead of U(-YAW_DEG, YAW_DEG))
       YAW_SIGN (unset; +1 / -1 with YAW_FIXED: that sign only, + = to the left)
       YAW_LOG (unset; 1: one more line per row: |heading off the riser normal| (deg,
         median over the envs) at spawn+1 s, when the first wheel is up on rise 1
         and on rise 2, and the median time from the first wheel touching rise 1's
         riser (x > riser - R - 2 cm) to that wheel being up (11-27, v16+)
       ZONE_FRONT (unset; e.g. 0.8: the climb bit, and everything else gated on the
         ledge zone, turns on this far (m) before a riser instead of 0.40 -- an
         operator pressing the climb button early; ledge_scan is widened to 2 m;
         v23+ with the zone_front event: that event fixed to it, default 0.40)
       ZONE_CHECK (unset; 1, v23+: count steps where the actor's bit (ledge_zone_far)
         and the rewards' zone (ledge_zone) differ, and print how far from rise 1
         the base is when the bit turns on)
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

import mjlab_playground  # noqa: E402, F401
from mjlab_playground.velocity import mdp  # noqa: E402

D = "cuda:0"
gb.DEVICE = D
VX = float(os.environ.get("VX", "0.5"))
T = float(os.environ.get("T", "15"))
E = int(os.environ.get("E", "16"))
YAW = math.radians(float(os.environ.get("YAW_DEG", "5")))
YAW_FIXED = bool(os.environ.get("YAW_FIXED"))
YAW_SIGN = os.environ.get("YAW_SIGN")
YAW_LOG = bool(os.environ.get("YAW_LOG"))
COL = "high_platform"
R_WHEEL = 0.086
RISERS = (2.0, 3.0)
ZONE = (0.40, 0.45)
LEGS = ("FL", "FR", "RL", "RR")

task = sys.argv[1]
cfg = load_env_cfg(task, play=True)
rows = cfg.scene.terrain.terrain_generator.num_rows
cfg.scene.num_envs = rows * E
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
if os.environ.get("NO_REW"):
  # Rewards are not used here; with no tilt termination a flipped robot can make
  # a terrain-normal fit inside a reward term fail (eigh, 11-27 pit-v11b).
  cfg.rewards = {}
  cfg.observations.pop("critic", None)  # dgv2_state reads a reward term
ZONE_FRONT = os.environ.get("ZONE_FRONT")
if "zone_front" in cfg.events:
  # pit v23+: the bit's lead is a reset event (narrowbar_mdp.sample_zone_front);
  # fixed here, 0.40 m (the old bit) unless ZONE_FRONT.
  f = float(ZONE_FRONT or 0.40)
  cfg.events["zone_front"].params.update(lo=f, hi=f, p_base=1.0)
elif ZONE_FRONT:
  import dataclasses

  from mjlab_playground.velocity.config.go2w_ledge import ledge_mdp

  d = list(ledge_mdp.ledge_zone.__defaults__)  # sensor, terrains, front, back, min_jump
  assert d[2] == 0.40 and d[3] == 0.45, d
  d[2] = float(ZONE_FRONT)
  assert d[2] < 0.975, d
  ledge_mdp.ledge_zone.__defaults__ = tuple(d)
  sens = list(cfg.scene.sensors)
  (k,) = [i for i, c in enumerate(sens) if c.name == "ledge_scan"]
  assert tuple(sens[k].pattern.size) == (1.0, 0.2), sens[k].pattern.size
  sens[k] = dataclasses.replace(sens[k], pattern=dataclasses.replace(sens[k].pattern, size=(2.0, 0.2)))
  cfg.scene.sensors = tuple(sens)
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D)
N = env.num_envs
terrain = env.scene.terrain
robot = env.scene["robot"]
col = list(cfg.scene.terrain.terrain_generator.sub_terrains).index(COL)
row_of = torch.arange(N, device=D) // E
term = env.command_manager.get_term("twist")


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = VX
  self.vel_command_b[ids, 1:] = 0.0
  self.is_heading_env[ids] = False
  self.is_standing_env[ids] = False
  if hasattr(self, "straight"):
    self.straight[ids] = True
  self.vel_command_w[ids] = self.vel_command_b[ids]


term._resample_command = types.MethodType(_fixed, term)

jn = list(robot.joint_names)
HIP = [jn.index(f"{leg}_hip_joint") for leg in LEGS]
TH = [jn.index(f"{leg}_thigh_joint") for leg in LEGS]
CA = [jn.index(f"{leg}_calf_joint") for leg in LEGS]
WB = [robot.body_names.index(f"{leg}_wheel_link") for leg in LEGS]
trunk = env.scene["trunk_ground_touch"] if "trunk_ground_touch" in env.scene.sensors else None


def place():
  env.reset()
  terrain.terrain_types[:] = col
  terrain.terrain_levels[:] = row_of
  terrain.env_origins[:] = terrain.terrain_origins[row_of, col]
  st = robot.data.default_root_state.clone()
  st[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, 0.42], device=D)
  if YAW_FIXED:  # exactly +-YAW (random sign), for the angled approach (11-27)
    yaw = torch.where(torch.rand(N, device=D) < 0.5, -YAW, YAW)
    if YAW_SIGN:
      yaw = torch.full((N,), YAW * float(YAW_SIGN), device=D)
  else:
    yaw = (torch.rand(N, device=D) * 2 - 1) * YAW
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


ZONE_CHECK = bool(os.environ.get("ZONE_CHECK"))
_ZC = {"steps": 0, "far_only": 0, "old_only": 0, "lead": None}


def _zone_check(o):
  """ZONE_CHECK=1 (v23+): per step, ledge_zone (0.40 m, the rewards' zone) vs
  ledge_zone_far (the actor's bit); and the base's distance to rise 1 along x
  the first step the bit is on (printed at exit)."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone
  from mjlab_playground.velocity.config.go2w_narrowbar.narrowbar_mdp import ledge_zone_far

  a, b = ledge_zone(env), ledge_zone_far(env)
  _ZC["steps"] += a.numel()
  _ZC["far_only"] += int((b & ~a).sum())
  _ZC["old_only"] += int((a & ~b).sum())
  if _ZC["lead"] is None:
    _ZC["lead"] = torch.full((N,), float("nan"), device=D)
  bx = robot.data.root_link_pos_w[:, 0] - o[:, 0]
  first = torch.isnan(_ZC["lead"]) & b & (bx < RISERS[0])
  _ZC["lead"][first] = RISERS[0] - bx[first]


def _zone_report():
  if not ZONE_CHECK or _ZC["lead"] is None:
    return
  ld = _ZC["lead"]
  ld = ld[~torch.isnan(ld)]
  q = torch.quantile(ld, torch.tensor([0.0, 0.5, 1.0], device=D)).tolist() if ld.numel() else []
  print(f"ZONE_CHECK env-steps {_ZC['steps']}: far-only {_ZC['far_only']}, old-only "
        f"{_ZC['old_only']}; base x to rise 1 when the bit turns on (min/med/max) "
        + " / ".join(f"{v:.3f}" for v in q) + f" m over {ld.numel()} envs")


import atexit  # noqa: E402

atexit.register(_zone_report)


def run(policy):
  obs = place()
  o = terrain.env_origins.clone()
  h = -o[:, 2] / 2
  steps = int(T / env.step_dt)
  t_up = torch.full((len(RISERS), N, 4), float("nan"), device=D)
  t_lift = torch.full((len(RISERS), N, 4), float("nan"), device=D)
  fell = torch.zeros(N, dtype=torch.bool, device=D)
  rec = {k: [] for k in ("roll", "pitch", "hip", "thA", "caA", "trunk", "wyaw")}
  t_touch = torch.full((N,), float("nan"), device=D)
  masks = []
  q0 = robot.data.default_joint_pos
  with torch.no_grad():
    for i in range(steps):
      obs, *_ = env.step(policy(obs["actor"]))
      t = (i + 1) * env.step_dt
      wp = robot.data.body_link_pos_w[:, WB]  # [N, 4, 3]
      wx = wp[..., 0] - o[:, None, 0]
      wz = wp[..., 2] - o[:, None, 2]
      for k, xr in enumerate(RISERS):
        top = (k + 1) * h
        up = (wx > xr) & (wz > top[:, None] + R_WHEEL - 0.03)
        t_up[k] = torch.where(torch.isnan(t_up[k]) & up, torch.full_like(t_up[k], t), t_up[k])
        lift = (wx < xr + 0.05) & (wx > xr - 0.6) & (wz > k * h[:, None] + R_WHEEL + 0.05)
        t_lift[k] = torch.where(
          torch.isnan(t_lift[k]) & lift, torch.full_like(t_lift[k], t), t_lift[k]
        )
      touch = (wx > RISERS[0] - R_WHEEL - 0.02).any(dim=1)
      t_touch = torch.where(torch.isnan(t_touch) & touch, torch.full_like(t_touch, t), t_touch)
      if ZONE_CHECK:
        _zone_check(o)
      hw = robot.data.heading_w
      rec["wyaw"].append(torch.rad2deg((hw - torch.round(hw / (math.pi / 2)) * (math.pi / 2)).abs()))
      done = ~torch.isnan(t_up[-1]).any(dim=1)
      g = robot.data.projected_gravity_b
      tilt = torch.acos((-g[:, 2]).clamp(-1, 1))
      fell |= (tilt > math.radians(80)) & ~done
      bx = robot.data.root_link_pos_w[:, 0] - o[:, 0]
      inzone = torch.zeros_like(fell)
      for xr in RISERS:
        inzone |= (bx >= xr - ZONE[0]) & (bx <= xr + ZONE[1])
      masks.append(inzone & ~done & ~fell)
      q = robot.data.joint_pos - q0
      rec["roll"].append(torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2]).abs()))
      rec["pitch"].append(torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2]).abs()))
      rec["hip"].append(torch.rad2deg(q[:, HIP].abs().amax(dim=1)))
      th, ca = q[:, TH], q[:, CA]
      rec["thA"].append(torch.rad2deg(torch.maximum((th[:, 0] - th[:, 1]).abs(), (th[:, 2] - th[:, 3]).abs())))
      rec["caA"].append(torch.rad2deg(torch.maximum((ca[:, 0] - ca[:, 1]).abs(), (ca[:, 2] - ca[:, 3]).abs())))
      if trunk is not None:
        f = trunk.data.found
        rec["trunk"].append(f.reshape(N, -1).any(dim=1).float())
      else:
        rec["trunk"].append(torch.zeros(N, device=D))
  M = torch.stack(masks)
  R = {k: torch.stack(v) for k, v in rec.items()}
  R["t_touch"] = t_touch
  return h, t_up, t_lift, fell, M, R


def q95(x):
  return torch.quantile(x, 0.95).item() if x.numel() else float("nan")


def climb_stats(tu, tl):
  """tu / tl [n, 4] up / lift-off times of one rise ->
  (n_all_up, order%, dtF p50, dtR p50, gap p50, lift dF p50, lift dR p50)."""
  ok = ~torch.isnan(tu).any(dim=1)
  if not ok.any():
    return 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
  x = tu[ok]
  front_last = x[:, :2].amax(dim=1)
  rear_first = x[:, 2:].amin(dim=1)
  order = (front_last < rear_first).float().mean().item() * 100
  dtf = (x[:, 0] - x[:, 1]).abs().median().item()
  dtr = (x[:, 2] - x[:, 3]).abs().median().item()
  gap = (rear_first - front_last).median().item()
  y = tl[ok]
  lf = (y[:, 0] - y[:, 1]).abs().nanmedian().item()
  lr = (y[:, 2] - y[:, 3]).abs().nanmedian().item()
  return int(ok.sum()), order, dtf, dtr, gap, lf, lr


for path in sys.argv[2:]:
  ck = Path(path)
  h, t_up, t_lift, fell, M, R = run(gb._load_policy(ck))
  print(f"\n{ck.parent.name} / {ck.name}  VX {VX}  T {T}s  E {E}/row" + (f"  ZONE_FRONT {ZONE_FRONT}" if ZONE_FRONT else ""))
  print(
    "  h(cm)  top% fall% | rise1: n order% dtF dtR gap lfF lfR | rise2: n order% dtF dtR gap lfF lfR |"
    " roll p95/max pitch p95/max | hip p95 | thA p95 caA p95 | trunk%"
  )
  for r in range(rows):
    s = row_of == r
    m = M[:, s]

    def v(k):
      return R[k][:, s][m]

    top = (~torch.isnan(t_up[-1, s]).any(dim=1)).float().mean().item() * 100
    c1 = climb_stats(t_up[0, s], t_lift[0, s])
    c2 = climb_stats(t_up[1, s], t_lift[1, s])
    roll, pitch = v("roll"), v("pitch")
    print(
      f"  {100 * h[s].mean().item():5.1f} {top:5.0f} {100 * fell[s].float().mean().item():5.0f} |"
      f" {c1[0]:2d} {c1[1]:4.0f} {c1[2]:.2f} {c1[3]:.2f} {c1[4]:5.2f} {c1[5]:.2f} {c1[6]:.2f} |"
      f" {c2[0]:2d} {c2[1]:4.0f} {c2[2]:.2f} {c2[3]:.2f} {c2[4]:5.2f} {c2[5]:.2f} {c2[6]:.2f} |"
      f" {q95(roll):4.1f}/{roll.max().item() if roll.numel() else float('nan'):4.1f}"
      f" {q95(pitch):4.1f}/{pitch.max().item() if pitch.numel() else float('nan'):4.1f} |"
      f" {q95(v('hip')):4.1f} | {q95(v('thA')):4.1f} {q95(v('caA')):4.1f} |"
      f" {100 * v('trunk').mean().item() if m.any() else float('nan'):4.0f}"
    )
    if YAW_LOG:
      W = R["wyaw"][:, s]  # [steps, n]
      dt = env.step_dt
      cols = [W[min(int(1.0 / dt), W.shape[0] - 1)].median().item()]
      for k in range(len(RISERS)):
        t1 = t_up[k, s].nan_to_num(nan=1e9).amin(dim=1)  # first wheel up
        ok = t1 < 1e8
        if ok.any():
          idx = (t1[ok] / dt).round().long().clamp(max=W.shape[0]) - 1
          cols.append(W[idx, ok.nonzero().squeeze(1)].median().item())
        else:
          cols.append(float("nan"))
      t1 = t_up[0, s].nan_to_num(nan=1e9).amin(dim=1)
      tt = R["t_touch"][s]
      ok = (t1 < 1e8) & ~torch.isnan(tt)
      dtc = (t1[ok] - tt[ok]).median().item() if ok.any() else float("nan")
      print(f"         yaw@1s {cols[0]:4.1f}  @rise1 {cols[1]:4.1f}  @rise2 {cols[2]:4.1f}  touch->up1 {dtc:4.2f}s")
