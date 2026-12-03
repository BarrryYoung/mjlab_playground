"""Up and over the bar ring (Playground-Velocity-Bar-*-Unitree-Go2W, 11-27).

Every env on the bar column, E per row (rows = bar heights 25 ... 70 cm, +-2),
spawned X0 m from the tile centre (the bar's near face is at x = 2.0, its far
face at 2.35-2.45), heading +-YAW_DEG (half each sign) and shifted in y so the
heading line meets the face's middle, command vx = VX, vy = wz = 0,
deterministic policy, no pushes / noise / terminations but the time-out.

Per row:
  over%   all four wheels past x = 2.45 + R and back on the floor (z < R + 4 cm),
          not fallen before
  fall%   tilt > 80 deg before over
  stuck%  neither within T
  t_over  median time to over (s)
  yaw@up  median |heading off +x| (deg) the first step a wheel is on the bar
          top (z > h + R - 4 cm), i.e. how square it climbs
  yaw@1s  the same at 1 s (the spawn yaw, unless it turned already)
  yaw@dn  the same the first step a wheel is past x = 2.35 + R (the bar's far
          face at the thinnest), i.e. how square it goes down
  bit@t   % of envs whose climb bit (ledge_zone) was on the step the first wheel
          reached the near face (wheel x > 2.0 - R - 2 cm); dly: median time
          from that step to the bit's first on (s, negative = on before)
  f u/t/d falls split by where the base was when it fell: before the near
          face (u: up), over the bar (t: top), past the far face (d: down)
Posture, steps with the base within 0.40 m before the near face to 0.45 m past
2.45, before over / a fall:
  pitch   |deg| p95, max nose up (+), max nose down (-)
  roll    |deg| p95
  hip     max |hip - default| over the four, p95 (deg)
  thA     |L - R| thigh, worse pair, p95 (deg)
  belly%  steps with the trunk on the terrain
Leg motion, same steps (second table, "how violent", 11-30):
  lift    max wheel height above the bar top over the four (cm): median over
          envs / p90 (how far above what it needs it throws the wheels)
  qd th/ca  |thigh| / |calf| joint speed p95 (rad/s)
  da      |action - previous action|, max over the 16, p95 (raw action units)
  tau     |thigh| / |calf| applied torque p95 (N m)

usage: python tools/bar_eval.py <task> <ckpt.pt> [...]
env:   VX (0.5) T (12) E (16) YAW_DEG (30) X0 (1.0)
       VX_LIST / YAW_LIST (unset; e.g. 0.3,0.5,0.8 / 0,30,45: every combination
         in one run, E per row each; prints a matrix of over / fall / stuck and
         one line of over/fall per row for each combination, not the posture)
       TRACE_ROW (unset; r: every 0.5 s print x, y (from the tile centre), heading,
         climb bit, forward speed, wheel heights of the first two envs of row r)
       (a checkpoint with ``obs_keep``, a tools/distill_bar.py student, is fed only those columns)
       HIGH_MIN (unset: the task's 0.475 m; e.g. 0: the "high" climb bit on for
         every row, i.e. the operator flips the high switch on low bars too)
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
from mjlab_playground.velocity.config.go2w_narrowbar import narrowbar_mdp  # noqa: E402

D = "cuda:0"
gb.DEVICE = D
VX = float(os.environ.get("VX", "0.5"))
T = float(os.environ.get("T", "12"))
E = int(os.environ.get("E", "16"))
YAW = math.radians(float(os.environ.get("YAW_DEG", "30")))
X0 = float(os.environ.get("X0", "1.0"))
COL = "bar"
R_WHEEL = 0.086
FACE, FAR = 2.0, 2.45
ZONE = (0.40, 0.45)
LEGS = ("FL", "FR", "RL", "RR")

task = sys.argv[1]
VXS = [float(v) for v in os.environ.get("VX_LIST", str(VX)).split(",")]
YAWS = [math.radians(float(v)) for v in os.environ.get("YAW_LIST", str(math.degrees(YAW))).split(",")]
COMBOS = [(v, y) for v in VXS for y in YAWS]
MATRIX = len(COMBOS) > 1
cfg = load_env_cfg(task, play=True)
rows = cfg.scene.terrain.terrain_generator.num_rows
cfg.scene.num_envs = rows * E * len(COMBOS)
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
cfg.rewards = {}
cfg.observations.pop("critic", None)
if "HIGH_MIN" in os.environ:
  t_hi = cfg.observations["actor"].terms["climb_high"]
  assert t_hi.func is narrowbar_mdp.climb_high_h_obs, t_hi.func
  t_hi.params["h_min"] = float(os.environ["HIGH_MIN"])
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D)
N = env.num_envs
terrain = env.scene.terrain
robot = env.scene["robot"]
col = list(cfg.scene.terrain.terrain_generator.sub_terrains).index(COL)
row_of = (torch.arange(N, device=D) % (rows * E)) // E
combo_of = torch.arange(N, device=D) // (rows * E)
vx_env = torch.tensor([c[0] for c in COMBOS], device=D)[combo_of]
yaw_env = torch.tensor([c[1] for c in COMBOS], device=D)[combo_of]
term = env.command_manager.get_term("twist")


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = vx_env[ids]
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
  yaw = torch.where(torch.arange(N, device=D) % 2 == 0, yaw_env, -yaw_env)
  st = robot.data.default_root_state.clone()
  off = torch.stack(
    [torch.full_like(yaw, X0), -(FACE - X0) * torch.tan(yaw), torch.full_like(yaw, 0.42)], 1
  )
  st[:, :3] = terrain.env_origins + off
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


def q95(x, m):
  return torch.quantile(x[m], 0.95).item() if m.any() else float("nan")


def run(policy):
  obs = place()
  o = terrain.env_origins.clone()
  h = narrowbar_mdp.rise_h(env)
  steps = int(T / env.step_dt)
  t_over = torch.full((N,), float("nan"), device=D)
  t_up = torch.full((N,), float("nan"), device=D)
  yaw_up = torch.full((N,), float("nan"), device=D)
  yaw_1s = torch.zeros(N, device=D)
  yaw_dn = torch.full((N,), float("nan"), device=D)
  fall_x = torch.full((N,), float("nan"), device=D)
  t_touch = torch.full((N,), float("nan"), device=D)
  t_bit = torch.full((N,), float("nan"), device=D)
  bit_t = torch.full((N,), float("nan"), device=D)
  from mjlab_playground.velocity.config.go2w_ledge import ledge_mdp
  fell = torch.zeros(N, dtype=torch.bool, device=D)
  rec = {k: [] for k in ("pitch", "roll", "hip", "thA", "belly", "m", "qth", "qca", "da", "tth", "tca")}
  lift = torch.full((N,), float("nan"), device=D)
  q0 = robot.data.default_joint_pos
  a_prev = None
  with torch.no_grad():
    for i in range(steps):
      a = policy(obs["actor"])
      rec["da"].append((a - a_prev).abs().amax(dim=1) if a_prev is not None else torch.zeros(N, device=D))
      a_prev = a
      obs, *_ = env.step(a)
      t = (i + 1) * env.step_dt
      wp = robot.data.body_link_pos_w[:, WB]
      wx = wp[..., 0] - o[:, None, 0]
      wz = wp[..., 2] - o[:, None, 2]
      ex = narrowbar_mdp.heading_err_x(env).abs()
      if abs(t - 1.0) < env.step_dt / 2:
        yaw_1s = torch.rad2deg(ex)
      up = (wz > h[:, None] + R_WHEEL - 0.04).any(dim=1) & torch.isnan(t_up)
      t_up[up] = t
      yaw_up[up] = torch.rad2deg(ex[up])
      bit = ledge_mdp.ledge_zone(env)
      if "TRACE_ROW" in os.environ and (i + 1) % int(0.5 / env.step_dt) == 0:
        for k in (int(os.environ["TRACE_ROW"]) * E, int(os.environ["TRACE_ROW"]) * E + 1):
          bp = robot.data.root_link_pos_w[k] - o[k]
          v = robot.data.root_link_lin_vel_b[k, 0].item()
          print(
            f"  trace env{k % 2} t {t:4.1f} x {bp[0].item():+.2f} y {bp[1].item():+.2f}"
            f" yaw {math.degrees(narrowbar_mdp.heading_err_x(env)[k].item()):+5.1f} bit {int(bit[k])}"
            f" vx {v:+.2f} wz FL/FR/RL/RR {' '.join(f'{100 * (z - R_WHEEL):3.0f}' for z in wz[k].tolist())}"
            f" wx {' '.join(f'{x:.2f}' for x in wx[k].tolist())}"
          )
      tc = (wx > FACE - R_WHEEL - 0.02).any(dim=1) & torch.isnan(t_touch)
      t_touch[tc] = t
      bit_t[tc] = bit[tc].float()
      bo = bit & torch.isnan(t_bit)
      t_bit[bo] = t
      dn = (wx > 2.35 + R_WHEEL).any(dim=1) & torch.isnan(yaw_dn)
      yaw_dn[dn] = torch.rad2deg(ex[dn])
      g = robot.data.projected_gravity_b
      tilt = torch.acos((-g[:, 2]).clamp(-1, 1))
      over = (wx > FAR + R_WHEEL).all(dim=1) & (wz < R_WHEEL + 0.04).all(dim=1) & ~fell
      t_over = torch.where(torch.isnan(t_over) & over, torch.full_like(t_over, t), t_over)
      done = ~torch.isnan(t_over)
      bx = robot.data.root_link_pos_w[:, 0] - o[:, 0]
      nf = (tilt > math.radians(80)) & ~done & ~fell
      fall_x[nf] = bx[nf]
      fell |= nf
      m = (bx >= FACE - ZONE[0]) & (bx <= FAR + ZONE[1]) & ~done & ~fell
      rec["m"].append(m)
      lz = torch.where(m, (wz - R_WHEEL - h[:, None]).amax(dim=1), torch.full_like(h, float("nan")))
      lift = torch.fmax(lift, lz)
      qd = robot.data.joint_vel.abs()
      rec["qth"].append(qd[:, TH].amax(dim=1))
      rec["qca"].append(qd[:, CA].amax(dim=1))
      tq = robot.data.qfrc_actuator.abs()
      rec["tth"].append(tq[:, TH].amax(dim=1))
      rec["tca"].append(tq[:, CA].amax(dim=1))
      rec["pitch"].append(torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2])))  # + nose up
      rec["roll"].append(torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2]).abs()))
      q = robot.data.joint_pos - q0
      rec["hip"].append(torch.rad2deg(q[:, HIP].abs().amax(dim=1)))
      th = robot.data.joint_pos[:, TH]
      rec["thA"].append(
        torch.rad2deg(torch.maximum((th[:, 0] - th[:, 1]).abs(), (th[:, 2] - th[:, 3]).abs()))
      )
      if trunk is not None:
        f = trunk.data.found
        rec["belly"].append(f.reshape(N, -1).any(dim=1).float())
      else:
        rec["belly"].append(torch.zeros(N, device=D))
  R = {k: torch.stack(v) for k, v in rec.items()}  # [steps, N]
  if MATRIX:
    lo = h < 0.475
    print("  over / fall / stuck %  (yaw@up median, rows < 47.5 cm | >= 47.5 cm)")
    print("  vx \\ yaw " + "".join(f"{math.degrees(y):>26.0f}" for y in YAWS))
    for v in VXS:
      line = f"  {v:8.1f}  "
      for y in YAWS:
        c = COMBOS.index((v, y))
        m = combo_of == c
        ov = 100 * (~torch.isnan(t_over) & m).float().sum().item() / m.sum().item()
        fl = 100 * (fell & m).float().sum().item() / m.sum().item()
        yl = torch.nanmedian(yaw_up[m & lo]).item()
        yh = torch.nanmedian(yaw_up[m & ~lo]).item()
        line += f"  {ov:3.0f}/{fl:3.0f}/{100 - ov - fl:3.0f} ({yl:4.1f}|{yh:4.1f})"
      print(line)
    for c, (v, y) in enumerate(COMBOS):
      cells = []
      for r in range(rows):
        e = (combo_of == c) & (row_of == r)
        ov = 100 * (~torch.isnan(t_over) & e).float().sum().item() / E
        fl = 100 * (fell & e).float().sum().item() / E
        cells.append(f"{100 * h[e].mean().item():.0f}:{ov:.0f}/{fl:.0f}")
      print(f"  vx {v:.1f} yaw {math.degrees(y):2.0f}  " + " ".join(cells))
    return
  print(
    "   h cm  over fall stuck  t_over | bit@t dly | f u/t/d | yaw@1s yaw@up yaw@dn | pitch p95 up/down | roll | hip | thA | belly%"
  )
  for r in range(rows):
    e = row_of == r
    M = R["m"] & e[None]
    ov = (~torch.isnan(t_over) & e).float().sum().item() / E
    fl = (fell & e).float().sum().item() / E
    pa = R["pitch"]
    print(
      f"  {100 * h[e].mean().item():5.1f}  {100 * ov:4.0f} {100 * fl:4.0f} {100 * (1 - ov - fl):5.0f}"
      f"  {torch.nanmedian(t_over[e]).item():6.2f} |"
      f" {100 * torch.nanmean(bit_t[e]).item():4.0f} {torch.nanmedian(t_bit[e] - t_touch[e]).item():+5.2f} |"
      f" {int((e & (fall_x < FACE)).sum()):2d}/{int((e & (fall_x >= FACE) & (fall_x <= FAR)).sum())}/{int((e & (fall_x > FAR)).sum())} |"
      f" {yaw_1s[e].median().item():6.1f} {torch.nanmedian(yaw_up[e]).item():6.1f} {torch.nanmedian(yaw_dn[e]).item():6.1f} |"
      f" {q95(pa.abs(), M):5.1f} {pa[M].max().item() if M.any() else float('nan'):+5.1f}"
      f" {pa[M].min().item() if M.any() else float('nan'):+6.1f} |"
      f" {q95(R['roll'], M):4.1f} | {q95(R['hip'], M):4.1f} | {q95(R['thA'], M):4.1f} |"
      f" {100 * R['belly'][M].mean().item() if M.any() else float('nan'):5.1f}"
    )
  print("   h cm | lift med p90 | qd th  ca | da p95 | tau th  ca")
  for r in range(rows):
    e = row_of == r
    M = R["m"] & e[None]
    le = lift[e]
    le = le[~torch.isnan(le)]
    lm = (100 * le.median().item(), 100 * torch.quantile(le, 0.9).item()) if le.numel() else (float("nan"),) * 2
    print(
      f"  {100 * h[e].mean().item():5.1f} | {lm[0]:4.0f} {lm[1]:4.0f}    |"
      f" {q95(R['qth'], M):5.1f} {q95(R['qca'], M):4.1f} | {q95(R['da'], M):5.2f}  |"
      f" {q95(R['tth'], M):5.1f} {q95(R['tca'], M):4.1f}"
    )
  pos = torch.arange(N, device=D) % 2 == 0
  print(f"  falls +yaw / -yaw: {int((fell & pos).sum())} / {int((fell & ~pos).sum())}")
  print(
    f"  falls up / top / down: {int((fall_x < FACE).sum())} / {int(((fall_x >= FACE) & (fall_x <= FAR)).sum())}"
    f" / {int((fall_x > FAR).sum())}"
  )
  print(
    f"  mean over {100 * (~torch.isnan(t_over)).float().mean().item():.1f}%"
    f"  fall {100 * fell.float().mean().item():.1f}%"
  )


for ck in sys.argv[2:]:
  ck = Path(ck)
  policy = gb._load_policy(ck)
  keep = torch.load(ck, map_location="cpu", weights_only=False).get("obs_keep")
  if keep is not None:  # a distilled student (tools/distill_bar.py) reads only these actor columns
    keep_t = torch.tensor(keep, device=D)
    policy = (lambda f: (lambda x: f(x[:, keep_t])))(policy)
  head = f"VX {VXS} YAW +-{[round(math.degrees(y)) for y in YAWS]}" if MATRIX else f"VX {VX}  YAW +-{math.degrees(YAW):.0f}"
  print(f"\n{ck.parent.name} / {ck.name}  {head}  T {T}s  E {E}/row  X0 {X0}  HIGH_MIN {os.environ.get('HIGH_MIN', '-')}")
  run(policy)
