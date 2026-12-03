"""固定拉力测试：被拉偏后怎么回正（11-27，配合 lateral_wheel_pull 事件）。

每个环境在 T0 拉一个轮子：力 = mu * 当前压力 + 10 N，水平朝外（按机身航向），外移 5 cm 或
拉满 0.3 s 松手（同训练事件）。网格：4 个轮子 x 摩擦 {0.3, 0.65, 1.0} x vx {0, 0.5, 1.0}
x 3 个起拉时刻（步态相位）x {拉, 不拉对照}，共 216 个环境。

统计（从松手起）：松手 / 峰值外移、回到 1 cm 以内的时间、被拉轮子离地时长和最高抬起（轮心
相对拉前的高度）、贴地横拖距离、3 s 残余、是否摔。对照组同样统计，用来区分「被拉后才抬腿」
和「平时本来就在抬」。

usage: uv run python -I scripts/eval_lateral_pull.py <task> <model_xxx.pt>
"""

import contextlib
import io
import itertools
import os
import sys
from dataclasses import asdict

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply

import mjlab_playground  # noqa: F401

task, ckpt = sys.argv[1:3]
MODE = os.environ.get("PULL_MODE", "center")
# center: force at the wheel CoM (as training); stoplift: release once the wheel leaves the ground;
# ground: same force applied at the contact point (CoM force + r x F torque); slip: that wheel's
# friction -> SLIP_MU for the pull, force SLIP_MU * load + 5 N, up to 0.8 s.
SLIP_MU = 0.1
R_WHEEL = 0.086
TMAX = 0.8 if MODE == "slip" else 0.3
LEGS = ("FL", "FR", "RL", "RR")
MUS = (0.3, 0.65, 1.0)
VXS = (0.0, 0.5, 1.0)
T0S = (4.0, 4.14, 4.28)
grid = list(itertools.product(range(4), MUS, VXS, T0S, (1, 0)))  # last: 0 = no-pull control
N = len(grid)

cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = N
cfg.episode_length_s = 60.0
for k in ("push_robot", "lateral_wheel_pull"):
  cfg.events.pop(k, None)
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions
  )
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(
    env, asdict(agent), device="cuda:0"
  )
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

u = env.unwrapped
robot = u.scene["robot"]
m = u.sim.mj_model
dev = u.device
dt = u.step_dt
cs = u.scene["feet_ground_contact"]
order = [s.primary_name.split("_")[0] for s in cs._slots if s.field_name == "found"]
bids = robot.find_bodies([f"{l}_wheel_link" for l in order], preserve_order=True)[0]
sids = robot.find_sites([f"{l}_wheel" for l in order], preserve_order=True)[0]
hj = robot.find_joints([f"{l}_hip_joint" for l in order], preserve_order=True)[0]
side = torch.tensor([1.0 if l[1] == "L" else -1.0 for l in order], device=dev)
gids = [
  mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{l}_wheel_collision")
  for l in order
]
wsel = torch.tensor([order.index(LEGS[g[0]]) for g in grid], device=dev)
mu = torch.tensor([g[1] for g in grid], device=dev)
vx = torch.tensor([g[2] for g in grid], device=dev)
t0 = torch.tensor([g[3] for g in grid], device=dev)
pf = torch.tensor([float(g[4]) for g in grid], device=dev)
gf = u.sim.model.geom_friction
for g in gids:
  gf[:, g, 0] = mu

obs, _ = env.reset()
cmd = u.command_manager.get_term("twist")
cmd.vel_command_b[:] = 0.0
cmd.vel_command_b[:, 0] = vx
for a in ("is_heading_env", "is_standing_env"):
  if hasattr(cmd, a):
    getattr(cmd, a)[:] = False
obs = env.get_observations()
rows = torch.arange(N, device=dev)
yv = torch.tensor([0.0, 1.0, 0.0], device=dev)


def state():
  q = robot.data.root_link_quat_w
  w, x, y, z = q.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  d = robot.data.body_link_pos_w[:, bids, :2] - robot.data.root_link_pos_w[:, None, :2]
  out = (-torch.sin(yaw)[:, None] * d[..., 0] + torch.cos(yaw)[:, None] * d[..., 1]) * side
  hip = (robot.data.joint_pos[:, hj] - robot.data.default_joint_pos[:, hj]) * side
  axle = quat_apply(robot.data.body_link_quat_w[:, bids], yv.expand(N, 4, 3))
  lat = (robot.data.site_lin_vel_w[:, sids] * axle).sum(-1)
  zc = robot.data.site_pos_w[:, sids, 2]
  return yaw, out[rows, wsel], hip[rows, wsel], lat[rows, wsel], zc[rows, wsel]


active = torch.zeros(N, dtype=torch.bool, device=dev)
started = torch.zeros_like(active)
died = torch.zeros_like(active)
mag = torch.zeros(N, device=dev)
st = torch.zeros(N, device=dev)
tpull = torch.zeros(N, device=dev)
rel = torch.full((N,), -1.0, device=dev)
H = []
for i in range(int(9.0 / dt)):
  t = i * dt
  yaw, out, hip, lat, zc = state()
  go = ~started & (t >= t0)
  started_now = go.clone()
  if go.any():
    fn = cs.data.force[rows, wsel].norm(dim=-1)
    mag = torch.where(go, (SLIP_MU * fn + 5.0) if MODE == "slip" else (mu * fn + 10.0), mag)
    if MODE == "slip":
      for e in go.nonzero().squeeze(-1).tolist():
        gf[e, gids[int(wsel[e])], 0] = SLIP_MU
    st = torch.where(go, out, st)
    active |= go
    started |= go
    tpull = torch.where(go, torch.full_like(tpull, t), tpull)
  stop = active & ((out - st >= 0.05) | (t - tpull >= TMAX))
  if MODE == "stoplift":
    stop |= active & ~started_now & ~(cs.data.found[rows, wsel] > 0)
  rel = torch.where(stop, torch.full_like(rel, t), rel)
  if MODE == "slip" and stop.any():
    for e in stop.nonzero().squeeze(-1).tolist():
      gf[e, gids[int(wsel[e])], 0] = mu[e]
  active &= ~stop
  f = torch.zeros(N, 4, 3, device=dev)
  s = mag * side[wsel] * active.float() * pf
  f[rows, wsel, 0] = -torch.sin(yaw) * s
  f[rows, wsel, 1] = torch.cos(yaw) * s
  tq = torch.zeros_like(f)
  if MODE == "ground":
    r = robot.data.site_pos_w[:, sids] - robot.data.body_com_pos_w[:, bids]
    r[..., 2] -= R_WHEEL
    tq = torch.cross(r, f, dim=-1)
  robot.write_external_wrench_to_sim(f, tq, body_ids=bids)
  with torch.no_grad():
    obs, _, done, _ = env.step(policy(obs))
  died |= done.bool()
  yaw, out, hip, lat, zc = state()
  found = cs.data.found > 0
  H.append((t + dt, out.clone(), hip.clone(), lat.clone(), found[rows, wsel].clone(), zc.clone()))

T = torch.tensor([h[0] for h in H], device=dev)
OUT = torch.stack([h[1] for h in H], 1)
HIP = torch.stack([h[2] for h in H], 1)
LAT = torch.stack([h[3] for h in H], 1)
DOWN = torch.stack([h[4] for h in H], 1)
Z = torch.stack([h[5] for h in H], 1)
pre = (T[None] >= t0[:, None] - 0.5) & (T[None] < t0[:, None])
o0 = (OUT * pre).sum(1) / pre.sum(1)
h0 = (HIP * pre).sum(1) / pre.sum(1)
z0 = (Z * pre).sum(1) / pre.sum(1)
dO = (OUT - o0[:, None]) * 100
dH = torch.rad2deg(HIP - h0[:, None])

res = []
for e in range(N):
  k0 = int((T < float(rel[e]) - 1e-6).sum())
  win = slice(k0, k0 + int(3.0 / dt))
  o = dO[e, win]
  kp = int(o.argmax())
  back = (o[kp:] < 1.0).nonzero()
  ret = (kp + int(back[0])) * dt if len(back) else float("nan")
  w2 = slice(k0, k0 + int(2.0 / dt))
  up = ~DOWN[e, w2]
  air = up.float().sum().item() * dt
  drag = float((LAT[e, w2].abs() * DOWN[e, w2]).sum() * dt * 100)
  lh = float(((Z[e, w2] - z0[e]) * 100)[up].max()) if up.any() else float("nan")
  ks = int(((T - dt) < float(t0[e]) - 1e-6).sum())
  wp = slice(ks, k0 + 1)
  pair = float((~DOWN[e, wp]).float().mean())
  prise = float(((Z[e, wp] - z0[e]) * 100).max())
  pdur = (k0 + 1 - ks) * dt
  res.append(
    dict(
      pull=grid[e][4], w=LEGS[grid[e][0]], mu=grid[e][1], vx=grid[e][2],
      rel=float(dO[e, k0]), peak=float(o.max()), ret=ret, air=air, lifted=air >= 0.04,
      drag=drag, lh=lh, end=float(dO[e, k0 + int(3.0 / dt) - 1]),
      hpk=float(dH[e, win].max()), died=bool(died[e]), pair=pair, prise=prise, pdur=pdur,
    )
  )


def summ(sel, tag):
  rs = [r for r in res if r["pull"] == 1 and sel(r)]
  cs_ = [r for r in res if r["pull"] == 0 and sel(r)]
  n = len(rs)
  ok = [r for r in rs if not r["died"]]
  cok = [r for r in cs_ if not r["died"]]
  rets = sorted(r["ret"] for r in ok if r["ret"] == r["ret"])
  med = rets[len(rets) // 2] if rets else float("nan")
  f = lambda k, L=ok: sum(r[k] for r in L) / max(1, len(L))  # noqa: E731
  lf = lambda L: sum(r["lifted"] for r in L) / max(1, len(L))  # noqa: E731
  hs = sorted(r["lh"] for r in ok if r["lifted"] and r["lh"] == r["lh"])
  hq = lambda q: hs[min(len(hs) - 1, int(q * len(hs)))] if hs else float("nan")  # noqa: E731
  print(
    f"{tag:8s} n={n:3d} | 松手 {f('rel'):4.1f}cm 峰值 {f('peak'):4.1f}cm 髋峰 {f('hpk'):4.1f}°"
    f" | 回1cm: 1s内 {sum(1 for r in ok if r['ret'] <= 1.0) / max(1, len(ok)):4.0%}"
    f" 3s内 {len(rets) / max(1, len(ok)):4.0%} 中位 {med:4.2f}s"
    f" | 抬腿 {lf(ok):4.0%}(对照 {lf(cok):4.0%}) 离地 {f('air'):4.2f}s(对照 {f('air', cok):4.2f})"
    f" 抬高 中位 {hq(0.5):4.1f}cm p90 {hq(0.9):4.1f}cm"
    f" 贴地横拖 {f('drag'):4.1f}cm(对照 {f('drag', cok):4.1f})"
    f" | 3s残余 {f('end'):+4.1f}cm | 摔 {n - len(ok)}+对照{len(cs_) - len(cok)}"
  )
  print(
    f"   拉的过程 {tag:6s}: 时长 {f('pdur'):4.2f}s 离地占比 {f('pair'):4.0%} 有离地的 {sum(1 for r in ok if r['pair'] > 0) / max(1, len(ok)):4.0%}"
    f" 轮心最高抬起 {f('prise'):4.1f}cm (对照同窗口 {f('prise', cok):4.1f}) | 松手外移 {f('rel'):4.1f}cm"
  )


print(f"ckpt {ckpt}  PULL_MODE={MODE}")
summ(lambda r: True, "全部")
for v in VXS:
  summ(lambda r, v=v: r["vx"] == v, f"vx {v}")
for mm in MUS:
  summ(lambda r, mm=mm: r["mu"] == mm, f"mu {mm}")
for w in LEGS:
  summ(lambda r, w=w: r["w"] == w, f"拉 {w}")
