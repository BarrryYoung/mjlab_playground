"""MDP terms for the Go2W narrow-bar task (go2w_narrowbar, 11-27).

The leg-posture rewards are paid on the whole bar column (not only in the
ledge zone), all positive, exp(-err^2 / std^2) in [0, 1]:
  - bar_hip_pose: the four hips near the default (HipZone's dead-zone shape);
  - bar_hip_sym: left / right hip abduction equal, front pair and rear pair;
  - bar_pair_sync: left / right thigh (or calf) angle equal, front and rear pair.
Front and rear pairs are independent, so the robot may tuck the rear legs in
(shorter wheelbase) to fit all four wheels on a 40 cm bar.
"""

from __future__ import annotations

import math

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
from mjlab_playground.velocity.config.go2w_rough import rough_mdp

BAR = ("bar",)
LEGS = ("FL", "FR", "RL", "RR")
_HIP_SIDE = (1.0, -1.0, 1.0, -1.0)  # FL FR RL RR: + = foot away from the body


def leg_joints(kind: str) -> SceneEntityCfg:
  """SceneEntityCfg for the four ``kind`` joints (hip / thigh / calf), FL FR RL RR."""
  return SceneEntityCfg(
    "robot", joint_names=tuple(f"{leg}_{kind}_joint" for leg in LEGS), preserve_order=True
  )


def _bar(env, terrains=BAR) -> torch.Tensor:
  return terrain_in(env, terrains)


def _log_bar_mean(env, key: str, value: torch.Tensor, on: torch.Tensor) -> None:
  if on.any():
    env.extras["log"][f"Metrics/{key}"] = value[on].mean()


def _rel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  return asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]


def _hip_out(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  q = _rel(env, asset_cfg)
  return q * torch.tensor(_HIP_SIDE, device=q.device)


def bar_hip_pose(
  env,
  asset_cfg: SceneEntityCfg,
  std: float = 0.1,
  inward_tol: float = 0.05,
  outward_scale: float = 4.0,
  terrains: tuple[str, ...] = BAR,
) -> torch.Tensor:
  """exp(-cost / std^2), cost = sum over the hips of outward_scale * over^2 +
  under^2 (over: splayed past the default; under: tucked in more than
  inward_tol), as rough's hip_splay_zone. asset_cfg: leg_joints("hip")."""
  out = _hip_out(env, asset_cfg)
  over = out.clamp(min=0.0)
  under = (-out - inward_tol).clamp(min=0.0)
  cost = (outward_scale * over.square() + under.square()).sum(dim=1)
  on = _bar(env, terrains)
  _log_bar_mean(env, "bar_hip_dev_max_deg", torch.rad2deg(out.abs().amax(dim=1)), on)
  return torch.exp(-cost / std**2) * on.float()


def bar_hip_sym(
  env, asset_cfg: SceneEntityCfg, std: float = 0.05, terrains: tuple[str, ...] = BAR
) -> torch.Tensor:
  """exp(-[(out_FL - out_FR)^2 + (out_RL - out_RR)^2] / std^2), out = abduction
  away from the body. asset_cfg: leg_joints("hip")."""
  out = _hip_out(env, asset_cfg)
  df, dr = out[:, 0] - out[:, 1], out[:, 2] - out[:, 3]
  on = _bar(env, terrains)
  _log_bar_mean(
    env, "bar_hip_lr_diff_deg", torch.rad2deg(0.5 * (df.abs() + dr.abs())), on
  )
  return torch.exp(-(df.square() + dr.square()) / std**2) * on.float()


def bar_pair_sync(
  env,
  asset_cfg: SceneEntityCfg,
  std: float = 0.1,
  terrains: tuple[str, ...] = BAR,
  name: str = "",
) -> torch.Tensor:
  """exp(-[(q_FL - q_FR)^2 + (q_RL - q_RR)^2] / std^2). Thigh and calf joints
  have the same sign convention on both sides. asset_cfg: leg_joints("thigh")
  or leg_joints("calf")."""
  q = _rel(env, asset_cfg)
  df, dr = q[:, 0] - q[:, 1], q[:, 2] - q[:, 3]
  on = _bar(env, terrains)
  if name:
    _log_bar_mean(
      env, f"bar_{name}_lr_diff_deg", torch.rad2deg(0.5 * (df.abs() + dr.abs())), on
    )
  return torch.exp(-(df.square() + dr.square()) / std**2) * on.float()


class hip_splay_zone_off(rough_mdp.hip_splay_zone):
  """HipZone's hip dead zone, off on ``off_terrains`` (bar_hip_pose there)."""

  def __call__(self, env, off_terrains: tuple[str, ...] = BAR, **kw):  # type: ignore[override]
    return super().__call__(env, **kw) * (~_bar(env, off_terrains)).float()


hip_splay_zone_off_bar = hip_splay_zone_off  # the narrowbar-v1 run's name


##
# Pit v2 (11-27): pay the climb only for symmetric pairs
##
# pit-v1@14400 climbs 40-50 cm every time, but one leg at a time (FL, FR, RR,
# RL, RR): left / right thigh + calf differ by 50-125 deg while a pair is going
# up, roll reaches 20 deg. The exp(-d^2 / 0.1^2) sync terms are ~0 there and flat,
# so they give no gradient, and the climb is a few steps of a long episode.


def _pair_quality(
  env,
  thigh_cfg: SceneEntityCfg,
  calf_cfg: SceneEntityCfg,
  wheel_z: torch.Tensor,
  joint_std: float,
  z_std: float,
  roll_std: float,
) -> torch.Tensor:
  """[B, 2] quality of the front / rear pair in (0, 1]:
  exp(-(|dthigh| + |dcalf|) / joint_std) * exp(-|dz_wheel| / z_std) *
  exp(-(g_y / roll_std)^2), d = left - right of the pair (L1, so the gradient
  does not vanish for large differences)."""
  th = _rel(env, thigh_cfg)
  ca = _rel(env, calf_cfg)
  dj = torch.stack(
    [
      (th[:, 0] - th[:, 1]).abs() + (ca[:, 0] - ca[:, 1]).abs(),
      (th[:, 2] - th[:, 3]).abs() + (ca[:, 2] - ca[:, 3]).abs(),
    ],
    dim=1,
  )
  dz = torch.stack(
    [(wheel_z[:, 0] - wheel_z[:, 1]).abs(), (wheel_z[:, 2] - wheel_z[:, 3]).abs()], dim=1
  )
  gy = env.scene["robot"].data.projected_gravity_b[:, 1]
  roll_q = torch.exp(-((gy / roll_std) ** 2))
  return torch.exp(-dj / joint_std) * torch.exp(-dz / z_std) * roll_q[:, None]


class sym_wheel_height_gain:
  """ledge_wheel_height_gain (per-wheel episode record of the capped wheel height,
  each centimetre paid once), with each wheel's increase paid times
  floor + (1 - floor) * q, q = _pair_quality of its pair at that step. A wheel
  that rises alone (its partner down, legs apart, body rolled) earns ~floor; a
  pair that rises together, level, earns up to 1. The record moves on either
  way, so a centimetre climbed badly is not paid again.
  asset_cfg: the four wheel links; thigh_cfg / calf_cfg: leg_joints(...)."""

  def __init__(self, cfg, env):
    self._rec = torch.full((env.num_envs, 4), float("nan"), device=env.device)

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self._rec[env_ids] = float("nan")

  def __call__(
    self,
    env,
    asset_cfg: SceneEntityCfg,
    thigh_cfg: SceneEntityCfg,
    calf_cfg: SceneEntityCfg,
    joint_std: float = 0.5,
    z_std: float = 0.1,
    roll_std: float = 0.15,
    floor: float = 0.3,
    sensor_name: str = "ledge_scan",
    wheel_radius: float = 0.086,
    margin: float = 0.02,
    terrains: tuple[str, ...] = ("high_platform",),
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]  # [B, 4]
    data = env.scene[sensor_name].data
    b = data.distances.shape[0]
    hz = data.hit_pos_w[..., 2].view(b, -1)
    hit = data.distances.view(b, -1) >= 0
    top = torch.where(hit, hz, torch.full_like(hz, -1e3)).amax(dim=1)
    cap = top + wheel_radius - margin
    zc = torch.minimum(z, cap[:, None])
    old = torch.where(torch.isnan(self._rec), z, self._rec)
    new = torch.maximum(old, zc)
    self._rec = new
    inc = new - old  # [B, 4]
    q = _pair_quality(env, thigh_cfg, calf_cfg, z, joint_std, z_std, roll_std)
    w = floor + (1.0 - floor) * q[:, [0, 0, 1, 1]]
    on = terrain_in(env, terrains)
    paid = inc.sum()
    if paid > 0:
      env.extras["log"]["Metrics/climb_quality"] = ((w - floor) / (1.0 - floor) * inc).sum() / paid
    gain = (inc * w).mean(dim=1) * on.float()
    return gain / env.step_dt


def zone_pair_sync(
  env, thigh_cfg: SceneEntityCfg, calf_cfg: SceneEntityCfg, std: float = 0.5
) -> torch.Tensor:
  """In the ledge zone: exp(-(sum over the two pairs of |dthigh| + |dcalf|) / std)
  (L1, no vanishing gradient)."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  th = _rel(env, thigh_cfg)
  ca = _rel(env, calf_cfg)
  d = (
    (th[:, 0] - th[:, 1]).abs()
    + (ca[:, 0] - ca[:, 1]).abs()
    + (th[:, 2] - th[:, 3]).abs()
    + (ca[:, 2] - ca[:, 3]).abs()
  )
  on = ledge_zone(env)
  _log_bar_mean(env, "zone_pair_diff_deg", torch.rad2deg(d), on)
  return torch.exp(-d / std) * on.float()


def zone_level(env, std: float = 0.15) -> torch.Tensor:
  """In the ledge zone: exp(-(g_y / std)^2), the body level side to side."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  gy = env.scene["robot"].data.projected_gravity_b[:, 1]
  return torch.exp(-((gy / std) ** 2)) * ledge_zone(env).float()


##
# Pit v3 (11-27): pair-symmetric leg actions in the ledge zone
##
# pit-v2 (sym gain + entropy 0.005) climbs higher but still steps one leg at a
# time (lift-off 0.14 s apart in front, 0.18 s behind, L/R thigh p95 100 deg):
# a local optimum the rewards do not move. Here the action space itself is
# reshaped in the ledge zone (the climb bit the policy sees): the left / right
# antisymmetric part of each pair's raw thigh and calf actions is scaled by
# ``alpha_leg`` and the common (same-direction) part of the hips by ``alpha_hip``
# (hip abduction stays mirror symmetric). Off the zone the actions are untouched.
# It is a fixed linear map of (raw action, climb bit), so an exported policy can
# carry it: out = a + bit * (P a - a).

from mjlab_playground.velocity.mdp.actions import (  # noqa: E402
  OrderedJointPositionAction,
  OrderedJointPositionActionCfg,
)
from dataclasses import dataclass  # noqa: E402

# Raw action layout of the joint_pos term (go2w): FR, FL, RR, RL x (hip, thigh, calf).
_PAIRS = ((3, 0), (9, 6))  # (left, right) leg base index: front, rear


def pair_symmetrize(a: torch.Tensor, alpha_leg: float, alpha_hip: float) -> torch.Tensor:
  """a [n, 12] raw leg actions (FR FL RR RL x hip thigh calf) -> projected copy."""
  out = a.clone()
  for left, right in _PAIRS:
    # hip: + on the left = outward, - on the right = outward. Mirror part s, shift c.
    hl, hr = a[:, left], a[:, right]
    s, c = 0.5 * (hl - hr), 0.5 * (hl + hr)
    out[:, left] = s + alpha_hip * c
    out[:, right] = -s + alpha_hip * c
    for j in (1, 2):  # thigh, calf: same sign convention on both sides
      lj, rj = a[:, left + j], a[:, right + j]
      m, d = 0.5 * (lj + rj), 0.5 * (lj - rj)
      out[:, left + j] = m + alpha_leg * d
      out[:, right + j] = m - alpha_leg * d
  return out


class ZoneSymJointPositionAction(OrderedJointPositionAction):
  cfg: "ZoneSymJointPositionActionCfg"

  def process_actions(self, actions: torch.Tensor):
    from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

    on = ledge_zone(self._env)
    if on.any():
      actions = actions.clone()
      actions[on] = pair_symmetrize(actions[on], self.cfg.alpha_leg, self.cfg.alpha_hip)
    super().process_actions(actions)


@dataclass(kw_only=True)
class ZoneSymJointPositionActionCfg(OrderedJointPositionActionCfg):
  alpha_leg: float = 0.15
  alpha_hip: float = 0.5

  def build(self, env) -> ZoneSymJointPositionAction:
    return ZoneSymJointPositionAction(self, env)


# -- Pit v4 (11-27): base pitch in the ledge zone ------------------------------


def _zone_pitch(env) -> tuple[torch.Tensor, torch.Tensor]:
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  g = env.scene["robot"].data.projected_gravity_b
  pitch = torch.atan2(-g[:, 0], -g[:, 2])
  return pitch, ledge_zone(env)


def zone_pitch_excess(env, tol_deg: float = 30.0) -> torch.Tensor:
  """In the ledge zone: (|pitch| - tol)^2 (rad^2) past tol, else 0. Logs the
  zone mean |pitch| (deg) as Metrics/zone_pitch_deg."""
  pitch, on = _zone_pitch(env)
  _log_bar_mean(env, "zone_pitch_deg", torch.rad2deg(pitch.abs()), on)
  ex = (pitch.abs() - math.radians(tol_deg)).clamp(min=0.0)
  return ex.square() * on.float()


def zone_pitch_rate(env) -> torch.Tensor:
  """In the ledge zone: w_y^2 (base pitch rate, rad^2/s^2)."""
  w = env.scene["robot"].data.root_link_ang_vel_b
  _, on = _zone_pitch(env)
  return w[:, 1].square() * on.float()


def zone_pitch_excess_h(
  env, tol0_deg: float = 10.0, tol_deg_per_m: float = 60.0
) -> torch.Tensor:
  """zone_pitch_excess with a rise-height tolerance: tol = tol0 + k * h, h the
  rise of the env's pit row (= -env_origin_z / 2: floor at -2h). 25 cm: 25 deg,
  40 cm: 34 deg, 70 cm: 52 deg with the defaults. Logs Metrics/zone_pitch_deg
  and Metrics/zone_pitch_over_deg (zone mean of the excess)."""
  pitch, on = _zone_pitch(env)
  h = -env.scene.terrain.env_origins[:, 2] / 2
  tol = torch.deg2rad(tol0_deg + tol_deg_per_m * h)
  ex = (pitch.abs() - tol).clamp(min=0.0)
  _log_bar_mean(env, "zone_pitch_deg", torch.rad2deg(pitch.abs()), on)
  _log_bar_mean(env, "zone_pitch_over_deg", torch.rad2deg(ex), on)
  return ex.square() * on.float()


# -- Pit v6 (11-27): the height gain paid by the base pitch -----------------------


def _pitch_over(env, tol0_deg: float, tol_deg_per_m: float) -> torch.Tensor:
  """[B] |pitch| past the rise-height tolerance tol0 + k * h (rad, >= 0)."""
  g = env.scene["robot"].data.projected_gravity_b
  pitch = torch.atan2(-g[:, 0], -g[:, 2])
  h = -env.scene.terrain.env_origins[:, 2] / 2
  return (pitch.abs() - torch.deg2rad(tol0_deg + tol_deg_per_m * h)).clamp(min=0.0)


class sym_pitch_wheel_height_gain(sym_wheel_height_gain):
  """sym_wheel_height_gain times a base-pitch factor at the step of the increase,
  pfloor + (1 - pfloor) * exp(-(ex / pitch_std)^2), ex = |pitch| past the
  rise-height tolerance (as zone_pitch_excess_h). A centimetre climbed while
  rearing earns ~pfloor of it; never negative (no reason to stay below).
  Logs Metrics/climb_pitch_q (the factor, over the envs paid this step)."""

  def __call__(  # type: ignore[override]
    self,
    env,
    tol0_deg: float = 10.0,
    tol_deg_per_m: float = 60.0,
    pitch_std: float = 0.15,
    pfloor: float = 0.3,
    **kw,
  ) -> torch.Tensor:
    gain = super().__call__(env, **kw)
    ex = _pitch_over(env, tol0_deg, tol_deg_per_m)
    f = pfloor + (1.0 - pfloor) * torch.exp(-((ex / pitch_std) ** 2))
    paid = gain > 0
    if paid.any():
      env.extras["log"]["Metrics/climb_pitch_q"] = (f * gain)[paid].sum() / gain[paid].sum()
    return gain * f


# -- Pit v7 (11-27): wheels thrown above the step -----------------------------------


def wheel_overshoot(
  env,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "ledge_scan",
  wheel_radius: float = 0.086,
  back: float = 0.10,
  ahead: float = 0.30,
  slack: float = 0.08,
) -> torch.Tensor:
  """[B, 4] wheel-centre height above what the terrain just ahead needs (m, >= 0):
  z_wheel - (max terrain z of the ledge_scan rays from ``back`` behind to
  ``ahead`` in front of the wheel, along the heading) - wheel_radius - slack.
  ledge_scan is the yaw-aligned base grid (x in [-size_x / 2, size_x / 2], rays
  along y merged by max). asset_cfg: the four wheel links."""
  sensor = env.scene[sensor_name]
  pat = sensor.cfg.pattern
  sx, sy = pat.size
  res = pat.resolution
  nx = int(round(sx / res)) + 1
  ny = int(round(sy / res)) + 1
  data = sensor.data
  b = data.distances.shape[0]
  z = data.hit_pos_w[..., 2].view(b, ny, nx)
  z = torch.where(data.distances.view(b, ny, nx) < 0, torch.full_like(z, -1e3), z)
  zx = z.amax(dim=1)  # [B, nx]
  gx = -sx / 2 + res * torch.arange(nx, device=z.device)  # [nx]
  robot: Entity = env.scene[asset_cfg.name]
  q = robot.data.root_link_quat_w  # w x y z
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  wp = robot.data.body_link_pos_w[:, asset_cfg.body_ids]  # [B, 4, 3]
  d = wp[..., :2] - robot.data.root_link_pos_w[:, None, :2]
  xw = torch.cos(yaw)[:, None] * d[..., 0] + torch.sin(yaw)[:, None] * d[..., 1]  # [B, 4]
  win = (gx[None, None] >= (xw - back)[..., None]) & (gx[None, None] <= (xw + ahead)[..., None])
  need = torch.where(win, zx[:, None, :], torch.full_like(win, -1e3, dtype=zx.dtype)).amax(dim=2)
  return (wp[..., 2] - need - wheel_radius - slack).clamp(min=0.0)


def zone_wheel_overshoot(env, asset_cfg: SceneEntityCfg, **kw) -> torch.Tensor:
  """In the ledge zone: sum over the four wheels of wheel_overshoot (m, linear).
  Logs Metrics/zone_overshoot_max_cm (zone mean of the largest wheel's)."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  o = wheel_overshoot(env, asset_cfg, **kw)
  on = ledge_zone(env)
  _log_bar_mean(env, "zone_overshoot_max_cm", 100 * o.amax(dim=1), on)
  return o.sum(dim=1) * on.float()


##
# Pit v10 (11-27): a second operator bit for the tall rises
##


def climb_high_obs(env, h_min: float = 0.475) -> torch.Tensor:
  """[B, 1] float: the climb bit AND the pit's rise height h > h_min.

  The actor is blind to the rise height; with this bit a tall rise (operator:
  "high climb") gets its own big lift while the low rows keep v9's calm one.
  h = -env_origin_z / 2 (pit floor at -2h; 0 off the pit). With v8's rows
  (25 + 5 r +- 2 cm) h_min 0.475 splits rows 0-4 (<= 47 cm) from 5-9 (>= 48 cm).
  """
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  h = -env.scene.terrain.env_origins[:, 2] / 2
  return (ledge_zone(env) & (h > h_min)).float().unsqueeze(1)


def terrain_levels_vel_mix(
  env,
  env_ids: torch.Tensor,
  command_name: str,
  skip_terrains: tuple[str, ...] = ("flat",),
  up_score: float = 0.6,
  mix_terrains: tuple[str, ...] = ("high_platform",),
  p_random: float = 0.5,
) -> dict[str, torch.Tensor]:
  """rough_mdp.terrain_levels_vel_on, then each reset env on ``mix_terrains`` is
  put on a uniformly random row with probability ``p_random`` (pit v11).

  With the plain curriculum an env climbs one row per successful episode and
  only falls back to a random row after the top one, so once the tall rows are
  open most pit envs sit there (pit-v10: mean row ~7) and the low rows go
  untrained: their climb drifts to the tall rows' throw although the
  climb_high bit tells them apart. Mixing keeps every row visited."""
  from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
  from mjlab_playground.velocity.config.go2w_rough import rough_mdp as _rm

  out = _rm.terrain_levels_vel_on(env, env_ids, command_name, skip_terrains, up_score)
  terrain = env.scene.terrain
  if terrain.terrain_origins is None:
    return out
  ids = torch.as_tensor(env_ids, device=env.device).flatten()
  if ids.dtype == torch.bool:
    ids = ids.nonzero().flatten()
  pick = terrain_in(env, mix_terrains)[ids] & (
    torch.rand(ids.numel(), device=env.device) < p_random
  )
  ids = ids[pick]
  if ids.numel():
    terrain.terrain_levels[ids] = torch.randint_like(
      terrain.terrain_levels[ids], terrain.max_terrain_level
    )
    terrain.env_origins[ids] = terrain.terrain_origins[
      terrain.terrain_levels[ids], terrain.terrain_types[ids]
    ]
  return out


def climb_high_rand_obs(env, lo: float = 0.40, hi: float = 0.55) -> torch.Tensor:
  """climb_high_obs with a per-episode threshold U(lo, hi) (pit v14, training only).

  The operator judges the rise by eye. pit-v12@19600 with the bit forced on
  falls on 36 cm rows (25 %), forced off it cannot climb >= 60 cm (no falls).
  Here rises between lo and hi are trained in both modes: < lo always low,
  > hi always high. The threshold is resampled once per env step for the envs
  whose episode just started (episode_length_buf == 0), so the actor and the
  critic (two calls per step) read the same bit.
  """
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  st = getattr(env, "_pit_high_thr", None)
  if st is None:
    st = {"thr": lo + (hi - lo) * torch.rand(env.num_envs, device=env.device), "step": -1}
    env._pit_high_thr = st
  if st["step"] != env.common_step_counter:
    st["step"] = env.common_step_counter
    new = env.episode_length_buf == 0
    if new.any():
      st["thr"][new] = lo + (hi - lo) * torch.rand(int(new.sum()), device=env.device)
  h = -env.scene.terrain.env_origins[:, 2] / 2
  return (ledge_zone(env) & (h > st["thr"])).float().unsqueeze(1)


##
# Pit v16 (11-27): an angled approach, squared up at the riser
##


def wall_heading_err(env) -> torch.Tensor:
  """[B] signed heading error (rad) to the nearest world axis (0, +-90, 180 deg),
  in [-45, 45] deg. The pit is axis aligned, so that axis is the normal of the
  face the robot drives into (spawn yaw within +-45 deg of +x: the +x face)."""
  h = env.scene["robot"].data.heading_w
  q = math.pi / 2
  return h - torch.round(h / q) * q


def zone_square_up(env, std: float = 0.2) -> torch.Tensor:
  """In the ledge zone: exp(-(e / std)^2), e = wall_heading_err (the heading off
  the riser's normal). Pays turning square to the riser before / while climbing.
  Logs Metrics/zone_wall_yaw_deg (zone mean |e|)."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  e = wall_heading_err(env)
  on = ledge_zone(env)
  _log_bar_mean(env, "zone_wall_yaw_deg", torch.rad2deg(e.abs()), on)
  return torch.exp(-((e / std) ** 2)) * on.float()


def heading_drift_or_square(
  env, terrains: tuple[str, ...], tolerance: float = 0.8
) -> torch.Tensor:
  """rough_mdp.heading_drift_penalty with the error min(|heading - spawn heading|,
  |wall_heading_err|): holding the commanded line or having squared up to the
  riser are both free, so a robot that turned square at the riser is not pushed
  back afterwards. Use with a negative weight."""
  from mjlab.utils.lab_api.math import wrap_to_pi

  h = env.scene["robot"].data.heading_w
  e_spawn = wrap_to_pi(h - rough_mdp._spawn_heading(env)).abs()
  e = torch.minimum(e_spawn, wall_heading_err(env).abs())
  return torch.clamp(e / tolerance, max=1.0) * terrain_in(env, terrains).float()


def wall_heading_err_obs(env, terrains: tuple[str, ...] = ("high_platform",)) -> torch.Tensor:
  """[B, 1] wall_heading_err on ``terrains``, 0 elsewhere. Critic only."""
  return (wall_heading_err(env) * terrain_in(env, terrains).float()).unsqueeze(-1)


##
# Pit v17 (11-27): square up before the climb
##


class sym_pitch_yaw_wheel_height_gain(sym_pitch_wheel_height_gain):
  """sym_pitch_wheel_height_gain times a heading factor at the step of the
  increase, yfloor + (1 - yfloor) * exp(-(e / yaw_std)^2), e = wall_heading_err
  (heading off the riser normal). A centimetre climbed at an angle earns ~yfloor
  of it, and is not paid again: square up at the riser, then climb.
  Logs Metrics/climb_yaw_q (the factor, over the envs paid this step)."""

  def __call__(  # type: ignore[override]
    self, env, yaw_std: float = 0.25, yfloor: float = 0.3, **kw
  ) -> torch.Tensor:
    gain = super().__call__(env, **kw)
    e = wall_heading_err(env)
    f = yfloor + (1.0 - yfloor) * torch.exp(-((e / yaw_std) ** 2))
    paid = gain > 0
    if paid.any():
      env.extras["log"]["Metrics/climb_yaw_q"] = (f * gain)[paid].sum() / gain[paid].sum()
    return gain * f


##
# Pit v18 (11-27): more practice at large yaw
##


def reset_root_state_yaw_mix(
  env,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  p_wide: float = 0.5,
  wide_yaw: tuple[float, float] = (math.radians(20.0), math.radians(35.0)),
) -> None:
  """mjlab reset_root_state_uniform, but a fraction ``p_wide`` of the envs get
  |yaw| ~ U(wide_yaw) with a random sign instead of pose_range["yaw"] (the rest
  of the pose range unchanged)."""
  from mjlab.envs.mdp.events import reset_root_state_uniform

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  u = torch.rand(len(env_ids), device=env.device)
  lo, hi = wide_yaw
  groups = (
    (u >= p_wide, pose_range),
    (u < p_wide / 2, {**pose_range, "yaw": (lo, hi)}),
    ((u >= p_wide / 2) & (u < p_wide), {**pose_range, "yaw": (-hi, -lo)}),
  )
  for m, pr in groups:
    if m.any():
      reset_root_state_uniform(env, env_ids[m], pr, velocity_range, asset_cfg)


##
# Pit v20 (11-27): slow down at the riser while not square
##


def ledge_track_lin_vel_square(
  env, command_name: str, std: float, sq_std: float = 0.35
) -> torch.Tensor:
  """ledge_mdp.ledge_track_lin_vel with the commanded planar velocity times
  exp(-(e / sq_std)^2), e = wall_heading_err: in the ledge zone, the further off
  square, the slower the wanted approach (30 deg: 0.11 of the command, 10 deg:
  0.78, square: 1), so turning square before driving at the riser is not paid
  against the tracking."""
  from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import _on

  asset = env.scene["robot"]
  cmd = env.command_manager.get_command(command_name)[:, :2]
  f = torch.exp(-((wall_heading_err(env) / sq_std) ** 2))
  v = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w)
  err = torch.sum(torch.square(cmd * f[:, None] - v[:, :2]), dim=1)
  return torch.exp(-err / std**2) * _on(env)


##
# Pit v23 (11-27): the climb bit turns on a random distance before the riser
##


def sample_zone_front(
  env, env_ids, lo: float = 0.40, hi: float = 0.95, p_base: float = 0.25
) -> None:
  """Reset event: per env, how far (m) before a riser the climb bit (and the
  action's left/right projection) turns on: ``lo`` with probability ``p_base``,
  else U(lo, hi). Stored in env._zone_front [B]; read by ledge_zone_far.

  The operator presses the climb button by eye, not at 0.40 m. pit-v19@24900,
  E 16, bit on at 0.80 m: square on 98 % top / 0 falls (0.40 m: 99 / 0.6), 30
  deg off square 66 % / falls 25 % (0.40 m: 97 / 1.8): the front legs are up
  before the wheels reach the riser, so the riser never squares the base.
  """
  zf = getattr(env, "_zone_front", None)
  if zf is None:
    zf = torch.full((env.num_envs,), lo, device=env.device)
    env._zone_front = zf
  if env_ids is None:
    ids = torch.arange(env.num_envs, device=env.device)
  else:
    ids = torch.as_tensor(env_ids, device=env.device).flatten()
    if ids.dtype == torch.bool:
      ids = ids.nonzero().flatten()
  n = ids.numel()
  if n == 0:
    return
  f = lo + (hi - lo) * torch.rand(n, device=env.device)
  base = torch.rand(n, device=env.device) < p_base
  zf[ids] = torch.where(base, torch.full_like(f, lo), f)


def ledge_zone_far(
  env,
  sensor_name: str = "zone_scan",
  terrains: tuple[str, ...] | None = None,
  back: float = 0.45,
  min_jump: float = 0.12,
) -> torch.Tensor:
  """[B] bool: ledge_mdp.ledge_zone with a per-env ``front`` (env._zone_front,
  0.40 m until sample_zone_front has run) on ``zone_scan``, a 2 m long copy of
  ledge_scan (x in [-1, 1], same 5 cm grid, so front 0.40 gives ledge_zone's
  bit). The rewards keep ledge_zone (0.40 m, ledge_scan)."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import LEDGE_TERRAINS

  sensor = env.scene[sensor_name]
  pat = sensor.cfg.pattern
  sx, sy = pat.size
  res = pat.resolution
  nx = int(round(sx / res)) + 1
  ny = int(round(sy / res)) + 1
  data = sensor.data
  b = data.distances.shape[0]
  z = data.hit_pos_w[..., 2].view(b, ny, nx)
  miss = data.distances.view(b, ny, nx) < 0
  z = torch.where(miss, torch.nan, z)
  jump = (z[..., 1:] - z[..., :-1]).abs() >= min_jump  # nan -> False
  xm = -sx / 2 + res * (torch.arange(nx - 1, device=z.device) + 0.5)
  front = getattr(env, "_zone_front", None)
  if front is None:
    front = torch.full((b,), 0.40, device=z.device)
  band = (xm[None] >= -back) & (xm[None] <= front[:, None])  # [B, nx - 1]
  hit = (jump & band[:, None, :]).any(dim=2).any(dim=1)
  return hit & terrain_in(env, terrains if terrains is not None else LEDGE_TERRAINS)


def ledge_zone_far_obs(env, **kw) -> torch.Tensor:
  """[B, 1] float: the climb bit, on from env._zone_front before a riser."""
  return ledge_zone_far(env, **kw).float().unsqueeze(1)


def climb_high_far_obs(env, h_min: float = 0.475) -> torch.Tensor:
  """climb_high_obs on ledge_zone_far."""
  h = -env.scene.terrain.env_origins[:, 2] / 2
  return (ledge_zone_far(env) & (h > h_min)).float().unsqueeze(1)


class FarZoneSymJointPositionAction(ZoneSymJointPositionAction):
  """ZoneSymJointPositionAction gated on ledge_zone_far (the actor's bit)."""

  def process_actions(self, actions: torch.Tensor):
    on = ledge_zone_far(self._env)
    if on.any():
      actions = actions.clone()
      actions[on] = pair_symmetrize(actions[on], self.cfg.alpha_leg, self.cfg.alpha_hip)
    OrderedJointPositionAction.process_actions(self, actions)


@dataclass(kw_only=True)
class FarZoneSymJointPositionActionCfg(ZoneSymJointPositionActionCfg):
  def build(self, env) -> FarZoneSymJointPositionAction:
    return FarZoneSymJointPositionAction(self, env)


##
# Bar v1 (11-27): the pit recipe on the bar ring (up and over, ~40 cm deep),
# approached up to 45 deg off square
##
#
# The pit's terms read the rise height as -env_origin_z / 2 (pit floor at -2h)
# and the heading off square as the error to the nearest world axis. On the bar
# ring the floor is at 0, and at 45 deg the nearest axis is ambiguous. The bar
# versions below read rise_h (bar: h0 + dh * row) and heading_err_x (heading
# off +x: the envs spawn facing the ring's +x side, see reset_root_state_aim).


def rise_h(env) -> torch.Tensor:
  """[B] rise height (m) of the env's tile: on the "bar" column h0 + dh * row
  (RowBarTerrainCfg's nominal row height; its +-jitter ignored), elsewhere
  -env_origin_z / 2 (the pit's floor is at -2h; flat: 0)."""
  terrain = env.scene.terrain
  h = -terrain.env_origins[:, 2] / 2
  gen = terrain.cfg.terrain_generator
  names = list(gen.sub_terrains)
  if "bar" in names:
    bar = gen.sub_terrains["bar"]
    hb = bar.h0 + bar.dh * terrain.terrain_levels.to(h.dtype)
    h = torch.where(terrain.terrain_types == names.index("bar"), hb, h)
  return h


def heading_err_x(env) -> torch.Tensor:
  """[B] signed heading off world +x (rad, [-pi, pi))."""
  from mjlab.utils.lab_api.math import wrap_to_pi

  return wrap_to_pi(env.scene["robot"].data.heading_w)


def zone_pitch_excess_hx(
  env, tol0_deg: float = 10.0, tol_deg_per_m: float = 60.0
) -> torch.Tensor:
  """zone_pitch_excess_h with h = rise_h."""
  pitch, on = _zone_pitch(env)
  tol = torch.deg2rad(tol0_deg + tol_deg_per_m * rise_h(env))
  ex = (pitch.abs() - tol).clamp(min=0.0)
  _log_bar_mean(env, "zone_pitch_deg", torch.rad2deg(pitch.abs()), on)
  _log_bar_mean(env, "zone_pitch_over_deg", torch.rad2deg(ex), on)
  return ex.square() * on.float()


class bar_sym_pitch_yaw_wheel_height_gain(sym_wheel_height_gain):
  """sym_pitch_yaw_wheel_height_gain with the pitch tolerance on rise_h and the
  heading factor on heading_err_x. Logs Metrics/climb_pitch_q, climb_yaw_q."""

  def __call__(  # type: ignore[override]
    self,
    env,
    tol0_deg: float = 10.0,
    tol_deg_per_m: float = 60.0,
    pitch_std: float = 0.15,
    pfloor: float = 0.3,
    yaw_std: float = 0.25,
    yfloor: float = 0.3,
    **kw,
  ) -> torch.Tensor:
    gain = super().__call__(env, **kw)
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(-g[:, 0], -g[:, 2])
    ex = (pitch.abs() - torch.deg2rad(tol0_deg + tol_deg_per_m * rise_h(env))).clamp(min=0.0)
    fp = pfloor + (1.0 - pfloor) * torch.exp(-((ex / pitch_std) ** 2))
    fy = yfloor + (1.0 - yfloor) * torch.exp(-((heading_err_x(env) / yaw_std) ** 2))
    paid = gain > 0
    if paid.any():
      s = gain[paid].sum()
      env.extras["log"]["Metrics/climb_pitch_q"] = (fp * gain)[paid].sum() / s
      env.extras["log"]["Metrics/climb_yaw_q"] = (fy * gain)[paid].sum() / s
    return gain * fp * fy


def zone_square_up_x(env, std: float = 0.5) -> torch.Tensor:
  """zone_square_up with e = heading_err_x. Logs Metrics/zone_wall_yaw_deg."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  e = heading_err_x(env)
  on = ledge_zone(env)
  _log_bar_mean(env, "zone_wall_yaw_deg", torch.rad2deg(e.abs()), on)
  return torch.exp(-((e / std) ** 2)) * on.float()


def heading_drift_or_square_x(
  env, terrains: tuple[str, ...], tolerance: float = 0.8
) -> torch.Tensor:
  """heading_drift_or_square with the square error heading_err_x."""
  from mjlab.utils.lab_api.math import wrap_to_pi

  h = env.scene["robot"].data.heading_w
  e_spawn = wrap_to_pi(h - rough_mdp._spawn_heading(env)).abs()
  e = torch.minimum(e_spawn, heading_err_x(env).abs())
  return torch.clamp(e / tolerance, max=1.0) * terrain_in(env, terrains).float()


def heading_err_x_obs(env, terrains: tuple[str, ...] = ("bar",)) -> torch.Tensor:
  """[B, 1] heading_err_x on ``terrains``, 0 elsewhere. Critic only."""
  return (heading_err_x(env) * terrain_in(env, terrains).float()).unsqueeze(-1)


def climb_high_h_obs(env, h_min: float = 0.475) -> torch.Tensor:
  """climb_high_obs with h = rise_h."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  return (ledge_zone(env) & (rise_h(env) > h_min)).float().unsqueeze(1)


def reset_root_state_aim(
  env,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  max_yaw: float = math.radians(45.0),
  p_wide: float = 0.5,
  wide_yaw: tuple[float, float] = (math.radians(25.0), math.radians(45.0)),
  aim_terrains: tuple[str, ...] = ("bar",),
  face_x: float = 2.0,
  x0: tuple[float, float] = (0.8, 1.2),
  y_jitter: float = 0.2,
) -> None:
  """Floating-base reset (as mjlab reset_root_state_uniform; pose_range gives z,
  roll, pitch and, off ``aim_terrains``, x / y) with yaw U(-max_yaw, max_yaw),
  or for a fraction ``p_wide`` +-U(wide_yaw). On ``aim_terrains`` the base is
  put at x ~ U(x0) and y = -(face_x - x) tan(yaw) + U(+-y_jitter) from the tile
  centre, so its heading line meets the +x face (face_x from the centre) near
  the middle whatever the yaw: from the centre at 45 deg it would run into the
  ring's corner."""
  from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  asset = env.scene[asset_cfg.name]
  n = len(env_ids)
  dev = env.device

  def u(lo, hi):
    return lo + (hi - lo) * torch.rand(n, device=dev)

  yaw = u(-max_yaw, max_yaw)
  wide = torch.rand(n, device=dev) < p_wide
  sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
  yaw = torch.where(wide, sign * u(*wide_yaw), yaw)
  x = u(*pose_range.get("x", (0.0, 0.0)))
  y = u(*pose_range.get("y", (0.0, 0.0)))
  aim = terrain_in(env, aim_terrains)[env_ids.long()]
  xa = u(*x0)
  ya = -(face_x - xa) * torch.tan(yaw) + u(-y_jitter, y_jitter)
  x = torch.where(aim, xa, x)
  y = torch.where(aim, ya, y)
  z = u(*pose_range.get("z", (0.0, 0.0)))
  roll = u(*pose_range.get("roll", (0.0, 0.0)))
  pitch = u(*pose_range.get("pitch", (0.0, 0.0)))

  root = asset.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + torch.stack([x, y, z], dim=1) + env.scene.env_origins[env_ids]
  quat = quat_mul(root[:, 3:7], quat_from_euler_xyz(roll, pitch, yaw))
  if velocity_range is None:
    velocity_range = {}
  vel = root[:, 7:13] + torch.stack(
    [u(*velocity_range.get(k, (0.0, 0.0))) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
    dim=1,
  )
  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(vel, env_ids=env_ids)


class bar_signed_yaw_wheel_height_gain(sym_wheel_height_gain):
  """bar_sym_pitch_yaw_wheel_height_gain with a cost for climbing askew: each
  wheel's gain is paid times fp * fy - yneg * ramp, ramp = clip((|e| - e0) /
  (e1 - e0), 0, 1) on e = heading_err_x. Bar v1 at 45 deg: on the 25-45 cm rows
  it lifts its legs as soon as a wheel touches the face, still 26-36 deg off,
  and rolls over (fy ~ 0 there only withholds the reward); on the higher rows
  the face stops it and turns it square first. Logs Metrics/climb_yaw_neg (the
  gain-weighted ramp)."""

  def __call__(  # type: ignore[override]
    self,
    env,
    tol0_deg: float = 10.0,
    tol_deg_per_m: float = 60.0,
    pitch_std: float = 0.15,
    pfloor: float = 0.3,
    yaw_std: float = 0.25,
    yfloor: float = 0.3,
    yneg: float = 0.5,
    e0_deg: float = 15.0,
    e1_deg: float = 30.0,
    **kw,
  ) -> torch.Tensor:
    gain = super().__call__(env, **kw)
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(-g[:, 0], -g[:, 2])
    ex = (pitch.abs() - torch.deg2rad(tol0_deg + tol_deg_per_m * rise_h(env))).clamp(min=0.0)
    fp = pfloor + (1.0 - pfloor) * torch.exp(-((ex / pitch_std) ** 2))
    e = heading_err_x(env)
    fy = yfloor + (1.0 - yfloor) * torch.exp(-((e / yaw_std) ** 2))
    ramp = ((e.abs() - math.radians(e0_deg)) / math.radians(e1_deg - e0_deg)).clamp(0.0, 1.0)
    paid = gain > 0
    if paid.any():
      s = gain[paid].sum()
      env.extras["log"]["Metrics/climb_pitch_q"] = (fp * gain)[paid].sum() / s
      env.extras["log"]["Metrics/climb_yaw_q"] = (fy * gain)[paid].sum() / s
      env.extras["log"]["Metrics/climb_yaw_neg"] = (ramp * gain)[paid].sum() / s
    return gain * (fp * fy - yneg * ramp)


##
# Bar v3 (11-30): smoothness inside the zone ("the leg lift is too violent")
##


def zone_joint_acc_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """In the ledge zone: sum of squared joint accelerations of ``asset_cfg``'s joints."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  robot: Entity = env.scene[asset_cfg.name]
  acc = robot.data.joint_acc[:, asset_cfg.joint_ids]
  return acc.square().sum(dim=1) * ledge_zone(env).float()


def zone_action_rate_l2(env) -> torch.Tensor:
  """In the ledge zone: sum of squared changes of the raw action."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  am = env.action_manager
  return (am.action - am.prev_action).square().sum(dim=1) * ledge_zone(env).float()


def ledge_zone_timeout(env, max_time: float = 8.0) -> torch.Tensor:
  """[B] bool: the climb bit (ledge_zone) has been on for more than ``max_time``
  s in a row. Bar v3b (zone smoothness x4) learned to park in front of >= 50 cm
  bars as soon as the high bit came on (parked: square-up paid, no smoothness
  cost); a full pass takes ~4.5 s at vx 0.5 and ~7 s at 0.3."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  t = getattr(env, "_zone_on_time", None)
  if t is None or t.shape[0] != env.num_envs:
    t = torch.zeros(env.num_envs, device=env.device)
  z = ledge_zone(env) & (env.episode_length_buf > 1)
  t = torch.where(z, t + env.step_dt, torch.zeros_like(t))
  env._zone_on_time = t
  return t > max_time


def termination_hit(env, term: str) -> torch.Tensor:
  """[B] float: termination term ``term`` fired this step (terminations are
  computed before rewards in the env step)."""
  return env.termination_manager.get_term(term).float()


def ledge_engage_timeout(env, max_time: float = 10.0, off_reset: float = 1.5) -> torch.Tensor:
  """[B] bool: an approach to a ledge has lasted more than ``max_time`` s. The
  clock starts the first step the climb bit (ledge_zone) is on and keeps running
  through short off spells; only ``off_reset`` s with the bit off in a row (the
  robot is past the bar, or backed well away) stops and clears it. v3c beat
  ledge_zone_timeout (bit on for N s *in a row*) by dithering at the zone's
  edge 0.4 m before the face, the bit flickering on / off."""
  from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone

  st = getattr(env, "_engage_state", None)
  if st is None or st[0].shape[0] != env.num_envs:
    z = torch.zeros(env.num_envs, device=env.device)
    st = (z.clone(), z.clone(), torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
  t, off, eng = st
  fresh = env.episode_length_buf <= 1
  on = ledge_zone(env) & ~fresh
  off = torch.where(on | fresh, torch.zeros_like(off), off + env.step_dt)
  eng = (eng | on) & (off <= off_reset) & ~fresh
  t = torch.where(eng, t + env.step_dt, torch.zeros_like(t))
  env._engage_state = (t, off, eng)
  return t > max_time


def engage_budget_gated(env, inner, t0: float = 2.0, dist: float = 1.5, command_name: str = "twist", **kw) -> torch.Tensor:
  """``inner(env, **kw)`` paid only while the approach clock of
  ledge_engage_timeout (must be a termination term, it advances the clock) is
  within t0 + dist / |vx command| s (vx 0.3: 7 s, 0.5: 5 s, 0.8: 3.9 s; a pass
  of the zone is ~1.3 m). The zone's per-step posture pay (hip pose / sym,
  pair sync, square-up) was ~3/4 of what a pass earns and was paid just as well
  parked in the zone: v3 / v3b / v3g parked in front of >= 50 cm bars."""
  r = inner(env, **kw)
  st = getattr(env, "_engage_state", None)
  if st is None:
    return r
  v = env.command_manager.get_command(command_name)[:, 0].abs().clamp(min=0.1)
  return r * (st[0] <= t0 + dist / v).float()
