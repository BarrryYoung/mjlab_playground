"""MDP terms for the Go2W rough + ledge task (go2w_ledge).

Everything keys off one mask, ``ledge_zone``: the robot is on a ledge column
(high_platform / bar) AND a riser of the terrain lies within ``front`` m ahead
of the base centre or ``back`` m behind it, along the heading. The band is
where rough en5e4 driving at 0.5 m/s first touched a riser (11-26
face_contact_probe: front 0.27-0.34 m, back 0.31-0.39 m), plus 5 cm.

The same mask is the actor's climb bit and switches the rewards: inside it the
climbing terms, outside it rough en5e4's terms unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.rewards import upright, variable_posture
from mjlab.terrains.terrain_generator import TerrainOutput
from mjlab.terrains.primitive_terrains import BoxInvertedPyramidStairsTerrainCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi, yaw_quat

from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
from mjlab_playground.velocity.config.go2w_climb.climb_terrains import (
  BoxBarRingTerrainCfg,
)
from mjlab_playground.velocity.config.go2w_rough import rough_mdp

LEDGE_TERRAINS = ("high_platform", "bar")
_ROBOT = SceneEntityCfg("robot")

##
# Terrain: one height band per row
##


def _row_height(difficulty: float, rng: np.random.Generator, cfg) -> float:
  """Row r of ``num_rows`` (difficulty in [r/N, (r+1)/N)) -> h0 + r*dh +- jitter."""
  row = min(int(difficulty * cfg.num_rows), cfg.num_rows - 1)
  return cfg.h0 + cfg.dh * row + float(rng.uniform(-cfg.jitter, cfg.jitter))


@dataclass(kw_only=True)
class RowLedgeStairsTerrainCfg(BoxInvertedPyramidStairsTerrainCfg):
  """The climbing pit, step height = h0 + dh * row +- jitter."""

  num_rows: int = 10
  h0: float = 0.20
  dh: float = 0.05
  jitter: float = 0.02
  step_height_range: tuple[float, float] = (0.0, 1.0)  # parent maps difficulty -> h

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    assert self.step_height_range == (0.0, 1.0)
    return super().function(_row_height(difficulty, rng, self), spec, rng)


@dataclass(kw_only=True)
class RowBarTerrainCfg(BoxBarRingTerrainCfg):
  """The long-bar ring, bar height = h0 + dh * row +- jitter."""

  num_rows: int = 10
  h0: float = 0.20
  dh: float = 0.05
  jitter: float = 0.02
  height_range: tuple[float, float] = (0.0, 1.0)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    assert self.height_range == (0.0, 1.0) and not self.heights
    return super().function(_row_height(difficulty, rng, self), spec, rng)


##
# The zone
##


def ledge_zone(
  env,
  sensor_name: str = "ledge_scan",
  terrains: tuple[str, ...] = LEDGE_TERRAINS,
  front: float = 0.40,
  back: float = 0.45,
  min_jump: float = 0.12,
) -> torch.Tensor:
  """[B] bool. ``ledge_scan`` is a yaw-aligned grid of nx (along the heading,
  from -size_x/2) x ny rays; a riser is a height jump >= ``min_jump`` between
  neighbouring rays along x, located at their midpoint."""
  sensor = env.scene[sensor_name]
  pat = sensor.cfg.pattern
  sx, sy = pat.size
  res = pat.resolution
  nx = int(round(sx / res)) + 1
  ny = int(round(sy / res)) + 1
  data = sensor.data
  b = data.distances.shape[0]
  z = data.hit_pos_w[..., 2].view(b, ny, nx)
  miss = (data.distances.view(b, ny, nx) < 0)
  z = torch.where(miss, torch.nan, z)
  jump = (z[..., 1:] - z[..., :-1]).abs() >= min_jump  # nan -> False
  xm = -sx / 2 + res * (torch.arange(nx - 1, device=z.device) + 0.5)
  band = (xm >= -back) & (xm <= front)
  hit = (jump & band).any(dim=2).any(dim=1)
  return hit & terrain_in(env, terrains)


def ledge_zone_obs(env, **kw) -> torch.Tensor:
  """[B, 1] float: the climb bit."""
  return ledge_zone(env, **kw).float().unsqueeze(1)


def _off(env) -> torch.Tensor:
  return (~ledge_zone(env)).float()


def _on(env) -> torch.Tensor:
  return ledge_zone(env).float()


##
# rough en5e4 terms, zeroed inside the zone
##


def track_linear_velocity_terrain_off(env, **kw) -> torch.Tensor:
  return rough_mdp.track_linear_velocity_terrain(env, **kw) * _off(env)


def track_angular_velocity_terrain_off(env, **kw) -> torch.Tensor:
  return rough_mdp.track_angular_velocity_terrain(env, **kw) * _off(env)


class upright_off(upright):
  def __call__(self, env, *args, **kw):  # type: ignore[override]
    return super().__call__(env, *args, **kw) * _off(env)


class variable_posture_off(variable_posture):
  def __call__(self, env, *args, **kw):  # type: ignore[override]
    return super().__call__(env, *args, **kw) * _off(env)


class diagonal_gait_v2_gated_off(rough_mdp.diagonal_gait_v2_gated):
  def __call__(self, env, *args, **kw):  # type: ignore[override]
    return super().__call__(env, *args, **kw) * _off(env)


class feet_swing_clearance_gated_off(rough_mdp.feet_swing_clearance_gated):
  def __call__(self, env, *args, **kw):  # type: ignore[override]
    return super().__call__(env, *args, **kw) * _off(env)


##
# Climbing terms, only inside the zone
##


def ledge_track_lin_vel(env, command_name: str, std: float) -> torch.Tensor:
  """Planar tracking in the yaw frame (no vz in the error), as the Climb tasks."""
  asset: Entity = env.scene["robot"]
  cmd = env.command_manager.get_command(command_name)
  v = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w)
  err = torch.sum(torch.square(cmd[:, :2] - v[:, :2]), dim=1)
  return torch.exp(-err / std**2) * _on(env)


def ledge_track_ang_vel(env, command_name: str, std: float) -> torch.Tensor:
  """World yaw rate only."""
  asset: Entity = env.scene["robot"]
  cmd = env.command_manager.get_command(command_name)
  err = torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  return torch.exp(-err / std**2) * _on(env)


def ledge_roll(env) -> torch.Tensor:
  """g_y^2 (lateral component of gravity in the base frame). Pitch is free."""
  g = env.scene["robot"].data.projected_gravity_b
  return torch.square(g[:, 1]) * _on(env)


_HIP_SIGN = (1.0, -1.0, 1.0, -1.0)  # FL, FR, RL, RR: + = outward


def ledge_hip_band(env, asset_cfg: SceneEntityCfg, inward: float = 0.15) -> torch.Tensor:
  """Hip abduction out = sign * (q - q_default), + = away from the body.
  Free on [-inward, 0]; squared cost outside. asset_cfg: the four hips, FL FR RL RR."""
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  q = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  out = q * torch.tensor(_HIP_SIGN, device=q.device)
  cost = out.clamp(min=0.0) ** 2 + (-(out + inward)).clamp(min=0.0) ** 2
  return cost.sum(dim=1) * _on(env)


def ledge_wheel_sync(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """(z_FL - z_FR)^2 + (z_RL - z_RR)^2 of the wheel bodies (world z).
  asset_cfg: the four wheel links, FL FR RL RR."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
  return ((z[:, 0] - z[:, 1]) ** 2 + (z[:, 2] - z[:, 3]) ** 2) * _on(env)


class ledge_wheel_height_gain:
  """Per-wheel height gain on a ledge column, capped at the ledge top.

  Each wheel keeps an episode record rec = max over time of min(z_wheel, cap),
  cap = (highest terrain point in ledge_scan) + wheel_radius - margin, i.e. just
  under where the wheel centre sits once the wheel is on the ledge ahead. The
  reward is the mean over the four wheels of the record's increase / step_dt, so
  an episode collects ``weight`` per metre of rise (per riser: weight * h).
  Lifting a wheel above the ledge top, or lifting it away from a ledge (scan sees
  only floor -> cap below the resting wheel), pays nothing; each centimetre is
  paid once. The record starts at the unclipped wheel height, so walking up to a
  wall pays nothing either. asset_cfg: the four wheel links."""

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
    sensor_name: str = "ledge_scan",
    wheel_radius: float = 0.086,
    margin: float = 0.02,
    terrains: tuple[str, ...] = LEDGE_TERRAINS,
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
    gain = (new - old).mean(dim=1) * terrain_in(env, terrains).float()
    return gain / env.step_dt


def ledge_zone_frac(env) -> torch.Tensor:
  """Metric: 1 inside the zone."""
  return _on(env)


##
# Command
##


class LedgeAwareCommand(rough_mdp.TerrainAwareBucketVelocityCommand):
  """rough en5e4's command, overridden on the ledge columns: every resample is
  vx U(ledge_lin_vel_x), vy 0, a heading target on the axis nearest the current
  heading (the pit walls / bars are axis aligned) +- ledge_heading_noise, held
  by a P controller (|wz| <= ledge_max_yaw_rate). As the Climb tasks (v6b)."""

  cfg: LedgeAwareCommandCfg

  def __init__(self, cfg: LedgeAwareCommandCfg, env) -> None:
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self.ledge = torch.zeros(n, dtype=torch.bool, device=dev)
    self._axis_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self._axis_noise = torch.zeros(n, device=dev)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    mask = terrain_in(self._env, cfg.ledge_terrains)[env_ids]
    self.ledge[env_ids] = mask
    ids = env_ids[mask]
    if len(ids) == 0:
      return
    r = torch.empty(len(ids), device=self.device)
    self.vel_command_b[ids, 0] = r.uniform_(*cfg.ledge_lin_vel_x)
    self.vel_command_b[ids, 1:] = 0.0
    self._axis_noise[ids] = torch.empty(len(ids), device=self.device).uniform_(
      -cfg.ledge_heading_noise, cfg.ledge_heading_noise
    )
    self._axis_pending[ids] = True
    self.is_standing_env[ids] = False
    self.vel_command_w[ids] = self.vel_command_b[ids]

  def _update_command(self) -> None:
    if self._axis_pending.any():
      ids = self._axis_pending.nonzero(as_tuple=False).flatten()
      quarter = 0.5 * math.pi
      axis = torch.round(self.robot.data.heading_w[ids] / quarter) * quarter
      self.heading_target[ids] = wrap_to_pi(axis + self._axis_noise[ids])
      self._axis_pending[ids] = False
    super()._update_command()
    ids = self.ledge.nonzero(as_tuple=False).flatten()
    if len(ids):
      err = wrap_to_pi(self.heading_target[ids] - self.robot.data.heading_w[ids])
      lim = self.cfg.ledge_max_yaw_rate
      self.vel_command_b[ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * err, min=-lim, max=lim
      )


@dataclass(kw_only=True)
class LedgeAwareCommandCfg(rough_mdp.TerrainAwareBucketVelocityCommandCfg):
  ledge_terrains: tuple[str, ...] = LEDGE_TERRAINS
  ledge_lin_vel_x: tuple[float, float] = (0.3, 0.8)
  ledge_heading_noise: float = math.radians(10.0)
  ledge_max_yaw_rate: float = 1.0

  def build(self, env) -> LedgeAwareCommand:
    return LedgeAwareCommand(self, env)


##
# Termination
##


class ledge_stall:
  """Termination: stuck on a ledge column. The command there always drives
  forward (vx 0.3-0.8), so every ``window`` s the planar net displacement of the
  base must be >= ``min_disp`` m; otherwise the episode ends (a failure, not a
  time-out). Net displacement, so rocking back and forth does not reset it.
  Catches straddling a bar (front wheels past it, rear wheels before it, belly
  on top), parking at the wall, spinning wheels."""

  def __init__(self, cfg, env):
    n = env.num_envs
    self._ref = torch.full((n, 2), float("nan"), device=env.device)
    self._t = torch.zeros(n, device=env.device)

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self._ref[env_ids] = float("nan")
    self._t[env_ids] = 0.0

  def __call__(
    self,
    env,
    window: float = 3.0,
    min_disp: float = 0.2,
    terrains: tuple[str, ...] = LEDGE_TERRAINS,
  ) -> torch.Tensor:
    p = env.scene["robot"].data.root_link_pos_w[:, :2]
    fresh = torch.isnan(self._ref[:, 0])
    self._ref[fresh] = p[fresh]
    self._t += env.step_dt
    due = self._t >= window - 1e-6
    stuck = due & ((p - self._ref).norm(dim=1) < min_disp)
    self._ref[due] = p[due]
    self._t[due] = 0.0
    return stuck & terrain_in(env, terrains)


class ledge_belly_rest:
  """Termination: the trunk touches the terrain for more than ``max_time`` s in a
  row on a ledge column (belly resting on a bar or a ledge edge)."""

  def __init__(self, cfg, env):
    self._t = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self._t[env_ids] = 0.0

  def __call__(
    self,
    env,
    sensor_name: str = "trunk_ground_touch",
    max_time: float = 1.0,
    terrains: tuple[str, ...] = LEDGE_TERRAINS,
  ) -> torch.Tensor:
    found = env.scene[sensor_name].data.found
    touch = found.reshape(found.shape[0], -1).any(dim=1)
    self._t = torch.where(touch, self._t + env.step_dt, torch.zeros_like(self._t))
    return (self._t > max_time) & terrain_in(env, terrains)


def bad_orientation_by_terrain(
  env,
  limit_angle: float,
  ledge_limit_angle: float,
  terrains: tuple[str, ...] = LEDGE_TERRAINS,
) -> torch.Tensor:
  """Tilt past ``ledge_limit_angle`` on the ledge columns (a 65 cm climb pitches
  40-50 deg), past ``limit_angle`` elsewhere (rough en5e4: 60 deg)."""
  g = env.scene["robot"].data.projected_gravity_b
  tilt = torch.acos((-g[:, 2]).clamp(-1.0, 1.0))
  lim = torch.where(terrain_in(env, terrains), ledge_limit_angle, limit_angle)
  return tilt > lim
