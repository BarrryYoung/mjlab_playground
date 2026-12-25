"""MDP terms for the Go2W rough tasks.

- TerrainAwareBucketVelocityCommand: the flat tasks' bucket command everywhere,
  except on the stair columns: there the heading is fixed for the whole episode
  (the spawn heading) and the robot drives straight forward or backward.
- tracking_curriculum: per-episode velocity tracking score by terrain column;
  logs it and, if ``promote`` is on, moves envs up / down a row on it.
- HeadingRoughVelocityCommand + terrain_levels_vel_on: bucket command on flat,
  ANYmal-rough heading command (no vy) elsewhere, promoted on distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.utils.lab_api.math import quat_apply, wrap_to_pi

from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
from mjlab_playground.velocity.mdp.commands import (
  BucketVelocityCommand,
  BucketVelocityCommandCfg,
)
from mjlab_playground.velocity.mdp.rewards import (
  _scaled_std,
  diagonal_gait_v2,
  feet_swing_clearance,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg


class TerrainAwareBucketVelocityCommand(BucketVelocityCommand):
  """Bucket command, with straight heading-held driving on ``straight_terrains``.

  On those columns every resample is vx = +-U(straight_lin_vel_x), vy = 0, and
  wz comes from a P controller on the heading error each step. The heading
  target is set once per episode, to the heading at spawn (+- noise), so the
  robot keeps one line across the tile.

  Also accumulates, per env and per episode, the velocity tracking kernels the
  tracking curriculum scores on (read in its compute, which runs before reset).
  """

  cfg: TerrainAwareBucketVelocityCommandCfg

  def __init__(self, cfg: TerrainAwareBucketVelocityCommandCfg, env) -> None:
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self.straight = torch.zeros(n, dtype=torch.bool, device=dev)
    self._new_episode = torch.zeros(n, dtype=torch.bool, device=dev)
    # The heading is stale inside a reset (pose written, forward() not run), so
    # the target is taken at the next _update_command.
    self._heading_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self._heading_noise = torch.zeros(n, device=dev)
    self.track_lin_sum = torch.zeros(n, device=dev)
    self.track_ang_sum = torch.zeros(n, device=dev)
    self.track_steps = torch.zeros(n, device=dev)

  def reset(self, env_ids):
    self._new_episode[env_ids] = True
    extras = super().reset(env_ids)
    self._new_episode[env_ids] = False
    self.track_lin_sum[env_ids] = 0.0
    self.track_ang_sum[env_ids] = 0.0
    self.track_steps[env_ids] = 0.0
    return extras

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    mask = terrain_in(self._env, cfg.straight_terrains)[env_ids]
    self.straight[env_ids] = mask
    ids = env_ids[mask]
    if len(ids) == 0:
      return
    r = torch.empty(len(ids), device=self.device)
    vx = r.uniform_(*cfg.straight_lin_vel_x)
    back = torch.rand(len(ids), device=self.device) < cfg.straight_backward_prob
    self.vel_command_b[ids, 0] = torch.where(back, -vx, vx)
    self.vel_command_b[ids, 1:] = 0.0
    self.is_standing_env[ids] = False
    self.vel_command_w[ids] = self.vel_command_b[ids]
    new = ids[self._new_episode[ids]]
    if len(new):
      self._heading_noise[new] = torch.empty(len(new), device=self.device).uniform_(
        -cfg.straight_heading_noise, cfg.straight_heading_noise
      )
      self._heading_pending[new] = True

  def _update_command(self) -> None:
    if self._heading_pending.any():
      ids = self._heading_pending.nonzero(as_tuple=False).flatten()
      self.heading_target[ids] = wrap_to_pi(
        self.robot.data.heading_w[ids] + self._heading_noise[ids]
      )
      self._heading_pending[ids] = False
    super()._update_command()
    ids = self.straight.nonzero(as_tuple=False).flatten()
    if len(ids):
      if not self.cfg.straight_hold_heading:
        # Open loop: the policy itself has to go straight (wz command 0).
        self.vel_command_b[ids, 2] = 0.0
        return
      err = wrap_to_pi(self.heading_target[ids] - self.robot.data.heading_w[ids])
      lim = self.cfg.straight_max_yaw_rate
      self.vel_command_b[ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * err, min=-lim, max=lim
      )

  def _update_metrics(self) -> None:
    super()._update_metrics()
    cfg = self.cfg
    cmd = self.vel_command_b
    lin_err = (cmd[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]).square().sum(1)
    ang_err = (cmd[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]).square()
    self.track_lin_sum += torch.exp(-lin_err / cfg.score_lin_std**2)
    self.track_ang_sum += torch.exp(-ang_err / cfg.score_ang_std**2)
    self.track_steps += 1.0


@dataclass(kw_only=True)
class TerrainAwareBucketVelocityCommandCfg(BucketVelocityCommandCfg):
  straight_terrains: tuple[str, ...] = ("stairs_up", "stairs_down")
  straight_lin_vel_x: tuple[float, float] = (0.3, 1.0)
  straight_backward_prob: float = 0.5
  straight_heading_noise: float = math.radians(10.0)
  straight_max_yaw_rate: float = 1.0
  # False: no heading P controller on the straight columns, wz command stays 0.
  straight_hold_heading: bool = True
  # Kernels of the tracking score: the tracking rewards' std (lin 0.5, ang
  # sqrt(0.5)), fixed rather than command-scaled so the score reads the same
  # for slow and fast commands.
  score_lin_std: float = 0.5
  score_ang_std: float = math.sqrt(0.5)

  def build(self, env) -> TerrainAwareBucketVelocityCommand:
    return TerrainAwareBucketVelocityCommand(self, env)


class HeadingRoughVelocityCommand(TerrainAwareBucketVelocityCommand):
  """Bucket command on flat; ANYmal-rough style heading command elsewhere.

  Off ``bucket_terrains`` every resample is vx = U(heading_lin_vel_x), vy = 0,
  a world heading target U(-pi, pi) tracked by the P controller (wz clipped to
  +-heading_max_yaw_rate), standing with ``heading_standing_prob``, held for
  ``heading_resampling_time`` s. The command is kept long and straight so the
  net distance the terrain curriculum measures means something.
  """

  cfg: HeadingRoughVelocityCommandCfg

  def __init__(self, cfg: HeadingRoughVelocityCommandCfg, env) -> None:
    super().__init__(cfg, env)
    self.heading_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    mask = ~terrain_in(self._env, cfg.bucket_terrains)[env_ids]
    self.heading_env[env_ids] = mask
    ids = env_ids[mask]
    if len(ids) == 0:
      return
    n, dev = len(ids), self.device
    self.vel_command_b[ids, 0] = torch.empty(n, device=dev).uniform_(
      *cfg.heading_lin_vel_x
    )
    self.vel_command_b[ids, 1:] = 0.0
    self.heading_target[ids] = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
    self.is_standing_env[ids] = torch.rand(n, device=dev) < cfg.heading_standing_prob
    self.vel_command_w[ids] = self.vel_command_b[ids]
    self.time_left[ids] = cfg.heading_resampling_time

  def _update_command(self) -> None:
    super()._update_command()
    ids = (self.heading_env & ~self.is_standing_env).nonzero(as_tuple=False).flatten()
    if len(ids):
      err = wrap_to_pi(self.heading_target[ids] - self.robot.data.heading_w[ids])
      lim = self.cfg.heading_max_yaw_rate
      self.vel_command_b[ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * err, min=-lim, max=lim
      )


@dataclass(kw_only=True)
class HeadingRoughVelocityCommandCfg(TerrainAwareBucketVelocityCommandCfg):
  straight_terrains: tuple[str, ...] = ()
  bucket_terrains: tuple[str, ...] = ("flat",)
  heading_lin_vel_x: tuple[float, float] = (-1.0, 1.0)
  heading_max_yaw_rate: float = 1.0
  heading_standing_prob: float = 0.02
  heading_resampling_time: float = 10.0

  def build(self, env) -> HeadingRoughVelocityCommand:
    return HeadingRoughVelocityCommand(self, env)


def track_linear_velocity_terrain(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  full_terrains: tuple[str, ...] = ("flat",),
  cmd_scaled: bool = False,
  std_min: float = 0.05,
  scaled_terrains: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """track_linear_velocity_scaled, with the vertical speed error on ``full_terrains``
  and command-scaled std on ``scaled_terrains`` (defaults to ``full_terrains``).
  On stairs, slopes and rough ground the base moves up and down so world/body z error
  is only charged on ``full_terrains``; meanwhile setting ``scaled_terrains`` to include
  rough/slopes keeps tight std_min precision for standing (vx=0) and low-speed control."""
  asset = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  full = terrain_in(env, full_terrains)
  scaled = full if scaled_terrains is None else terrain_in(env, scaled_terrains)
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2]) * full.float()
  s = torch.where(
    scaled, _scaled_std(command[:, :2].norm(dim=1), std, cmd_scaled, std_min), std
  )
  return torch.exp(-xy_error / s**2 - z_error / std**2)


def terrain_levels_vel_on(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  skip_terrains: tuple[str, ...] = ("flat",),
  up_score: float = 0.6,
) -> dict[str, torch.Tensor]:
  """terrain_levels_vel (up: net distance > half a tile; down: < half of the
  commanded distance), with the envs on ``skip_terrains`` left where they are:
  the bucket command there (standing, turning in place) does not travel.
  Promotion also needs the episode's tracking score (as tracking_curriculum)
  >= ``up_score``; demotion is on distance only."""
  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  term = env.command_manager.get_term(command_name)
  command = env.command_manager.get_command(command_name)
  asset = env.scene["robot"]
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )
  n = term.track_steps[env_ids].clamp(min=1)
  score = 0.5 * (term.track_lin_sum[env_ids] + term.track_ang_sum[env_ids]) / n
  move_up = (distance > gen.size[0] / 2) & (score >= up_score)
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  ) & ~move_up
  active = ~terrain_in(env, skip_terrains)[env_ids]
  terrain.update_env_origins(env_ids, move_up & active, move_down & active)
  levels = terrain.terrain_levels.float()
  out = {"mean": levels.mean()}
  for i, name in enumerate(gen.sub_terrains):
    m = terrain.terrain_types == i
    if m.any():
      lv = levels[m]
      out[name] = lv.mean()
      # An env promoted past the top row is put on a random row, so these read
      # the current rows, not how many envs have graduated.
      out[f"{name}_max"] = lv.max()
      out[f"{name}_p50"] = torch.quantile(lv, 0.5)
      out[f"{name}_p90"] = torch.quantile(lv, 0.9)
  return out


def track_angular_velocity_terrain(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  full_terrains: tuple[str, ...] = ("flat",),
  cmd_scaled: bool = False,
  std_min: float = 0.05,
  scaled_terrains: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """track_angular_velocity_scaled, with the roll / pitch rate part on ``full_terrains``
  and command-scaled std on ``scaled_terrains`` (defaults to ``full_terrains``)."""
  asset = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  full = terrain_in(env, full_terrains)
  scaled = full if scaled_terrains is None else terrain_in(env, scaled_terrains)
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  xy_error = xy_error * full.float()
  s = torch.where(scaled, _scaled_std(command[:, 2].abs(), std, cmd_scaled, std_min), std)
  return torch.exp(-z_error / s**2 - xy_error / std**2)


class tracking_curriculum:
  """Per-episode tracking score; logs it by column, optionally moves rows on it.

  score = mean over the episode of (lin kernel + ang kernel) / 2, in [0, 1].
  An episode succeeds if it did not fall and score >= ``up_score``; it fails if
  it fell or score < ``down_score``. With ``promote`` on, success moves the env
  one row up and failure one row down (as terrain_levels_vel does, but on how
  well the command was followed instead of the net distance travelled).
  Episodes shorter than ``min_steps`` are not scored.

  Logged under Curriculum/<term>/: <column>_score, <column>_succ, <column>_fell,
  <column>_level, and the same for "all". Values are running means (EMA over
  episodes, ``ema``) so they are not dominated by whichever envs reset this step.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self._env = env
    gen = env.scene.terrain.cfg.terrain_generator
    self.names = list(gen.sub_terrains)
    self.stats: dict[str, torch.Tensor] = {}

  def _ema(self, key: str, value: torch.Tensor, a: float) -> None:
    old = self.stats.get(key)
    self.stats[key] = value if old is None else (1 - a) * old + a * value

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    promote: bool = False,
    up_score: float = 0.6,
    down_score: float = 0.3,
    min_steps: int = 50,
    fell_term: str = "fell_over",
    ema: float = 0.05,
  ) -> dict[str, torch.Tensor]:
    term = env.command_manager.get_term(command_name)
    terrain = env.scene.terrain
    steps = term.track_steps[env_ids]
    valid = steps >= min_steps
    if valid.any():
      ids = env_ids[valid]
      n = steps[valid]
      score = 0.5 * (term.track_lin_sum[ids] + term.track_ang_sum[ids]) / n
      fell = env.termination_manager.get_term(fell_term)[ids]
      succ = ~fell & (score >= up_score)
      fail = fell | (score < down_score)
      if promote:
        terrain.update_env_origins(ids, succ, fail & ~succ)
      cols = terrain.terrain_types[ids]
      a = ema
      for i, name in enumerate(["all", *self.names]):
        m = torch.ones_like(cols, dtype=torch.bool) if i == 0 else cols == i - 1
        if m.any():
          self._ema(f"{name}_score", score[m].mean(), a)
          self._ema(f"{name}_succ", succ[m].float().mean(), a)
          self._ema(f"{name}_fell", fell[m].float().mean(), a)
    levels = terrain.terrain_levels.float()
    out = dict(self.stats)
    out["all_level"] = levels.mean()
    for i, name in enumerate(self.names):
      m = terrain.terrain_types == i
      if m.any():
        out[f"{name}_level"] = levels[m].mean()
    return out


def flat_ground_mask(
  env: ManagerBasedRlEnv, sensor_name: str, max_std: float
) -> torch.Tensor:
  """[B] bool, True where the terrain under the base is flat: the std of the
  terrain_scan hit heights (rays that miss left out) is below ``max_std`` m."""
  sensor = env.scene[sensor_name]
  data = sensor.data
  b = data.distances.shape[0]
  z = data.hit_pos_w[..., 2].view(b, -1)
  valid = (data.distances.view(b, -1) >= 0).float()
  n = valid.sum(1).clamp(min=1.0)
  mean = (z * valid).sum(1) / n
  var = (((z - mean[:, None]) ** 2) * valid).sum(1) / n
  return var.sqrt() < max_std


class diagonal_gait_v2_gated(diagonal_gait_v2):
  """dgv2 paid on the ``posture_terrains`` columns, and also wherever the ground
  under the base is flat (scan std < ``flat_std``), e.g. a stair tile's centre."""

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    posture_terrains: tuple[str, ...],
    scan_sensor_name: str,
    flat_std: float,
    **kw,
  ):
    on = terrain_in(env, posture_terrains) | flat_ground_mask(
      env, scan_sensor_name, flat_std
    )
    return super().__call__(env, **kw) * on.float()


class diagonal_gait_v2_lift_gated(diagonal_gait_v2):
  """diagonal_gait_v2_gated whose straight branch lets one wheel up briefly (11-27).

  Straight = |vy| + |wz| <= straight_threshold on the dgv2 ground. The old straight
  score is raw = balance ** balance_power * min(c), 0 whenever a wheel is up. Here:
    - no wheel up (contact sensor): raw, as before;
    - one wheel up for <= max_air s: min(mean of the last ``history`` s of raw,
      raw at the last all-down step), so a lift never pays more than staying down
      did and dodging a bad load split by lifting gets nothing;
    - one wheel up longer, or two or more up: 0, as before.
  The ring keeps raw (0 on lift steps), so lifting a fraction f of the time costs
  about f^2 of the score: rare lifts are nearly free, shuffling is not. It only
  advances on straight steps; entering straight (or a reset) refills it with 1
  and clears the last all-down score, so the first lift after entry gets 0
  until a four-wheel step has been seen. The stepping (trot) branch is dgv2's.
  The critic still sees dgv2's 5-value state only (warm-start compatible).
  posture_terrains=None (flat tasks): no terrain gate, every env is on.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = env.num_envs, env.device
    self.hw = max(2, round(cfg.params.get("history", 3.0) / env.step_dt))
    self.hist = torch.ones((n, self.hw), device=dev)
    self.hptr = torch.zeros(n, dtype=torch.long, device=dev)
    self.s_last = torch.zeros(n, device=dev)
    self.was_on = torch.zeros(n, dtype=torch.bool, device=dev)
    self.rows = torch.arange(n, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self.hist[env_ids] = 1.0
    self.hptr[env_ids] = 0
    self.s_last[env_ids] = 0.0
    self.was_on[env_ids] = False

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    posture_terrains: tuple[str, ...] | None = None,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.0,
    history: float = 3.0,
    max_air: float = 0.25,
    **kw,
  ):
    del history  # Read once in __init__.
    old = super().__call__(env, **kw)
    if posture_terrains is None:  # flat tasks: no terrain gate
      on = torch.ones_like(old, dtype=torch.bool)
    else:
      assert scan_sensor_name is not None
      on = terrain_in(env, posture_terrains) | flat_ground_mask(
        env, scan_sensor_name, flat_std
      )
    cmd = env.command_manager.get_command(kw["command_name"])
    assert cmd is not None
    steer = cmd[:, 1].abs() + cmd[:, 2].abs()
    straight = (steer <= kw.get("straight_threshold", 1e-3)) & on

    entered = straight & ~self.was_on
    self.hist[entered] = 1.0
    self.s_last[entered] = 0.0
    self.was_on = straight

    air = env.scene[kw["sensor_name"]].data.current_air_time  # (N, 4)
    up = air > 0.0
    n_up = up.sum(1)
    all_down = n_up == 0
    one_short = (n_up == 1) & ((air * up).amax(1) <= max_air)

    # On straight steps old == raw; push it, advance only those envs.
    slot = self.hist[self.rows, self.hptr]
    self.hist[self.rows, self.hptr] = torch.where(straight, old, slot)
    self.hptr = torch.where(straight, (self.hptr + 1) % self.hw, self.hptr)
    self.s_last = torch.where(straight & all_down, old, self.s_last)
    lift = torch.minimum(self.hist.mean(1), self.s_last)
    zero = torch.zeros_like(old)
    new = torch.where(all_down, old, torch.where(one_short, lift, zero))
    out = torch.where(straight, new, old)

    log = env.extras["log"]
    m = straight.float()
    k = m.sum().clamp(min=1)
    log["Metrics/dgv2l_lift_frac"] = ((n_up > 0).float() * m).sum() / k
    log["Metrics/dgv2l_lift_paid_frac"] = (one_short.float() * m).sum() / k
    log["Metrics/dgv2l_straight_score"] = (new * m).sum() / k
    log["Metrics/dgv2l_hist_mean"] = (self.hist.mean(1) * m).sum() / k
    return out * on.float()


def vx_step_alpha(
  env: ManagerBasedRlEnv,
  alpha0: float,
  alpha1: float,
  ramp_start: int,
  ramp_end: int,
  relative: bool = False,
) -> float:
  """Linear schedule on env.common_step_counter (env steps; 24 per PPO iteration),
  alpha0 before ramp_start, alpha1 after ramp_end. When ``relative=True``, counts
  steps elapsed since this process started (so resume does not skip the ramp)."""
  t = env.common_step_counter
  if relative:
    t0 = getattr(env, "_run_step_t0", None)
    if t0 is None:
      t0 = t
      env._run_step_t0 = t0
    t = t - t0
  if ramp_end <= ramp_start:
    return alpha1 if t >= ramp_end else alpha0
  f = min(max((t - ramp_start) / (ramp_end - ramp_start), 0.0), 1.0)
  return alpha0 + (alpha1 - alpha0) * f


class diagonal_gait_v2_vxstep(diagonal_gait_v2_lift_gated):
  """dgv2 lift-gated with the trot also asked for on vx-only driving (12-02).

  vx-moving = |vy| + |wz| <= straight_threshold and |vx| >= vx_step_min. There:
  score = alpha * gait + (1 - alpha) * end, end = the lift-gated straight score
  (end_mode "lift") or 0 (end_mode "free": nothing asked once the trot is off).
  Standing and steering are as in diagonal_gait_v2_lift_gated. alpha follows
  vx_step_alpha (alpha0 = alpha1 = 1: always trot). Stage A trains alpha 1, stage
  B anneals it from a stage-A checkpoint.
  """

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    vx_step_min: float = 0.2,
    alpha0: float = 1.0,
    alpha1: float = 1.0,
    ramp_start: int = 0,
    ramp_end: int = 0,
    end_mode: str = "lift",
    relative_step: bool = False,
    **kw,
  ):
    out = super().__call__(env, **kw)
    cmd = env.command_manager.get_command(kw["command_name"])
    assert cmd is not None
    steer = cmd[:, 1].abs() + cmd[:, 2].abs()
    vxm = (steer <= kw.get("straight_threshold", 1e-3)) & (cmd[:, 0].abs() >= vx_step_min)
    a = vx_step_alpha(env, alpha0, alpha1, ramp_start, ramp_end, relative=relative_step)
    assert end_mode in ("lift", "free"), end_mode
    end = out if end_mode == "lift" else torch.zeros_like(out)
    r = torch.where(vxm, a * self.last_gait + (1.0 - a) * end, out)
    log = env.extras["log"]
    m = vxm.float()
    log["Metrics/vxstep_alpha"] = torch.tensor(a, device=out.device)
    log["Metrics/vxstep_gait"] = (self.last_gait * m).sum() / m.sum().clamp(min=1)
    return r


class feet_swing_clearance_vxstep(feet_swing_clearance):
  """feet_swing_clearance also paid on vx-only driving (|vx| >= vx_step_min), scaled
  by the same alpha schedule as diagonal_gait_v2_vxstep (12-02)."""

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    target_clearance: float,
    command_name: str,
    command_threshold: float,
    vx_step_min: float = 0.2,
    alpha0: float = 1.0,
    alpha1: float = 1.0,
    ramp_start: int = 0,
    ramp_end: int = 0,
    posture_terrains: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    contact_sensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    clearance = env.scene[height_sensor_name].data.heights[:, self.perm] - self.radius
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air, torch.maximum(self.peak_heights, clearance), self.peak_heights
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    steer = torch.abs(command[:, 1]) + torch.abs(command[:, 2])
    a = vx_step_alpha(env, alpha0, alpha1, ramp_start, ramp_end)
    vxm = (steer <= command_threshold) & (command[:, 0].abs() >= vx_step_min)
    active = (steer > command_threshold).float() + a * vxm.float()
    if posture_terrains is not None:
      active = active * terrain_in(env, posture_terrains).float()
    error = self.peak_heights / target_clearance - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    env.extras["log"]["Metrics/peak_clearance_mean"] = torch.sum(
      self.peak_heights * first_contact.float()
    ) / torch.clamp(num_landings, min=1)
    self.peak_heights = torch.where(
      first_contact, torch.zeros_like(self.peak_heights), self.peak_heights
    )
    return cost


def _vx_moving(cmd: torch.Tensor, straight_threshold: float, vx_min: float) -> torch.Tensor:
  steer = cmd[:, 1].abs() + cmd[:, 2].abs()
  return (steer <= straight_threshold) & (cmd[:, 0].abs() >= vx_min)


class grf_total_dev:
  """(|sum wheel normal force / its own ~ema_s running mean - 1| - deadband)_+ clipped to
  clip, squared, on vx-only driving (12-03: E2 loaded the about-to-lift diagonal and
  pushed off at 1.8x body weight before each step, then slammed the other diagonal ->
  a "charge then burst" step). Normalised by a running mean (not the nominal weight):
  the sensor under-reads multi-contact wheels and base mass is randomised. Negative weight."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.mean = torch.zeros(env.num_envs, device=env.device)
    self.step_dt = env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.mean[slice(None) if env_ids is None else env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    ema_s: float = 1.0,
    deadband: float = 0.15,
    clip: float = 1.5,
    straight_threshold: float = 1e-3,
    vx_min: float = 0.2,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    f = env.scene[sensor_name].data.force
    assert f is not None
    tot = (-f[..., 2]).sum(1)
    fresh = self.mean <= 0.0
    if fresh.any():  # start from the true weight (mass x g), the sensor's own level is learned below
      w = env.sim.model.body_mass
      w = (w.sum(-1) if w.ndim == 2 else w.sum().expand(env.num_envs)) * 9.81
      self.mean = torch.where(fresh, w.to(self.mean.dtype), self.mean)
    a = min(self.step_dt / ema_s, 1.0)
    # clamp what goes into the mean so reset drops / landing spikes do not drag it
    self.mean = (1.0 - a) * self.mean + a * torch.minimum(torch.maximum(tot, 0.5 * self.mean), 1.5 * self.mean)
    ratio = tot / self.mean.clamp(min=1.0)
    dev = ((ratio - 1.0).abs() - deadband).clamp(min=0.0, max=clip)
    m = _vx_moving(cmd, straight_threshold, vx_min).float()
    log = env.extras["log"]
    k = m.sum().clamp(min=1)
    log["Metrics/grf_ratio_max"] = (ratio * m).max()
    log["Metrics/grf_out_frac"] = ((dev > 0).float() * m).sum() / k
    return dev.square() * m


class soft_takeoff:
  """At each liftoff (wheel contact 1 -> 0) on vx-only driving: (max normal force of that
  wheel over the last hist steps / mean per-wheel load)^2, summed over wheels (12-03: E2/S1
  kept the full load, even pushed 1.1-1.2x, on the leg until the step it left the ground,
  then flipped the calf torque +5 -> -3 N.m in 20 ms = the "burst"; a natural step unloads
  first). Mirror of soft_landing. Mean load: running mean of the total force / 4 (same
  clamped EMA as grf_total_dev). Use a negative weight."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    self.hist = int(cfg.params.get("hist", 3))
    self.fh = torch.zeros(n, self.hist, 4, device=dev)
    self.prev = torch.ones(n, 4, dtype=torch.bool, device=dev)
    self.mean = torch.zeros(n, device=dev)
    self.step_dt = env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.fh[ids] = 0.0
    self.prev[ids] = True
    self.mean[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    hist: int = 3,
    ema_s: float = 1.0,
    straight_threshold: float = 1e-3,
    vx_min: float = 0.2,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    data = env.scene[sensor_name].data
    assert data.force is not None
    fz = (-data.force[..., 2]).clamp(min=0.0)  # (N, 4)
    tot = fz.sum(1)
    fresh = self.mean <= 0.0
    if fresh.any():
      w = env.sim.model.body_mass
      w = (w.sum(-1) if w.ndim == 2 else w.sum().expand(env.num_envs)) * 9.81
      self.mean = torch.where(fresh, w.to(self.mean.dtype), self.mean)
    a = min(self.step_dt / ema_s, 1.0)
    self.mean = (1.0 - a) * self.mean + a * torch.minimum(torch.maximum(tot, 0.5 * self.mean), 1.5 * self.mean)
    down = data.found > 0
    lift = self.prev & ~down  # (N, 4)
    load = self.fh.max(1).values / (self.mean / 4.0).clamp(min=1.0)[:, None]  # before this step
    cost = (load.square() * lift.float()).sum(1)
    self.fh = torch.cat([self.fh[:, 1:], fz[:, None]], 1)
    self.prev = down
    m = _vx_moving(cmd, straight_threshold, vx_min).float()
    nl = (lift.float() * m[:, None]).sum()
    env.extras["log"]["Metrics/takeoff_load"] = (load * lift.float() * m[:, None]).sum() / nl.clamp(min=1)
    return cost * m


class leg_tau_rate:
  """sum over the 12 leg joints (hip / thigh / calf, not wheels) of (d tau / dt / scale)^2,
  tau = actuator force, on vx-only driving (12-03: each step flipped the calf torque
  +5 -> -3 N.m within 20-40 ms (~290 N.m/s vs Q3 150) = the "charge then burst" look;
  action_rate -0.1 halved it but also slowed the wheels -> yaw drift). Negative weight."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    robot = env.scene["robot"]
    self.j = torch.tensor(
      [robot.joint_names.index(f"{l}_{k}_joint") for l in ("FR", "FL", "RR", "RL") for k in ("hip", "thigh", "calf")],
      device=env.device,
    )
    self.prev = torch.zeros(env.num_envs, len(self.j), device=env.device)
    self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    self.step_dt = env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.fresh[slice(None) if env_ids is None else env_ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    scale: float = 100.0,
    dead: float = 0.0,
    straight_threshold: float = 1e-3,
    vx_min: float = 0.2,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    tau = env.scene["robot"].data.qfrc_actuator[:, self.j]
    rate = (tau - self.prev) / self.step_dt
    # dead (N.m/s): rates below it are free (12-03: a plain dense penalty >= 0.05 made the policy stop stepping)
    cost = ((rate.abs() - dead).clamp(min=0.0) / scale).square().sum(1) * (~self.fresh).float()
    self.prev = tau.clone()
    self.fresh[:] = False
    m = _vx_moving(cmd, straight_threshold, vx_min).float()
    k = m.sum().clamp(min=1)
    env.extras["log"]["Metrics/leg_tau_rate_max"] = (rate.abs().max(1).values * m).sum() / k
    return cost * m


def soft_landing_vx(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  straight_threshold: float = 1e-3,
  vx_min: float = 0.2,
  posture_terrains: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """mjlab soft_landing (sum of |F| of wheels touching down this step) only on vx-only
  driving (12-03: the ungated term cost lateral tracking, vy error .019 -> .029 and W4
  without it .047 -> .028: a wheel can't roll sideways, so vy needs small side hops,
  each one paid a landing penalty). Negative weight."""
  from mjlab.tasks.velocity.mdp.rewards import soft_landing

  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  mask = _vx_moving(cmd, straight_threshold, vx_min)
  if posture_terrains is not None:
    mask = mask & terrain_in(env, posture_terrains)
  return soft_landing(env, sensor_name) * mask.float()


def action_rate_vx(
  env: ManagerBasedRlEnv,
  command_name: str,
  straight_threshold: float = 1e-3,
  vx_min: float = 0.2,
) -> torch.Tensor:
  """action_rate_l2 only on vx-only driving (12-03: global action_rate -0.2 took the burst
  out of the step (calf dtau/dt 290 -> 155-180) but doubled vy tracking error; the steps
  only happen on vx-only driving). Use a negative weight on top of the global -0.01."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  am = env.action_manager
  r = torch.sum(torch.square(am.action - am.prev_action), dim=1)
  return r * _vx_moving(cmd, straight_threshold, vx_min).float()


def swing_leg_vel(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  straight_threshold: float = 1e-3,
  vx_min: float = 0.2,
) -> torch.Tensor:
  """sum of thigh^2 + calf^2 joint speed (rad/s) of legs whose wheel is off the ground,
  on vx-only driving (12-02 evening: make the K1 double step slower; use a negative weight)."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  robot = env.scene["robot"]
  sensor = env.scene[sensor_name]
  names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
  idx = torch.tensor(
    [[robot.joint_names.index(f"{l}_{j}_joint") for j in ("thigh", "calf")] for l in names],
    device=env.device,
  )  # (4 feet, 2)
  qd = robot.data.joint_vel[:, idx.flatten()].view(-1, len(names), 2)
  up = (sensor.data.found == 0).float()
  r = (qd.square().sum(-1) * up).sum(-1)
  return r * _vx_moving(cmd, straight_threshold, vx_min).float()


class diag_swing_vxstep:
  """Dense trot shaping on vx-only driving (12-02): per step, 1 when exactly one
  diagonal is in the air and the other down, times q of that air time
  (exp(-((t - target) / sigma)^2) once t > target, else 1, so short holds are not
  cut and long holds fade). x the vx_step_alpha schedule. dgv2's trot score is
  ~0 until the trot is nearly right, so stage A never found it on vx alone."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor = env.scene[cfg.params["sensor_name"]]
    names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
    self.diag_a = [names.index("FL"), names.index("RR")]
    self.diag_b = [names.index("FR"), names.index("RL")]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    target_air: float = 0.25,
    air_sigma: float = 0.1,
    straight_threshold: float = 1e-3,
    vx_step_min: float = 0.2,
    alpha0: float = 1.0,
    alpha1: float = 1.0,
    ramp_start: int = 0,
    ramp_end: int = 0,
    relative_step: bool = False,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    data = env.scene[sensor_name].data
    air = data.current_air_time
    assert air is not None
    up = data.found == 0
    a, b = self.diag_a, self.diag_b
    a_up = up[:, a].all(1) & ~up[:, b].any(1)
    b_up = up[:, b].all(1) & ~up[:, a].any(1)
    t = torch.where(a_up, air[:, a].min(1).values, air[:, b].min(1).values)
    q = torch.where(t > target_air, torch.exp(-torch.square((t - target_air) / air_sigma)), 1.0)
    state = (a_up | b_up).float() * q
    m = _vx_moving(cmd, straight_threshold, vx_step_min)
    al = vx_step_alpha(env, alpha0, alpha1, ramp_start, ramp_end, relative=relative_step)
    mf = m.float()
    env.extras["log"]["Metrics/diag_swing_vx"] = (state * mf).sum() / mf.sum().clamp(min=1)
    return state * mf * al


class straight_lift_quality:
  """Per landing on vx-only driving (12-02, "natural lift" route): a wheel that was
  up for t pays bump(t) = exp(-((t - target) / sigma)^2) minus flick_cost if
  t < flick_max. Lifts stay optional (nothing paid without one); a 40-60 ms
  flick costs, a ~0.2 s step earns."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    target_air: float = 0.2,
    air_sigma: float = 0.07,
    flick_max: float = 0.1,
    flick_cost: float = 1.0,
    straight_threshold: float = 1e-3,
    vx_min: float = 0.2,
    bump_gain: float = 1.0,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    sensor = env.scene[sensor_name]
    t = sensor.data.last_air_time
    assert t is not None
    land = sensor.compute_first_contact(dt=self.step_dt).float()
    val = bump_gain * torch.exp(-torch.square((t - target_air) / air_sigma)) - flick_cost * (t < flick_max).float()
    m = _vx_moving(cmd, straight_threshold, vx_min).float()
    r = (val * land).sum(1) * m
    log = env.extras["log"]
    nl = (land.sum(1) * m).sum()
    log["Metrics/vx_landings_per_s"] = nl / m.sum().clamp(min=1) / self.step_dt
    log["Metrics/vx_flick_frac"] = ((t < flick_max).float() * land * m[:, None]).sum() / nl.clamp(min=1)
    return r


class hip_vel_straight:
  """sum of hip (abduction) joint velocity^2 on vx-only driving: the snap is a
  ~100 deg/s hip swing; a natural lift mostly uses thigh / calf."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    robot = env.scene["robot"]
    self.ids = [robot.joint_names.index(f"{l}_hip_joint") for l in ("FR", "FL", "RR", "RL")]

  def __call__(
    self, env: ManagerBasedRlEnv, command_name: str, straight_threshold: float = 1e-3, vx_min: float = 0.2
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    qd = env.scene["robot"].data.joint_vel[:, self.ids]
    return torch.square(qd).sum(1) * _vx_moving(cmd, straight_threshold, vx_min).float()


class feet_swing_clearance_gated(feet_swing_clearance):
  """feet_swing_clearance with the same gate as diagonal_gait_v2_gated."""

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    posture_terrains: tuple[str, ...],
    scan_sensor_name: str,
    flat_std: float,
    **kw,
  ):
    on = terrain_in(env, posture_terrains) | flat_ground_mask(
      env, scan_sensor_name, flat_std
    )
    return super().__call__(env, **kw) * on.float()


class hip_splay_zone:
  """Hip-angle dead zone (11-26), positive value, use a negative weight.

  out = side * (q_hip - q_default), + = foot away from the body (side +1 on the
  left legs, -1 on the right: +q moves the foot to +y). Per hip:
    - out in [-inward_tol, 0]: 0 (tucked in a little is fine);
    - out > 0 (splayed past the default): outward_scale * out^2;
    - out < -inward_tol: (out + inward_tol)^2.
  Summed over the 4 hips. Paid only where |vy| + |wz| < step_threshold (vx-only or
  standing, the hip_torques_l2 gate) and on the dgv2 ground (``posture_terrains``
  or a flat scan under the base), so stair tiles stay free.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_hip_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    dev = env.device
    self.joint_ids = torch.tensor(ids, device=dev, dtype=torch.long)
    self.side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=dev)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    inward_tol: float,
    outward_scale: float,
    step_threshold: float,
    posture_terrains: tuple[str, ...] | None,
    scan_sensor_name: str | None,
    flat_std: float,
    asset_name: str = "robot",
    outward_tol_rear: float = 0.0,
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    q = asset.data.joint_pos[:, self.joint_ids]
    q0 = asset.data.default_joint_pos[:, self.joint_ids]
    out = self.side * (q - q0)
    # 12-02: rear hips may splay outward_tol_rear (rad) free -- the toe-out rest point
    # (~2-3 deg in sim); the outward cost made the policy yank the hip back.
    tol = torch.tensor([0.0, 0.0, outward_tol_rear, outward_tol_rear], device=out.device)
    over = torch.clamp(out - tol, min=0.0)
    under = torch.clamp(-out - inward_tol, min=0.0)
    cost = (outward_scale * over.square() + under.square()).sum(1)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    straight = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    if posture_terrains is None:  # flat tasks: no terrain gate
      on = straight
    else:
      assert scan_sensor_name is not None
      on = straight & (
        terrain_in(env, posture_terrains)
        | flat_ground_mask(env, scan_sensor_name, flat_std)
      )
    log = env.extras["log"]
    log["Metrics/hip_out_max_deg"] = torch.rad2deg(out.max(1).values).mean()
    log["Metrics/hip_in_min_deg"] = torch.rad2deg(out.min(1).values).mean()
    return cost * on.float()


class thigh_zone:
  """Thigh-angle zone (12-02), the thigh counterpart of hip_splay_zone; positive
  value, use a negative weight.

  dev = q_thigh - q_default; cost = sum over the 4 thighs of
  forward_scale * max(dev, 0)^2 + backward_scale * max(-dev, 0)^2 (rad^2).
  Same gate as hip_splay_zone: paid only where |vy| + |wz| < step_threshold
  (vx-only or standing). If the thighs hold the default, the calves should too:
  a calf moving alone changes the wheel height and the whole posture.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_thigh_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    forward_scale: float,
    backward_scale: float,
    step_threshold: float,
    asset_name: str = "robot",
    posture_terrains: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    dev = (
      asset.data.joint_pos[:, self.joint_ids]
      - asset.data.default_joint_pos[:, self.joint_ids]
    )
    cost = (
      forward_scale * torch.clamp(dev, min=0.0).square()
      + backward_scale * torch.clamp(-dev, min=0.0).square()
    ).sum(1)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    on = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    if posture_terrains is not None:
      on = on & terrain_in(env, posture_terrains)
    log = env.extras["log"]
    log["Metrics/thigh_dev_absmax_deg"] = torch.rad2deg(dev.abs().max(1).values).mean()
    return cost * on.float()


class calf_zone(thigh_zone):
  """thigh_zone on the 4 calves (12-02: C1 drives with the RR calf ~9 deg off)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_calf_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  def __call__(self, env: ManagerBasedRlEnv, **kw) -> torch.Tensor:  # type: ignore[override]
    log = env.extras["log"]
    prev = log.get("Metrics/thigh_dev_absmax_deg")
    out = super().__call__(env, **kw)
    log["Metrics/calf_dev_absmax_deg"] = log["Metrics/thigh_dev_absmax_deg"]
    if prev is None:
      del log["Metrics/thigh_dev_absmax_deg"]
    else:
      log["Metrics/thigh_dev_absmax_deg"] = prev
    return out


def _spawn_heading(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[B] world heading at the start of the episode, latched on the first steps.

  The reward manager runs before the reset of a step, the observation manager
  after it, so a fresh env is seen with episode_length_buf 0 (obs) and 1
  (reward): latch on <= 1, shared by the reward and the critic observation."""
  heading = env.scene["robot"].data.heading_w
  if not hasattr(env, "_spawn_heading_ref"):
    env._spawn_heading_ref = heading.clone()
  ref = env._spawn_heading_ref
  fresh = env.episode_length_buf <= 1
  if fresh.any():
    ref[fresh] = heading[fresh]
  return ref


def heading_drift_penalty(
  env: ManagerBasedRlEnv, terrains: tuple[str, ...], tolerance: float = 0.8
) -> torch.Tensor:
  """min(|heading - spawn heading| / tolerance, 1) on ``terrains``, else 0.

  Use with a negative weight. A pure penalty, bounded by the weight: standing
  still never pays more than walking a little crooked."""
  err = wrap_to_pi(env.scene["robot"].data.heading_w - _spawn_heading(env)).abs()
  return torch.clamp(err / tolerance, max=1.0) * terrain_in(env, terrains).float()


def heading_error_from_spawn(
  env: ManagerBasedRlEnv, terrains: tuple[str, ...]
) -> torch.Tensor:
  """[B, 1] signed heading error from the spawn heading (rad) on ``terrains``,
  0 elsewhere. Critic only: the actor cannot see the spawn heading."""
  err = wrap_to_pi(env.scene["robot"].data.heading_w - _spawn_heading(env))
  return (err * terrain_in(env, terrains).float()).unsqueeze(-1)


def _wheel_legs(env: ManagerBasedRlEnv, sensor_name: str) -> tuple[list[str], list[str]]:
  """Legs and global wheel geom names in the contact sensor's slot order."""
  sensor = env.scene[sensor_name]
  entity = sensor.cfg.primary.entity
  prim = [s.primary_name for s in sensor._slots if s.field_name == "found"]
  return [p.split("_")[0] for p in prim], [f"{entity}/{p}" for p in prim]


class lateral_wheel_pull:
  """Pull one wheel straight out sideways for a short time (11-27), mode="step".

  Per env: cooldown U(cooldown_s) -> on a straight step (|vy| + |wz| <
  step_threshold) pick one wheel on the ground at random -> force = mu * |F_contact|
  + U(extra_force) N, mu the env's friction on that wheel, so every pull just
  breaks the wheel loose (a fixed force either does nothing on mu 1.0 or throws the
  wheel 20 cm on mu 0.3: sim test 11-27). Held U(duration_s), then off and a new
  cooldown. The force is horizontal, along the base heading's lateral axis, away
  from the body (left legs +y), at the wheel center, recomputed every step from the
  heading, so wheel camber or spin never tilts it. The pull also stops once the
  wheel has moved U(max_move) m outward relative to the base: past the friction
  limit the extra force throws the light leg fast (17 cm mean, 30 cm p90 at
  0.1-0.3 s without this cap, 11-27 smoke test).

  Sets ``env._lat_pull_mask`` (N, 4, contact-sensor order): the pulled wheel,
  during the pull and ``grace_s`` after, which wheel_lateral_slip leaves out.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    import mujoco

    p = cfg.params
    self.asset = env.scene[p.get("asset_name", "robot")]
    legs, geoms = _wheel_legs(env, p["sensor_name"])
    ids, names = self.asset.find_bodies(
      [f"{leg}_wheel_link" for leg in legs], preserve_order=True
    )
    assert list(names) == [f"{leg}_wheel_link" for leg in legs], names
    self.body_ids = list(ids)
    m = env.sim.mj_model
    self.geom_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in geoms]
    assert -1 not in self.geom_ids, geoms
    n, dev = env.num_envs, env.device
    self.dev = dev
    self.side = torch.tensor(
      [1.0 if leg[1] == "L" else -1.0 for leg in legs], device=dev
    )
    self.step_dt = env.step_dt
    self.rows = torch.arange(n, device=dev)
    lo, hi = p["cooldown_s"]
    self.cool = torch.rand(n, device=dev) * (hi - lo) + lo
    self.left = torch.zeros(n, device=dev)
    self.grace = torch.zeros(n, device=dev)
    self.active = torch.zeros(n, dtype=torch.bool, device=dev)
    self.wheel = torch.zeros(n, dtype=torch.long, device=dev)
    self.mag = torch.zeros(n, device=dev)
    self.start = torch.zeros(n, device=dev)
    self.target = torch.zeros(n, device=dev)
    self.cooldown_s = p["cooldown_s"]
    env._lat_pull_mask = torch.zeros((n, len(legs)), dtype=torch.bool, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.active[env_ids] = False
    self.left[env_ids] = 0.0
    self.grace[env_ids] = 0.0
    lo, hi = self.cooldown_s
    k = self.cool[env_ids].shape[0]
    self.cool[env_ids] = torch.rand(k, device=self.dev) * (hi - lo) + lo

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    sensor_name: str,
    command_name: str,
    cooldown_s: tuple[float, float],
    duration_s: tuple[float, float],
    extra_force: tuple[float, float],
    max_move: tuple[float, float] = (0.02, 0.08),
    step_threshold: float = 0.05,
    grace_s: float = 0.1,
    asset_name: str = "robot",
  ) -> None:
    del env_ids, asset_name  # step event: all envs; asset read in __init__.
    dt = self.step_dt
    q = self.asset.data.root_link_quat_w
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    sy, cy = torch.sin(yaw), torch.cos(yaw)
    d = (
      self.asset.data.body_link_pos_w[:, self.body_ids, :2]
      - self.asset.data.root_link_pos_w[:, None, :2]
    )
    out = (-sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]) * self.side  # (N, 4)
    out_sel = out[self.rows, self.wheel]
    self.left = torch.where(self.active, self.left - dt, self.left)
    self.cool = torch.where(self.active, self.cool, self.cool - dt)
    self.grace = (self.grace - dt).clamp(min=0.0)
    expired = self.active & (
      (self.left <= 0.0) | (out_sel - self.start >= self.target)
    )
    if expired.any():
      lo, hi = cooldown_s
      k = int(expired.sum())
      self.cool[expired] = torch.rand(k, device=self.dev) * (hi - lo) + lo
      self.grace[expired] = grace_s
      self.active &= ~expired

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    straight = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    sensor = env.scene[sensor_name]
    down = sensor.data.found > 0  # (N, 4)
    go = ~self.active & (self.cool <= 0.0) & straight & down.any(1)
    if go.any():
      ids = go.nonzero(as_tuple=False).squeeze(-1)
      k = len(ids)
      wheel = (torch.rand(k, down.shape[1], device=self.dev) * down[ids]).argmax(1)
      fn = sensor.data.force[ids, wheel].norm(dim=-1)
      gf = env.sim.model.geom_friction
      gid = torch.tensor(self.geom_ids, device=self.dev)[wheel]
      mu = gf[ids, gid, 0] if gf.dim() == 3 else gf[gid, 0]
      lo, hi = extra_force
      self.mag[ids] = mu * fn + torch.rand(k, device=self.dev) * (hi - lo) + lo
      lo, hi = duration_s
      self.left[ids] = torch.rand(k, device=self.dev) * (hi - lo) + lo
      self.wheel[ids] = wheel
      self.start[ids] = out[ids, wheel]
      lo, hi = max_move
      self.target[ids] = torch.rand(k, device=self.dev) * (hi - lo) + lo
      self.active[ids] = True
      self.grace[ids] = 0.0

    s = self.mag * self.side[self.wheel] * self.active.float()
    f = torch.zeros((env.num_envs, len(self.body_ids), 3), device=self.dev)
    f[self.rows, self.wheel, 0] = -sy * s
    f[self.rows, self.wheel, 1] = cy * s
    self.asset.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=self.body_ids)

    mask = torch.zeros_like(env._lat_pull_mask)
    mask[self.rows, self.wheel] = self.active | (self.grace > 0.0)
    env._lat_pull_mask = mask
    log = env.extras["log"]
    log["Metrics/lat_pull_active_frac"] = self.active.float().mean()
    log["Metrics/lat_pull_force_mean"] = (self.mag * self.active).sum() / self.active.sum().clamp(min=1)


class wheel_lateral_slip:
  """Sideways scrub of the wheels on the ground (11-27), positive, negative weight.

  Per wheel: v = velocity of the wheel center (the ``<leg>_wheel`` site), a =
  the wheel's axle (its body y axis, unchanged by spin), slip = v . a: rolling
  costs nothing, dragging the wheel sideways does. Sum of slip^2 over wheels on
  the ground, on straight steps (|vy| + |wz| < step_threshold; turning in place
  scrubs by design). A wheel lateral_wheel_pull is pulling (``env._lat_pull_mask``)
  is left out. foot_slip cannot be used: it charges the whole xy velocity of the
  wheel center, i.e. driving.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.asset = env.scene[p.get("asset_name", "robot")]
    legs, _ = _wheel_legs(env, p["sensor_name"])
    ids, names = self.asset.find_bodies(
      [f"{leg}_wheel_link" for leg in legs], preserve_order=True
    )
    assert list(names) == [f"{leg}_wheel_link" for leg in legs], names
    self.body_ids = list(ids)
    sids, snames = self.asset.find_sites(
      [f"{leg}_wheel" for leg in legs], preserve_order=True
    )
    assert list(snames) == [f"{leg}_wheel" for leg in legs], snames
    self.site_ids = list(sids)
    self.y = torch.tensor([0.0, 1.0, 0.0], device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    step_threshold: float = 0.05,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    del asset_name
    quat = self.asset.data.body_link_quat_w[:, self.body_ids]  # (N, 4, 4)
    axle = quat_apply(quat, self.y.expand(quat.shape[:-1] + (3,)))
    v = self.asset.data.site_lin_vel_w[:, self.site_ids]
    slip = (v * axle).sum(-1)  # (N, 4)
    down = env.scene[sensor_name].data.found > 0
    mask = getattr(env, "_lat_pull_mask", None)
    keep = down & ~mask if mask is not None else down
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    straight = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    k = keep & straight[:, None]
    env.extras["log"]["Metrics/wheel_lat_slip_mean"] = (slip.abs() * k).sum() / k.sum().clamp(min=1)
    return (slip.square() * keep).sum(1) * straight.float()


class wheel_pair_slip:
  """Front or rear wheel pair slips, then sticks (11-27), mode="step".

  Per env: cooldown U(cooldown_s) -> on a vx-only step (|vy| + |wz| < step_threshold,
  |vx| >= min_vx) pick the front or the rear pair (50/50), both wheels on the ground
  -> their friction goes to slip_mu (ramp over ramp_s, 0 = at once) for U(slip_s) s,
  so the legs splay under the robot's own weight (no push), then to lock_mu for
  U(lock_s) s, so the wheels stay where they slid to and sliding them back in is
  not an option, then back to the env's own value. Ends early (friction restored)
  as soon as the command is no longer vx-only. Why the lock: with the env's own
  (often low) friction restored right after the slip, the legs just slid back.

  Sets ``env._lat_pull_mask`` (N, 4, contact-sensor order) for the slipping pair,
  during the window and ``grace_s`` after, which wheel_lateral_slip leaves out.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    import mujoco

    p = cfg.params
    legs, geoms = _wheel_legs(env, p["sensor_name"])
    m = env.sim.mj_model
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in geoms]
    assert -1 not in gid, geoms
    front = [i for i, leg in enumerate(legs) if leg[0] == "F"]
    rear = [i for i, leg in enumerate(legs) if leg[0] == "R"]
    assert len(front) == 2 and len(rear) == 2, legs
    n, dev = env.num_envs, env.device
    self.env, self.dev, self.step_dt = env, dev, env.step_dt
    self.pair_w = torch.tensor([front, rear], device=dev)  # (2, 2) contact slots
    self.pair_g = torch.tensor([[gid[i] for i in front], [gid[i] for i in rear]], device=dev)
    self.rows = torch.arange(n, device=dev)
    self.cooldown_s = p["cooldown_s"]
    self.grace_s = p.get("grace_s", 0.1)
    lo, hi = self.cooldown_s
    self.cool = torch.rand(n, device=dev) * (hi - lo) + lo
    self.t = torch.zeros(n, device=dev)
    self.dur = torch.zeros(n, device=dev)  # slip phase
    self.lock = torch.zeros(n, device=dev)  # lock phase
    self.grace = torch.zeros(n, device=dev)
    self.active = torch.zeros(n, dtype=torch.bool, device=dev)
    self.pair = torch.zeros(n, dtype=torch.long, device=dev)
    self.mu0 = torch.zeros(n, 2, device=dev)
    self.cur = torch.zeros(n, 2, device=dev)  # last friction this term wrote
    env._lat_pull_mask = torch.zeros((n, len(legs)), dtype=torch.bool, device=dev)

  def _set(self, ids: torch.Tensor, mu: torch.Tensor) -> None:
    gf = self.env.sim.model.geom_friction
    gf[ids[:, None], self.pair_g[self.pair[ids]], 0] = mu
    self.cur[ids] = mu

  def _end(self, mask: torch.Tensor) -> None:
    if mask.any():
      ids = mask.nonzero(as_tuple=False).squeeze(-1)
      self._set(ids, self.mu0[ids])
      lo, hi = self.cooldown_s
      self.cool[ids] = torch.rand(len(ids), device=self.dev) * (hi - lo) + lo
      self.grace[ids] = self.grace_s
      self.active[ids] = False

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    sel = torch.zeros_like(self.active)
    sel[slice(None) if env_ids is None else env_ids] = True
    hit = self.active & sel
    if hit.any():
      # Reset-mode events (friction randomization) run before this; only undo the
      # slip where the friction is still the value this term wrote.
      ids = hit.nonzero(as_tuple=False).squeeze(-1)
      gf = self.env.sim.model.geom_friction
      g = self.pair_g[self.pair[ids]]
      mine = torch.isclose(gf[ids[:, None], g, 0], self.cur[ids])
      gf[ids[:, None], g, 0] = torch.where(mine, self.mu0[ids], gf[ids[:, None], g, 0])
    self.active &= ~sel
    self.grace[sel] = 0.0
    lo, hi = self.cooldown_s
    self.cool[sel] = torch.rand(int(sel.sum()), device=self.dev) * (hi - lo) + lo

  def debug_vis(self, visualizer) -> None:
    """Viewer marker (11-30): a sphere above each wheel of the active pair, blue
    while the friction ramps down (slip), red while it is held high (lock).
    The radius grows with how far the friction is from the env's own value."""
    act = self.active.cpu()
    if not act.any():
      return
    pos = self.env.sim.data.geom_xpos
    for i in visualizer.get_env_indices(self.env.num_envs):
      if not act[i]:
        continue
      locked = bool(self.t[i] + self.step_dt > self.dur[i] + 1e-6)  # as __call__
      color = (0.9, 0.15, 0.1, 0.85) if locked else (0.1, 0.45, 1.0, 0.85)
      for k in range(2):
        mu, mu0 = float(self.cur[i, k]), float(self.mu0[i, k])
        r = 0.03 + 0.03 * min(abs(mu - mu0), 1.0)
        c = pos[i, self.pair_g[self.pair[i], k]].cpu().numpy().copy()
        c[2] += 0.15
        visualizer.add_sphere(c, r, color)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    sensor_name: str,
    command_name: str,
    cooldown_s: tuple[float, float],
    slip_s: tuple[float, float],
    slip_mu: float,
    lock_s: tuple[float, float],
    lock_mu: float,
    ramp_s: float = 0.0,
    min_vx: float = 0.05,
    step_threshold: float = 0.05,
    grace_s: float = 0.1,
    asset_name: str = "robot",
  ) -> None:
    del env_ids, asset_name, cooldown_s, grace_s  # read in __init__
    assert env.sim.model.geom_friction.dim() == 3, "geom_friction must be per-env"
    dt = self.step_dt
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    vx_only = (cmd[:, 1].abs() + cmd[:, 2].abs() < step_threshold) & (
      cmd[:, 0].abs() >= min_vx
    )
    self.grace = (self.grace - dt).clamp(min=0.0)
    self.t = torch.where(self.active, self.t + dt, self.t)
    self.cool = torch.where(self.active, self.cool, self.cool - dt)
    self._end(self.active & ((self.t >= self.dur + self.lock) | ~vx_only))

    down = env.scene[sensor_name].data.found > 0
    pick = (torch.rand(env.num_envs, device=self.dev) < 0.5).long()
    pdown = down[self.rows[:, None], self.pair_w[pick]].all(1)
    go = ~self.active & (self.cool <= 0.0) & vx_only & pdown
    if go.any():
      ids = go.nonzero(as_tuple=False).squeeze(-1)
      self.pair[ids] = pick[ids]
      self.mu0[ids] = env.sim.model.geom_friction[ids[:, None], self.pair_g[pick[ids]], 0]
      lo, hi = slip_s
      self.dur[ids] = torch.rand(len(ids), device=self.dev) * (hi - lo) + lo
      lo, hi = lock_s
      self.lock[ids] = torch.rand(len(ids), device=self.dev) * (hi - lo) + lo
      self.t[ids] = 0.0
      self.active[ids] = True
      self.grace[ids] = 0.0
    if self.active.any():
      ids = self.active.nonzero(as_tuple=False).squeeze(-1)
      tt = self.t[ids] + dt  # time at the end of the coming step
      a = (tt / ramp_s).clamp(max=1.0) if ramp_s > 0 else torch.ones_like(tt)
      mu = self.mu0[ids] + (slip_mu - self.mu0[ids]) * a[:, None]
      locked = (tt > self.dur[ids] + 1e-6)[:, None]
      self._set(ids, torch.where(locked, torch.full_like(mu, lock_mu), mu))

    on = self.active | (self.grace > 0.0)
    mask = torch.zeros_like(env._lat_pull_mask)
    mask[self.rows[:, None], self.pair_w[self.pair]] = on[:, None]
    env._lat_pull_mask = mask
    log = env.extras["log"]
    log["Metrics/slip_active_frac"] = self.active.float().mean()
    log["Metrics/slip_lock_frac"] = (self.active & (self.t + dt > self.dur + 1e-6)).float().mean()
    log["Metrics/slip_rear_frac"] = (self.active & (self.pair == 1)).float().sum() / self.active.sum().clamp(min=1)


class straight_heading_hold:
  """Heading drift on a straight segment (12-01), positive value, use a negative weight.

  Flat-task version of heading_drift_penalty: there is no "spawn heading" on flat
  (commands turn), so the reference is the heading at the start of the current
  vx-only segment. A step is straight when |vx| >= min_vx and |vy| + |wz| <
  step_threshold (the hip_torques_l2 gate). The reference is re-latched whenever
  the step is not straight, the vx command changed (a new segment) or the episode
  is fresh. Cost min(|heading - ref| / tolerance, 1) on straight steps, else 0:
  bounded, so standing still never pays more than driving a bit crooked.
  The actor cannot see the reference (as in Straight-H6); it sees its yaw rate.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    self.ref = torch.zeros(n, device=dev)
    self.prev_vx = torch.full((n,), float("nan"), device=dev)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    tolerance: float,
    step_threshold: float,
    min_vx: float,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    heading = env.scene[asset_name].data.heading_w
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    straight = ((cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold) & (
      cmd[:, 0].abs() >= min_vx
    )
    relatch = (~straight) | (cmd[:, 0] != self.prev_vx) | (env.episode_length_buf <= 1)
    self.ref = torch.where(relatch, heading, self.ref)
    self.prev_vx = cmd[:, 0].clone()
    err = wrap_to_pi(heading - self.ref).abs()
    on = straight & ~relatch
    log = env.extras["log"]
    if on.any():
      log["Metrics/straight_heading_err_deg"] = torch.rad2deg(err[on]).mean()
    return torch.clamp(err / tolerance, max=1.0) * on.float()


# ---------------------------------------------------------------------------
# 12-02 morning: per-env rear toe randomisation + hip-triggered alternating step.
# ---------------------------------------------------------------------------

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields  # noqa: E402
from mjlab.utils.lab_api.math import quat_mul  # noqa: E402

_TOE_DEFAULT_Q = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}


def _rear_toe_axes(env: ManagerBasedRlEnv):
  """(body ids [RR, RL], unit axes in the calf frame, toe-out signs), cached on env.
  Axis = world vertical at the default standing pose, as in toe.py."""
  c = getattr(env, "_rear_toe_axes_cache", None)
  if c is not None:
    return c
  import mujoco
  import numpy as np

  m = env.sim.mj_model
  d = mujoco.MjData(m)
  for j in range(m.njnt):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
    for k, v in _TOE_DEFAULT_Q.items():
      if nm.endswith(f"_{k}_joint"):
        d.qpos[m.jnt_qposadr[j]] = v
  mujoco.mj_forward(m, d)
  robot = env.scene["robot"]
  ids, names = robot.find_bodies(["RR_wheel_link", "RL_wheel_link"], preserve_order=True)
  gids = robot.indexing.body_ids[torch.tensor(list(ids), device=env.device)]
  axes = []
  for g in gids.tolist():
    Rp = d.xmat[m.body_parentid[g]].reshape(3, 3)
    a = Rp.T @ np.array([0.0, 0.0, 1.0])
    axes.append(a / np.linalg.norm(a))
  c = (
    gids,
    torch.tensor(np.array(axes), dtype=torch.float32, device=env.device),
    torch.tensor([-1.0, 1.0], device=env.device),  # toe-out: RR nose -y, RL nose +y
  )
  env._rear_toe_axes_cache = c
  env._rear_toe_deg = torch.zeros(env.num_envs, 2, device=env.device)
  return c


@requires_model_fields("body_quat", recompute=RecomputeLevel.set_const_0)
def rear_toe_random(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  total_range: tuple[float, float] = (0.0, 1.0),
  baked_deg: float = 0.25,
) -> None:
  """mode="reset": per env, RR and RL toe-out drawn independently from
  U(total_range) deg. The spec already carries baked_deg (with_toe), so the extra
  rotation about the calf-frame vertical is (total - baked)."""
  gids, axes, sgn = _rear_toe_axes(env)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(env.device, dtype=torch.long)
  n = len(env_ids)
  lo, hi = total_range
  tot = torch.rand(n, 2, device=env.device) * (hi - lo) + lo
  env._rear_toe_deg[env_ids] = tot
  ang = torch.deg2rad(tot - baked_deg) * sgn  # (n, 2)
  half = 0.5 * ang
  dq = torch.cat([torch.cos(half)[..., None], torch.sin(half)[..., None] * axes[None]], -1)
  q0 = env.sim.get_default_field("body_quat")[gids]  # (2, 4)
  qn = quat_mul(dq.reshape(-1, 4), q0[None].expand(n, 2, 4).reshape(-1, 4)).reshape(n, 2, 4)
  bq = env.sim.model.body_quat
  eg, bg = torch.meshgrid(env_ids.to(torch.int), gids.to(torch.int), indexing="ij")
  bq[eg, bg] = qn.to(bq.dtype)


class diag_step_trig:
  """Hip-triggered alternating diagonal step on vx-only driving (12-02 morning).

  dev = |rear hip - default| (deg). When RR dev + RL dev >= sum_deg and no step is
  owed, a step is owed by the diagonal holding the larger one (FL+RR for RR, FR+RL
  for RL; tie -> the other one than last time). With equal drift this settles to
  even alternation (one step every sum_deg / (3 * drift) s, each rear leg reset at
  2/3 sum_deg). Per step:
    owed:      1 x q(air) while exactly the owed diagonal is up, else 0
    not owed:  1 while all four wheels are down, else 0
  so stepping when owed pays like rolling when not; hard holding stays owed (0).
  unowed_lift_pay < 0 charges lifting when nothing is owed (T1b with 0 learned to
  follow each owed step with the other diagonal at once: B-A bursts every 2-3 s;
  -1 alone was not enough: the 2nd diagonal is already owed when the 1st lands).
  min_gap_s: no new debt within this long after a step lands, so with
  unowed_lift_pay < 0 the B-then-A burst is penalized and steps spread out.
  owed_idle_pay: pay while owed and all down (default 0 = a debt costs reward, which
  is what makes bursts pay: resetting both hips halves how often debts come). 1 makes
  debts free, so the only reason left to step is land_bonus, and more (uniform) debts
  mean more bonus. Lifting the wrong diagonal while owed then also costs unowed_lift_pay.
  owed_idle_pay alone stopped stepping (stay owed forever); owed_grace_s limits it to the
  first s of a debt, so paying promptly is free and bursting saves nothing.
  settle_s: only trigger after all four wheels have been down this long. The real cause
  of B-A bursts: lifting/landing B swings the hips by ~1-2 deg, which pushed the sum over
  sum_deg within 0.04 s of landing, so A was owed (and earned land_bonus) at once.
  (settle 0.3 + unowed -2 -> policy stopped stepping and went back to flash unloading.)
  gap_target_s: land_bonus fades (gaussian, gap_sigma_s) if this step lands sooner than
  gap_target_s after the previous one, so a burst's 2nd step earns ~nothing; with
  owed_idle_pay + owed_grace_s waiting for the gap is free.
  owed_pay < 1 makes a step worth less than rolling, so it is only done when
  owed (v1 with owed_pay 1 + land_bonus 10 just kept trotting, 81% owed).
  Completion (owed diagonal was up >= min_air, now all down, that rear leg
  within done_dev_max deg) pays land_bonus x
  exp(-(dev of that rear leg / reset_sigma)^2) once and clears the debt.
  Off vx-only driving: 0 and the debt is dropped. Replaces dgv2's vx branch
  (run dgv2 vxstep with alpha 0 end_mode free)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor = env.scene[cfg.params["sensor_name"]]
    names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
    self.diag = torch.tensor(
      [[names.index("FL"), names.index("RR")], [names.index("FR"), names.index("RL")]],
      device=env.device,
    )
    robot = env.scene["robot"]
    self.hip = [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")]
    n, dev = env.num_envs, env.device
    self.owed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.tgt = torch.zeros(n, dtype=torch.long, device=dev)  # 0: FL+RR, 1: FR+RL
    self.last = torch.zeros(n, dtype=torch.long, device=dev)
    self.swung = torch.zeros(n, dtype=torch.bool, device=dev)
    self.since = torch.full((n,), 1e3, device=dev)
    self.owed_t = torch.zeros(n, device=dev)
    self.down_t = torch.zeros(n, device=dev)
    self.rows = torch.arange(n, device=dev)
    self.step_dt = env.step_dt
    # swing speed cap: thigh+calf of each diagonal's two legs
    self.sw_j = torch.tensor(
      [[robot.joint_names.index(f"{l}_{j}_joint") for l in legs for j in ("thigh", "calf")]
       for legs in (("FL", "RR"), ("FR", "RL"))],
      device=dev,
    )
    self.peak = torch.zeros(n, device=dev)
    # swing reference: calf joints of each diagonal's legs, lift clock, calf angle at trigger
    self.calf_j = torch.tensor(
      [[robot.joint_names.index(f"{l}_calf_joint") for l in legs] for legs in (("FL", "RR"), ("FR", "RL"))],
      device=dev,
    )
    self.lift_t = torch.full((n,), -1.0, device=dev)  # <0: not lifted yet in this debt
    self.max_air = torch.zeros(n, device=dev)  # longest airtime of the owed diagonal in this debt
    self.since_d = torch.full((n, 2), 1e3, device=dev)  # time since each diagonal's last completed step
    self.calf0 = torch.zeros(n, 2, device=dev)
    # single-leg mode: owed "diagonal" 0 -> RR alone, 1 -> RL alone (other three stay down)
    self.sgl_t = torch.tensor([[names.index("RR")], [names.index("RL")]], device=dev)
    self.sgl_o = torch.tensor(
      [[names.index(x) for x in ("FL", "FR", "RL")], [names.index(x) for x in ("FL", "FR", "RR")]], device=dev
    )
    # lift height (12-03): wheel bodies of each diagonal, baseline z at trigger, peak z during the debt
    self.wb = torch.tensor(
      [[robot.find_bodies(f"{l}_wheel_link")[0][0] for l in legs] for legs in (("FL", "RR"), ("FR", "RL"))],
      device=dev,
    )
    self.z0 = torch.zeros(n, 2, device=dev)
    self.zpk = torch.zeros(n, 2, device=dev)
    # soft takeoff (12-03): wheel force history, contact last step, running total load, worst takeoff load of this debt
    self.fh = torch.zeros(n, 3, 4, device=dev)
    self.down_prev = torch.ones(n, 4, dtype=torch.bool, device=dev)
    self.ftot = torch.zeros(n, device=dev)
    self.tol = torch.zeros(n, device=dev)
    self.tol_w = torch.full((n, 2), -1.0, device=dev)  # first-liftoff load of each owed wheel this debt (<0: not yet)
    # smooth step (12-03 06:05): thigh/calf torque of both diagonals last step, peak |d tau/dt| of the owed diagonal this debt
    self.tr_prev = torch.zeros(n, 8, device=dev)
    self.tr_fresh = torch.ones(n, dtype=torch.bool, device=dev)
    self.trpk = torch.zeros(n, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.owed[env_ids] = False
    self.swung[env_ids] = False
    self.since[env_ids] = 1e3
    self.peak[env_ids] = 0.0
    self.lift_t[env_ids] = -1.0
    self.max_air[env_ids] = 0.0
    self.since_d[env_ids] = 1e3
    self.fh[env_ids] = 0.0
    self.down_prev[env_ids] = True
    self.ftot[env_ids] = 0.0
    self.tol[env_ids] = 0.0
    self.tol_w[env_ids] = -1.0
    self.tr_fresh[env_ids] = True
    self.trpk[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    sum_deg: float = 3.0,
    target_air: float = 0.25,
    air_sigma: float = 0.1,
    min_air: float = 0.12,
    land_bonus: float = 10.0,
    reset_sigma: float = 0.5,
    straight_threshold: float = 1e-3,
    vx_step_min: float = 0.2,
    owed_pay: float = 1.0,
    done_dev_max: float = 99.0,
    unowed_lift_pay: float = 0.0,
    min_gap_s: float = 0.0,
    owed_idle_pay: float = 0.0,
    owed_grace_s: float = 1e9,
    settle_s: float = 0.0,
    gap_target_s: float = 0.0,
    gap_sigma_s: float = 0.3,
    per_leg_deg: float = 0.0,
    swing_vmax: float = 0.0,
    swing_vsigma: float = 100.0,
    single_leg: bool = False,
    ref_T: float = 0.0,
    ref_amp_deg: float = 10.0,
    ref_sigma_deg: float = 4.0,
    ref_w: float = 1.0,
    air_q_target: float = 0.0,
    air_q_sigma: float = 0.08,
    gap_diag_s: float = 0.0,
    h_target: float = 0.0,
    h_sigma: float = 0.02,
    h_eq_sigma: float = 0.01,
    alt_only: bool = False,
    h_dense_w: float = 0.0,
    h_dense_T: float = 0.22,
    h_dense_peak: float = 0.05,
    h_dense_sigma: float = 0.015,
    h_dense_gap_s: float = 0.0,
    h_dense_pair_s: float = 0.0,
    h_dense_shape: str = "sin",
    to_dead: float = 0.0,
    to_sigma: float = 0.0,
    tr_dead: float = 0.0,
    tr_sigma: float = 0.0,
    trig_ramp_start: int = 0,
    trig_ramp_end: int = 0,
    additive_bonus: bool = False,
    posture_terrains: tuple[str, ...] | None = None,
    h_dense_max_owed_s: float = 0.0,
    outward_only: bool = False,
    max_idle_s: float = 0.0,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    m = _vx_moving(cmd, straight_threshold, vx_step_min)
    if posture_terrains is not None:
      m = m & terrain_in(env, posture_terrains)
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, self.hip] - robot.data.default_joint_pos[:, self.hip]
    if outward_only:
      # RR has side -1, RL has side +1: positive = splayed outward; inward tuck counts as 0 deg.
      side = torch.tensor([-1.0, 1.0], device=q.device)
      devd = torch.rad2deg(torch.clamp(side * q, min=0.0))  # (N, 2): RR, RL outward splay
    else:
      devd = torch.rad2deg(q.abs())  # (N, 2): RR, RL
    data = env.scene[sensor_name].data
    up = data.found == 0
    air = data.current_air_time
    assert air is not None

    self.owed &= m
    self.swung &= self.owed
    self.since = self.since + self.step_dt
    self.down_t = torch.where(~up.any(1), self.down_t + self.step_dt, torch.zeros_like(self.down_t))
    over = devd.max(1).values >= per_leg_deg if per_leg_deg > 0.0 else devd.sum(1) >= sum_deg
    if max_idle_s > 0.0:
      over = over | (self.since >= max_idle_s)
    if h_dense_pair_s > 0.0:
      other = 1 - self.last
      pair_due = (
        (self.since >= min_gap_s)
        & (self.since <= h_dense_pair_s)
        & (self.since_d[self.rows, other] >= max(h_dense_gap_s, gap_diag_s))
      )
      over = over | pair_due
    trig = m & ~self.owed & over & (self.since >= min_gap_s) & (self.down_t >= settle_s)
    pick = torch.where(
      devd[:, 0] > devd[:, 1],
      torch.zeros_like(self.tgt),
      torch.where(devd[:, 1] > devd[:, 0], torch.ones_like(self.tgt), 1 - self.last),
    )
    if alt_only or h_dense_pair_s > 0.0:
      pick = torch.where(self.since < 500.0, 1 - self.last, pick)
    self.tgt = torch.where(trig, pick, self.tgt)
    self.owed |= trig
    self.owed_t = torch.where(self.owed & ~trig, self.owed_t + self.step_dt, torch.zeros_like(self.owed_t))

    wz = robot.data.body_link_pos_w[:, :, 2].gather(1, self.wb[self.tgt])  # (N, 2) owed diagonal wheels
    self.z0 = torch.where(trig[:, None], wz, self.z0)
    self.zpk = torch.where(trig[:, None], wz, torch.maximum(self.zpk, wz))
    if to_sigma > 0.0:  # takeoff load of the owed diagonal: max force over the 3 steps before liftoff / mean wheel load
      fz = (-data.force[..., 2]).clamp(min=0.0)
      tot = fz.sum(1)
      fresh = self.ftot <= 0.0
      self.ftot = torch.where(fresh, tot, self.ftot)
      self.ftot = 0.98 * self.ftot + 0.02 * torch.minimum(torch.maximum(tot, 0.5 * self.ftot), 1.5 * self.ftot)
      dn = data.found > 0
      load = self.fh.max(1).values / (self.ftot / 4.0).clamp(min=1.0)[:, None]
      lift = (self.down_prev & ~dn).float()
      self.tol_w = torch.where(trig[:, None], torch.full_like(self.tol_w, -1.0), self.tol_w)
      di = self.diag[self.tgt]
      first = self.owed[:, None] & (self.tol_w < 0.0) & (lift.gather(1, di) > 0)  # first liftoff only (no landing bounces)
      self.tol_w = torch.where(first, load.gather(1, di), self.tol_w)
      self.tol = self.tol_w.clamp(min=0.0).mean(1)
      self.fh = torch.cat([self.fh[:, 1:], fz[:, None]], 1)
      self.down_prev = dn
    if tr_sigma > 0.0:  # peak thigh/calf |d tau/dt| (N.m/s) of the owed diagonal from trigger to landing
      tau = robot.data.qfrc_actuator[:, self.sw_j.flatten()]  # (N, 8): diag 0 thigh/calf x2, diag 1 ...
      rate = ((tau - self.tr_prev) / self.step_dt).abs() * (~self.tr_fresh).float()[:, None]
      self.tr_prev = tau.clone()
      self.tr_fresh[:] = False
      rd = rate.view(-1, 2, 4)[self.rows, self.tgt].max(1).values
      self.trpk = torch.where(trig, rd, torch.where(self.owed, torch.maximum(self.trpk, rd), self.trpk))
    if single_leg:
      ti = self.sgl_t[self.tgt]  # (N, 1)
      oi = self.sgl_o[self.tgt]  # (N, 3)
    else:
      ti = self.diag[self.tgt]  # (N, 2)
      oi = self.diag[1 - self.tgt]
    t_up = up.gather(1, ti).all(1) & ~up.gather(1, oi).any(1)
    t_air = air.gather(1, ti).min(1).values
    qa = torch.where(
      t_air > target_air, torch.exp(-torch.square((t_air - target_air) / air_sigma)), 1.0
    )
    all_down = ~up.any(1)
    # peak thigh/calf speed (deg/s) of the owed diagonal while any of its feet is up
    self.peak = torch.where(trig, torch.zeros_like(self.peak), self.peak)
    vj = torch.rad2deg(robot.data.joint_vel.gather(1, self.sw_j[self.tgt]).abs()).max(1).values
    self.peak = torch.where(self.owed & up.gather(1, ti).any(1), torch.maximum(self.peak, vj), self.peak)
    # swing reference (ref_T > 0): from the owed diagonal's liftoff, reward both calves of
    # that diagonal for following |calf - calf at trigger| = amp * sin(pi * tau / ref_T)
    ref_r = torch.zeros_like(self.peak)
    if ref_T > 0.0:
      cj = self.calf_j[self.tgt]  # (N, 2)
      cq = torch.rad2deg(robot.data.joint_pos.gather(1, cj))
      self.calf0 = torch.where(trig[:, None], cq, self.calf0)
      self.lift_t = torch.where(trig, torch.full_like(self.lift_t, -1.0), self.lift_t)
      started = self.owed & (self.lift_t >= 0.0)
      self.lift_t = torch.where(started, self.lift_t + self.step_dt, self.lift_t)
      self.lift_t = torch.where(self.owed & (self.lift_t < 0.0) & t_up, torch.zeros_like(self.lift_t), self.lift_t)
      tau = self.lift_t
      on = self.owed & (tau >= 0.0) & (tau <= ref_T)
      ref = ref_amp_deg * torch.sin(torch.pi * (tau / ref_T).clamp(0.0, 1.0))
      err = (cq - self.calf0).abs() - ref[:, None]
      ref_r = ref_w * torch.exp(-torch.square(err / ref_sigma_deg)).mean(1) * on.float()
    self.since_d = self.since_d + self.step_dt
    self.max_air = torch.where(trig, torch.zeros_like(self.max_air), self.max_air)
    self.max_air = torch.where(self.owed & t_up, torch.maximum(self.max_air, t_air), self.max_air)
    self.swung |= self.owed & t_up & (t_air >= min_air)
    leg_dev = devd[self.rows, self.tgt]  # tgt 0 -> RR, 1 -> RL
    done = self.owed & self.swung & all_down & (leg_dev <= done_dev_max)
    short = (gap_target_s - self.since).clamp(min=0.0)
    hl = self.zpk - self.z0  # (N, 2) this step's lift of each wheel of the owed diagonal (m)
    if additive_bonus:
      q_reset = torch.exp(-torch.square(leg_dev / reset_sigma))
      q_air = (
        torch.exp(-torch.square((self.max_air - air_q_target).clamp(max=0.0) / air_q_sigma))
        if air_q_target > 0.0
        else torch.ones_like(q_reset)
      )
      if h_target > 0.0:
        qh = torch.exp(-torch.square((hl - h_target) / h_sigma)).mean(1)
        qe = torch.exp(-torch.square((hl[:, 0] - hl[:, 1]) / h_eq_sigma))
      else:
        qh = torch.ones_like(q_reset)
        qe = torch.ones_like(q_reset)
      q_tr = (
        torch.exp(-torch.square((self.trpk - tr_dead).clamp(min=0.0) / tr_sigma))
        if tr_sigma > 0.0
        else torch.ones_like(q_reset)
      )
      if tr_sigma > 0.0:
        nd = done.float().sum()
        if nd > 0:
          env.extras["log"]["Metrics/trig_tau_rate_pk"] = (self.trpk * done.float()).sum() / nd
      qual = 0.25 + 0.20 * q_air + 0.25 * qh + 0.15 * qe + 0.15 * q_tr
      bonus = land_bonus * q_reset * qual * done.float()
      bonus = bonus * torch.exp(-torch.square(short / gap_sigma_s))
      if gap_diag_s > 0.0:
        bonus = bonus * (self.since_d[self.rows, self.tgt] >= gap_diag_s).float()
      if alt_only:
        bonus = bonus * ((self.since >= 500.0) | (self.tgt != self.last)).float()
    else:
      bonus = land_bonus * torch.exp(-torch.square(leg_dev / reset_sigma)) * done.float()
      bonus = bonus * torch.exp(-torch.square(short / gap_sigma_s))
      if air_q_target > 0.0:  # bonus by how close this step's airtime is to air_q_target (short = less)
        bonus = bonus * torch.exp(-torch.square((self.max_air - air_q_target).clamp(max=0.0) / air_q_sigma))
      if gap_diag_s > 0.0:  # no bonus if the same diagonal completed a step within gap_diag_s
        bonus = bonus * (self.since_d[self.rows, self.tgt] >= gap_diag_s).float()
      if swing_vmax > 0.0:
        bonus = bonus * torch.exp(-torch.square((self.peak - swing_vmax).clamp(min=0.0) / swing_vsigma))
      if h_target > 0.0:  # both wheels near h_target and near each other
        qh = torch.exp(-torch.square((hl - h_target) / h_sigma)).mean(1)
        qe = torch.exp(-torch.square((hl[:, 0] - hl[:, 1]) / h_eq_sigma))
        bonus = bonus * qh * qe
      if to_sigma > 0.0:  # soft takeoff: full bonus only if the legs were unloaded (<= to_dead x mean wheel load) at liftoff
        bonus = bonus * torch.exp(-torch.square((self.tol - to_dead).clamp(min=0.0) / to_sigma))
      if tr_sigma > 0.0:  # smooth step: full bonus only if the step's peak thigh/calf torque rate stayed <= tr_dead
        bonus = bonus * torch.exp(-torch.square((self.trpk - tr_dead).clamp(min=0.0) / tr_sigma))
        nd = done.float().sum()
        if nd > 0:
          env.extras["log"]["Metrics/trig_tau_rate_pk"] = (self.trpk * done.float()).sum() / nd
      if alt_only:  # no bonus if this diagonal also completed the previous step
        bonus = bonus * ((self.since >= 500.0) | (self.tgt != self.last)).float()

    not_owed = torch.where(all_down, 1.0, unowed_lift_pay)
    owed_r = torch.where(
      t_up, owed_pay * qa, torch.where(all_down, owed_idle_pay * (self.owed_t < owed_grace_s).float(), min(unowed_lift_pay, 0.0))
    )
    r = torch.where(self.owed & ~done, owed_r, not_owed) + bonus + ref_r
    if h_dense_w > 0.0:  # dense: while the owed diagonal is up, each wheel follows peak * sin(pi * air / T)
      ta = air.gather(1, ti)  # (N, 2) per-leg air time
      ph = torch.pi * (ta / h_dense_T).clamp(0.0, 1.0)
      # "sin": max vertical speed at liftoff/touchdown (snappy); "sin2": zero speed at both ends (12-03)
      href = h_dense_peak * (torch.sin(ph) ** 2 if h_dense_shape == "sin2" else torch.sin(ph))
      hd = torch.exp(-torch.square((wz - self.z0 - href) / h_dense_sigma)).mean(1)
      ok = self.owed & t_up
      if h_dense_max_owed_s > 0.0:  # prevent farming h_dense forever without completing a clean reset step
        ok = ok & (self.owed_t <= h_dense_max_owed_s)
      if h_dense_gap_s > 0.0:  # only if this diagonal has not completed a step for h_dense_gap_s
        ok = ok & (self.since_d[self.rows, self.tgt] >= h_dense_gap_s)
      if h_dense_pair_s > 0.0:  # ... and the last step of either diagonal was either just now (pair) or long ago
        ok = ok & ((self.since <= h_dense_pair_s) | (self.since >= h_dense_gap_s))
      if alt_only:
        ok = ok & ((self.since >= 500.0) | (self.tgt != self.last))
      r = r + h_dense_w * hd * ok.float()
    self.last = torch.where(done, self.tgt, self.last)
    self.since = torch.where(done, torch.zeros_like(self.since), self.since)
    self.since_d[self.rows, self.tgt] = torch.where(done, torch.zeros_like(self.since), self.since_d[self.rows, self.tgt])
    self.owed &= ~done
    self.swung &= ~done
    scale = (
      vx_step_alpha(env, 0.0, 1.0, trig_ramp_start, trig_ramp_end, relative=True)
      if trig_ramp_end > 0
      else 1.0
    )
    r = r * m.float() * scale

    log = env.extras["log"]
    if trig_ramp_end > 0:
      log["Metrics/trig_scale"] = torch.tensor(scale, device=r.device)
    mf = m.float()
    k = mf.sum().clamp(min=1)
    log["Metrics/trig_rate_per_s"] = (trig.float() * mf).sum() / k / self.step_dt
    log["Metrics/trig_done_per_s"] = (done.float() * mf).sum() / k / self.step_dt
    log["Metrics/trig_owed_frac"] = (self.owed.float() * mf).sum() / k
    log["Metrics/trig_reset_dev_deg"] = (leg_dev * done.float()).sum() / done.float().sum().clamp(min=1)
    log["Metrics/rear_hip_dev_deg"] = (devd.mean(1) * mf).sum() / k
    log["Metrics/trig_done_air_s"] = (self.max_air * done.float()).sum() / done.float().sum().clamp(min=1)
    log["Metrics/trig_ref_r"] = (ref_r * mf).sum() / k
    log["Metrics/trig_swing_peak_dps"] = (self.peak * done.float()).sum() / done.float().sum().clamp(min=1)
    nd = done.float().sum().clamp(min=1)
    log["Metrics/trig_h_front_cm"] = 100 * (hl[:, 0] * done.float()).sum() / nd
    log["Metrics/trig_h_rear_cm"] = 100 * (hl[:, 1] * done.float()).sum() / nd
    log["Metrics/trig_takeoff_load"] = (self.tol * done.float()).sum() / nd
    return r


def _event_phase(env: ManagerBasedRlEnv, period_s: float) -> torch.Tensor:
  """Hip-triggered gait phase (12-02, E runs). Rests at 0.25 or 0.75 (quiet in the
  clock runs) until, on straight vx driving, all four wheels have been down for
  settle_s and a rear hip is >= thr_deg off default; then it jumps to just before
  that hip's diagonal window (0.95 -> FL+RR window [0, 0.1) for RR, 0.45 -> FR+RL
  [0.5, 0.6) for RL; larger hip wins), runs at 1/period_s through the window and
  stops at the next rest (0.25 / 0.75). Params come from env._event_phase_cfg
  (thr_deg, settle_s, straight_threshold, vx_step_min, command_name, sensor_name).
  Deploy: same state machine on the measured rear hip angles."""
  c = env._event_phase_cfg
  st = getattr(env, "_event_phase_st", None)
  n, dev = env.num_envs, env.device
  if st is None:
    robot = env.scene["robot"]
    st = {
      "ph": torch.full((n,), 0.25, device=dev),
      "run": torch.zeros(n, dtype=torch.bool, device=dev),
      "tgt": torch.full((n,), 0.25, device=dev),
      "rest": torch.zeros(n, device=dev),
      "step": -1,
      "hip": [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")],
    }
    env._event_phase_st = st
  new = env.episode_length_buf == 0
  if new.any():
    st["ph"] = torch.where(new, 0.25, st["ph"])
    st["tgt"] = torch.where(new, 0.25, st["tgt"])
    st["run"] = st["run"] & ~new
    st["rest"] = torch.where(new, 0.0, st["rest"])
  if st["step"] != env.common_step_counter:
    st["step"] = env.common_step_counter
    dt = env.step_dt
    ph = torch.where(st["run"], torch.remainder(st["ph"] + dt / period_s, 1.0), st["ph"])
    d = torch.remainder(ph - st["tgt"], 1.0)
    arrived = st["run"] & (d < dt / period_s + 1e-6)
    ph = torch.where(arrived, st["tgt"], ph)
    run = st["run"] & ~arrived
    rest = torch.where(run, 0.0, st["rest"] + dt)
    cmd = env.command_manager.get_command(c["command_name"])
    m = _vx_moving(cmd, c["straight_threshold"], c["vx_step_min"])
    robot = env.scene["robot"]
    hip = st["hip"]
    devd = torch.rad2deg((robot.data.joint_pos[:, hip] - robot.data.default_joint_pos[:, hip]).abs())
    down = (env.scene[c["sensor_name"]].data.found > 0).all(1)
    go = m & ~run & (rest >= c["settle_s"]) & down & (devd.max(1).values >= c["thr_deg"])
    a = devd[:, 0] >= devd[:, 1]  # RR -> FL+RR window at 0
    lead = c.get("lead", 0.05)  # phase jumps to lead before the window (anticipation)
    ph = torch.where(go, torch.where(a, 1.0 - lead, 0.5 - lead), ph)
    st["tgt"] = torch.where(go, torch.where(a, 0.25, 0.75), st["tgt"])
    st["run"] = run | go
    st["rest"] = torch.where(go, 0.0, rest)
    st["ph"] = ph
    log = env.extras.setdefault("log", {})
    mf = m.float()
    log["Metrics/event_go_per_s"] = (go.float() * mf).sum() / mf.sum().clamp(min=1) / dt
    log["Metrics/event_hip_max_deg"] = (devd.max(1).values * mf).sum() / mf.sum().clamp(min=1)
  return st["ph"]


def event_clock(
  env: ManagerBasedRlEnv,
  period_s: float = 2.0,
  thr_deg: float = 2.0,
  settle_s: float = 0.3,
  straight_threshold: float = 1e-3,
  vx_step_min: float = 0.2,
  command_name: str = "twist",
  sensor_name: str = "feet_ground_contact",
  lead: float = 0.05,
) -> torch.Tensor:
  """(sin, cos) of _event_phase; the obs term owns its params."""
  env._event_phase_cfg = dict(
    lead=lead, thr_deg=thr_deg, settle_s=settle_s, straight_threshold=straight_threshold,
    vx_step_min=vx_step_min, command_name=command_name, sensor_name=sensor_name,
  )
  ph = _event_phase(env, period_s) * (2.0 * math.pi)
  return torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1)


def _gait_phase(env: ManagerBasedRlEnv, period_s: float) -> torch.Tensor:
  """Per-env gait phase in [0, 1): episode time / period + a random per-env offset
  (drawn once per process, so episodes still start at different phases).
  Uses the hip-triggered _event_phase instead once an event_clock obs exists."""
  if getattr(env, "_event_phase_cfg", None) is not None:
    return _event_phase(env, period_s)
  off = getattr(env, "_gait_phase_off", None)
  if off is None or off.shape[0] != env.num_envs:
    off = torch.rand(env.num_envs, device=env.device)
    env._gait_phase_off = off
  t = env.episode_length_buf.float() * env.step_dt
  return torch.remainder(t / period_s + off, 1.0)


def gait_clock(env: ManagerBasedRlEnv, period_s: float = 2.0) -> torch.Tensor:
  """(sin, cos) of the gait phase. Deploy: phase = (t / period_s) mod 1 from any start.
  period_s <= 0: zeros (clock slot kept so clock-trained ckpts load; H runs)."""
  if period_s <= 0.0:
    return torch.zeros(env.num_envs, 2, device=env.device)
  ph = _gait_phase(env, period_s) * (2.0 * math.pi)
  return torch.stack([torch.sin(ph), torch.cos(ph)], dim=-1)


def diag_step_clock(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  period_s: float = 2.0,
  swing_frac: float = 0.1,
  straight_threshold: float = 1e-3,
  vx_step_min: float = 0.2,
  swing_gain: float = 1.0,
  hip_gate_deg: float = 0.0,
  hip_pen_per_deg: float = 0.0,
  hip_tau_pen: float = 0.0,
  reset_gain: float = 0.0,
  reset_sigma_deg: float = 0.5,
) -> torch.Tensor:
  """Clocked alternating diagonal steps on straight vx (12-02, C1): one diagonal per
  period_s / 2. Phase [0, swing_frac): FL+RR in the air, other two down; phase
  [0.5, 0.5 + swing_frac): FR+RL; otherwise all four down. Reward = fraction of
  the 4 wheels whose contact matches, so 1 is perfect and steps are evenly spaced
  by construction (the hip-triggered diag_step_trig always ended in B-A bursts).
  swing_gain: in a swing window pay swing_gain * (2 * match - 1) (0 if all down, +gain
  for the right diagonal up, -gain for the wrong one) instead of the match fraction (gain 1 / match only: swing match
  sat at 0.5 = not stepping for 400 iters).
  hip_gate_deg > 0 (C4): a slot only asks for the step if, when the window opens,
  that diagonal's rear hip (RR for FL+RR, RL for FR+RL) is >= hip_gate_deg off its
  default; otherwise the slot wants all four down. The clock spaces the steps, the
  hip decides whether to take one.
  hip_pen_per_deg: minus this x mean |rear hip - default| in deg (E runs: without it
  the C1b start sat at 4-5 deg and the hip-driven clock fired at its max rate; but
  holding the hips at default under toe-out took 2.9 N m / 10 W, 10x T1b).
  hip_tau_pen: minus this x mean |rear hip actuator torque| (N m) instead.
  reset_gain: after a window (phase in [win end, win end + 0.15)) and all down, cost
  reset_gain * (1 - exp(-(stepped rear hip dev / reset_sigma_deg)^2)) (a cost, not a
  pay: as a pay, E14 stepped at the max rate to farm it): the step should put
  that hip back to default (E11 only got 2.5 -> 1.4 deg; T1b 1.7 -> 0.2, yaw ~0)."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  m = _vx_moving(cmd, straight_threshold, vx_step_min)
  sensor = env.scene[sensor_name]
  idx = getattr(env, "_diag_clock_idx", None)
  if idx is None:
    names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
    idx = torch.tensor(
      [[names.index("FL"), names.index("RR")], [names.index("FR"), names.index("RL")]],
      device=env.device,
    )
    env._diag_clock_idx = idx
  up = (sensor.data.found == 0).float()
  ph = _gait_phase(env, period_s)
  in_a = (ph < swing_frac).float()
  in_b = ((ph >= 0.5) & (ph < 0.5 + swing_frac)).float()
  want = torch.zeros_like(up)
  want[:, idx[0]] = in_a.unsqueeze(1)
  want[:, idx[1]] = in_b.unsqueeze(1)
  match = 1.0 - (up - want).abs().mean(1)
  if hip_gate_deg > 0.0:
    robot = env.scene["robot"]
    hip = getattr(env, "_diag_clock_hip", None)
    if hip is None:
      hip = [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")]
      env._diag_clock_hip = hip
    q = robot.data.joint_pos[:, hip] - robot.data.default_joint_pos[:, hip]
    devd = torch.rad2deg(q.abs())
    cur = torch.stack([in_a, in_b], 1) > 0
    prev = getattr(env, "_diag_clock_prev", None)
    if prev is None or prev.shape != cur.shape:
      prev = torch.zeros_like(cur)
      env._diag_clock_req = torch.zeros_like(cur)
    req = env._diag_clock_req
    enter = cur & ~prev
    req = torch.where(enter, devd >= hip_gate_deg, req)
    env._diag_clock_req, env._diag_clock_prev = req, cur
    in_a = in_a * req[:, 0].float()
    in_b = in_b * req[:, 1].float()
    want = torch.zeros_like(up)
    want[:, idx[0]] = in_a.unsqueeze(1)
    want[:, idx[1]] = in_b.unsqueeze(1)
    match = 1.0 - (up - want).abs().mean(1)
    slot = (cur.float() * m.float().unsqueeze(1)).sum()
    env.extras["log"]["Metrics/clock_req_frac"] = (
      (req & cur).float() * m.float().unsqueeze(1)
    ).sum() / slot.clamp(min=1)
  win_any = (in_a + in_b) > 0
  hit = torch.where(win_any, (match == 1.0).float(), 0.0)
  r = torch.where(win_any, swing_gain * (2.0 * match - 1.0), match)
  log = env.extras["log"]
  mf = m.float()
  k = mf.sum().clamp(min=1)
  log["Metrics/clock_match"] = (match * mf).sum() / k
  win = ((in_a + in_b) * mf)
  log["Metrics/clock_match_swing"] = (match * win).sum() / win.sum().clamp(min=1)
  log["Metrics/clock_swing_hit"] = (hit * win).sum() / win.sum().clamp(min=1)
  if reset_gain > 0.0:
    robot = env.scene["robot"]
    hp = getattr(env, "_diag_clock_hip", None)
    if hp is None:
      hp = [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")]
      env._diag_clock_hip = hp
    dv = torch.rad2deg((robot.data.joint_pos[:, hp] - robot.data.default_joint_pos[:, hp]).abs())
    post_a = (ph >= swing_frac) & (ph < swing_frac + 0.15)
    post_b = (ph >= 0.5 + swing_frac) & (ph < 0.65 + swing_frac)
    if hip_gate_deg > 0.0:
      post_a = post_a & env._diag_clock_req[:, 0]
      post_b = post_b & env._diag_clock_req[:, 1]
    alld = (up.sum(1) == 0)
    rr = torch.exp(-torch.square(dv[:, 0] / reset_sigma_deg))
    rl = torch.exp(-torch.square(dv[:, 1] / reset_sigma_deg))
    rs = torch.where(post_a, rr, torch.where(post_b, rl, torch.zeros_like(rr))) * alld.float()
    post = (post_a | post_b) & alld
    r = r - reset_gain * (1.0 - rs) * post.float()
    pw = ((post_a | post_b).float() * mf)
    log["Metrics/clock_reset_q"] = (rs * pw).sum() / pw.sum().clamp(min=1)
  if hip_tau_pen > 0.0:
    robot = env.scene["robot"]
    hp = getattr(env, "_diag_clock_hip", None)
    if hp is None:
      hp = [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")]
      env._diag_clock_hip = hp
    tq = robot.data.qfrc_actuator[:, hp].abs().mean(1)
    log["Metrics/clock_rear_hip_tau"] = (tq * mf).sum() / k
    r = r - hip_tau_pen * tq
  if hip_pen_per_deg > 0.0:
    robot = env.scene["robot"]
    hp = getattr(env, "_diag_clock_hip", None)
    if hp is None:
      hp = [robot.joint_names.index(f"{l}_hip_joint") for l in ("RR", "RL")]
      env._diag_clock_hip = hp
    dv = torch.rad2deg((robot.data.joint_pos[:, hp] - robot.data.default_joint_pos[:, hp]).abs()).mean(1)
    r = r - hip_pen_per_deg * dv
  return r * mf


from mjlab.actuator import BuiltinPositionActuator, BuiltinVelocityActuator, IdealPdActuator
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def leg_pd_gains(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float] = (0.8, 1.2),
  kd_range: tuple[float, float] = (0.8, 1.2),
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Randomize Kp and Kd only on position-controlled leg actuators."""
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  default_gain = env.sim.get_default_field("actuator_gainprm")
  default_bias = env.sim.get_default_field("actuator_biasprm")
  for act in asset.actuators:
    if isinstance(act, BuiltinPositionActuator):
      ctrl_ids = act.global_ctrl_ids
      n = len(ctrl_ids)
      kp = torch.empty((len(env_ids), n), device=env.device).uniform_(*kp_range)
      kd = torch.empty((len(env_ids), n), device=env.device).uniform_(*kd_range)
      env.sim.model.actuator_gainprm[env_ids[:, None], ctrl_ids, 0] = (
        default_gain[ctrl_ids, 0] * kp
      )
      env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 1] = (
        default_bias[ctrl_ids, 1] * kp
      )
      env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 2] = (
        default_bias[ctrl_ids, 2] * kd
      )
    elif isinstance(act, IdealPdActuator) and act.command_field == "position":
      n = len(act.target_ids)
      kp = torch.empty((len(env_ids), n), device=env.device).uniform_(*kp_range) * act.cfg.stiffness
      kd = torch.empty((len(env_ids), n), device=env.device).uniform_(*kd_range) * act.cfg.damping
      act.set_gains(env_ids, kp=kp, kd=kd)


@requires_model_fields("actuator_forcerange")
def wheel_effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  effort_limit_range: tuple[float, float] = (0.7, 1.0),
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Independently randomize torque limit per wheel on BuiltinVelocityActuator."""
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  default_fr = env.sim.get_default_field("actuator_forcerange")
  for act in asset.actuators:
    if not isinstance(act, BuiltinVelocityActuator):
      continue
    ctrl_ids = act.global_ctrl_ids
    n = len(ctrl_ids)
    scale = torch.empty((len(env_ids), n), device=env.device).uniform_(
      *effort_limit_range
    )
    env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 0] = (
      default_fr[ctrl_ids, 0] * scale
    )
    env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
      default_fr[ctrl_ids, 1] * scale
    )


class airborne_wheel_spin:
  """Penalize airborne wheel speed deviating from expected rolling speed (vx_cmd / R).
  Stops the policy from spinning lifted wheels like reaction wheels (30-46 rad/s in air).
  Positive value; use a negative weight.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.asset = env.scene[p.get("asset_name", "robot")]
    legs, _ = _wheel_legs(env, p["sensor_name"])
    ids, names = self.asset.find_joints(
      [f"{leg}_wheel_joint" for leg in legs], preserve_order=True
    )
    assert list(names) == [f"{leg}_wheel_joint" for leg in legs], names
    self.wheel_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    wheel_radius: float = 0.086,
    deadband: float = 2.0,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    in_air = (sensor.data.found == 0).float()  # [B, 4]
    dq = self.asset.data.joint_vel[:, self.wheel_ids]  # [B, 4]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    dq_ref = (cmd[:, 0] / wheel_radius).unsqueeze(1)  # [B, 1]
    tol = deadband + (cmd[:, 2].abs() * 0.25 / wheel_radius).unsqueeze(1)
    # Clamp excess to prevent single-step contact-penetration velocity spikes on stairs from blowing up critic value loss
    excess = torch.clamp((dq - dq_ref).abs() - tol, min=0.0, max=40.0)
    cost = (in_air * excess.square()).sum(1)
    log = env.extras["log"]
    log["Metrics/air_wheel_excess_max_rads"] = (
      (in_air * (dq - dq_ref).abs()).max(1).values.mean()
    )
    return cost


class stance_calf_zone:
  """Two-sided calf angle zone applied ONLY to grounded (stance) legs, with deadband.
  Prevents both straightening/rising tall and squatting too low during straight driving
  and standing, while leaving lifted (in-air) legs 100% penalty-free for 4cm stepping.
  Positive value; use a negative weight.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.asset = env.scene[p.get("asset_name", "robot")]
    legs, _ = _wheel_legs(env, p["sensor_name"])
    ids, names = self.asset.find_joints(
      [f"{leg}_calf_joint" for leg in legs], preserve_order=True
    )
    assert list(names) == [f"{leg}_calf_joint" for leg in legs], names
    self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    tol_straight: float = 0.0524,  # ~3 deg above default (-85.9 -> -82.9 deg)
    tol_bend: float = 0.0873,      # ~5 deg below default (-85.9 -> -90.9 deg)
    forward_scale: float = 1.0,
    backward_scale: float = 1.0,
    step_threshold: float = 0.05,
    asset_name: str = "robot",
    posture_terrains: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    in_contact = (sensor.data.found > 0).float()  # [B, 4]
    dev = (
      self.asset.data.joint_pos[:, self.joint_ids]
      - self.asset.data.default_joint_pos[:, self.joint_ids]
    )
    over = torch.clamp(dev - tol_straight, min=0.0)
    under = torch.clamp(-dev - tol_bend, min=0.0)
    cost = (
      in_contact
      * (forward_scale * over.square() + backward_scale * under.square())
    ).sum(1)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    on = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    if posture_terrains is not None:
      on = on & terrain_in(env, posture_terrains)
    log = env.extras["log"]
    log["Metrics/stance_calf_dev_max_deg"] = torch.rad2deg(
      (in_contact * dev.abs()).max(1).values
    ).mean()
    return cost * on.float()


def sample_synced_act_delay(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  min_lag: int = 0,
  max_lag: int = 4,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Sample one steady actuator delay lag per env on reset and apply identically
  to ALL actuators (hip/thigh, calf, wheel) so they stay synchronized."""
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)
  if len(env_ids) == 0:
    return
  lags = torch.randint(min_lag, max_lag + 1, (len(env_ids),), device=env.device)
  for act in asset.actuators:
    if act.has_delay:
      act.set_lags(lags, env_ids)


def sample_synced_obs_delay(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  group_name: str = "actor",
  choices: tuple[int, ...] = (0, 0, 1, 1, 2),
) -> None:
  """On step 1 of each fresh episode (after observation_manager.reset), sample one
  steady observation delay lag per env and apply identically to all delayed sensor terms."""
  del env_ids
  fresh = (env.episode_length_buf == 1).nonzero(as_tuple=False).squeeze(-1)
  if fresh.numel() == 0:
    return
  table = torch.tensor(choices, device=env.device, dtype=torch.long)
  idx = torch.randint(0, len(choices), (fresh.numel(),), device=env.device)
  lags = table[idx]
  bufs = env.observation_manager._group_obs_term_delay_buffer.get(group_name, {})
  for buf in bufs.values():
    buf.set_lags(lags, fresh)


class turn_hip_inward_guard:
  """Symmetric inward-hip adduction guard during turning / strafing (|vy|+|wz| >= step_threshold).

  out = side * (q_hip - q_default), where + is outward splay and - is inward tuck.
  Outward splay is completely free (wider support polygon); inward tuck past
  inward_tol (rad) is penalized quadratically across all 4 hips (FR/FL/RR/RL).
  Prevents CCW (FL/RR) and CW (FR/RL) inward tuck from stacking with vy and flipping.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_hip_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    dev = env.device
    self.joint_ids = torch.tensor(ids, device=dev, dtype=torch.long)
    self.side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=dev)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    inward_tol: float = 0.0,
    outward_tol: float = 0.314,
    outward_scale: float = 0.25,
    step_threshold: float = 0.05,
    asset_name: str = "robot",
    posture_terrains: tuple[str, ...] | None = None,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.0,
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    q = asset.data.joint_pos[:, self.joint_ids]
    q0 = asset.data.default_joint_pos[:, self.joint_ids]
    inward = -self.side * (q - q0)  # + = tucked inward (<90 deg wheel-ground), - = splayed outward (>90 deg)
    in_excess = torch.clamp(inward - inward_tol, min=0.0)
    out_excess = torch.clamp(-inward - outward_tol, min=0.0)
    cost = (in_excess.square() + outward_scale * out_excess.square()).sum(1)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    turning = (cmd[:, 1].abs() + cmd[:, 2].abs()) >= step_threshold
    if posture_terrains is not None:
      assert scan_sensor_name is not None
      turning = turning & (
        terrain_in(env, posture_terrains)
        | flat_ground_mask(env, scan_sensor_name, flat_std)
      )
    if turning.any():
      env.extras["log"]["Metrics/turn_hip_in_max_deg"] = torch.rad2deg(
        inward[turning].max(1).values
      ).mean()
      env.extras["log"]["Metrics/turn_hip_out_max_deg"] = torch.rad2deg(
        (-inward[turning]).max(1).values
      ).mean()
    return cost * turning.float()


class straight_hip_heat_excess:
  """Per-hip copper-loss excess penalty on straight / standing commands (positive value, use negative weight).

  Computes hip_heat = hip_coeff * tau_hip^2 (W) for each of the 4 hips (FR/FL/RR/RL)
  and penalizes sum(max(0, hip_heat - limit_w)). Encourages compliant hip tracking during
  straight rolling (no fighting ground static friction against rear toe-out) and timely
  unloading steps before sustained hip copper heating crosses the 2.5 W thermal limit.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_hip_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_actuators(names, preserve_order=True)
    assert list(found) == names, (names, found)
    self.act_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    hip_coeff: float = 0.53,
    limit_w: float = 1.2,
    step_threshold: float = 0.05,
    asset_name: str = "robot",
    posture_terrains: tuple[str, ...] | None = None,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.0,
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    tau = asset.data.actuator_force[:, self.act_ids]
    heat = hip_coeff * torch.square(tau)  # (N, 4) in Watts
    excess = torch.clamp(heat - limit_w, min=0.0, max=15.0).sum(1)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    straight = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    if posture_terrains is not None:
      assert scan_sensor_name is not None
      straight = straight & (
        terrain_in(env, posture_terrains)
        | flat_ground_mask(env, scan_sensor_name, flat_std)
      )
    if straight.any():
      env.extras["log"]["Metrics/straight_hip_heat_max_w"] = (
        heat[straight].max(1).values.mean()
      )
    return excess * straight.float()


def base_height_zone(
  env: ManagerBasedRlEnv,
  target_height: float = 0.40,
  tol: float = 0.025,
  asset_name: str = "robot",
  posture_terrains: tuple[str, ...] | None = None,
  scan_sensor_name: str | None = None,
  flat_std: float = 0.0,
) -> torch.Tensor:
  """Quadratic dead-band penalty when base height leaves [target_height - tol, target_height + tol].

  Positive value; use a negative weight. Zero inside the deadband so natural suspension
  travel is free, while preventing excessive crouching or leg-straightening during high-speed
  turns/combos. On rough terrain, pass posture_terrains=('flat',) + terrain_scan so slopes
  and stairs remain unconstrained.
  """
  asset = env.scene[asset_name]
  if scan_sensor_name is not None:
    scan = env.scene[scan_sensor_name].data
    # Mean ground z directly beneath robot from height scanner
    ground_z = scan.hit_pos_w[:, :, 2].mean(dim=1)
    h = asset.data.root_link_pos_w[:, 2] - ground_z
  else:
    h = asset.data.root_link_pos_w[:, 2]
  err = torch.clamp((h - target_height).abs() - tol, min=0.0)
  cost = torch.square(err)
  if posture_terrains is not None:
    assert scan_sensor_name is not None
    on = terrain_in(env, posture_terrains) | flat_ground_mask(env, scan_sensor_name, flat_std)
    cost = cost * on.float()
  env.extras["log"]["Metrics/base_height_mean_m"] = h.mean()
  return cost


def _lerp_pair(a: tuple[float, float], b: tuple[float, float], s: float) -> tuple[float, float]:
  return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)


def l2_aligned_dr_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  start_step: int = 60000,   # iter 2500 (24 env steps/iter)
  end_step: int = 120000,    # iter 5000
  update_levels: int = 10,
  ramp_real_id: bool = True,
) -> dict[str, torch.Tensor]:
  """One-stage DR curriculum smoothly ramping gentle bootstrap -> full Feishu L2 + Real-ID.

  Updates discrete levels (0..update_levels) so startup physics DR is refreshed only
  11 times total across the whole run (zero per-step overhead).
  """
  del env_ids
  t = env.common_step_counter
  if end_step <= start_step:
    s = 1.0 if t >= end_step else 0.0
  else:
    s = min(max((t - start_step) / (end_step - start_step), 0.0), 1.0)
  bucket = int(round(s * update_levels))
  prev = getattr(env, "_l2_dr_curr_bucket", -1)

  if bucket != prev:
    env._l2_dr_curr_bucket = bucket
    sb = bucket / float(update_levels)
    em = env.event_manager

    # 1. Startup physics & Real-ID joint dynamics
    startup_pairs = {
      "foot_friction": ((0.60, 1.00), (0.2, 1.25)),
      "base_mass": ((-0.3, 0.5), (-1.0, 2.0)),
    }
    if ramp_real_id:
      startup_pairs.update({
        "calf_frictionloss": ((0.05, 0.30), (0.2, 1.6)),
        "calf_damping": ((0.05, 0.30), (0.2, 1.5)),
        "hip_thigh_frictionloss": ((0.02, 0.15), (0.1, 0.8)),
        "hip_thigh_damping": ((0.02, 0.12), (0.1, 0.6)),
      })
    for name, (r0, r1) in startup_pairs.items():
      if name in em.active_terms["startup"]:
        em.get_term_cfg(name).params["ranges"] = _lerp_pair(r0, r1, sb)

    if "base_com" in em.active_terms["startup"]:
      com0 = {0: (-0.012, 0.008), 1: (-0.01, 0.01), 2: (-0.008, 0.012)}
      com1 = {0: (-0.05, 0.03), 1: (-0.04, 0.04), 2: (-0.03, 0.05)}
      em.get_term_cfg("base_com").params["ranges"] = {
        ax: _lerp_pair(com0[ax], com1[ax], sb) for ax in (0, 1, 2)
      }
    if "leg_pd_gains" in em.active_terms["startup"]:
      pd_r = _lerp_pair((0.95, 1.05), (0.8, 1.2), sb)
      cfg_pd = em.get_term_cfg("leg_pd_gains")
      cfg_pd.params["kp_range"] = pd_r
      cfg_pd.params["kd_range"] = pd_r
    if "wheel_effort_limits" in em.active_terms["startup"]:
      em.get_term_cfg("wheel_effort_limits").params["effort_limit_range"] = _lerp_pair(
        (0.90, 1.0), (0.7, 1.0), sb
      )
    if "encoder_bias" in em.active_terms["startup"]:
      em.get_term_cfg("encoder_bias").params["bias_range"] = _lerp_pair(
        (-0.005, 0.005), (-0.015, 0.015), sb
      )

    # Re-apply startup physics randomization (triggers set_const automatically)
    em.apply("startup")

    # 2. Delays & burst action drop
    if "synced_act_delay" in em.active_terms["reset"]:
      em.get_term_cfg("synced_act_delay").params["max_lag"] = int(round(4 * sb))
    if "synced_obs_delay" in em.active_terms["step"]:
      if sb < 0.25:
        choices = (0,)
      elif sb < 0.65:
        choices = (0, 0, 1, 1)
      else:
        choices = (0, 0, 1, 1, 2)
      em.get_term_cfg("synced_obs_delay").params["choices"] = choices

    for act_name in ("joint_pos", "wheel_vel"):
      if act_name in env.action_manager.active_terms:
        env.action_manager.get_term(act_name).cfg.drop_prob = 0.004 * sb

    # 3. Gaussian observation noise
    noise_targets = {
      "base_ang_vel": 0.05,
      "projected_gravity": 0.03,
      "joint_pos": 0.008,
      "joint_vel": 0.25,
    }
    noise_scale = 0.3 + 0.7 * sb
    om = env.observation_manager
    for term_name, term_cfg in zip(
      om._group_obs_term_names["actor"], om._group_obs_term_cfgs["actor"], strict=False
    ):
      if term_name in noise_targets and term_cfg.noise is not None and hasattr(term_cfg.noise, "std"):
        term_cfg.noise.std = noise_targets[term_name] * noise_scale

    # 4. Reset tilt & push perturbations
    if "reset_base" in em.active_terms["reset"]:
      tilt = 0.05 + (0.175 - 0.05) * sb
      z_r = _lerp_pair((0.01, 0.03), (0.03, 0.08), sb)
      pr = em.get_term_cfg("reset_base").params["pose_range"]
      pr["roll"] = (-tilt, tilt)
      pr["pitch"] = (-tilt, tilt)
      pr["z"] = z_r
    if "push_robot" in em.active_terms["interval"]:
      p_scale = 0.3 + 0.7 * sb
      vr = em.get_term_cfg("push_robot").params["velocity_range"]
      vr["x"] = (-0.5 * p_scale, 0.5 * p_scale)
      vr["y"] = (-0.5 * p_scale, 0.5 * p_scale)
      vr["z"] = (-0.4 * p_scale, 0.4 * p_scale)
      vr["roll"] = (-0.52 * p_scale, 0.52 * p_scale)
      vr["pitch"] = (-0.52 * p_scale, 0.52 * p_scale)
      vr["yaw"] = (-0.78 * p_scale, 0.78 * p_scale)

  return {"dr_scale": torch.tensor(s, device=env.device)}
