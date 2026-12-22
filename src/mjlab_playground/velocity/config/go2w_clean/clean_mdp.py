"""Minimalist, self-contained MDP terms for the Go2W Clean two-stage pipeline.

Built directly on Barry's 10-term `en5e4` (`leg_energy = -5e-4`) philosophy with
no multi-layer config patching:
  1. `clean_diagonal_gait`: `dgv2` + bootstrap instant diagonal lift shaping (replaces separate `diag_swing`).
  2. `smooth_hip_guard`: single smooth command-blended hip inward/outward guard (replaces dual hard walls).
  3. `hip_thermal_excess`: 1.0 s EMA copper-loss excess penalty (protects sustained heating, not transient kicks).
  4. `hip_unload_step`: clean paired 1-2 alternating hip-release step with 4-dim Critic state (eliminates POMDP blindness) and quiet entry (no t=0.3s startup hop).
  5. `CleanRoughVelocityCommand` / `clean_rough_curriculum`: bidirectional + 25% omni stairs, tracking-based promotion for slopes/rough.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.lab_api.string import resolve_matching_names_values

from mjlab_playground.velocity import mdp
from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
from mjlab_playground.velocity.config.go2w_rough import rough_mdp
from mjlab_playground.velocity.mdp.rewards import _scaled_std

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg


def _lerp(a: float, b: float, s: float) -> float:
  return a + (b - a) * s


class clean_diagonal_gait(rough_mdp.diagonal_gait_v2_vxstep):
  """`dgv2` with integrated dense diagonal-lift shaping during straight-vx bootstrap.

  While `alpha > 0`, straight moving envs receive `0.5 * last_gait + 0.5 * dense_diag`,
  so the separate `diag_swing` reward term is no longer needed. When `alpha == 0` and
  `end_mode == "free"`, straight moving envs pay 0 and never conflict with `hip_unload_step`.
  """

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    vx_step_min: float = 0.2,
    alpha0: float = 1.0,
    alpha1: float = 1.0,
    ramp_start: int = 0,
    ramp_end: int = 0,
    end_mode: str = "free",
    lift_terrains: tuple[str, ...] | None = None,
    relative_step: bool = False,
    target_air: float = 0.24,
    air_sigma: float = 0.10,
    **kw,
  ):
    out = super().__call__(
      env,
      vx_step_min=vx_step_min,
      alpha0=alpha0,
      alpha1=alpha1,
      ramp_start=ramp_start,
      ramp_end=ramp_end,
      end_mode="lift" if lift_terrains is not None else end_mode,
      relative_step=relative_step,
      **kw,
    )
    cmd = env.command_manager.get_command(kw["command_name"])
    assert cmd is not None
    steer = cmd[:, 1].abs() + cmd[:, 2].abs()
    vxm = (steer <= kw.get("straight_threshold", 1e-3)) & (cmd[:, 0].abs() >= vx_step_min)
    if lift_terrains is not None:
      end = out * terrain_in(env, lift_terrains).float()
    else:
      end = out if end_mode == "lift" else torch.zeros_like(out)
    a = rough_mdp.vx_step_alpha(
      env, alpha0, alpha1, ramp_start, ramp_end, relative=relative_step
    )
    if a <= 0.0:
      return torch.where(vxm, end, out)
    data = env.scene[kw["sensor_name"]].data
    up = data.found == 0
    air = data.current_air_time
    assert air is not None
    a_up = up[:, self.diag_a].all(1) & ~up[:, self.diag_b].any(1)
    b_up = up[:, self.diag_b].all(1) & ~up[:, self.diag_a].any(1)
    t_air = torch.where(a_up, air[:, self.diag_a].min(1).values, air[:, self.diag_b].min(1).values)
    q_air = torch.where(
      t_air > target_air,
      torch.exp(-torch.square((t_air - target_air) / air_sigma)),
      1.0,
    )
    dense_diag = (a_up | b_up).float() * q_air
    blended = a * (0.5 * self.last_gait + 0.5 * dense_diag) + (1.0 - a) * end
    step_m = steer > kw.get("straight_threshold", 1e-3)
    step_blended = (1.0 - 0.5 * a) * out + (0.5 * a) * dense_diag
    out = torch.where(step_m, step_blended, out)
    return torch.where(vxm, blended, out)


class smooth_hip_guard:
  """Single smooth command-blended hip inward/outward guard (positive cost -> negative weight).

  Replaces both `hip_splay_zone` (straight hard wall) and `turn_hip_inward_guard` (turn hard wall)
  with one continuous blend `s = clamp((|vy| + 0.5*|wz| - 0.03) / 0.22, 0, 1)`.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params.get("asset_name", "robot")]
    names = [f"{leg}_hip_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, found = asset.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    # +1 on left legs, -1 on right legs so positive = foot splayed outward.
    self.side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    in_tol_straight: float = 0.0,    # 0.0 deg straight inward deadband
    in_tol_turn: float = 0.122,      # ~7.0 deg free turning buffer (strict eval limit: 12 deg)
    in_turn_boost: float = 4.5,      # firm cushion above 7.0 deg -> prevents 12-14 deg spillover
    out_tol_front: float = 0.025,    # ~1.43 deg free front splay deadband
    out_tol_rear: float = 0.042,     # ~2.4 deg free rear toe-out rest band
    out_tol_turn: float = 0.35,      # ~20.0 deg free outward support polygon while turning
    posture_terrains: tuple[str, ...] | None = None,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.0,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    q = asset.data.joint_pos[:, self.joint_ids]
    q0 = asset.data.default_joint_pos[:, self.joint_ids]
    out = self.side * (q - q0)
    inward = -out

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    steer = cmd[:, 1].abs() + cmd[:, 2].abs()
    s = ((steer - 0.03) / 0.07).clamp(0.0, 1.0).unsqueeze(1)

    in_tol = in_tol_straight + (in_tol_turn - in_tol_straight) * s
    base_out = out.new_tensor([out_tol_front, out_tol_front, out_tol_rear, out_tol_rear]).unsqueeze(0)
    out_tol = base_out * (1.0 - s) + out_tol_turn * s
    out_scale = 0.70 * (1.0 - s) + 0.08 * s
    lin_w = 0.05 * (1.0 - s) + 0.08 * s
    in_quad_scale = 1.0 + in_turn_boost * s

    in_err = torch.relu(inward - in_tol)
    out_err = torch.relu(out - out_tol)
    cost = (
      (lin_w * in_err + in_quad_scale * in_err.square())
      + out_scale * out_err.square()
    ).sum(dim=1)

    if posture_terrains is not None:
      assert scan_sensor_name is not None
      on = terrain_in(env, posture_terrains) | rough_mdp.flat_ground_mask(
        env, scan_sensor_name, flat_std
      )
      cost = cost * on.float()

    log = env.extras["log"]
    straight_m = (s.squeeze(1) < 0.05)
    turn_m = (s.squeeze(1) > 0.5)
    if straight_m.any():
      log["Metrics/clean_hip_in_straight_deg"] = torch.rad2deg(
        inward[straight_m].max(1).values
      ).mean()
    if turn_m.any():
      log["Metrics/clean_hip_in_turn_deg"] = torch.rad2deg(
        inward[turn_m].max(1).values
      ).mean()
    return cost


class hip_thermal_excess:
  """Instantaneous, unclamped hip copper-loss guard (100% Markovian, zero EMA lag).

  Combines continuous hip torque regularization (`0.22 * heat` straight, `0.06 * heat` turning,
  replacing separate `hip_torques_l2`) with a sharp unclamped linear excess penalty above
  `limit_w` (1.0 W) on straight/standing commands so 15W+ thermal blowups have full gradient.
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
    command_name: str = "twist",
    hip_coeff: float = 0.53,
    limit_w: float = 1.0,
    step_threshold: float = 0.05,
    posture_terrains: tuple[str, ...] | None = None,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.0,
    asset_name: str = "robot",
  ) -> torch.Tensor:
    asset = env.scene[asset_name]
    tau = asset.data.actuator_force[:, self.act_ids]
    inst_heat = hip_coeff * torch.square(tau)

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    straight = (cmd[:, 1].abs() + cmd[:, 2].abs()) < step_threshold
    if posture_terrains is not None:
      assert scan_sensor_name is not None
      straight = straight & (
        terrain_in(env, posture_terrains)
        | rough_mdp.flat_ground_mask(env, scan_sensor_name, flat_std)
      )
    straight_cost = (0.22 * inst_heat + torch.relu(inst_heat - limit_w)).sum(dim=1)
    if straight.any():
      env.extras["log"]["Metrics/hip_heat_ema_max_w"] = (
        inst_heat[straight].max(1).values.mean()
      )
    return straight_cost * straight.float()


class hip_unload_step:
  """Clean paired 1-2 alternating diagonal hip-release step on straight driving.

  Key improvements over legacy `diag_step_trig`:
    - Exposes a 4-dim state vector to the Critic (`hip_unload_state`) so value estimation
      is fully Markovian (no blind critic guessing which diagonal is owed!).
    - Initializes `since = entry_since_s (1.6 s)` on reset/straight-entry (with `max_idle_s=3.6`),
      eliminating the t=0.3s startup twitch while guaranteeing a symmetric pair around t=2.0..2.6s.
    - Trims 30+ legacy knobs down to a readable, orthogonal specification.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor = env.scene[cfg.params["sensor_name"]]
    names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
    self.diag = torch.tensor(
      [[names.index("FL"), names.index("RR")], [names.index("FR"), names.index("RL")]],
      device=env.device,
    )
    robot = env.scene["robot"]
    self.hip = [robot.joint_names.index(f"{leg}_hip_joint") for leg in ("RR", "RL")]
    self.wb = torch.tensor(
      [
        [robot.find_bodies(f"{leg}_wheel_link")[0][0] for leg in legs]
        for legs in (("FL", "RR"), ("FR", "RL"))
      ],
      device=env.device,
    )
    self.side_rear = torch.tensor([-1.0, 1.0], device=env.device)
    n, dev = env.num_envs, env.device
    self.rows = torch.arange(n, device=dev)
    self.step_dt = env.step_dt
    self.entry_since_s = float(cfg.params.get("entry_since_s", 1.8))
    self.max_idle_s = float(cfg.params.get("period_s", cfg.params.get("max_idle_s", 3.4)))
    self.min_gap_s = float(cfg.params.get("min_gap_s", 0.08))
    self.pair_window_s = float(cfg.params.get("pair_window_s", 0.65))

    self.owed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.tgt = torch.zeros(n, dtype=torch.long, device=dev)
    # Alternating initial parity guarantees 50/50 batch symmetry from step 0.
    self.last = torch.arange(n, device=dev) % 2
    self.swung = torch.zeros(n, dtype=torch.bool, device=dev)
    self.was_straight = torch.zeros(n, dtype=torch.bool, device=dev)
    self.since = torch.full((n,), self.entry_since_s, device=dev)
    self.since_d = torch.full((n, 2), 10.0, device=dev)
    self.owed_t = torch.zeros(n, device=dev)
    self.max_air = torch.zeros(n, device=dev)
    self.z0 = torch.zeros((n, 2), device=dev)
    self.zpk = torch.zeros((n, 2), device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.owed[env_ids] = False
    self.swung[env_ids] = False
    self.was_straight[env_ids] = False
    self.since[env_ids] = self.entry_since_s
    self.since_d[env_ids] = 10.0
    self.owed_t[env_ids] = 0.0
    self.max_air[env_ids] = 0.0

  def state(self) -> torch.Tensor:
    """4-dim Critic state: [owed_A, owed_B, since_norm, last_parity_and_pair_window]."""
    c0 = (self.owed & (self.tgt == 0)).float()
    c1 = (self.owed & (self.tgt == 1)).float()
    c2 = (self.since / max(self.max_idle_s, 1e-3)).clamp(0.0, 1.5) * self.was_straight.float()
    in_pair = (self.since >= self.min_gap_s) & (self.since <= self.pair_window_s)
    c3 = torch.where(self.last == 0, 1.0, -1.0) * torch.where(in_pair, 1.0, 0.3)
    return torch.stack([c0, c1, c2, c3], dim=1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    period_s: float = 3.4,
    entry_since_s: float = 1.8,
    min_gap_s: float = 0.08,
    pair_window_s: float = 0.65,
    cooldown_s: float = 3.0,
    h_target: float = 0.043,
    h_dense_w: float = 2.2,
    land_bonus: float = 12.0,
    reset_sigma: float = 1.6,
    unowed_lift_pay: float = -0.45,
    straight_threshold: float = 1e-3,
    vx_step_min: float = 0.2,
    ramp_start: int = 0,
    ramp_end: int = 0,
    posture_terrains: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    self.entry_since_s = entry_since_s
    self.max_idle_s = period_s
    self.min_gap_s = min_gap_s
    self.pair_window_s = pair_window_s

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    steer = cmd[:, 1].abs() + cmd[:, 2].abs()
    m = (steer <= straight_threshold) & (cmd[:, 0].abs() >= vx_step_min)
    if posture_terrains is not None:
      m = m & terrain_in(env, posture_terrains)

    entered = m & ~self.was_straight
    self.since = torch.where(
      entered,
      torch.full_like(self.since, entry_since_s),
      self.since + self.step_dt,
    )
    self.since_d = self.since_d + self.step_dt
    self.was_straight = m
    self.owed &= m
    self.swung &= self.owed

    other = 1 - self.last
    pair_due = (
      (self.since >= min_gap_s)
      & (self.since <= pair_window_s)
      & (self.since_d[self.rows, other] >= cooldown_s)
    )
    first_due = self.since >= period_s
    trig = m & ~self.owed & (pair_due | first_due)

    # Strict alternation: always trigger the opposite diagonal from `last`.
    self.tgt = torch.where(trig, other, self.tgt)
    self.owed |= trig
    self.owed_t = torch.where(
      self.owed & ~trig, self.owed_t + self.step_dt, torch.zeros_like(self.owed_t)
    )

    robot = env.scene["robot"]
    q_rear = robot.data.joint_pos[:, self.hip] - robot.data.default_joint_pos[:, self.hip]
    wz = robot.data.body_link_pos_w[:, :, 2].gather(1, self.wb[self.tgt])
    self.z0 = torch.where(trig[:, None], wz, self.z0)
    self.zpk = torch.where(trig[:, None], wz, torch.maximum(self.zpk, wz))

    data = env.scene[sensor_name].data
    up = data.found == 0
    air = data.current_air_time
    assert air is not None
    ti = self.diag[self.tgt]
    oi = self.diag[1 - self.tgt]
    t_up = up.gather(1, ti).all(1) & ~up.gather(1, oi).any(1)
    all_down = ~up.any(1)
    t_air = air.gather(1, ti).min(1).values

    qa = torch.where(t_air > 0.24, torch.exp(-torch.square((t_air - 0.24) / 0.10)), 1.0)
    self.max_air = torch.where(trig, torch.zeros_like(self.max_air), self.max_air)
    self.max_air = torch.where(
      self.owed & t_up, torch.maximum(self.max_air, t_air), self.max_air
    )
    self.swung |= self.owed & t_up & (t_air >= 0.12)
    done = self.owed & self.swung & all_down

    leg_abs_deg = torch.rad2deg(q_rear.abs())[self.rows, self.tgt]
    q_reset = 0.35 + 0.65 * torch.exp(-torch.square(leg_abs_deg / reset_sigma))
    hl = self.zpk - self.z0
    qh = torch.exp(-torch.square((hl - h_target) / 0.015)).mean(1)
    qe = torch.exp(-torch.square((hl[:, 0] - hl[:, 1]) / 0.012))
    q_air_done = torch.exp(-torch.square((self.max_air - 0.20).clamp(max=0.0) / 0.08))
    cd_ok = (self.since_d[self.rows, self.tgt] >= cooldown_s).float()
    bonus = (
      land_bonus
      * q_reset
      * (0.25 + 0.35 * qh + 0.20 * qe + 0.20 * q_air_done)
      * done.float()
      * cd_ok
    )

    not_owed_r = torch.where(all_down, 1.0, unowed_lift_pay)
    owed_r = torch.where(
      t_up, 0.65 * qa, torch.where(all_down, 0.0, unowed_lift_pay)
    )
    r = torch.where(self.owed & ~done, owed_r, not_owed_r) + bonus

    ta = air.gather(1, ti)
    href = h_target * torch.sin(torch.pi * (ta / 0.23).clamp(0.0, 1.0))
    hd = torch.exp(-torch.square((wz - self.z0 - href) / 0.015)).mean(1)
    guide_ok = self.owed & t_up & (self.owed_t <= 0.60) & (cd_ok > 0.5)
    r = r + h_dense_w * hd * guide_ok.float()

    self.last = torch.where(done, self.tgt, self.last)
    self.since = torch.where(done, torch.zeros_like(self.since), self.since)
    self.since_d[self.rows, self.tgt] = torch.where(
      done, torch.zeros_like(self.since), self.since_d[self.rows, self.tgt]
    )
    self.owed &= ~done
    self.swung &= ~done

    scale = (
      rough_mdp.vx_step_alpha(env, 0.0, 1.0, ramp_start, ramp_end, relative=False)
      if ramp_end > 0
      else 1.0
    )
    r = r * m.float() * scale

    log = env.extras["log"]
    mf = m.float()
    k = mf.sum().clamp(min=1.0)
    nd = done.float().sum().clamp(min=1.0)
    log["Metrics/unload_done_per_s"] = (done.float() * mf).sum() / k / self.step_dt
    log["Metrics/unload_h_front_cm"] = 100.0 * (hl[:, 0] * done.float()).sum() / nd
    log["Metrics/unload_h_rear_cm"] = 100.0 * (hl[:, 1] * done.float()).sum() / nd
    log["Metrics/unload_air_s"] = (self.max_air * done.float()).sum() / nd
    log["Metrics/unload_land_hip_deg"] = (leg_abs_deg * done.float()).sum() / nd
    if ramp_end > 0:
      log["Metrics/unload_scale"] = torch.tensor(scale, device=r.device)
    return r


def hip_unload_state(
  env: ManagerBasedRlEnv, reward_name: str = "hip_unload_step"
) -> torch.Tensor:
  """Critic-only 4-dim state from `hip_unload_step` (safe zeros before reward manager init)."""
  rm = getattr(env, "reward_manager", None)
  if rm is None or reward_name not in rm.active_terms:
    return torch.zeros((env.num_envs, 4), device=env.device)
  return rm.get_term_cfg(reward_name).func.state()


def track_angular_velocity_terrain_decoupled(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  full_terrains: tuple[str, ...] | None = ("flat",),
  cmd_scaled: bool = False,
  std_min: float = 0.05,
  scaled_terrains: tuple[str, ...] | None = None,
  xy_std: float = 0.70,
  l1_ratio: float = 0.0,
  l1_std: float = 0.095,
  l1_eps: float = 0.015,
) -> torch.Tensor:
  """Terrain-aware yaw tracking with decoupled roll/pitch damping (`xy_std`) and optional pseudo-L1 core."""
  asset = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  if full_terrains is None:
    full_f = torch.ones(env.num_envs, device=env.device)
    scaled = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  else:
    full = terrain_in(env, full_terrains)
    full_f = full.float()
    scaled = full if scaled_terrains is None else terrain_in(env, scaled_terrains)
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_damp = torch.exp(-torch.sum(torch.square(actual[:, :2]), dim=1) * full_f / xy_std**2)
  s = torch.where(scaled, _scaled_std(command[:, 2].abs(), std, cmd_scaled, std_min), std)
  gauss = torch.exp(-z_error / s**2)
  if l1_ratio > 0.0:
    z_l1 = torch.sqrt(z_error + l1_eps**2) - l1_eps
    lap = torch.exp(-z_l1 / l1_std)
    lr = torch.where(scaled, l1_ratio, 0.0)
    yaw_score = (1.0 - lr) * gauss + lr * lap
  else:
    yaw_score = gauss
  return xy_damp * yaw_score


def track_linear_velocity_terrain_clean(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  full_terrains: tuple[str, ...] | None = ("flat",),
  cmd_scaled: bool = False,
  std_min: float = 0.05,
  zero_axis_std: float = 0.13,
  scaled_terrains: tuple[str, ...] | None = None,
  unscaled_std: float | None = None,
  std_y: float | None = None,
  l1_ratio: float = 0.0,
  l1_std_x: float = 0.09,
  l1_std_y: float = 0.075,
  l1_eps: float = 0.015,
) -> torch.Tensor:
  """Per-axis scaled linear tracking: prevents downhill x-drift & decoupled vx/vy pseudo-L1 core."""
  asset = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  if full_terrains is None:
    full_f = torch.ones(env.num_envs, device=env.device)
    scaled = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  else:
    full = terrain_in(env, full_terrains)
    full_f = full.float()
    scaled = full if scaled_terrains is None else terrain_in(env, scaled_terrains)
  actual = asset.data.root_link_lin_vel_b
  err_sq = torch.square(command[:, :2] - actual[:, :2])
  z_damp = torch.exp(-torch.square(actual[:, 2]) * full_f / std**2)
  moving = (torch.norm(command, dim=1, keepdim=True) >= 0.05) & cmd_scaled
  cmd_xy = command[:, :2].abs()
  std_vec = err_sq.new_tensor([std, std if std_y is None else std_y])
  clamped_xy = torch.maximum(
    cmd_xy.clamp(min=std_min),
    torch.zeros_like(cmd_xy),
  )
  clamped_xy = torch.minimum(clamped_xy, std_vec)
  axis_s = torch.where(
    moving,
    torch.where(cmd_xy > 0.0, clamped_xy, err_sq.new_full((1, 2), zero_axis_std)),
    std_vec,
  )
  fallback_std = std_vec if unscaled_std is None else err_sq.new_full((1, 2), unscaled_std)
  s = torch.where(scaled.unsqueeze(1), axis_s, fallback_std)
  gauss = torch.exp(-torch.sum(err_sq / (s * s), dim=1))
  if l1_ratio > 0.0:
    err_l1 = torch.sqrt(err_sq + l1_eps**2) - l1_eps
    l1_vec = err_sq.new_tensor([l1_std_x, l1_std_y])
    lap = torch.exp(-torch.sum(err_l1 / l1_vec, dim=1))
    lr = torch.where(scaled, l1_ratio, 0.0)
    xy_score = (1.0 - lr) * gauss + lr * lap
  else:
    xy_score = gauss
  return z_damp * xy_score


class variable_posture_terrain(mdp.variable_posture):
  """Wheel-legged posture: tight thigh during straight rolling, open during vy/wz stepping."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if cfg.params.get("std_rolling") is not None:
      asset = env.scene[cfg.params["asset_cfg"].name]
      _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
      _, _, std_rolling = resolve_matching_names_values(
        data=cfg.params["std_rolling"],
        list_of_strings=joint_names,
      )
      self.std_rolling = torch.tensor(std_rolling, device=env.device, dtype=torch.float32)
    else:
      self.std_rolling = self.std_walking

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    std_rolling=None,
    walking_threshold: float = 0.05,
    running_threshold: float = 1.5,
    steer_blend: tuple[float, float] = (0.03, 0.14),
    rolling_terrains: tuple[str, ...] | None = None,
    walking_terrains: tuple[str, ...] | None = ("flat",),
    stair_walk_scale: float = 0.15,
    roll_blend: float = 1.0,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running, std_rolling
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed
    steer = command[:, 1].abs() + angular_speed
    s_steer = ((steer - steer_blend[0]) / max(steer_blend[1] - steer_blend[0], 1e-4)).clamp(0.0, 1.0)
    if rolling_terrains is not None:
      s_steer = torch.where(terrain_in(env, rolling_terrains), s_steer, torch.ones_like(s_steer))
    s_steer = s_steer.unsqueeze(1)
    move_std = torch.where((total_speed >= running_threshold).unsqueeze(1), self.std_running, self.std_walking)
    eff_rolling = self.std_walking + (self.std_rolling - self.std_walking) * roll_blend
    active_std = eff_rolling + (move_std - eff_rolling) * s_steer
    std = torch.where((total_speed < walking_threshold).unsqueeze(1), self.std_standing, active_std)
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    out = torch.exp(-torch.mean(torch.square(current_joint_pos - desired_joint_pos) / (std**2), dim=1))
    if walking_terrains is not None:
      moving = total_speed >= walking_threshold
      off = ~terrain_in(env, walking_terrains) & moving
      out = torch.where(off, out * stair_walk_scale, out)
    return out


class leg_electrical_power_terrain(mdp.leg_electrical_power):
  """`leg_electrical_power` scoped to selected terrain columns (full on flat, scaled off-flat)."""

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    coeffs: dict[str, float],
    asset_name: str = "robot",
    terrains: tuple[str, ...] | None = None,
    full_terrains: tuple[str, ...] | None = None,
    scaled_terrains: tuple[str, ...] | None = None,
    off_flat_scale: float = 0.35,
  ) -> torch.Tensor:
    out = super().__call__(env, coeffs=coeffs, asset_name=asset_name)
    if full_terrains is not None and scaled_terrains is not None:
      is_full = terrain_in(env, full_terrains)
      is_scaled = terrain_in(env, scaled_terrains)
      mult = torch.where(
        is_full,
        torch.ones_like(out),
        torch.where(is_scaled, torch.full_like(out, off_flat_scale), torch.zeros_like(out)),
      )
      return out * mult
    if terrains is not None:
      out = out * terrain_in(env, terrains).float()
    return out


def reset_root_state_clean(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  stair_terrains: tuple[str, ...] = ("stairs_up", "stairs_down"),
  stair_yaw_noise: float = 0.14,
) -> None:
  """Uniform root reset, snapping stair spawn yaw to cardinal axes +- jitter."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  asset = env.scene[asset_cfg.name]
  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  root_states = default_root_state[env_ids].clone()

  p_ranges = torch.tensor(
    [pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
    device=env.device,
  )
  pose_samples = p_ranges[:, 0] + (p_ranges[:, 1] - p_ranges[:, 0]) * torch.rand(
    (len(env_ids), 6), device=env.device
  )
  on_stairs = terrain_in(env, stair_terrains)[env_ids]
  if on_stairs.any():
    ns = int(on_stairs.sum().item())
    pose_samples[on_stairs, 5] = (
      torch.randint(0, 4, (ns,), device=env.device).float() * (0.5 * math.pi)
      + torch.empty(ns, device=env.device).uniform_(-stair_yaw_noise, stair_yaw_noise)
    )

  positions = root_states[:, 0:3] + pose_samples[:, 0:3] + env.scene.env_origins[env_ids]
  orientations = quat_mul(
    root_states[:, 3:7],
    quat_from_euler_xyz(pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]),
  )
  v_dict = velocity_range or {}
  v_ranges = torch.tensor(
    [v_dict.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
    device=env.device,
  )
  velocities = root_states[:, 7:13] + v_ranges[:, 0] + (
    v_ranges[:, 1] - v_ranges[:, 0]
  ) * torch.rand((len(env_ids), 6), device=env.device)

  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)


class safe_upright(mdp.upright):
  """`mdp.upright` with world-up fallback if `linalg.eigh` fails on degenerate rays."""

  def __call__(self, env: ManagerBasedRlEnv, std: float, **kw) -> torch.Tensor:  # type: ignore[override]
    try:
      return super().__call__(env, std=std, **kw)
    except RuntimeError:
      return super().__call__(env, std=std, **{**kw, "terrain_sensor_names": None})


def non_wheel_contact_cost(
  env: ManagerBasedRlEnv,
  thigh_w: float = 0.35,
  shank_w: float = 0.30,
  trunk_w: float = 1.0,
) -> torch.Tensor:
  """Combined soft contact penalty for thigh, shank, and trunk (use negative weight)."""
  return (
    thigh_w * mdp.self_collision_cost(env, sensor_name="thigh_ground_touch")
    + shank_w * mdp.self_collision_cost(env, sensor_name="shank_ground_touch")
    + trunk_w * mdp.self_collision_cost(env, sensor_name="trunk_ground_touch")
  )


class CleanRoughVelocityCommand(rough_mdp.TerrainAwareBucketVelocityCommand):
  """Stairs receive bidirectional straight traversal or omni commands chosen once
  per episode; continuous terrains (flat, rough, slopes) always receive full 7-bucket omni commands."""

  cfg: CleanRoughVelocityCommandCfg

  def __init__(self, cfg: CleanRoughVelocityCommandCfg, env) -> None:
    super().__init__(cfg, env)
    self._stair_omni = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._stair_back = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Call BucketVelocityCommand directly, then override only the straight-stair subset.
    rough_mdp.BucketVelocityCommand._resample_command(self, env_ids)
    cfg = self.cfg
    new_ids = env_ids[self._new_episode[env_ids]]
    if len(new_ids):
      self._stair_omni[new_ids] = (
        torch.rand(len(new_ids), device=self.device) < cfg.stair_omni_prob
      )
      self._stair_back[new_ids] = (
        torch.rand(len(new_ids), device=self.device) < cfg.straight_backward_prob
      )
    on_stairs = terrain_in(self._env, cfg.straight_terrains)[env_ids]
    mask = on_stairs & ~self._stair_omni[env_ids]
    self.straight[env_ids] = mask
    ids = env_ids[mask]
    if len(ids) == 0:
      return
    r = torch.empty(len(ids), device=self.device)
    vx = r.uniform_(*cfg.straight_lin_vel_x)
    self.vel_command_b[ids, 0] = torch.where(self._stair_back[ids], -vx, vx)
    self.vel_command_b[ids, 1:] = 0.0
    self.is_standing_env[ids] = False
    self.vel_command_w[ids] = self.vel_command_b[ids]
    new = ids[self._new_episode[ids]]
    if len(new):
      self._heading_noise[new] = torch.empty(len(new), device=self.device).uniform_(
        -cfg.straight_heading_noise, cfg.straight_heading_noise
      )
      self._heading_pending[new] = True


@dataclass(kw_only=True)
class CleanRoughVelocityCommandCfg(rough_mdp.TerrainAwareBucketVelocityCommandCfg):
  stair_omni_prob: float = 0.25

  def build(self, env) -> CleanRoughVelocityCommand:
    return CleanRoughVelocityCommand(self, env)


class clean_rough_curriculum:
  """Hybrid terrain curriculum fixing slope/rough demotion and stair omni demotion.

  - Stairs (`stairs_up`, `stairs_down`): distance promotion, ONLY on `cmd_term.straight` episodes
    (never demoting the 25% standing/turning/strafing episodes on stairs!).
  - Continuous non-flat (`random_rough`, `hf_pyramid_slope`, `hf_pyramid_slope_inv`):
    tracking + survival promotion (`~fell & score >= up_score` -> up; `fell | score < down_score` -> down).
  - Flat: stays at row 0.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    gen = env.scene.terrain.cfg.terrain_generator
    self.names = list(gen.sub_terrains)
    self.stats: dict[str, torch.Tensor] = {}

  def _ema(self, key: str, value: torch.Tensor, a: float = 0.05) -> None:
    old = self.stats.get(key)
    self.stats[key] = value if old is None else (1.0 - a) * old + a * value

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stair_terrains: tuple[str, ...] = ("stairs_up", "stairs_down"),
    track_terrains: tuple[str, ...] = ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv"),
    up_score: float = 0.68,
    down_score: float = 0.38,
    stair_up_score: float = 0.60,
    min_steps: int = 50,
    fell_term: str = "fell_over",
  ) -> dict[str, torch.Tensor]:
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    asset = env.scene["robot"]

    steps = term.track_steps[env_ids]
    n = steps.clamp(min=1.0)
    score = 0.5 * (term.track_lin_sum[env_ids] + term.track_ang_sum[env_ids]) / n
    fell = env.termination_manager.get_term(fell_term)[env_ids]
    valid = steps >= min_steps

    # 1. Stairs: distance promotion on straight-travel episodes only.
    on_stair_straight = terrain_in(env, stair_terrains)[env_ids] & term.straight[env_ids]
    dist = torch.norm(
      asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    stair_up = on_stair_straight & (dist > gen.size[0] / 2.0) & (score >= stair_up_score)
    stair_dn = (
      on_stair_straight
      & (dist < torch.norm(cmd[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5)
      & ~stair_up
    )

    # 2. Rough & Slopes: tracking + survival promotion (omni-command friendly!).
    on_track = terrain_in(env, track_terrains)[env_ids] & valid
    trk_up = on_track & ~fell & (score >= up_score)
    trk_dn = on_track & (fell | (score < down_score)) & ~trk_up

    terrain.update_env_origins(env_ids, stair_up | trk_up, stair_dn | trk_dn)

    if valid.any():
      cols = terrain.terrain_types[env_ids[valid]]
      sc_v = score[valid]
      fe_v = fell[valid].float()
      for i, name in enumerate(self.names):
        m = cols == i
        if m.any():
          self._ema(f"{name}_score", sc_v[m].mean())
          self._ema(f"{name}_fell", fe_v[m].mean())

    levels = terrain.terrain_levels.float()
    out = dict(self.stats)
    out["mean"] = levels.mean()
    for i, name in enumerate(self.names):
      m = terrain.terrain_types == i
      if m.any():
        out[name] = levels[m].mean()
    return out


def clean_flat_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  start_step: int = 43200,   # iter 1800 (24 steps/iter)
  end_step: int = 86400,     # iter 3600
  update_levels: int = 10,
) -> dict[str, torch.Tensor]:
  """Ramps DR/Real-ID physics AND core reward sharpness smoothly over iters 1800..3600."""
  out = rough_mdp.l2_aligned_dr_curriculum(
    env,
    env_ids,
    start_step=start_step,
    end_step=end_step,
    update_levels=update_levels,
    ramp_real_id=True,
  )
  t = env.common_step_counter
  s = (1.0 if t >= end_step else 0.0) if end_step <= start_step else min(
    max((t - start_step) / (end_step - start_step), 0.0), 1.0
  )
  bucket = int(round(s * update_levels))
  prev = getattr(env, "_clean_flat_curr_bucket", -1)
  if bucket != prev:
    env._clean_flat_curr_bucket = bucket
    sb = bucket / float(update_levels)
    rm = env.reward_manager
    updates = (
      (
        "track_linear_velocity",
        _lerp(1.6, 3.8, sb),
        {"std": _lerp(0.45, 0.28, sb), "std_y": _lerp(0.40, 0.22, sb), "l1_ratio": _lerp(0.0, 0.40, sb)},
      ),
      (
        "track_angular_velocity",
        _lerp(2.2, 5.4, sb),
        {"std": _lerp(0.45, 0.24, sb), "l1_ratio": _lerp(0.0, 0.45, sb)},
      ),
      ("pose", _lerp(1.0, 1.25, sb), {"roll_blend": _lerp(0.0, 1.0, sb)}),
      ("dgv2", _lerp(0.85, 0.6, sb), {}),
      ("foot_swing_clearance", _lerp(-0.9, -2.9, sb), {"target_clearance": _lerp(0.056, 0.068, sb)}),
      ("smooth_hip_guard", _lerp(-2.0, -30.0, sb), {"in_tol_straight": _lerp(0.015, 0.0, sb)}),
      ("hip_thermal", _lerp(-0.0005, -0.055, sb), {}),
      ("hip_unload_step", _lerp(2.5, 2.8, sb), {}),
    )
    for name, w, p_upd in updates:
      if name in rm.active_terms:
        tcfg = rm.get_term_cfg(name)
        tcfg.weight = w
        tcfg.params.update(p_upd)
  out["reward_scale"] = torch.tensor(s, device=env.device)
  return out
