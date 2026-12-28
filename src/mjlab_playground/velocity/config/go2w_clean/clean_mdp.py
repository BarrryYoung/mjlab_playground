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
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains.heightfield_terrains import (
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  _compute_flat_patches,
  color_by_height,
)
from mjlab.terrains.primitive_terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.lab_api.string import resolve_matching_names_values

from mjlab_playground.velocity import mdp
from mjlab_playground.velocity.config.go2w_climb.climb_mdp import terrain_in
from mjlab_playground.velocity.config.go2w_rough import rough_mdp
from mjlab_playground.velocity.mdp.commands import ALL_BUCKETS
from mjlab_playground.velocity.mdp.rewards import _scaled_std, feet_swing_height_aligned

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

_ROBOT = SceneEntityCfg("robot")


def _lerp[T: (float, torch.Tensor)](a: float, b: float, s: T) -> T:
  return a + (b - a) * s


@dataclass(kw_only=True)
class GradedRandomRoughCfg(HfRandomUniformTerrainCfg):
  """Random uniform rough heightfield that scales amplitude linearly with curriculum difficulty.

  `amp = amp_range[0] + difficulty * (amp_range[1] - amp_range[0])`
  (default: +-1.0 cm at row 0 -> +-7.5 cm at row 9, matching Eval 15 cm grid & +-6.5 cm L2).
  Uses `noise_range=(0.0, 2.0 * amp)` internally so MuJoCo hfield elevation span is `2 * amp`
  (+-amp around mean) AND `origin.z = amp` matches the mean surface height (never buried).
  """

  amp_range: tuple[float, float] = (0.010, 0.075)
  noise_range: tuple[float, float] = (0.0, 0.020)
  noise_step: float = 0.004
  vertical_scale: float = 0.002
  downsampled_scale: float | None = 0.15
  border_width: float = 0.25

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    amp = self.amp_range[0] + float(difficulty) * (self.amp_range[1] - self.amp_range[0])
    # Quantize 2*amp up to a clean multiple of noise_step so arange covers the full span.
    span = max(2.0 * amp, self.noise_step)
    cfg = replace(self, noise_range=(0.0, span))
    return HfRandomUniformTerrainCfg.function(cfg, difficulty, spec, rng)


@dataclass(kw_only=True)
class TruePyramidSlopedTerrainCfg(HfPyramidSlopedTerrainCfg):
  """Pyramid slope heightfield with true constant planar faces (`min(xx, yy)` vs `xx * yy`)."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")

    if self.inverted:
      slope = -self.slope_range[0] - difficulty * (
        self.slope_range[1] - self.slope_range[0]
      )
    else:
      slope = self.slope_range[0] + difficulty * (
        self.slope_range[1] - self.slope_range[0]
      )

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    border_pixels = int(self.border_width / self.horizontal_scale)
    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)

    inner_width_pixels = width_pixels - 2 * border_pixels
    inner_length_pixels = length_pixels - 2 * border_pixels

    noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)

    if border_pixels > 0:
      height_max = int(
        slope * (inner_width_pixels * self.horizontal_scale) / 2 / self.vertical_scale
      )

      center_x = int(inner_width_pixels / 2)
      center_y = int(inner_length_pixels / 2)

      x = np.arange(0, inner_width_pixels)
      y = np.arange(0, inner_length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)

      xx = (center_x - np.abs(center_x - xx)) / center_x
      yy = (center_y - np.abs(center_y - yy)) / center_y

      xx = xx.reshape(inner_width_pixels, 1)
      yy = yy.reshape(1, inner_length_pixels)

      hf_raw = height_max * np.minimum(xx, yy)

      platform_width = int(self.platform_width / self.horizontal_scale / 2)
      x_pf = inner_width_pixels // 2 - platform_width
      y_pf = inner_length_pixels // 2 - platform_width
      z_pf = hf_raw[x_pf, y_pf] if x_pf >= 0 and y_pf >= 0 else 0
      hf_raw = np.clip(hf_raw, min(0, z_pf), max(0, z_pf))

      noise[
        border_pixels : -border_pixels if border_pixels else width_pixels,
        border_pixels : -border_pixels if border_pixels else length_pixels,
      ] = np.rint(hf_raw).astype(np.int16)
    else:
      height_max = int(slope * self.size[0] / 2 / self.vertical_scale)

      center_x = int(width_pixels / 2)
      center_y = int(length_pixels / 2)

      x = np.arange(0, width_pixels)
      y = np.arange(0, length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)

      xx = (center_x - np.abs(center_x - xx)) / center_x
      yy = (center_y - np.abs(center_y - yy)) / center_y

      xx = xx.reshape(width_pixels, 1)
      yy = yy.reshape(1, length_pixels)

      hf_raw = height_max * np.minimum(xx, yy)

      platform_width = int(self.platform_width / self.horizontal_scale / 2)
      x_pf = width_pixels // 2 - platform_width
      y_pf = length_pixels // 2 - platform_width
      z_pf = hf_raw[x_pf, y_pf]
      hf_raw = np.clip(hf_raw, min(0, z_pf), max(0, z_pf))

      noise = np.rint(hf_raw).astype(np.int16)

    elevation_min = np.min(noise)
    elevation_max = np.max(noise)
    elevation_range = (
      elevation_max - elevation_min if elevation_max != elevation_min else 1
    )

    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max_physical_height * self.base_thickness_ratio

    if elevation_range > 0:
      normalized_elevation = (noise - elevation_min) / elevation_range
    else:
      normalized_elevation = np.zeros_like(noise)

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized_elevation.flatten().astype(np.float32).tolist(),
    )

    if self.inverted:
      hfield_z_offset = -max_physical_height
    else:
      hfield_z_offset = 0

    material_name = color_by_height(spec, noise, unique_id, normalized_elevation)

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[
        self.size[0] / 2,
        self.size[1] / 2,
        hfield_z_offset,
      ],
      material=material_name,
    )

    if self.inverted:
      spawn_height = hfield_z_offset
    else:
      spawn_height = max_physical_height

    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      hfield_z_offset,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)


@dataclass(kw_only=True)
class GradedPyramidStairsTerrainCfg(BoxPyramidStairsTerrainCfg):
  """Pyramid stairs (spawn at top, descend outward) with difficulty-graded step width."""

  step_width_range: tuple[float, float] = (0.42, 0.30)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    sw = self.step_width_range[0] + float(difficulty) * (
      self.step_width_range[1] - self.step_width_range[0]
    )
    cfg = replace(self, step_width=sw)
    return BoxPyramidStairsTerrainCfg.function(cfg, difficulty, spec, rng)


@dataclass(kw_only=True)
class GradedInvertedPyramidStairsTerrainCfg(BoxInvertedPyramidStairsTerrainCfg):
  """Inverted pyramid stairs (spawn in pit, climb outward) with difficulty-graded step width."""

  step_width_range: tuple[float, float] = (0.42, 0.30)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    sw = self.step_width_range[0] + float(difficulty) * (
      self.step_width_range[1] - self.step_width_range[0]
    )
    cfg = replace(self, step_width=sw)
    return BoxInvertedPyramidStairsTerrainCfg.function(cfg, difficulty, spec, rng)


class soft_contact_force_substep:
  """200 Hz 4-substep peak 3D touchdown force excess penalty (pure 2-frame TD window).

  Reads `sensor.data.force_history` of shape `[N, 4_feet, H_substeps, 3]`:
    Penalizes `((relu(f_pk - td_thresh) / td_scale) ** 2).clamp(max=max_per_foot)` ONLY
    on the 2-frame (40 ms) touchdown transition (`just_landed`: in contact now > `contact_thresh`
    AND airborne on at least 1 of the previous 2 control steps), catching boundary-straddling
    compression peaks while leaving normal stance/turning (frames 3..N) strictly 0.0.
  Ignores spawn frames (`episode_length_buf <= spawn_ignore_steps`). Optionally restricted to
  `posture_terrains` (`('flat',)` in Stage-2 so off-flat terrains pay strictly 0.0).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    n, dev = env.num_envs, env.device
    self.was_air_1 = torch.zeros((n, 4), dtype=torch.bool, device=dev)
    self.was_air_2 = torch.zeros((n, 4), dtype=torch.bool, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.was_air_1[env_ids] = False
    self.was_air_2[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    td_thresh: float = 116.0,
    td_scale: float = 50.0,
    contact_thresh: float = 5.0,
    max_per_foot: float = 9.0,
    spawn_ignore_steps: int = 5,
    posture_terrains: tuple[str, ...] | None = None,
    speed_td_bonus: float = 0.0,
    speed_td_start: float = 1.05,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.006,
  ) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None, (
      f"Sensor '{sensor_name}' must set history_length=4 for soft_contact_force_substep"
    )
    # fh: [N, 4_feet, H_substeps, 3] (index 0 = most recent substep)
    f_norm = torch.linalg.norm(fh, dim=-1)
    f_pk = f_norm.max(dim=-1).values      # [N, 4_feet]
    f_now = f_norm[:, :, 0]               # [N, 4_feet]

    fresh = env.episode_length_buf <= 1
    if fresh.any():
      self.was_air_1[fresh] = False
      self.was_air_2[fresh] = False

    in_contact = f_now > contact_thresh
    just_landed = in_contact & (self.was_air_1 | self.was_air_2)
    self.was_air_2 = self.was_air_1
    self.was_air_1 = ~in_contact

    post_spawn = env.episode_length_buf > spawn_ignore_steps
    if speed_td_bonus > 0.0:
      cmd = env.command_manager.get_command("twist")
      assert cmd is not None
      td_thresh = td_thresh + speed_td_bonus * torch.relu(cmd[:, :1].abs() - speed_td_start)
    cost = (
      (torch.relu(f_pk - td_thresh) / td_scale).square().clamp(max=max_per_foot)
      * just_landed.float()
    ).sum(dim=1) * post_spawn.float()

    if posture_terrains is not None:
      on = terrain_in(env, posture_terrains)
    else:
      on = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if scan_sensor_name is not None:
      on &= rough_mdp.flat_ground_mask(env, scan_sensor_name, flat_std)
    if posture_terrains is not None or scan_sensor_name is not None:
      cost = cost * on.float()

    log = env.extras["log"]
    active_env = on & post_spawn
    if active_env.any():
      f_on = f_pk[active_env]
      log["Metrics/foot_force_substep_max_n"] = f_on.max(dim=1).values.mean()
      td_m = just_landed[active_env]
      if td_m.any():
        log["Metrics/foot_td_force_p95_n"] = torch.quantile(f_on[td_m], 0.95)
    return cost


class clean_swing_arch_clearance(feet_swing_height_aligned):
  """Continuous half-sine swing-arch clearance floor (zero single-frame landing spike).

  While a foot is airborne (`found == 0`), requires wheel-bottom ground clearance
  `clearance = height_scan - wheel_radius` to clear:
      h_ref(t_air) = target_clearance * sin(pi * clamp(t_air / arch_dur_s, 0, 1))
  Penalizes `((relu(h_ref - clearance) / target_clearance) ** 2) * in_air` per frame.
  Vanishes smoothly at liftoff (`t_air -> 0`) and pre-touchdown (`t_air >= arch_dur_s`).
  """

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    target_clearance: float = 0.036,
    arch_dur_s: float = 0.22,
    command_name: str = "twist",
    command_threshold: float = 0.05,
    vx_step_min: float = 0.2,
    alpha0: float = 0.0,
    alpha1: float = 0.0,
    ramp_start: int = 0,
    ramp_end: int = 0,
    posture_terrains: tuple[str, ...] | None = None,
    vx_terrains: tuple[str, ...] | None = None,
    vx_terrain_scale: float = 0.30,
    terrain_targets: dict[str, float] | None = None,
    terrain_vx_scales: dict[str, float] | None = None,
    terrain_steer_scales: dict[str, float] | None = None,
    arch_blend: float = 1.0,
    vxstep_target: float = 0.054,
  ) -> torch.Tensor:
    contact_sensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    clearance = env.scene[height_sensor_name].data.heights[:, self.perm] - self.radius
    in_air = contact_sensor.data.found == 0
    t_air = contact_sensor.data.current_air_time
    assert t_air is not None

    self.peak_heights = torch.where(
      in_air, torch.maximum(self.peak_heights, clearance), self.peak_heights
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)

    steer = torch.abs(command[:, 1]) + torch.abs(command[:, 2])
    a = rough_mdp.vx_step_alpha(env, alpha0, alpha1, ramp_start, ramp_end)
    vxm = (steer <= command_threshold) & (command[:, 0].abs() >= vx_step_min)

    vxstep_cost = None
    if arch_blend < 1.0:
      vxstep_active = (steer > command_threshold).float() + a * vxm.float()
      if posture_terrains is not None:
        vxstep_active = vxstep_active * terrain_in(env, posture_terrains).float()
      vx_err = self.peak_heights / max(vxstep_target, 1e-4) - 1.0
      vxstep_cost = torch.sum(torch.square(vx_err) * first_contact.float(), dim=1) * vxstep_active

    if terrain_targets is None and terrain_vx_scales is None and terrain_steer_scales is None:
      vx_w = torch.full_like(steer, a)
      if vx_terrains is not None:
        vx_w = torch.where(
          terrain_in(env, vx_terrains),
          torch.maximum(vx_w, torch.full_like(vx_w, vx_terrain_scale)),
          vx_w,
        )
      active = (steer > command_threshold).float() + vx_w * vxm.float()
      if posture_terrains is not None:
        active = active * terrain_in(env, posture_terrains).float()

      act_fc = first_contact.float() * (active > 0.0).unsqueeze(1).float()
      if act_fc.any():
        env.extras["log"]["Metrics/peak_clearance_mean"] = (
          (self.peak_heights * act_fc).sum() / act_fc.sum().clamp(min=1.0)
        )
      self.peak_heights = torch.where(
        first_contact, torch.zeros_like(self.peak_heights), self.peak_heights
      )

      if arch_blend <= 0.0:
        assert vxstep_cost is not None
        return vxstep_cost
      phase = (t_air / max(arch_dur_s, 1e-3)).clamp(0.0, 1.0)
      h_ref = target_clearance * torch.sin(torch.pi * phase)
      under = torch.relu(h_ref - clearance) / max(target_clearance, 1e-4)
      arch_cost = (under.square() * in_air.float()).sum(dim=1) * active
      if arch_blend >= 1.0:
        return arch_cost
      assert vxstep_cost is not None
      return (1.0 - arch_blend) * vxstep_cost + arch_blend * arch_cost

    tgt = torch.full((env.num_envs, 1), target_clearance, device=env.device)
    if terrain_targets is not None:
      for t_name, val in terrain_targets.items():
        m = terrain_in(env, (t_name,))
        if m.any():
          tgt[m] = val
    vx_s = torch.full_like(steer, a)
    if terrain_vx_scales is not None:
      for t_name, val in terrain_vx_scales.items():
        m = terrain_in(env, (t_name,))
        if m.any():
          vx_s[m] = val
    elif vx_terrains is not None:
      vx_s = torch.where(
        terrain_in(env, vx_terrains),
        torch.maximum(vx_s, torch.full_like(vx_s, vx_terrain_scale)),
        vx_s,
      )
    steer_s = torch.ones_like(steer)
    if terrain_steer_scales is not None:
      for t_name, val in terrain_steer_scales.items():
        m = terrain_in(env, (t_name,))
        if m.any():
          steer_s[m] = val
    active = steer_s * (steer > command_threshold).float() + vx_s * vxm.float()
    if posture_terrains is not None:
      active = active * terrain_in(env, posture_terrains).float()

    act_fc = first_contact.float() * (active > 0.0).unsqueeze(1).float()
    if act_fc.any():
      env.extras["log"]["Metrics/peak_clearance_mean"] = (
        (self.peak_heights * act_fc).sum() / act_fc.sum().clamp(min=1.0)
      )
    self.peak_heights = torch.where(
      first_contact, torch.zeros_like(self.peak_heights), self.peak_heights
    )

    if arch_blend <= 0.0:
      assert vxstep_cost is not None
      return vxstep_cost
    phase = (t_air / max(arch_dur_s, 1e-3)).clamp(0.0, 1.0)
    h_ref = tgt * torch.sin(torch.pi * phase)
    under = torch.relu(h_ref - clearance) / tgt.clamp(min=1e-4)
    arch_cost = (under.square() * in_air.float()).sum(dim=1) * active
    if arch_blend >= 1.0:
      return arch_cost
    assert vxstep_cost is not None
    return (1.0 - arch_blend) * vxstep_cost + arch_blend * arch_cost


class clean_diagonal_gait(rough_mdp.diagonal_gait_v2_vxstep):
  """`dgv2` with integrated dense diagonal-lift shaping during straight-vx bootstrap
  and dynamic ring-buffer resizing so curriculum can smoothly ramp `period` (0.50 -> 0.58 s).

  While `alpha > 0`, straight moving envs receive `0.5 * last_gait + 0.5 * dense_diag`,
  so the separate `diag_swing` reward term is no longer needed. Anti-monopoly EMA gating
  (`tau=1.5s`, deadband `0.10`, ramp `0.10`) passes 100% of alternating trot while shutting
  off single-diagonal repeated hopping within <1s. When `alpha == 0` and `end_mode == "free"`,
  straight moving envs pay 0 and never conflict with `hip_unload_step`.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.air_ema_a = torch.zeros(env.num_envs, device=env.device)
    self.air_ema_b = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      self.air_ema_a.zero_()
      self.air_ema_b.zero_()
    else:
      self.air_ema_a[env_ids] = 0.0
      self.air_ema_b[env_ids] = 0.0

  def set_period(self, period: float) -> None:
    new_w = max(2, round(period / self.step_dt))
    if new_w == self.w:
      return
    n, _, old_w = self.down.shape
    dev = self.down.device
    ordered = torch.roll(self.down, shifts=-self.ptr, dims=2)
    new_down = torch.zeros((n, 2, new_w), dtype=torch.bool, device=dev)
    keep = min(old_w, new_w)
    new_down[:, :, new_w - keep :] = ordered[:, :, old_w - keep :]
    self.w = new_w
    self.down = new_down
    self.ptr = 0
    self.ring = torch.arange(new_w, device=dev)
    self.idx2 = torch.arange(2 * new_w, device=dev)
    self.run_len = self.run_len.clamp(max=float(new_w))
    self.union = self.union.clamp(max=float(new_w))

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
    terrain_scales: dict[str, float] | None = None,
    **kw,
  ):
    if "period" in kw and kw["period"] is not None:
      self.set_period(float(kw["period"]))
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
      res = torch.where(vxm, end, out)
    else:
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
      decay = math.exp(-self.step_dt / 1.5)
      self.air_ema_a.mul_(decay).add_(a_up.float(), alpha=1.0 - decay)
      self.air_ema_b.mul_(decay).add_(b_up.float(), alpha=1.0 - decay)
      gate_a = torch.clamp(1.0 - ((self.air_ema_a - self.air_ema_b) - 0.10) / 0.10, 0.0, 1.0)
      gate_b = torch.clamp(1.0 - ((self.air_ema_b - self.air_ema_a) - 0.10) / 0.10, 0.0, 1.0)
      dense_diag = torch.maximum(a_up.float() * gate_a, b_up.float() * gate_b) * q_air
      env.extras["log"]["Metrics/dgv2_gate_a"] = gate_a.mean()
      env.extras["log"]["Metrics/dgv2_gate_b"] = gate_b.mean()
      blended = a * (0.5 * self.last_gait + 0.5 * dense_diag) + (1.0 - a) * end
      step_m = steer > kw.get("straight_threshold", 1e-3)
      step_blended = (1.0 - 0.5 * a) * out + (0.5 * a) * dense_diag
      out = torch.where(step_m, step_blended, out)
      res = torch.where(vxm, blended, out)
    if terrain_scales is not None:
      sc = torch.ones_like(res)
      for t_name, val in terrain_scales.items():
        m = terrain_in(env, (t_name,))
        if m.any():
          sc = torch.where(m, torch.full_like(sc, val), sc)
      res = res * sc
    return res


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
    in_tol_straight: float = 0.0,      # 0.0 deg straight/stand inward deadband
    in_tol_turn: float = 0.095,        # ~5.4 deg turning buffer (keeps P95 < 12 deg eval limit)
    in_straight_boost: float = 7.0,    # 8.0x quadratic stiffness on straight/stand -> blocks >5 deg spillover
    in_turn_boost: float = 6.5,        # 7.5x quadratic cushion above 5.4 deg while turning
    lin_in_straight: float = 0.18,     # crisp linear restoring slope at small 1-4 deg angles
    lin_in_turn: float = 0.10,
    out_tol_front: float = 0.025,      # ~1.43 deg free front splay deadband
    out_tol_rear: float = 0.042,       # ~2.4 deg free rear toe-out rest band
    out_tol_turn: float = 0.35,        # ~20.0 deg free outward support polygon while turning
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
    lin_w = lin_in_straight * (1.0 - s) + lin_in_turn * s
    in_quad_scale = (1.0 + in_straight_boost) * (1.0 - s) + (1.0 + in_turn_boost) * s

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


class unload_phase_clock:
  """Deterministic 2-dim straight-unload phase clock: [sin(phi), cos(phi)] * is_straight.

  Shared between Actor (`unload_phase` obs), Critic, and `hip_unload_step` via
  `env._unload_phase_clock`. Guarded by `env.common_step_counter` so reward and
  end-of-step observation always read the exact same `t_straight` and `phi`.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.period_s = float(cfg.params.get("period_s", 4.0))
    self.entry_since_s = float(cfg.params.get("entry_since_s", 2.0))
    self.vx_step_min = float(cfg.params.get("vx_step_min", 0.2))
    self.straight_threshold = float(cfg.params.get("straight_threshold", 1e-3))
    self.random_parity = bool(cfg.params.get("random_parity", False))
    n, dev = env.num_envs, env.device
    self.t_straight = torch.zeros(n, device=dev)
    self.was_straight = torch.zeros(n, dtype=torch.bool, device=dev)
    self.is_straight = torch.zeros(n, dtype=torch.bool, device=dev)
    self.parity = torch.zeros(n, device=dev)
    self.phi = torch.zeros(n, device=dev)
    self._last_step = -1
    self._last_out = torch.zeros((n, 2), device=dev)
    env._unload_phase_clock = self

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self.t_straight.zero_()
      self.was_straight.zero_()
      self.is_straight.zero_()
      self.parity.zero_()
      self.phi.zero_()
      self._last_out.zero_()
      self._last_step = -1
      return
    self.t_straight[env_ids] = 0.0
    self.was_straight[env_ids] = False
    self.is_straight[env_ids] = False
    self.parity[env_ids] = 0.0
    self.phi[env_ids] = 0.0
    self._last_out[env_ids] = 0.0

  def advance(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    period_s: float | None = None,
    entry_since_s: float | None = None,
    vx_step_min: float | None = None,
    straight_threshold: float | None = None,
    random_parity: bool | None = None,
  ) -> torch.Tensor:
    step = int(env.common_step_counter)
    if step == self._last_step:
      return self._last_out
    self._last_step = step

    p_s = self.period_s if period_s is None else float(period_s)
    e_s = self.entry_since_s if entry_since_s is None else float(entry_since_s)
    v_min = self.vx_step_min if vx_step_min is None else float(vx_step_min)
    s_thr = self.straight_threshold if straight_threshold is None else float(straight_threshold)
    rnd_par = self.random_parity if random_parity is None else bool(random_parity)

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    steer = torch.hypot(cmd[:, 1], 0.5 * cmd[:, 2])
    is_straight = (steer <= s_thr) & (cmd[:, 0].abs() >= v_min)
    entered = is_straight & (~self.was_straight)
    if rnd_par and entered.any():
      rnd_p = torch.randint(0, 2, (env.num_envs,), device=env.device, dtype=cmd.dtype) * math.pi
      self.parity = torch.where(entered, rnd_p, self.parity)
    base_t = torch.where(entered, torch.full_like(self.t_straight, e_s), self.t_straight)
    self.t_straight = torch.where(
      is_straight, base_t + env.step_dt, torch.zeros_like(self.t_straight)
    )
    self.was_straight = is_straight
    self.is_straight = is_straight
    self.phi = self.parity + (math.pi / p_s) * (self.t_straight - e_s)
    gate = is_straight.to(dtype=cmd.dtype).unsqueeze(1)
    self._last_out = torch.stack((torch.sin(self.phi), torch.cos(self.phi)), dim=1) * gate
    return self._last_out

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    period_s: float = 4.0,
    entry_since_s: float = 2.0,
    vx_step_min: float = 0.2,
    straight_threshold: float = 1e-3,
    random_parity: bool = False,
  ) -> torch.Tensor:
    self.period_s = float(period_s)
    self.entry_since_s = float(entry_since_s)
    self.vx_step_min = float(vx_step_min)
    self.straight_threshold = float(straight_threshold)
    self.random_parity = bool(random_parity)
    return self.advance(env, command_name=command_name)


def unload_phase_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Read-only 2-dim view of the single shared `unload_phase_clock` (for Critic)."""
  clk = getattr(env, "_unload_phase_clock", None)
  if clk is None:
    return torch.zeros((env.num_envs, 2), device=env.device)
  return clk.advance(env)


class hip_unload_step:
  """Clean paired 1-2 alternating diagonal hip-release step on straight driving.

  Key improvements over legacy `diag_step_trig`:
    - Exposes a 4-dim state vector to the Critic (`hip_unload_state`) so value estimation
      is fully Markovian (no blind critic guessing which diagonal is owed!).
    - Initializes `since = entry_since_s (1.6 s)` on reset/straight-entry (with `max_idle_s=3.6`),
      eliminating the t=0.3s startup twitch while guaranteeing a symmetric pair around t=2.0..2.6s.
    - Trims 30+ legacy knobs down to a readable, orthogonal specification.

  `dense_debt=True` (needs the shared `unload_phase_clock`) makes the owed phase dense:
    - A due step stays owed until it is done; there is no timeout. If a new clock cycle
      starts first, the debt moves to that cycle's diagonal, so it always matches the
      phase the actor observes.
    - Until both target wheels are up, each wheel pays linearly for its distance to a
      reference that rises to `h_target` and holds there. Unloading the target wheels
      earns a small credit, which gives a gradient before the wheels leave the ground.
    - Lifting only one target wheel is no longer punished; lifting the other diagonal is.
    - Once both are up, the half-sine arch is paid linearly, for at most `air_budget_s`
      per debt, so repeated hops or hovering cannot farm it.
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
    self._eff_period = (
      torch.full_like(self.since, self.max_idle_s)
      if cfg.params.get("speed_scale_above", 0.0) > 0.0 else None
    )
    self.since_d = torch.full((n, 2), 10.0, device=dev)
    self.owed_t = torch.zeros(n, device=dev)
    self.max_air = torch.zeros(n, device=dev)
    self.z0 = torch.zeros((n, 2), device=dev)
    self.zpk = torch.zeros((n, 2), device=dev)
    self.td_f_pk = torch.zeros((n, 2), device=dev)
    self.last_cycle_idx = torch.zeros(n, dtype=torch.long, device=dev)
    self.pair_pending = torch.zeros(n, dtype=torch.bool, device=dev)
    self.air_used = torch.zeros(n, device=dev)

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
    self.td_f_pk[env_ids] = 0.0
    self.last_cycle_idx[env_ids] = 0
    self.pair_pending[env_ids] = False
    self.air_used[env_ids] = 0.0

  def state(self) -> torch.Tensor:
    """4-dim Critic state: [owed_A, owed_B, since_norm, last_parity_and_pair_window]."""
    c0 = (self.owed & (self.tgt == 0)).float()
    c1 = (self.owed & (self.tgt == 1)).float()
    period = (
      self._eff_period.clamp(min=1e-3) if self._eff_period is not None else max(self.max_idle_s, 1e-3)
    )
    c2 = (self.since / period).clamp(0.0, 1.5) * self.was_straight.float()
    in_pair = (self.since >= self.min_gap_s) & (self.since <= self.pair_window_s)
    c3 = torch.where(self.last == 0, 1.0, -1.0) * torch.where(in_pair, 1.0, 0.3)
    return torch.stack([c0, c1, c2, c3], dim=1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    period_s: float = 4.2,
    entry_since_s: float = 1.8,
    min_gap_s: float = 0.08,
    pair_window_s: float = 0.65,
    cooldown_s: float = 3.0,
    h_target: float = 0.038,
    h_dense_w: float = 2.2,
    land_bonus: float = 12.0,
    reset_sigma: float = 1.6,
    unowed_lift_pay: float = -0.45,
    href_dur_s: float = 0.29,
    min_air_s: float = 0.17,
    q_air_target_s: float = 0.25,
    q_air_cap_s: float = 0.31,
    soft_force_thresh: float = 140.0,
    soft_force_sigma: float = 55.0,
    soft_land_blend: float = 1.0,
    straight_threshold: float = 1e-3,
    vx_step_min: float = 0.2,
    ramp_start: int = 0,
    ramp_end: int = 0,
    posture_terrains: tuple[str, ...] | None = None,
    speed_scale_above: float = 0.0,
    hi_speed_h_target: float = 0.024,
    hi_speed_href_dur_s: float = 0.22,
    hi_speed_min_air_s: float = 0.11,
    hi_speed_q_air_target_s: float = 0.18,
    hi_speed_soft_force_thresh: float = 175.0,
    scan_sensor_name: str | None = None,
    flat_std: float = 0.006,
    dense_debt: bool = False,
    miss_w: float = 1.0,
    unload_w: float = 0.3,
    air_budget_s: float = 0.40,
  ) -> torch.Tensor:
    self.entry_since_s = entry_since_s
    self.max_idle_s = period_s
    self.min_gap_s = min_gap_s
    self.pair_window_s = pair_window_s

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    clock = getattr(env, "_unload_phase_clock", None)
    if clock is not None:
      clock.advance(env, command_name=command_name)
      steer = torch.hypot(cmd[:, 1], 0.5 * cmd[:, 2])
      m = (steer <= straight_threshold) & (cmd[:, 0].abs() >= vx_step_min)
    else:
      steer = cmd[:, 1].abs() + cmd[:, 2].abs()
      m = (steer <= straight_threshold) & (cmd[:, 0].abs() >= vx_step_min)
    if posture_terrains is not None:
      m = m & terrain_in(env, posture_terrains)
      if scan_sensor_name is not None:
        m &= rough_mdp.flat_ground_mask(env, scan_sensor_name, flat_std)

    if speed_scale_above > 0.0:
      vx = cmd[:, 0].abs()
      ratio = (vx / speed_scale_above).clamp(1.0, 1.75)
      self._eff_period = period_s / ratio
      cooldown_s = cooldown_s / ratio
      s_hi = ((vx - 1.05) / 0.95).clamp(0.0, 1.0)
      # Height and touchdown targets broadcast over the two diagonal wheels.
      h_target = _lerp(h_target, hi_speed_h_target, s_hi[:, None])
      href_dur_s = _lerp(href_dur_s, hi_speed_href_dur_s, s_hi[:, None])
      min_air_s = _lerp(min_air_s, hi_speed_min_air_s, s_hi)
      q_air_target_s = _lerp(q_air_target_s, hi_speed_q_air_target_s, s_hi)
      q_air_cap_s = _lerp(q_air_cap_s, 0.24, s_hi)
      soft_force_thresh = _lerp(soft_force_thresh, hi_speed_soft_force_thresh, s_hi[:, None])
    else:
      self._eff_period = None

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
    self.pair_pending &= m
    self.last_cycle_idx = torch.where(m, self.last_cycle_idx, torch.zeros_like(self.last_cycle_idx))

    other = 1 - self.last
    if clock is not None:
      t_clk = clock.t_straight
      cycle_idx = torch.where(
        t_clk >= period_s - 1e-5,
        torch.floor((t_clk - period_s + 1e-5) / period_s).long() + 1,
        torch.zeros_like(self.last_cycle_idx),
      )
      can_start = ~self.owed
      if dense_debt:
        # Unpaid debt follows the clock to the new cycle's diagonal (not mid-swing).
        can_start = can_start | (~self.swung & (self.max_air <= 0.0))
      first_due = m & can_start & (cycle_idx > self.last_cycle_idx)
      pair_due = (
        m
        & (~self.owed)
        & self.pair_pending
        & (self.since >= min_gap_s)
        & (self.since <= pair_window_s)
        & (self.since_d[self.rows, other] >= cooldown_s)
      )
      # Clear expired pair window so we wait cleanly for the next clock cycle.
      # Only judge expiry after the lead lift has finished (`owed` False): during an
      # in-progress lift `since` is still ~period (large) and would wipe pair_pending
      # on the very next step, killing the second diagonal of the pair.
      self.pair_pending &= ~((~self.owed) & (self.since > pair_window_s))
      trig = first_due | (pair_due & ~first_due)
      lead_tgt = torch.where(torch.sin(clock.phi) >= 0.0, 0, 1)
      new_tgt = torch.where(first_due, lead_tgt, other)
      self.last_cycle_idx = torch.where(first_due, cycle_idx, self.last_cycle_idx)
      self.pair_pending = torch.where(
        first_due, torch.ones_like(self.pair_pending), torch.where(pair_due & ~first_due, torch.zeros_like(self.pair_pending), self.pair_pending)
      )
      self.tgt = torch.where(trig, new_tgt, self.tgt)
    else:
      assert not dense_debt, "dense_debt requires the unload_phase_clock observation"
      pair_due = (
        (self.since >= min_gap_s)
        & (self.since <= pair_window_s)
        & (self.since_d[self.rows, other] >= cooldown_s)
      )
      first_due = self.since >= (self._eff_period if self._eff_period is not None else period_s)
      trig = m & ~self.owed & (pair_due | first_due)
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

    if dense_debt:
      # The trigger may catch a wheel mid-air: use its lowest height as ground level.
      self.z0 = torch.where(self.owed[:, None], torch.minimum(self.z0, wz), self.z0)

    data = env.scene[sensor_name].data
    up = data.found == 0
    air = data.current_air_time
    assert air is not None
    ti = self.diag[self.tgt]
    oi = self.diag[1 - self.tgt]
    t_up = up.gather(1, ti).all(1) & ~up.gather(1, oi).any(1)
    all_down = ~up.any(1)
    t_air = air.gather(1, ti).min(1).values

    # 200 Hz 4-substep max 3D ||F||_2 per foot for soft touchdown modulation.
    if data.force_history is not None:
      f_pk_all = torch.linalg.norm(data.force_history, dim=-1).max(dim=-1).values
    else:
      assert data.force is not None
      f_pk_all = torch.linalg.norm(data.force, dim=-1)
    f_pk_tgt = f_pk_all.gather(1, ti)

    qa = torch.where(
      t_air > q_air_cap_s, torch.exp(-torch.square((t_air - q_air_cap_s) / 0.10)), 1.0
    )
    self.max_air = torch.where(trig, torch.zeros_like(self.max_air), self.max_air)
    self.air_used = torch.where(trig, torch.zeros_like(self.air_used), self.air_used)
    self.td_f_pk = torch.where(trig[:, None], torch.zeros_like(self.td_f_pk), self.td_f_pk)
    self.max_air = torch.where(
      self.owed & t_up, torch.maximum(self.max_air, t_air), self.max_air
    )
    self.swung |= self.owed & t_up & (t_air >= min_air_s)
    # Track touchdown force peaks across the landing transition (handles 1-step staggered TD).
    self.td_f_pk = torch.where(
      (self.owed & self.swung)[:, None],
      torch.maximum(self.td_f_pk, f_pk_tgt),
      self.td_f_pk,
    )
    done = self.owed & self.swung & all_down

    leg_abs_deg = torch.rad2deg(q_rear.abs())[self.rows, self.tgt]
    q_reset = 0.35 + 0.65 * torch.exp(-torch.square(leg_abs_deg / reset_sigma))
    hl = self.zpk - self.z0
    qh = torch.exp(-torch.square((hl - h_target) / 0.015)).mean(1)
    qe = torch.exp(-torch.square((hl[:, 0] - hl[:, 1]) / 0.012))
    q_air_done = torch.exp(-torch.square((self.max_air - q_air_target_s).clamp(max=0.0) / 0.08))
    raw_soft = torch.exp(
      -0.5 * torch.square(torch.clamp(self.td_f_pk - soft_force_thresh, min=0.0) / soft_force_sigma)
    ).mean(1)
    soft_land = (1.0 - soft_land_blend) + soft_land_blend * raw_soft
    cd_ok = (self.since_d[self.rows, self.tgt] >= cooldown_s).float()
    bonus = (
      land_bonus
      * soft_land
      * q_reset
      * (0.25 + 0.35 * qh + 0.20 * qe + 0.20 * q_air_done)
      * done.float()
      * cd_ok
    )

    not_owed_r = torch.where(all_down, 1.0, unowed_lift_pay)
    owed_r = torch.where(
      t_up, 0.65 * qa, torch.where(all_down, 0.0, unowed_lift_pay)
    )
    ta = air.gather(1, ti)
    href = h_target * torch.sin(torch.pi * (ta / href_dur_s).clamp(0.0, 1.0))
    if dense_debt:
      h_now = (wz - self.z0).clamp(min=0.0)
      self.air_used = self.air_used + self.step_dt * (self.owed & t_up).float()
      in_budget = (self.air_used <= air_budget_s).float()
      arch = (1.0 - (h_now - href).abs() / h_target).clamp(0.0, 1.0).mean(1)
      lift_r = (0.65 * qa + h_dense_w * arch) * in_budget
      rise = (2.0 * self.owed_t[:, None] / href_dur_s).clamp(0.0, 1.0)
      ref_up = h_target * torch.sin(0.5 * torch.pi * rise)
      miss = ((ref_up - h_now) / h_target).clamp(0.0, 1.0).mean(1)
      load = f_pk_tgt.sum(1) / f_pk_all.sum(1).clamp(min=1.0)
      unload = (1.0 - 2.0 * load).clamp(0.0, 1.0)
      wrong = up.gather(1, oi).any(1)
      try_r = -miss_w * miss + unload_w * unload * (~wrong).float()
      # A completed swing may touch down one wheel at a time without being charged.
      try_r = torch.where(self.swung, torch.zeros_like(try_r), try_r)
      try_r = try_r + unowed_lift_pay * wrong.float()
      owed_r = torch.where(t_up, lift_r, try_r)
      r = torch.where(self.owed & ~done, owed_r, not_owed_r) + bonus
      env.extras["log"]["Metrics/unload_miss"] = (miss * self.owed.float()).sum() / (
        self.owed.float().sum().clamp(min=1.0)
      )
      env.extras["log"]["Metrics/unload_owed_frac"] = (self.owed & m).float().sum() / (
        m.float().sum().clamp(min=1.0)
      )
      # Paying late clears every cycle that has started, so the next debt waits for the clock.
      self.last_cycle_idx = torch.where(done, cycle_idx, self.last_cycle_idx)
    else:
      r = torch.where(self.owed & ~done, owed_r, not_owed_r) + bonus
      hd = torch.exp(-torch.square((wz - self.z0 - href) / 0.015)).mean(1)
      guide_ok = self.owed & t_up & (self.owed_t <= 0.70) & (cd_ok > 0.5)
      r = r + h_dense_w * hd * guide_ok.float()

    td_f_done = self.td_f_pk.max(1).values
    self.last = torch.where(done, self.tgt, self.last)
    self.since = torch.where(done, torch.zeros_like(self.since), self.since)
    self.since_d[self.rows, self.tgt] = torch.where(
      done, torch.zeros_like(self.since), self.since_d[self.rows, self.tgt]
    )
    self.owed &= ~done
    self.swung &= ~done
    self.td_f_pk = torch.where(done[:, None], torch.zeros_like(self.td_f_pk), self.td_f_pk)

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
    log["Metrics/unload_td_force_n"] = (td_f_done * done.float()).sum() / nd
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
  stair_terrains: tuple[str, ...] | None = None,
  stair_scale: float = 1.0,
  off_flat_wide_tail: bool = False,
  off_flat_b_move: float = 0.080,
  off_flat_b_zero: float = 0.050,
  off_flat_c: float = 0.32,
) -> torch.Tensor:
  """Terrain-aware yaw tracking with decoupled roll/pitch damping (`xy_std`) and optional pseudo-L1 core."""
  asset = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  if full_terrains is None:
    full = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    full_f = torch.ones(env.num_envs, device=env.device)
    scaled = full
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
  if off_flat_wide_tail:
    ez_abs = (command[:, 2] - actual[:, 2]).abs()
    rho_z = torch.sqrt(ez_abs.square() + l1_eps**2) - l1_eps
    bz = torch.where(command[:, 2].abs() < 0.05, off_flat_b_zero, off_flat_b_move)
    wide_yaw = 0.65 * torch.exp(-rho_z / bz) + 0.35 / (1.0 + (ez_abs / off_flat_c).square())
    yaw_score = torch.where(full, yaw_score, wide_yaw)
  out = xy_damp * yaw_score
  if stair_terrains is not None and stair_scale != 1.0:
    out = torch.where(terrain_in(env, stair_terrains), out * stair_scale, out)
  return out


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
  off_flat_decoupled: bool = False,
  terrain_lin_cfgs: dict[str, dict[str, float]] | None = None,
  wide_tail_weight: float = 0.0,
  wide_tail_c: float = 0.65,
  wide_tail_vx_start: float = 1.02,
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
  if wide_tail_weight > 0.0:
    fast_flat = full_f.bool() & (command[:, 0].abs() > wide_tail_vx_start)
    tail = 1.0 / (1.0 + err_sq.sum(dim=1) / wide_tail_c**2)
    xy_score = torch.where(
      fast_flat, (1.0 - wide_tail_weight) * xy_score + wide_tail_weight * tail, xy_score
    )
  base_out = z_damp * xy_score
  if not (off_flat_decoupled and terrain_lin_cfgs):
    return base_out
  out = base_out
  is_stand = torch.norm(command, dim=1) < 0.05
  for t_name, tc in terrain_lin_cfgs.items():
    m = terrain_in(env, (t_name,))
    if not m.any():
      continue
    if tc.get("joint_2d", False):
      e2_sq = err_sq[:, 0] + err_sq[:, 1]
      dec_score = tc["w_scale"] * (
        0.75 * torch.exp(-e2_sq / (tc["bx"] ** 2))
        + 0.25 / (1.0 + e2_sq / (tc["cx"] ** 2))
      )
      out = torch.where(m, dec_score, out)
      continue
    qs = []
    for i, (bk, ck) in enumerate((("bx", "cx"), ("by", "cy"))):
      ei = (command[:, i] - actual[:, i]).abs()
      rho_i = torch.sqrt(ei.square() + l1_eps**2) - l1_eps
      bi = torch.where(
        is_stand,
        torch.full_like(ei, tc["b_stand"]),
        torch.where(
          command[:, i].abs() < 0.05,
          torch.full_like(ei, tc["b_zero"]),
          torch.full_like(ei, tc[bk]),
        ),
      )
      ci = torch.where(
        is_stand,
        torch.full_like(ei, tc["c_stand"]),
        torch.where(
          command[:, i].abs() < 0.05,
          torch.full_like(ei, tc["c_zero"]),
          torch.full_like(ei, tc[ck]),
        ),
      )
      qs.append(0.60 * torch.exp(-rho_i / bi) + 0.40 / (1.0 + (ei / ci).square()))
    qx, qy = qs[0], qs[1]
    ax_x = command[:, 0].abs() >= 0.05
    ax_y = command[:, 1].abs() >= 0.05
    only_x = ax_x & (~ax_y)
    only_y = (~ax_x) & ax_y
    comb_sym = 0.35 * (qx + qy) + 0.30 * (qx * qy)
    comb_x = 0.60 * qx + 0.10 * qy + 0.30 * (qx * qy)
    comb_y = 0.60 * qy + 0.10 * qx + 0.30 * (qx * qy)
    comb = torch.where(only_x, comb_x, torch.where(only_y, comb_y, comb_sym))
    dec_score = tc["w_scale"] * comb
    out = torch.where(m, dec_score, out)
  return out


class variable_posture_terrain(mdp.variable_posture):
  """Wheel-legged posture: tight thigh during straight rolling, open during vy/wz stepping."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    asset = env.scene[cfg.params["asset_cfg"].name]
    _, self._joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    self._device = env.device
    self._std_keys: dict[str, tuple | None] = {
      "std_standing": self._dict_key(cfg.params.get("std_standing")),
      "std_walking": self._dict_key(cfg.params.get("std_walking")),
      "std_running": self._dict_key(cfg.params.get("std_running")),
      "std_rolling": self._dict_key(cfg.params.get("std_rolling")),
    }
    if cfg.params.get("std_rolling") is not None:
      self.std_rolling = self._resolve_std(cfg.params["std_rolling"])
    else:
      self.std_rolling = self.std_walking

  @staticmethod
  def _dict_key(d) -> tuple | None:
    if d is None:
      return None
    return tuple(sorted((str(k), float(v)) for k, v in d.items()))

  def _resolve_std(self, d) -> torch.Tensor:
    _, _, vals = resolve_matching_names_values(data=d, list_of_strings=self._joint_names)
    return torch.tensor(vals, device=self._device, dtype=torch.float32)

  def _maybe_refresh_std(self, name: str, d) -> None:
    key = self._dict_key(d)
    if key == self._std_keys.get(name):
      return
    self._std_keys[name] = key
    if d is None:
      if name == "std_rolling":
        self.std_rolling = self.std_walking
      return
    setattr(self, name, self._resolve_std(d))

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
    flat_terrains: tuple[str, ...] | None = None,
    flat_scale: float = 1.0,
    off_flat_standing_scale: float = 1.0,
  ) -> torch.Tensor:
    self._maybe_refresh_std("std_standing", std_standing)
    self._maybe_refresh_std("std_walking", std_walking)
    self._maybe_refresh_std("std_running", std_running)
    self._maybe_refresh_std("std_rolling", std_rolling)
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
    if flat_terrains is not None:
      is_flat = terrain_in(env, flat_terrains)
      stand_std = torch.where(
        is_flat.unsqueeze(1), self.std_standing, self.std_standing * off_flat_standing_scale
      )
    else:
      is_flat = None
      stand_std = self.std_standing
    std = torch.where((total_speed < walking_threshold).unsqueeze(1), stand_std, active_std)
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    out = torch.exp(-torch.mean(torch.square(current_joint_pos - desired_joint_pos) / (std**2), dim=1))
    if walking_terrains is not None:
      moving = total_speed >= walking_threshold
      off = ~terrain_in(env, walking_terrains) & moving
      out = torch.where(off, out * stair_walk_scale, out)
    if is_flat is not None and flat_scale != 1.0:
      out = torch.where(is_flat, out * flat_scale, out)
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
  asset_cfg: SceneEntityCfg = _ROBOT,
  stair_terrains: tuple[str, ...] = ("stairs_up", "stairs_down"),
  stair_yaw_noise: float = 0.06,
  stair_tilt: float = 0.10,
  flat_high_speed_corridor: bool = False,
  flat_terrains: tuple[str, ...] = ("flat",),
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
    if stair_tilt > 0.0:
      pose_samples[on_stairs, 3] = pose_samples[on_stairs, 3].clamp(-stair_tilt, stair_tilt)
      pose_samples[on_stairs, 4] = pose_samples[on_stairs, 4].clamp(-stair_tilt, stair_tilt)

  if flat_high_speed_corridor:
    flat = terrain_in(env, flat_terrains)[env_ids]
    yaw = torch.randint(2, (len(env_ids),), device=env.device) * math.pi
    yaw += torch.empty_like(yaw).uniform_(-0.20, 0.20)
    pose_samples[flat, 5] = yaw[flat]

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

  if not hasattr(env, "_clean_spawn_xy"):
    env._clean_spawn_xy = env.scene.env_origins[:, :2].clone()
  if not hasattr(env, "_clean_spawn_yaw"):
    env._clean_spawn_yaw = torch.zeros(env.num_envs, device=env.device)
  env._clean_spawn_xy[env_ids] = positions[:, :2]
  w, x, y, z = orientations[:, 0], orientations[:, 1], orientations[:, 2], orientations[:, 3]
  env._clean_spawn_yaw[env_ids] = torch.atan2(
    2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)
  )


class safe_upright(mdp.upright):
  """`mdp.upright` with world-up fallback and optional stair weight attenuation."""

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    std: float,
    stair_terrains: tuple[str, ...] | None = None,
    stair_scale: float = 1.0,
    **kw,
  ) -> torch.Tensor:
    try:
      out = super().__call__(env, std=std, **kw)
    except RuntimeError:
      out = super().__call__(env, std=std, **{**kw, "terrain_sensor_names": None})
    if stair_terrains is not None and stair_scale != 1.0:
      out = torch.where(terrain_in(env, stair_terrains), out * stair_scale, out)
    return out


def non_wheel_contact_cost(
  env: ManagerBasedRlEnv,
  thigh_w: float = 0.35,
  shank_w: float = 0.30,
  trunk_w: float = 1.0,
  terrain_weights: dict[str, tuple[float, float, float]] | None = None,
) -> torch.Tensor:
  """Combined soft contact penalty for thigh, shank, and trunk (use negative weight)."""
  thigh = mdp.self_collision_cost(env, sensor_name="thigh_ground_touch")
  shank = mdp.self_collision_cost(env, sensor_name="shank_ground_touch")
  trunk = mdp.self_collision_cost(env, sensor_name="trunk_ground_touch")
  if terrain_weights is None:
    return thigh_w * thigh + shank_w * shank + trunk_w * trunk
  tw = torch.full_like(thigh, thigh_w)
  sw = torch.full_like(shank, shank_w)
  bw = torch.full_like(trunk, trunk_w)
  for t_name, (w_t, w_s, w_b) in terrain_weights.items():
    m = terrain_in(env, (t_name,))
    if m.any():
      tw = torch.where(m, torch.full_like(tw, w_t), tw)
      sw = torch.where(m, torch.full_like(sw, w_s), sw)
      bw = torch.where(m, torch.full_like(bw, w_b), bw)
  return tw * thigh + sw * shank + bw * trunk


def heading_drift_straight_only(
  env: ManagerBasedRlEnv,
  terrains: tuple[str, ...] = ("stairs_up", "stairs_down"),
  tolerance: float = 0.7,
  command_name: str = "twist",
) -> torch.Tensor:
  """Heading drift penalty applied strictly on straight-stair episodes (not stair omni turns)."""
  term = env.command_manager.get_term(command_name)
  raw = rough_mdp.heading_drift_penalty(env, terrains=terrains, tolerance=tolerance)
  return raw * term.straight.float() if hasattr(term, "straight") else raw


def base_height_zone_clean(
  env: ManagerBasedRlEnv,
  target_height: float = 0.40,
  tol: float = 0.022,
  asset_name: str = "robot",
  posture_terrains: tuple[str, ...] | None = None,
  scan_sensor_name: str | None = None,
  flat_std: float = 0.015,
  stair_terrains: tuple[str, ...] | None = ("stairs_up", "stairs_down"),
  stair_min_height: float = 0.33,
  stair_scale: float = 8.0 / 45.0,
) -> torch.Tensor:
  """Unified base height zone: band deadzone on continuous terrains + anti-crouch floor on stairs."""
  asset = env.scene[asset_name]
  if scan_sensor_name is not None:
    ground_z = env.scene[scan_sensor_name].data.hit_pos_w[:, :, 2].mean(dim=1)
    h = asset.data.root_link_pos_w[:, 2] - ground_z
  else:
    h = asset.data.root_link_pos_w[:, 2]
  err = torch.clamp((h - target_height).abs() - tol, min=0.0)
  cost = torch.square(err)
  on_st = (
    terrain_in(env, stair_terrains)
    if stair_terrains is not None
    else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  )
  if posture_terrains is not None:
    assert scan_sensor_name is not None
    on = (
      terrain_in(env, posture_terrains)
      | rough_mdp.flat_ground_mask(env, scan_sensor_name, flat_std)
    ) & (~on_st)
    cost = cost * on.float()
  if stair_terrains is not None:
    s_err = torch.relu(stair_min_height - h)
    cost = cost + stair_scale * (s_err + 5.0 * s_err.square()) * on_st.float()
  env.extras["log"]["Metrics/base_height_mean_m"] = h.mean()
  return cost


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


class CleanRoughFastVelocityCommand(CleanRoughVelocityCommand):
  """Keep the old sampler on stairs/slopes, extending forward travel on easier ground."""

  cfg: CleanRoughFastVelocityCommandCfg

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.cfg.terrain_generator is None or terrain.terrain_origins is None:
      # terrain_in matches every column on a plane, including stairs.
      rough_mdp.BucketVelocityCommand._resample_command(self, env_ids)
    else:
      super()._resample_command(env_ids)
    cfg = self.cfg
    flat = terrain_in(self._env, ("flat",))[env_ids]
    levels = getattr(terrain, "terrain_levels", None)
    if levels is not None and cfg.rough_fast_max_vx > 1.0:
      easy = ~flat & terrain_in(self._env, ("random_rough",))[env_ids] & (levels[env_ids] <= 4)
      ids = env_ids[easy]
      vx = self.vel_command_b[ids, 0]
      self.vel_command_b[ids, 0] = vx + vx.relu() * (cfg.rough_fast_max_vx - 1.0)
      self.vel_command_w[ids] = self.vel_command_b[ids]

    ids = env_ids[flat]
    if not len(ids):
      return
    self.straight[ids] = False
    bucket = self.bucket[ids]
    # Transfer the extra long probability proportionally from these three buckets.
    donors = ("standing", "slow", "combo")
    transfer = (cfg.flat_long_prob - cfg.p["long"]) / sum(cfg.p[b] for b in donors)
    eligible = torch.zeros_like(bucket, dtype=torch.bool)
    for name in donors:
      eligible |= bucket == ALL_BUCKETS.index(name)
    promote = eligible & (torch.rand(len(ids), device=self.device) < transfer)
    bucket[promote] = ALL_BUCKETS.index("long")
    self.bucket[ids] = bucket
    self.is_standing_env[ids] = bucket == ALL_BUCKETS.index("standing")

    lo, hi = cfg.flat_lin_vel_x
    vx_ids = ids[bucket == ALL_BUCKETS.index("vx")]
    u = torch.rand(len(vx_ids), device=self.device)
    self.vel_command_b[vx_ids, 0] = torch.where(
      torch.rand_like(u) < 0.75, 0.3 + u * (hi - 0.3), lo + u * (-0.3 - lo)
    )

    long_ids = ids[bucket == ALL_BUCKETS.index("long")]
    u = torch.rand(len(long_ids), device=self.device)
    old_sign = torch.where(torch.rand_like(u) < 0.5, -1.0, 1.0)
    self.vel_command_b[long_ids, 0] = torch.where(
      torch.rand_like(u) < 0.85, 1.05 + u * (hi - 1.05), old_sign * (0.8 + 0.2 * u)
    )
    self.vel_command_b[long_ids, 1:] = 0.0
    self.time_left[long_ids] = 1e9

    combo_ids = ids[bucket == ALL_BUCKETS.index("combo")]
    ranges = (cfg.flat_lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z)
    combo = torch.stack(
      [torch.empty(len(combo_ids), device=self.device).uniform_(*bounds) for bounds in ranges],
      dim=1,
    )
    combo[:, 1:] /= combo[:, :1].abs().clamp(min=1.0)
    self.vel_command_b[combo_ids] = combo
    self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class CleanRoughFastVelocityCommandCfg(CleanRoughVelocityCommandCfg):
  # The inherited symmetric single-axis sampler must keep ranges.lin_vel_x at ±1.
  flat_lin_vel_x: tuple[float, float] = (-1.0, 2.0)
  flat_long_prob: float = 0.20
  rough_fast_max_vx: float = 1.4

  def build(self, env) -> CleanRoughFastVelocityCommand:
    return CleanRoughFastVelocityCommand(self, env)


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
    up_score: float = 0.75,
    down_score: float = 0.45,
    stair_up_score: float = 0.45,
    stair_up_dist: float = 2.4,
    stair_dn_dist: float = 1.2,
    min_steps: int = 50,
    fell_term: str = "fell_over",
  ) -> dict[str, torch.Tensor]:
    terrain = env.scene.terrain
    term = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]

    steps = term.track_steps[env_ids]
    n = steps.clamp(min=1.0)
    score = 0.5 * (term.track_lin_sum[env_ids] + term.track_ang_sum[env_ids]) / n
    fell = env.termination_manager.get_term(fell_term)[env_ids]
    valid = steps >= min_steps

    # 1. Stairs: signed forward/backward progress from exact spawn pose on straight-travel episodes only.
    on_stair_straight = terrain_in(env, stair_terrains)[env_ids] & term.straight[env_ids]
    if hasattr(env, "_clean_spawn_xy"):
      spawn_xy = env._clean_spawn_xy[env_ids]
    else:
      spawn_xy = env.scene.env_origins[env_ids, :2]
    if hasattr(env, "_clean_spawn_yaw"):
      spawn_yaw = env._clean_spawn_yaw[env_ids]
    elif hasattr(term, "heading_target"):
      spawn_yaw = term.heading_target[env_ids]
    else:
      spawn_yaw = torch.zeros(len(env_ids), device=env.device)
    delta = asset.data.root_link_pos_w[env_ids, :2] - spawn_xy
    fwd_dir = torch.stack([torch.cos(spawn_yaw), torch.sin(spawn_yaw)], dim=1)
    cmd_sgn = torch.where(term.vel_command_b[env_ids, 0] >= 0.0, 1.0, -1.0)
    signed_dist = (delta * fwd_dir).sum(dim=1) * cmd_sgn
    is_bwd_stair = on_stair_straight & (term.vel_command_b[env_ids, 0] < 0.0)
    cur_lvl = terrain.terrain_levels[env_ids]
    stair_up = on_stair_straight & (~fell) & (signed_dist > stair_up_dist) & (score >= stair_up_score)
    stair_dn = (
      on_stair_straight
      & (fell | ((signed_dist < stair_dn_dist) & ((~is_bwd_stair) | (cur_lvl >= 7))))
      & (~stair_up)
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
        out[f"{name}_ge7_frac"] = (levels[m] >= 7.0).float().mean()
    return out


def clean_flat_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  stage_b_start: int = 28800,   # iter 1200 (24 steps/iter)
  stage_b_end: int = 60000,     # iter 2500
  stage_c_start: int = 60000,   # iter 2500
  stage_c_end: int = 86400,     # iter 3600 (then steady 3600..8000 = 4400 iters)
  update_levels: int = 10,
) -> dict[str, torch.Tensor]:
  """Condensed single-shot Stage-1 curriculum reproducing v11b -> v12_arch_val -> v12e@9250:
    Stage A (0..28800):     exact v11b boot smooth_hip_guard (0.0/0.05/0.08), track_ang=2.2, loose pose calf=0.36 (DR=0, obs_delay=(0,)).
    Stage B (28800..60000): v11b-exact smooth_hip_guard + arch clearance + full L2 DR/delay (s_b: 0->1, s_c=0).
    Stage C (60000..86400): interpolate smoothly (incl. pose calf 0.36->0.28) to exact v12e@9250 final values (s_c: 0->1).
  """
  out = rough_mdp.l2_aligned_dr_curriculum(
    env,
    env_ids,
    start_step=stage_b_start,
    end_step=stage_b_end,
    update_levels=update_levels,
    ramp_real_id=True,
  )
  t = env.common_step_counter
  s_b_raw = (1.0 if t >= stage_b_end else 0.0) if stage_b_end <= stage_b_start else min(
    max((t - stage_b_start) / (stage_b_end - stage_b_start), 0.0), 1.0
  )
  s_c_raw = (1.0 if t >= stage_c_end else 0.0) if stage_c_end <= stage_c_start else min(
    max((t - stage_c_start) / (stage_c_end - stage_c_start), 0.0), 1.0
  )
  bucket_b = int(round(s_b_raw * update_levels))
  bucket_c = int(round(s_c_raw * update_levels))
  bucket = (bucket_b, bucket_c)
  prev = getattr(env, "_clean_flat_curr_bucket", None)
  if bucket != prev:
    env._clean_flat_curr_bucket = bucket
    sb = bucket_b / float(update_levels)
    sc = bucket_c / float(update_levels)
    rm = env.reward_manager
    updates = (
      (
        "track_linear_velocity",
        _lerp(_lerp(1.6, 4.8, sb), 4.3, sc),
        {"std": _lerp(0.45, 0.25, sb), "std_y": _lerp(0.40, 0.22, sb), "l1_ratio": _lerp(0.0, 0.42, sb)},
      ),
      (
        "track_angular_velocity",
        _lerp(2.2, 6.4, sb),
        {"std": _lerp(0.45, 0.18, sb), "l1_ratio": _lerp(0.0, 0.48, sb)},
      ),
      (
        "pose",
        _lerp(_lerp(1.0, 1.30, sb), 1.40, sc),
        {
          "roll_blend": _lerp(0.0, 1.0, sb),
          "std_rolling": {
            r".*(FR|FL|RR|RL)_hip_joint.*": 0.16,
            r".*(FR|FL|RR|RL)_thigh_joint.*": 0.06,
            r".*(FR|FL|RR|RL)_calf_joint.*": _lerp(0.36, 0.28, sc),
          },
          "std_walking": {
            r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
            r".*(FR|FL|RR|RL)_thigh_joint.*": _lerp(0.22, 0.21, sc),
            r".*(FR|FL|RR|RL)_calf_joint.*": _lerp(0.36, 0.34, sc),
          },
          "std_running": {
            r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
            r".*(FR|FL|RR|RL)_thigh_joint.*": _lerp(0.22, 0.21, sc),
            r".*(FR|FL|RR|RL)_calf_joint.*": _lerp(0.36, 0.34, sc),
          },
        },
      ),
      (
        "dgv2",
        _lerp(_lerp(1.05, 1.00, sb), 0.85, sc),
        {
          "period": _lerp(0.50, 0.595, sb),
          "sigma": _lerp(_lerp(0.05, 0.055, sb), 0.075, sc),
        },
      ),
      (
        "foot_swing_clearance",
        _lerp(-0.8, -2.25, sb),
        {
          "arch_blend": sb,
          "vxstep_target": 0.054,
          "target_clearance": _lerp(0.034, 0.036, sb),
          "arch_dur_s": _lerp(0.20, 0.22, sb),
        },
      ),
      ("leg_energy", -0.0005, {}),
      (
        "smooth_hip_guard",
        _lerp(_lerp(-2.0, -28.0, sb), -32.0, sc),
        {
          "in_tol_straight": _lerp(0.015, 0.025, sc),
          "in_tol_turn": _lerp(0.122, 0.095, sc),
          "in_straight_boost": _lerp(0.0, 4.0, sc),
          "in_turn_boost": _lerp(4.5, 6.5, sc),
          "lin_in_straight": _lerp(0.05, 0.10, sc),
          "lin_in_turn": _lerp(0.08, 0.10, sc),
        },
      ),
      ("hip_thermal", _lerp(_lerp(-0.0005, -0.055, sb), -0.12, sc), {}),
      (
        "hip_unload_step",
        _lerp(_lerp(2.5, 3.0, sb), 2.8, sc),
        {
          "period_s": 4.0,
          "entry_since_s": 2.0,
          "h_target": _lerp(_lerp(0.044, 0.038, sb), 0.033, sc),
          "h_dense_w": 2.2,
          "href_dur_s": _lerp(0.23, 0.29, sb),
          "min_air_s": _lerp(0.12, 0.16, sb),
          "q_air_target_s": _lerp(0.20, 0.24, sb),
          "q_air_cap_s": _lerp(0.24, 0.30, sb),
          "soft_land_blend": _lerp(0.0, 1.0, sb),
        },
      ),
      (
        "soft_contact_force_substep",
        _lerp(_lerp(0.0, -1.05, sb), -1.35, sc),
        {
          "td_thresh": _lerp(110.0, 116.0, sc),
          "td_scale": _lerp(55.0, 50.0, sc),
        },
      ),
    )
    for name, w, p_upd in updates:
      if name in rm.active_terms:
        tcfg = rm.get_term_cfg(name)
        tcfg.weight = w
        tcfg.params.update(p_upd)
  out["stage_b_s"] = torch.tensor(s_b_raw, device=env.device)
  out["stage_c_s"] = torch.tensor(s_c_raw, device=env.device)
  out["reward_scale"] = torch.tensor(s_b_raw, device=env.device)
  return out
