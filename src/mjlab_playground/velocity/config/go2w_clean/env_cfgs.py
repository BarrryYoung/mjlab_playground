"""Clean, flat two-stage Go2W configuration (zero deep inheritance chains).

Two functions only:
  1. `unitree_go2w_flat_clean_env_cfg`:  12 orthogonal rewards on top of Barry's `en5e4` base
     (Real-ID + Feishu L2 DR curriculum + smooth hip guard + Markov thermal guard + Critic-visible 1-2 unload step).
  2. `unitree_go2w_rough_clean_env_cfg`: 14 non-conflicting rewards for the unified all-terrain policy
     (warm-started from Clean-Flat + TeacherAnchorPPO flat KL anchor + omni slopes/rough + 15% omni stairs).
"""

from __future__ import annotations

from dataclasses import fields, replace

from mjlab.entity import EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import flat as flat_terrain
from mjlab.utils.noise import GaussianNoiseCfg

from mjlab_playground.asset_zoo.robots.unitree_go2w.go2w_constants import (
  ALIGNED_V2_COLLISION,
  BASE_BODY,
  GO2W_ALIGNED_CALF_ACTUATOR_CFG,
  GO2W_ALIGNED_HIP_THIGH_ACTUATOR_CFG,
  GO2W_ALIGNED_WHEEL_ACTUATOR_CFG,
  WHEEL_GEOM_NAMES,
  get_spec_m22,
)
from mjlab_playground.velocity import mdp
from mjlab_playground.velocity.config.go2w.env_cfgs import (
  _LEG_ACTION_SCALE,
  _LEG_JOINTS,
  _SDK_LEGS,
  _SDK_WHEELS,
  _WHEEL_ACTION_SCALE,
  _WHEEL_JOINTS,
  _make_go2w_base_cfg,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg,
)
from mjlab_playground.velocity.config.go2w_climb import climb_mdp
from mjlab_playground.velocity.config.go2w_climb.env_cfgs import (
  _SHANK_GEOMS,
  _THIGH_GEOMS,
  _TRUNK_GEOMS,
  _body_ground_sensor,
)
from mjlab_playground.velocity.config.go2w_rough import rough_mdp
from mjlab_playground.velocity.config.go2w_rough.toe import with_toe

from . import clean_mdp

_STAIRS_ONLY = ("stairs_up", "stairs_down")
_CONTINUOUS_TERRAINS = ("flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv")
_HIP_THIGH = (".*_hip_joint", ".*_thigh_joint")
_CALF = (".*_calf_joint",)
_WHEEL = (".*_wheel_joint",)

CLEAN_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=6,
  curriculum=True,
  sub_terrains={
    "flat": flat_terrain(proportion=0.16),
    "random_rough": clean_mdp.GradedRandomRoughCfg(
      proportion=0.18,
      amp_range=(0.010, 0.075),
      noise_step=0.004,
      vertical_scale=0.002,
      downsampled_scale=0.15,
      border_width=0.25,
    ),
    "hf_pyramid_slope": clean_mdp.TruePyramidSlopedTerrainCfg(
      proportion=0.16,
      slope_range=(0.06, 0.35),
      platform_width=0.80,
      border_width=0.25,
      inverted=False,
    ),
    "hf_pyramid_slope_inv": clean_mdp.TruePyramidSlopedTerrainCfg(
      proportion=0.16,
      slope_range=(0.06, 0.35),
      platform_width=0.80,
      border_width=0.25,
      inverted=True,
    ),
    # Swapped to match true travel direction:
    # stairs_up = inverted pit (climb UP out of pit); stairs_down = pyramid (descend DOWN from top).
    "stairs_up": clean_mdp.GradedInvertedPyramidStairsTerrainCfg(
      proportion=0.18,
      step_height_range=(0.030, 0.155),
      step_width=0.36,
      step_width_range=(0.42, 0.30),
      platform_width=1.8,
      border_width=0.40,
    ),
    "stairs_down": clean_mdp.GradedPyramidStairsTerrainCfg(
      proportion=0.16,
      step_height_range=(0.030, 0.155),
      step_width=0.36,
      step_width_range=(0.42, 0.30),
      platform_width=1.8,
      border_width=0.40,
    ),
  },
  add_lights=True,
)


def _clean_terrain_scan():
  scan = next(s for s in _make_go2w_base_cfg().scene.sensors if s.name == "terrain_scan")
  return replace(
    scan,
    pattern=climb_mdp.RaisedGridPatternCfg(
      size=scan.pattern.size, resolution=scan.pattern.resolution, z_offset=1.0
    ),
  )


def _l2_delay(play: bool) -> dict:
  return (
    dict(delay_min_lag=0, delay_max_lag=0)
    if play
    else dict(
      delay_min_lag=0,
      delay_max_lag=4,
      delay_hold_prob=1.0,
      delay_update_period=4000,
      delay_per_env_phase=False,
    )
  )


def _apply_real_id_and_l2_events(cfg: ManagerBasedRlEnvCfg, *, play: bool, gentle_start: bool) -> None:
  """Configure actuators, obs noise/delays, action drop, and startup Real-ID/L2 DR events."""
  dr = envs_mdp.dr
  l2_delay = _l2_delay(play)
  cfg.scene.entities["robot"] = replace(
    cfg.scene.entities["robot"],
    spec_fn=with_toe(get_spec_m22, rear_deg=0.25),
    collisions=(ALIGNED_V2_COLLISION,),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        replace(GO2W_ALIGNED_HIP_THIGH_ACTUATOR_CFG, **l2_delay),
        replace(GO2W_ALIGNED_CALF_ACTUATOR_CFG, **l2_delay),
        replace(GO2W_ALIGNED_WHEEL_ACTUATOR_CFG, **l2_delay),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )

  # Actions: SDK order, burst drop enabled at full L2 (or ramped from 0 during Flat curriculum).
  drop_p = 0.0 if (play or gentle_start) else 0.004
  cfg.actions = {
    "joint_pos": mdp.OrderedJointPositionActionCfg(
      entity_name="robot",
      actuator_names=_SDK_LEGS,
      preserve_order=True,
      scale=_LEG_ACTION_SCALE,
      use_default_offset=True,
      drop_prob=drop_p,
      drop_max_steps=0 if play else 3,
    ),
    "wheel_vel": mdp.OrderedJointVelocityActionCfg(
      entity_name="robot",
      actuator_names=_SDK_WHEELS,
      preserve_order=True,
      scale=_WHEEL_ACTION_SCALE,
      use_default_offset=True,
      drop_prob=drop_p,
      drop_max_steps=0 if play else 3,
    ),
  }

  # Observations: exact Eval-compatible IsaacObs 6-frame actor (342 dims).
  actor = cfg.observations["actor"]
  actor.history_length = 6
  actor.flatten_history_dim = True
  actor.nan_policy = "sanitize"
  actor.terms["joint_pos"] = replace(
    actor.terms["joint_pos"],
    params={**actor.terms["joint_pos"].params, "biased": True},
  )
  for k, tcfg in list(actor.terms.items()):
    if tcfg.clip is None:
      actor.terms[k] = replace(tcfg, clip=(-100.0, 100.0))

  if play:
    cfg.events.pop("rear_toe_random", None)
    cfg.events.pop("encoder_bias", None)
    cfg.events.pop("push_robot", None)
    cfg.events["calf_frictionloss"] = EventTermCfg(
      mode="startup", func=dr.joint_friction,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF), "ranges": (1.2, 1.2)},
    )
    cfg.events["hip_thigh_frictionloss"] = EventTermCfg(
      mode="startup", func=dr.joint_friction,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_THIGH), "ranges": (0.5, 0.5)},
    )
    cfg.events["wheel_frictionloss"] = EventTermCfg(
      mode="startup", func=dr.joint_friction,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL), "ranges": (0.05, 0.05)},
    )
    cfg.events["calf_damping"] = EventTermCfg(
      mode="startup", func=dr.joint_damping,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF), "ranges": (1.2, 1.2)},
    )
    cfg.events["hip_thigh_damping"] = EventTermCfg(
      mode="startup", func=dr.joint_damping,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_THIGH), "ranges": (0.4, 0.4)},
    )
    cfg.events["calf_armature"] = EventTermCfg(
      mode="startup", func=dr.joint_armature,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF), "ranges": (0.015, 0.015)},
    )
    cfg.events["wheel_armature"] = EventTermCfg(
      mode="startup", func=dr.joint_armature,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL), "ranges": (0.006, 0.006)},
    )
    cfg.events["foot_friction"] = replace(
      cfg.events["foot_friction"],
      params={**cfg.events["foot_friction"].params, "ranges": (1.0, 1.0), "shared_random": True},
    )
    cfg.events["wheel_torsional_friction"] = EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOM_NAMES), "ranges": (0.010, 0.010), "axes": [1], "shared_random": True},
    )
    cfg.events["wheel_rolling_friction"] = EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOM_NAMES), "ranges": (0.0013, 0.0013), "axes": [2], "shared_random": True},
    )
    cfg.events["wheel_damping"] = EventTermCfg(
      mode="startup", func=dr.joint_damping,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL), "ranges": (0.01, 0.01), "shared_random": True},
    )
    return

  # Training DR: start gentle on Flat (ramped by clean_flat_curriculum) or full L2 on Rough.
  nscale = 0.3 if gentle_start else 1.0
  noise_targets = {
    "base_ang_vel": 0.08,
    "projected_gravity": 0.035,
    "joint_pos": 0.010,
    "joint_vel": 0.45,
  }
  for k, std in noise_targets.items():
    actor.terms[k] = replace(
      actor.terms[k],
      noise=GaussianNoiseCfg(mean=0.0, std=std * nscale),
      delay_min_lag=0,
      delay_max_lag=3,
      delay_per_env=True,
      delay_hold_prob=1.0,
      delay_update_period=1000,
      delay_per_env_phase=False,
    )

  cfg.events["foot_friction"] = replace(
    cfg.events["foot_friction"],
    params={
      **cfg.events["foot_friction"].params,
      "ranges": (0.60, 1.10) if gentle_start else (0.20, 1.60),
      "shared_random": False,
    },
  )
  cfg.events["wheel_torsional_friction"] = EventTermCfg(
    mode="startup", func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOM_NAMES),
      "ranges": (0.002, 0.008) if gentle_start else (0.002, 0.020),
      "axes": [1], "shared_random": False,
    },
  )
  cfg.events["wheel_rolling_friction"] = EventTermCfg(
    mode="startup", func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOM_NAMES),
      "ranges": (0.0003, 0.0015) if gentle_start else (0.0003, 0.0030),
      "axes": [2], "shared_random": False,
    },
  )
  cfg.events["wheel_damping"] = EventTermCfg(
    mode="startup", func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL),
      "ranges": (0.0, 0.02) if gentle_start else (0.0, 0.05),
      "shared_random": False,
    },
  )
  cfg.events["base_mass"] = replace(
    cfg.events["base_mass"],
    params={**cfg.events["base_mass"].params, "ranges": (-0.3, 0.5) if gentle_start else (-1.0, 2.0)},
  )
  cfg.events["base_com"] = replace(
    cfg.events["base_com"],
    params={
      **cfg.events["base_com"].params,
      "ranges": (
        {0: (-0.012, 0.008), 1: (-0.01, 0.01), 2: (-0.008, 0.012)}
        if gentle_start
        else {0: (-0.05, 0.03), 1: (-0.04, 0.04), 2: (-0.03, 0.05)}
      ),
    },
  )
  if "encoder_bias" in cfg.events:
    cfg.events["encoder_bias"] = replace(
      cfg.events["encoder_bias"],
      params={
        **cfg.events["encoder_bias"].params,
        "bias_range": (-0.005, 0.005) if gentle_start else (-0.015, 0.015),
      },
    )
  tilt = 0.05 if gentle_start else 0.175
  z_r = (0.01, 0.03) if gentle_start else (0.03, 0.08)
  cfg.events["reset_base"] = replace(
    cfg.events["reset_base"],
    params={
      **cfg.events["reset_base"].params,
      "pose_range": {
        "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": z_r,
        "roll": (-tilt, tilt), "pitch": (-tilt, tilt), "yaw": (-3.14, 3.14),
      },
    },
  )
  ps = 0.3 if gentle_start else 1.0
  cfg.events["push_robot"] = replace(
    cfg.events["push_robot"],
    interval_range_s=(9.0, 11.0),
    params={
      "velocity_range": {
        "x": (-0.5 * ps, 0.5 * ps), "y": (-0.5 * ps, 0.5 * ps), "z": (-0.4 * ps, 0.4 * ps),
        "roll": (-0.52 * ps, 0.52 * ps), "pitch": (-0.52 * ps, 0.52 * ps), "yaw": (-0.78 * ps, 0.78 * ps),
      },
    },
  )
  cfg.events["rear_toe_random"] = EventTermCfg(
    mode="reset",
    func=rough_mdp.rear_toe_random,
    params={"total_range": (0.0, 0.5), "baked_deg": 0.25},
  )
  pd_r = (0.95, 1.05) if gentle_start else (0.8, 1.2)
  cfg.events["leg_pd_gains"] = EventTermCfg(
    mode="startup", func=rough_mdp.leg_pd_gains,
    params={"kp_range": pd_r, "kd_range": pd_r},
  )
  cfg.events["wheel_effort_limits"] = EventTermCfg(
    mode="startup", func=rough_mdp.wheel_effort_limits,
    params={"effort_limit_range": (0.9, 1.0) if gentle_start else (0.5, 1.0)},
  )
  cfg.events["calf_frictionloss"] = EventTermCfg(
    mode="startup", func=dr.joint_friction,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF),
            "ranges": (0.05, 0.30) if gentle_start else (0.2, 1.6), "shared_random": True},
  )
  cfg.events["hip_thigh_frictionloss"] = EventTermCfg(
    mode="startup", func=dr.joint_friction,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_THIGH),
            "ranges": (0.02, 0.15) if gentle_start else (0.1, 0.8), "shared_random": True},
  )
  cfg.events["wheel_frictionloss"] = EventTermCfg(
    mode="startup", func=dr.joint_friction,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL),
            "ranges": (0.0, 0.1), "shared_random": True},
  )
  cfg.events["calf_damping"] = EventTermCfg(
    mode="startup", func=dr.joint_damping,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF),
            "ranges": (0.05, 0.30) if gentle_start else (0.2, 1.5), "shared_random": True},
  )
  cfg.events["hip_thigh_damping"] = EventTermCfg(
    mode="startup", func=dr.joint_damping,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_THIGH),
            "ranges": (0.02, 0.12) if gentle_start else (0.1, 0.6), "shared_random": True},
  )
  cfg.events["calf_armature"] = EventTermCfg(
    mode="startup", func=dr.joint_armature,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_CALF),
            "ranges": (0.01, 0.025), "shared_random": True},
  )
  cfg.events["wheel_armature"] = EventTermCfg(
    mode="startup", func=dr.joint_armature,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL),
            "ranges": (0.002, 0.01), "shared_random": True},
  )
  cfg.events["synced_act_delay"] = EventTermCfg(
    mode="reset", func=rough_mdp.sample_synced_act_delay,
    params={"min_lag": 0, "max_lag": 0 if gentle_start else 4},
  )
  cfg.events["synced_obs_delay"] = EventTermCfg(
    mode="step", func=rough_mdp.sample_synced_obs_delay,
    params={"group_name": "actor", "choices": (0,) if gentle_start else (0, 0, 1, 1, 2, 3)},
  )


def unitree_go2w_flat_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1: Clean 14-reward Flat Go2W base (7.5k iters from scratch, slower cadence & soft landing)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg(play=play)
  # Enable 200 Hz 4-substep contact force history in BOTH Stage-1 and Stage-2.
  cfg.scene.sensors = tuple(
    replace(s, history_length=4) if s.name == "feet_ground_contact" else s
    for s in (cfg.scene.sensors or ())
  )
  _apply_real_id_and_l2_events(cfg, play=play, gentle_start=not play)

  # Critic: exact 85-dim flat prefix + 4-dim hip_unload state + 2-dim unload_phase = 91 dims total.
  critic = cfg.observations["critic"]
  critic.nan_policy = "sanitize"
  for k, tcfg in list(critic.terms.items()):
    if tcfg.clip is None:
      critic.terms[k] = replace(tcfg, clip=(-100.0, 100.0))
  critic.terms["hip_unload"] = ObservationTermCfg(
    func=clean_mdp.hip_unload_state,
    params={"reward_name": "hip_unload_step"},
    clip=(-10.0, 10.0),
  )
  _phase_params = {
    "command_name": "twist",
    "period_s": 4.0,
    "entry_since_s": 2.0,
    "vx_step_min": 0.2,
    "straight_threshold": 1e-3,
    "random_parity": not play,
  }
  critic.terms["unload_phase"] = ObservationTermCfg(
    func=clean_mdp.unload_phase_state,
    clip=(-2.0, 2.0),
  )
  cfg.observations["actor"].terms["unload_phase"] = ObservationTermCfg(
    func=clean_mdp.unload_phase_clock,
    params=dict(_phase_params),
    noise=None,
    delay_min_lag=0,
    delay_max_lag=0,
    clip=(-2.0, 2.0),
  )

  # Balanced 7-bucket velocity mix matching eval workload.
  # Window (2.4, 6.5) s ensures straight commands reliably span 1-2 full 4.0s unload cycles.
  cfg.commands["twist"] = replace(
    cfg.commands["twist"],
    deadzone=0.05,
    resampling_time_range=(2.4, 6.5),
    long_speed=(0.8, 1.0),
    vx_forward_prob=0.5,
    p={
      "standing": 0.09, "vx": 0.09, "vy": 0.12, "wz": 0.20,
      "slow": 0.10, "combo": 0.28, "long": 0.12,
    },
  )

  # Bootstrap vs final weights: slow (pre-9075c5a) anneal. Boot ramp iters 900..1700, Stage B 1800..3600, Stage C 3600..5000.
  boot = {"alpha0": 1.0, "alpha1": 0.0, "ramp_start": 21600, "ramp_end": 40800}
  final = play
  cfg.rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=clean_mdp.track_linear_velocity_terrain_clean,
      weight=4.3 if final else 1.6,
      params={
        "command_name": "twist",
        "std": 0.25 if final else 0.45,
        "std_y": 0.22 if final else 0.40,
        "cmd_scaled": True,
        "std_min": 0.06,
        "zero_axis_std": 0.14,
        "full_terrains": None,
        "l1_ratio": 0.42 if final else 0.0,
        "l1_std_x": 0.085,
        "l1_std_y": 0.070,
      },
    ),
    "track_angular_velocity": RewardTermCfg(
      func=clean_mdp.track_angular_velocity_terrain_decoupled,
      weight=6.4 if final else 2.2,
      params={
        "command_name": "twist",
        "std": 0.18 if final else 0.45,
        "cmd_scaled": True,
        "std_min": 0.07,
        "xy_std": 1.10,
        "full_terrains": None,
        "l1_ratio": 0.48 if final else 0.0,
        "l1_std": 0.085,
      },
    ),
    "upright": RewardTermCfg(
      func=mdp.upright,
      weight=1.0,
      params={"std": 0.24, "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY,))},
    ),
    "pose": RewardTermCfg(
      func=clean_mdp.variable_posture_terrain,
      weight=1.40 if final else 1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
        "command_name": "twist",
        "walking_terrains": None,
        "std_standing": {
          r".*(FR|FL|RR|RL)_(hip|thigh|calf)_joint.*": 0.05,
        },
        "std_rolling": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.16,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.06,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.28 if final else 0.36,
        },
        "std_walking": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.21 if final else 0.22,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.34 if final else 0.36,
        },
        "std_running": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.21 if final else 0.22,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.34 if final else 0.36,
        },
        "walking_threshold": 0.05,
        "running_threshold": 1.5,
        "roll_blend": 1.0 if final else 0.0,
      },
    ),
    "dgv2": RewardTermCfg(
      func=clean_mdp.clean_diagonal_gait,
      weight=0.85 if final else 1.05,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "period": 0.595 if final else 0.50,
        "sigma": 0.075 if final else 0.05,
        "contact_threshold": 0.8,
        "full_load_frac": 0.5,
        "straight_threshold": 1e-3,
        "balance_power": 2.0,
        "require_all_down": True,
        "end_mode": "free",
        "vx_step_min": 0.2,
        **({"alpha0": 0.0, "alpha1": 0.0, "ramp_start": 0, "ramp_end": 0} if final else boot),
      },
    ),
    "foot_swing_clearance": RewardTermCfg(
      func=clean_mdp.clean_swing_arch_clearance,
      weight=-2.25 if final else -0.8,
      params={
        "sensor_name": "feet_ground_contact",
        "height_sensor_name": "foot_height_scan",
        "target_clearance": 0.036 if final else 0.034,
        "arch_dur_s": 0.22 if final else 0.20,
        "arch_blend": 1.0 if final else 0.0,
        "vxstep_target": 0.054,
        "command_name": "twist",
        "command_threshold": 0.05,
        "vx_step_min": 0.2,
        **({"alpha0": 0.0, "alpha1": 0.0, "ramp_start": 0, "ramp_end": 0} if final else boot),
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=-0.01,
    ),
    "stand_still_wheel_avg": RewardTermCfg(
      func=mdp.stand_still_wheel_vel_avg,
      weight=-0.03,
      params={
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL_JOINTS),
        "tau": 0.5,
      },
    ),
    "leg_energy": RewardTermCfg(
      func=mdp.leg_electrical_power,
      weight=-0.0005,
      params={"coeffs": {".*_hip_joint": 0.53, ".*_thigh_joint": 0.60, ".*_calf_joint": 0.17}},
    ),
    "hip_thermal": RewardTermCfg(
      func=clean_mdp.hip_thermal_excess,
      weight=-0.12 if final else -0.0005,
      params={"command_name": "twist", "hip_coeff": 0.53, "limit_w": 1.0, "step_threshold": 0.05},
    ),
    "smooth_hip_guard": RewardTermCfg(
      func=clean_mdp.smooth_hip_guard,
      weight=-32.0 if final else -2.0,
      params={
        "command_name": "twist",
        "in_tol_straight": 0.025 if final else 0.015,
        "in_tol_turn": 0.095 if final else 0.122,
        "in_straight_boost": 4.0 if final else 0.0,
        "in_turn_boost": 6.5 if final else 4.5,
        "lin_in_straight": 0.10 if final else 0.05,
        "lin_in_turn": 0.10 if final else 0.08,
        "out_tol_front": 0.025,
        "out_tol_rear": 0.042,
        "out_tol_turn": 0.35,
      },
    ),
    "hip_unload_step": RewardTermCfg(
      func=clean_mdp.hip_unload_step,
      weight=2.8 if final else 2.5,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "period_s": 4.0,
        "entry_since_s": 2.0,
        "min_gap_s": 0.08,
        "pair_window_s": 0.65,
        "cooldown_s": 3.0,
        "h_target": 0.033 if final else 0.044,
        "h_dense_w": 2.2,
        "land_bonus": 12.0,
        "reset_sigma": 1.6,
        "unowed_lift_pay": -0.45,
        "href_dur_s": 0.29 if final else 0.23,
        "min_air_s": 0.16 if final else 0.12,
        "q_air_target_s": 0.24 if final else 0.20,
        "q_air_cap_s": 0.30 if final else 0.24,
        "soft_force_thresh": 140.0,
        "soft_force_sigma": 55.0,
        "soft_land_blend": 1.0 if final else 0.0,
        "ramp_start": 0 if final else 21600,
        "ramp_end": 0 if final else 40800,
        "dense_debt": True,
        "miss_w": 1.0,
        "unload_w": 0.3,
        "air_budget_s": 0.40,
      },
    ),
    "soft_contact_force_substep": RewardTermCfg(
      func=clean_mdp.soft_contact_force_substep,
      weight=-1.35 if final else 0.0,
      params={
        "sensor_name": "feet_ground_contact",
        "td_thresh": 116.0 if final else 110.0,
        "td_scale": 50.0 if final else 55.0,
        "contact_thresh": 5.0,
        "max_per_foot": 9.0,
        "spawn_ignore_steps": 5,
      },
    ),
  }

  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)
  if not play:
    cfg.curriculum = {
      "clean_flat_curr": CurriculumTermCfg(
        func=clean_mdp.clean_flat_curriculum,
        params={
          "stage_b_start": 43200,
          "stage_b_end": 86400,
          "stage_c_start": 86400,
          "stage_c_end": 120000,
          "update_levels": 10,
        },
      ),
    }
  else:
    cfg.curriculum = {}
  return cfg


def unitree_go2w_rough_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 2: Unified all-terrain Go2W policy (14 non-conflicting rewards + KL flat anchor)."""
  cfg = unitree_go2w_flat_clean_env_cfg(play=play)
  # Warm-started from converged Clean-Flat -> enable full Real-ID + full L2 DR immediately!
  _apply_real_id_and_l2_events(cfg, play=play, gentle_start=False)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(CLEAN_ROUGH_TERRAINS_CFG, curriculum=True)
  cfg.scene.terrain.max_init_terrain_level = None if play else 0

  scan = _clean_terrain_scan()
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    scan,
    _body_ground_sensor("thigh_ground_touch", _THIGH_GEOMS),
    _body_ground_sensor("shank_ground_touch", _SHANK_GEOMS),
    _body_ground_sensor("trunk_ground_touch", _TRUNK_GEOMS),
  )
  cfg.sim.njmax = 1500
  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.contact_sensor_maxmatch = 500

  # Append height_scan (187) + heading_err (1) AFTER the exact 89-dim Clean-Flat critic prefix -> 277 dims.
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    scale=1.0 / scan.max_distance,
    clip=(-100.0, 100.0),
  )
  cfg.observations["critic"].terms["heading_err"] = ObservationTermCfg(
    func=rough_mdp.heading_error_from_spawn,
    params={"terrains": _STAIRS_ONLY},
    clip=(-100.0, 100.0),
  )

  # Stairs: 75% bidirectional straight (25% reverse, locked per episode, heading-held) + 25% omni.
  # Continuous terrains (flat, rough, slopes): 100% full 7-bucket omni with full +-10 deg L2 tilt.
  if not play:
    cfg.events["reset_base"] = replace(
      cfg.events["reset_base"],
      func=clean_mdp.reset_root_state_clean,
      params={
        **cfg.events["reset_base"].params,
        "pose_range": {
          "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.05, 0.10),
          "roll": (-0.175, 0.175), "pitch": (-0.175, 0.175), "yaw": (-3.14, 3.14),
        },
        "stair_terrains": _STAIRS_ONLY,
        "stair_yaw_noise": 0.06,
        "stair_tilt": 0.10,
      },
    )
  tw = cfg.commands["twist"]
  base_fields = {f.name for f in fields(clean_mdp.CleanRoughVelocityCommandCfg)}
  cfg.commands["twist"] = clean_mdp.CleanRoughVelocityCommandCfg(
    **{
      **{f.name: getattr(tw, f.name) for f in fields(tw) if f.name in base_fields},
      "p": {
        "standing": 0.13, "vx": 0.10, "vy": 0.12, "wz": 0.18,
        "slow": 0.10, "combo": 0.24, "long": 0.13,
      },
      "straight_terrains": _STAIRS_ONLY,
      "straight_lin_vel_x": (0.38, 0.95),
      "straight_backward_prob": 0.35,
      "straight_hold_heading": False,
      "heading_control_stiffness": 0.5,
      "straight_max_yaw_rate": 0.6,
      "stair_omni_prob": 0.32,
      "score_lin_std": 0.32,
      "score_ang_std": 0.42,
    }
  )

  # Clean, non-conflicting all-terrain rewards (exact 16 terms; flat slice aligned with v12e teacher; soft-landing strictly flat-only!).
  r = cfg.rewards
  _slope_lin_cfg = {
    "w_scale": 6.8 / 4.3,
    "bx": 0.065, "by": 0.060, "cx": 0.24, "cy": 0.20,
    "b_zero": 0.045, "c_zero": 0.18, "b_stand": 0.025, "c_stand": 0.10,
  }
  _stair_lin_cfg = {
    "w_scale": 6.4 / 4.3,
    "joint_2d": True,
    "bx": 0.30,
    "cx": 0.36,
  }
  r["track_linear_velocity"] = RewardTermCfg(
    func=clean_mdp.track_linear_velocity_terrain_clean,
    weight=4.3,
    params={
      "command_name": "twist", "std": 0.25, "std_y": 0.22,
      "cmd_scaled": True, "std_min": 0.06, "zero_axis_std": 0.14,
      "full_terrains": ("flat",), "scaled_terrains": _CONTINUOUS_TERRAINS,
      "l1_ratio": 0.42, "l1_std_x": 0.085, "l1_std_y": 0.070,
      "off_flat_decoupled": True,
      "terrain_lin_cfgs": {
        "hf_pyramid_slope": dict(_slope_lin_cfg),
        "hf_pyramid_slope_inv": dict(_slope_lin_cfg),
        "random_rough": {
          "w_scale": 6.2 / 4.3,
          "bx": 0.075, "by": 0.065, "cx": 0.28, "cy": 0.24,
          "b_zero": 0.055, "c_zero": 0.20, "b_stand": 0.035, "c_stand": 0.12,
        },
        "stairs_up": dict(_stair_lin_cfg),
        "stairs_down": dict(_stair_lin_cfg),
      },
    },
  )
  r["track_angular_velocity"] = RewardTermCfg(
    func=clean_mdp.track_angular_velocity_terrain_decoupled,
    weight=6.4,
    params={
      "command_name": "twist", "std": 0.18, "xy_std": 1.10, "cmd_scaled": True, "std_min": 0.07,
      "full_terrains": ("flat",), "scaled_terrains": _CONTINUOUS_TERRAINS,
      "l1_ratio": 0.48, "l1_std": 0.085,
      "stair_terrains": _STAIRS_ONLY, "stair_scale": 0.70,
      "off_flat_wide_tail": True, "off_flat_b_move": 0.072, "off_flat_b_zero": 0.038, "off_flat_c": 0.32,
    },
  )
  r["upright"] = RewardTermCfg(
    func=clean_mdp.safe_upright,
    weight=0.85,
    params={
      "std": 0.28,
      "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY,)),
      "terrain_sensor_names": ("terrain_scan",),
      "stair_terrains": _STAIRS_ONLY,
      "stair_scale": 0.15,
    },
  )
  r["pose"] = replace(
    r["pose"],
    func=clean_mdp.variable_posture_terrain,
    weight=0.85,
    params={
      **r["pose"].params,
      "std_rolling": {
        r".*(FR|FL|RR|RL)_hip_joint.*": 0.16,
        r".*(FR|FL|RR|RL)_thigh_joint.*": 0.12,
        r".*(FR|FL|RR|RL)_calf_joint.*": 0.28,
      },
      "std_walking": {
        r".*(FR|FL|RR|RL)_hip_joint.*": 0.34,
        r".*(FR|FL|RR|RL)_thigh_joint.*": 0.28,
        r".*(FR|FL|RR|RL)_calf_joint.*": 0.55,
      },
      "std_running": {
        r".*(FR|FL|RR|RL)_hip_joint.*": 0.34,
        r".*(FR|FL|RR|RL)_thigh_joint.*": 0.28,
        r".*(FR|FL|RR|RL)_calf_joint.*": 0.55,
      },
      "walking_terrains": _CONTINUOUS_TERRAINS,
      "rolling_terrains": ("flat",),
      "flat_terrains": ("flat",),
      "flat_scale": 1.40 / 0.85,
      "off_flat_standing_scale": 1.5,
      "stair_walk_scale": 0.18,
      "roll_blend": 1.0,
    },
  )
  r["dgv2"] = replace(
    r["dgv2"],
    weight=0.85,
    params={
      **r["dgv2"].params,
      "period": 0.595,
      "sigma": 0.075,
      "alpha0": 0.0, "alpha1": 0.0, "ramp_start": 0, "ramp_end": 0,
      "end_mode": "free",
      "lift_terrains": (),
      "posture_terrains": _CONTINUOUS_TERRAINS,
      "scan_sensor_name": "terrain_scan",
      "flat_std": 0.006,
      "terrain_scales": {
        "flat": 1.0,
        "random_rough": 0.75,
        "hf_pyramid_slope": 0.50,
        "hf_pyramid_slope_inv": 0.50,
      },
    },
  )
  r["foot_swing_clearance"] = replace(
    r["foot_swing_clearance"],
    weight=-2.25,
    params={
      **{
        k: v
        for k, v in r["foot_swing_clearance"].params.items()
        if k not in ("vx_terrains", "vx_terrain_scale")
      },
      "target_clearance": 0.036,
      "arch_dur_s": 0.22,
      "alpha0": 0.0, "alpha1": 0.0, "ramp_start": 0, "ramp_end": 0,
      "posture_terrains": None,
      "terrain_targets": {
        "flat": 0.036,
        "random_rough": 0.060,
        "hf_pyramid_slope": 0.040,
        "hf_pyramid_slope_inv": 0.040,
        "stairs_up": 0.075,
        "stairs_down": 0.075,
      },
      "terrain_vx_scales": {
        "flat": 0.0,
        "random_rough": 0.65,
        "hf_pyramid_slope": 0.0,
        "hf_pyramid_slope_inv": 0.0,
        "stairs_up": 0.0,
        "stairs_down": 0.0,
      },
      "terrain_steer_scales": {
        "flat": 1.0,
        "random_rough": 1.0,
        "hf_pyramid_slope": 0.45,
        "hf_pyramid_slope_inv": 0.45,
        "stairs_up": 0.0,
        "stairs_down": 0.0,
      },
    },
  )
  r["stand_still_wheel_avg"] = RewardTermCfg(
    func=mdp.stand_still_wheel_vel_avg,
    weight=-0.24,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WHEEL_JOINTS),
      "tau": 0.5,
      "kernel": "l1",
      "max_vel": 5.0,
    },
  )
  r["leg_energy"] = replace(
    r["leg_energy"],
    func=clean_mdp.leg_electrical_power_terrain,
    weight=-0.0005,
    params={
      **r["leg_energy"].params,
      "full_terrains": ("flat",),
      "scaled_terrains": _CONTINUOUS_TERRAINS,
      "off_flat_scale": 0.35,
    },
  )
  r["hip_thermal"] = replace(
    r["hip_thermal"],
    weight=-0.12,
    params={
      **r["hip_thermal"].params,
      "limit_w": 1.0,
      "posture_terrains": ("flat",),
      "scan_sensor_name": "terrain_scan",
      "flat_std": 0.006,
    },
  )
  r["smooth_hip_guard"] = replace(
    r["smooth_hip_guard"],
    weight=-32.0,
    params={
      **r["smooth_hip_guard"].params,
      "in_tol_straight": 0.025,
      "in_straight_boost": 4.0,
      "lin_in_straight": 0.10,
      "in_tol_turn": 0.095,
      "in_turn_boost": 6.5,
      "posture_terrains": ("flat",),
      "scan_sensor_name": "terrain_scan",
      "flat_std": 0.006,
    },
  )
  r["hip_unload_step"] = replace(
    r["hip_unload_step"],
    weight=2.8,
    params={
      **r["hip_unload_step"].params,
      "period_s": 3.7,
      "h_target": 0.033,
      "h_dense_w": 2.2,
      "href_dur_s": 0.29,
      "min_air_s": 0.16,
      "q_air_target_s": 0.24,
      "q_air_cap_s": 0.30,
      "soft_land_blend": 1.0,
      "ramp_start": 0,
      "ramp_end": 0,
      "posture_terrains": ("flat",),
      "dense_debt": False,
    },
  )
  # Soft-landing term: strictly flat-only (0.0 off-flat so rough/slopes/stairs are uninhibited!).
  r["soft_contact_force_substep"] = replace(
    r["soft_contact_force_substep"],
    weight=-1.35,
    params={
      **r["soft_contact_force_substep"].params,
      "td_thresh": 116.0,
      "td_scale": 50.0,
      "posture_terrains": ("flat",),
    },
  )
  r["base_height_zone"] = RewardTermCfg(
    func=clean_mdp.base_height_zone_clean,
    weight=-45.0,
    params={
      "target_height": 0.40,
      "tol": 0.022,
      "posture_terrains": _CONTINUOUS_TERRAINS,
      "scan_sensor_name": "terrain_scan",
      "flat_std": 0.015,
      "stair_terrains": _STAIRS_ONLY,
      "stair_min_height": 0.34,
      "stair_scale": 8.0 / 45.0,
    },
  )
  r["non_wheel_contact"] = RewardTermCfg(
    func=clean_mdp.non_wheel_contact_cost,
    weight=-1.0,
    params={
      "terrain_weights": {
        "flat": (0.40, 0.35, 1.25),
        "hf_pyramid_slope": (0.40, 0.35, 1.25),
        "hf_pyramid_slope_inv": (0.40, 0.35, 1.25),
        "random_rough": (0.55, 0.55, 1.30),
        "stairs_up": (0.38, 0.22, 1.25),
        "stairs_down": (0.38, 0.22, 1.25),
      },
    },
  )
  r["heading_drift"] = RewardTermCfg(
    func=clean_mdp.heading_drift_straight_only,
    weight=-0.75,
    params={"terrains": _STAIRS_ONLY, "tolerance": 0.35, "command_name": "twist"},
  )

  if not play:
    cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
      func=mdp.out_of_terrain_bounds, time_out=True, params={"margin": -10.0}
    )
    cfg.curriculum = {
      "clean_rough_curr": CurriculumTermCfg(
        func=clean_mdp.clean_rough_curriculum,
        params={
          "command_name": "twist",
          "up_score": 0.75,
          "down_score": 0.45,
          "stair_up_score": 0.45,
          "stair_up_dist": 2.4,
          "stair_dn_dist": 1.2,
        },
      ),
    }
  else:
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
  return cfg
