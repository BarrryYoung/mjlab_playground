"""Go2W rough terrain: the flat dgv2 policy carried onto stairs, slopes and rough ground.

New task family; nothing in config/go2w or config/go2w_climb is modified, only
imported.

Built on the flat Cmd-Dgv2-M22 task, warm-started from a8ea1db@7999:
  - Rewards: that run's CLI settings (tl1 ta1 p05 a001 fsc035-004 u05 sa003
    dgv2w05 bp2 alldown push10) as defaults. dgv2 and the swing clearance are
    only paid on the flat / rough / slope columns (a trot score and a 4 cm swing
    target are not what a stair needs); upright is measured against the terrain
    normal; thigh / shank / trunk ground contacts are a soft cost (as v6b).
  - Terrain: the climb grid without the high platform and the bar, stairs
    2-18 cm (30 cm treads) over 10 rows.
  - Robot: v6b's DC motor model (torque-speed curve, 0-15 ms delay, kp / kd
    +-15%), 22 kg +-1 kg, wheel friction 0.3-1.0.
  - Actor: unchanged (robot_lab 57, single frame), so the policy loads as-is.
  - Critic: the flat critic (85) + the 187-ray height scan appended last;
    tools/warmstart_ckpt.py pads the first critic layer with zero columns.
"""

from dataclasses import fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.velocity import mdp
from mjlab_playground.velocity.config.go2w.env_cfgs import (
  apply_aligned_v1,
  apply_aligned_v2,
  _make_go2w_base_cfg,
  get_spec_m22_hull_wheels,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_env_cfg,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg,
)
from mjlab_playground.velocity.config.go2w.terrains import (
  HIGH_PLATFORM_NAME,
  HIGHPLATFORM_TERRAINS_CFG,
)
from mjlab_playground.velocity.config.go2w_climb import climb_mdp
from mjlab_playground.velocity.config.go2w_climb.env_cfgs import (
  _POSTURE_TERRAINS,
  _SHANK_GEOMS,
  _THIGH_GEOMS,
  _TRUNK_GEOMS,
  _body_ground_sensor,
  _climb_robot_cfg,
)
from mjlab_playground.velocity.config.go2w_rough import rough_mdp

##
# Terrain: the climb grid minus the climbing columns.
##

_PROPORTIONS = {
  "flat": 0.10,
  "random_rough": 0.10,
  "hf_pyramid_slope": 0.05,
  "hf_pyramid_slope_inv": 0.05,
  "stairs_up": 0.10,
  "stairs_down": 0.10,
}
STAIR_STEP_RANGE = (0.02, 0.18)

ROUGH_TERRAINS_CFG = replace(
  HIGHPLATFORM_TERRAINS_CFG,
  num_rows=10,
  sub_terrains={
    name: replace(sub, proportion=_PROPORTIONS[name])
    for name, sub in HIGHPLATFORM_TERRAINS_CFG.sub_terrains.items()
    if name != HIGH_PLATFORM_NAME
  },
)
for _name in ("stairs_up", "stairs_down"):
  ROUGH_TERRAINS_CFG.sub_terrains[_name] = replace(
    ROUGH_TERRAINS_CFG.sub_terrains[_name], step_height_range=STAIR_STEP_RANGE
  )


def _terrain_scan():
  """The base cfg's terrain_scan, rays raised 1 m (an 18 cm stair pyramid puts
  steps above the base within the 1.6 x 1.0 m grid; see RaisedGridPatternCfg)."""
  scan = next(
    s for s in _make_go2w_base_cfg().scene.sensors if s.name == "terrain_scan"
  )
  return replace(
    scan,
    pattern=climb_mdp.RaisedGridPatternCfg(
      size=scan.pattern.size, resolution=scan.pattern.resolution, z_offset=1.0
    ),
  )


def unitree_go2w_rough_dgv2_m22_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_env_cfg(play=play)

  # -- Scene -----------------------------------------------------------------
  cfg.scene.entities = {"robot": _climb_robot_cfg(dc=True)}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(ROUGH_TERRAINS_CFG, curriculum=True)
  # The flat policy has never seen a step: start on the two easiest rows.
  cfg.scene.terrain.max_init_terrain_level = 1
  scan = _terrain_scan()
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    scan,
    _body_ground_sensor("thigh_ground_touch", _THIGH_GEOMS),
    _body_ground_sensor("shank_ground_touch", _SHANK_GEOMS),
    _body_ground_sensor("trunk_ground_touch", _TRUNK_GEOMS),
  )
  # The flat task runs njmax 300 / ccd 50 / maxmatch 64; the climb settings.
  cfg.sim.njmax = 1500
  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.contact_sensor_maxmatch = 500

  # -- Observations: critic gets the scan, appended last ----------------------
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    scale=1 / scan.max_distance,
  )
  for group in ("actor", "critic"):
    cfg.observations[group].nan_policy = "sanitize"

  # -- Rewards: a8ea1db's CLI settings ----------------------------------------
  r = cfg.rewards
  for name in ("track_linear_velocity", "track_angular_velocity"):
    r[name].weight = 1.0
    r[name].params.update(cmd_scaled=True, std_min=0.1)
  r["upright"].weight = 0.5
  r["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  r["pose"].weight = 0.5
  r["dof_pos_limits"].weight = 0.0
  r["action_rate_l2"].weight = -0.01
  r["foot_clearance"].weight = 0.0
  r["foot_slip"].weight = 0.0
  r["soft_landing"].weight = 0.0
  r["stand_still_wheel_avg"].weight = -0.03
  r["stand_still_wheel_avg"].params["max_vel"] = 3.0
  r["dgv2"] = replace(
    r["dgv2"],
    func=climb_mdp.diagonal_gait_v2_on,
    weight=0.5,
    params={
      **r["dgv2"].params,
      "balance_power": 2.0,
      "require_all_down": True,
      "posture_terrains": _POSTURE_TERRAINS,
      # A heading controller writes wz every step and settles at a degree or two
      # (0.001-0.05): charge neither trot nor balance there.
      "steer_deadband": 0.05,
    },
  )
  r["foot_swing_clearance"] = replace(
    r["foot_swing_clearance"],
    func=climb_mdp.feet_swing_clearance_on,
    weight=-0.35,
    params={**r["foot_swing_clearance"].params, "posture_terrains": _POSTURE_TERRAINS},
  )
  # v6b's contact costs: 0-4 substeps per sensor per step, never a termination.
  for name, weight in (("thigh", -0.3), ("shank", -0.1), ("trunk", -1.0)):
    r[f"{name}_contact"] = RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=weight,
      params={"sensor_name": f"{name}_ground_touch"},
    )

  # -- Terminations ----------------------------------------------------------
  # Upstream truncates 0.3 m inside the grid edge, 3.7 m from the centre of an
  # edge tile: robots heading out of an edge column never reach the 4 m
  # promotion distance. The 20 m border is flat, so only truncate 10 m out.
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=mdp.out_of_terrain_bounds, time_out=True, params={"margin": -10.0}
  )
  # Wheel vs stair-box EPA can still NaN a world (mujoco_warp#1782): reset it.
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)

  # -- Curriculum: terrain only, commands fixed --------------------------------
  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=mdp.terrain_levels_vel, params={"command_name": "twist"}
    ),
  }

  # -- Events ----------------------------------------------------------------
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (9.0, 11.0)
  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.0)
  cfg.events["pd_gains"] = EventTermCfg(
    mode="reset",
    func=climb_mdp.scale_pd_gains,
    params={"scale_range": (0.85, 1.15)},
  )

  if play:
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    # Curriculum layout kept (column = terrain type), every row populated.
    cfg.scene.terrain.max_init_terrain_level = None

  return cfg


def unitree_go2w_rough_dgv2_m22_track_l0_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough-Dgv2-M22 pinned to the easiest row, scored on velocity tracking.

  - Command: the bucket command on flat / rough / slopes; on the stairs straight
    forward / backward driving with the heading held from spawn for the episode.
  - Curriculum: no promotion. tracking_curriculum only logs, per column, the
    per-episode tracking score, the share of episodes that would be promoted
    (no fall, score >= 0.6) and the fall rate. This is the baseline before
    switching promotion on with the same criterion.
  """
  cfg = unitree_go2w_rough_dgv2_m22_env_cfg(play=play)
  old = cfg.commands["twist"]
  cfg.commands["twist"] = rough_mdp.TerrainAwareBucketVelocityCommandCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)}
  )
  if not play:
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum = {
      "tracking": CurriculumTermCfg(
        func=rough_mdp.tracking_curriculum,
        params={"command_name": "twist", "promote": False},
      ),
    }
  return cfg


def unitree_go2w_rough_dgv2_m22_track_l0_wz_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TrackL0 with the angular tracking reward split by terrain: on flat it
  scores the yaw rate and the roll / pitch rates (as before); everywhere else
  only the yaw rate. Observations unchanged, so TrackL0 checkpoints load."""
  cfg = unitree_go2w_rough_dgv2_m22_track_l0_env_cfg(play=play)
  term = cfg.rewards["track_angular_velocity"]
  cfg.rewards["track_angular_velocity"] = replace(
    term,
    func=rough_mdp.track_angular_velocity_terrain,
    params={**term.params, "full_terrains": ("flat",)},
  )
  return cfg


def unitree_go2w_rough_dgv2_m22_track_l0_wz_h6_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TrackL0-Wz with 6 frames of actor history (57 x 6 = 342), as the Climb-Blind
  policies. The blind single-frame actor cannot tell a step from flat ground;
  the history shows the wheels being stopped and the base lifting. Warm-start
  with tools/warmstart_ckpt.py: the old weights go on the newest frame, the
  five older frames start at zero."""
  cfg = unitree_go2w_rough_dgv2_m22_track_l0_wz_env_cfg(play=play)
  actor = cfg.observations["actor"]
  actor.history_length = 6
  actor.flatten_history_dim = True
  return cfg


def unitree_go2w_rough_heading_h6_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TrackL0-Wz-H6 with an ANYmal-rough command and a terrain curriculum.

  - Command: the bucket command on flat; on rough / slopes / stairs vx U(-1, 1),
    vy 0, a random world heading held by the P controller (wz <= 1), 2%
    standing, 10 s per command.
  - Curriculum: from row 0. Off flat, up a row on net distance > 4 m and
    tracking score >= 0.6; down a row on distance < half the commanded one.
    Flat envs stay put. tracking_curriculum still logs the per-column scores.
  - dgv2 0.2 (warm-start from the dgv2w02 flat run d9d5fa1@7999).
  """
  cfg = unitree_go2w_rough_dgv2_m22_track_l0_wz_h6_env_cfg(play=play)
  # Vertical speed is part of the tracking error only on flat ground: climbing
  # a stair means the base moves up, and charging that costs the term there.
  lin = cfg.rewards["track_linear_velocity"]
  cfg.rewards["track_linear_velocity"] = replace(
    lin,
    func=rough_mdp.track_linear_velocity_terrain,
    params={**lin.params, "full_terrains": ("flat",)},
  )
  old = cfg.commands["twist"]
  cfg.commands["twist"] = rough_mdp.HeadingRoughVelocityCommandCfg(
    **{
      f.name: getattr(old, f.name) for f in fields(old) if f.name != "straight_terrains"
    }
  )
  cfg.rewards["dgv2"].weight = 0.2
  if not play:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=rough_mdp.terrain_levels_vel_on, params={"command_name": "twist"}
      ),
      "tracking": CurriculumTermCfg(
        func=rough_mdp.tracking_curriculum,
        params={"command_name": "twist", "promote": False},
      ),
    }
  return cfg


def unitree_go2w_rough_heading_fwd_h6_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Heading-H6 with the 11-17 design:

  - Command: flat and random_rough use the flat bucket command; stairs and slopes
    a forward-only heading command (vx U(0.3, 1), vy 0, a world heading
    U(-pi, pi) held for the whole episode), no standing. Backward is left out: the calves point
    back, a reversing robot scrapes them on the steps and would learn to stretch
    them out behind.
  - Tracking: random_rough is scored like flat (vz, roll / pitch rate, command-
    scaled std); stairs and slopes keep the relaxed version.
  - dgv2 (weight 0.5, as the a8ea1db warm start) and the swing clearance: on flat, random_rough and the slopes, and
    anywhere the scan under the base is flat (std < 1.5 cm); off on stair tiles.
  - Curriculum: random_rough does not promote (its levels are all alike and its
    bucket command does not travel).
  """
  cfg = unitree_go2w_rough_heading_h6_env_cfg(play=play)
  full = ("flat", "random_rough")
  for name in ("track_linear_velocity", "track_angular_velocity"):
    term = cfg.rewards[name]
    cfg.rewards[name] = replace(term, params={**term.params, "full_terrains": full})
  old = cfg.commands["twist"]
  cfg.commands["twist"] = replace(
    old,
    bucket_terrains=full,
    heading_lin_vel_x=(0.3, 1.0),
    heading_standing_prob=0.0,
    heading_resampling_time=1e6,  # one heading per episode
  )
  gate = {"scan_sensor_name": "terrain_scan", "flat_std": 0.015}
  dgv2 = cfg.rewards["dgv2"]
  cfg.rewards["dgv2"] = replace(
    dgv2,
    func=rough_mdp.diagonal_gait_v2_gated,
    weight=0.5,  # warm-start from the flat dgv2 w05 run (a8ea1db), not w02
    params={**dgv2.params, **gate},
  )
  fsc = cfg.rewards["foot_swing_clearance"]
  cfg.rewards["foot_swing_clearance"] = replace(
    fsc, func=rough_mdp.feet_swing_clearance_gated, params={**fsc.params, **gate}
  )
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=rough_mdp.terrain_levels_vel_on,
      params={"command_name": "twist", "skip_terrains": full},
    )
  return cfg


_STRAIGHT_TERRAINS = (
  "hf_pyramid_slope",
  "hf_pyramid_slope_inv",
  "stairs_up",
  "stairs_down",
)


def unitree_go2w_rough_straight_h6_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Heading-Fwd-H6 without the heading controller (11-18).

  The heading controller wrote wz every step on slopes and stairs and hid a
  steady yaw drift of the policy (about -0.09 rad/s, also on flat ground: the
  policy cannot see the terrain). Here slopes and stairs get vx U(0.3, 1) only,
  wz 0, no standing, from a random spawn yaw (the reset event draws +-pi), and a
  bounded drift penalty on the heading change since the spawn:
  -0.3 * min(|yaw - yaw_spawn| / 0.8 rad, 1). The critic sees that error.
  """
  cfg = unitree_go2w_rough_heading_fwd_h6_env_cfg(play=play)
  old = cfg.commands["twist"]
  base_fields = {f.name for f in fields(rough_mdp.TerrainAwareBucketVelocityCommandCfg)}
  cfg.commands["twist"] = rough_mdp.TerrainAwareBucketVelocityCommandCfg(
    **{
      **{f.name: getattr(old, f.name) for f in fields(old) if f.name in base_fields},
      "straight_terrains": _STRAIGHT_TERRAINS,
      "straight_lin_vel_x": (0.3, 1.0),
      "straight_backward_prob": 0.0,
      "straight_hold_heading": False,
    }
  )
  cfg.rewards["heading_drift"] = RewardTermCfg(
    func=rough_mdp.heading_drift_penalty,
    weight=-0.3,
    params={"terrains": _STRAIGHT_TERRAINS, "tolerance": 0.8},
  )
  # 腿部力矩平方和惩罚(不含轮子);unitree_rl_lab Go2 / LocoWheeledLegged 都是 -2e-4。
  cfg.rewards["joint_torques_l2"].weight = -2e-4
  cfg.observations["critic"].terms["heading_err"] = ObservationTermCfg(
    func=rough_mdp.heading_error_from_spawn,
    params={"terrains": _STRAIGHT_TERRAINS},
  )
  return cfg


def unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-H6 on the flat lownoise_ht0003 recipe (warm start: lownoise_ht0003@7999).

  Same two changes the flat run made on top of w05: actor noise ang_vel +-0.05 and
  joint_vel +-0.5 (measured on the real robot), and hip_torques_l2 -0.003 (hips only,
  straight / standing only). The leg-wide joint_torques_l2 stays at 0 as in the flat run.
  """
  cfg = unitree_go2w_rough_straight_h6_env_cfg(play=play)
  terms = cfg.observations["actor"].terms
  for name, a in (("base_ang_vel", 0.05), ("joint_vel", 0.5)):
    assert isinstance(terms[name].noise, Unoise), name
    terms[name] = replace(terms[name], noise=Unoise(n_min=-a, n_max=a))
  cfg.rewards["hip_torques_l2"].weight = -0.003
  cfg.rewards["joint_torques_l2"].weight = 0.0
  return cfg


def unitree_go2w_rough_straight_h6_lownoise_ht0003_aligned_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-H6-LowNoise-Ht0003 with the flat Aligned-V1 robot (apply_aligned_v1).

  Replaces the climb DC actuators (sat = effort, curve from 0 rad/s; delay 0-15 ms)
  with the Aligned-V1 ones (Go2HV knee at 13.5 / calf 9 rad/s, effort 23.7 / 35.55,
  armature 0.01, delay 0-10 ms sticky), switches the wheels to the hull collider
  with condim 4, and randomizes joint frictionloss / leg damping / wheel armature /
  wheel torsional friction. Rewards, commands, terrain, obs unchanged.
  """
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg(play=play)
  return apply_aligned_v1(cfg)


def unitree_go2w_rough_straight_h6_lownoise_ht0003_aligned_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-H6-LowNoise-Ht0003 with the Aligned-V2 robot (apply_aligned_v2):
  Aligned-V1 plus wheel rolling friction (condim 6) and per-wheel drag."""
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg(play=play)
  return apply_aligned_v2(cfg)


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-H6-LowNoise-Ht0003 plus the hip-angle dead zone (11-26).

  The 10100 run (this task, leg_energy -5e-4) tucks the hips in 5-10 deg while
  standing and, driving straight, lets the rear hips drift out past the default
  (RL +2.5 deg on the hull wheel, more on the real robot). hip_splay_zone: no
  cost within 0.05 rad inward of the default, (out + 0.05)^2 further in,
  4 * out^2 past the default outward; vx-only / standing commands on the dgv2
  ground only. Weight -5: the 10100 stand pose costs about -0.18, RL at
  +2.5 deg about -0.04.
  """
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg(play=play)
  gate = {
    k: cfg.rewards["dgv2"].params[k]
    for k in ("posture_terrains", "scan_sensor_name", "flat_std")
  }
  cfg.rewards["hip_splay_zone"] = RewardTermCfg(
    func=rough_mdp.hip_splay_zone,
    weight=-5.0,
    params={
      "command_name": "twist",
      "inward_tol": 0.05,
      "outward_scale": 4.0,
      "step_threshold": 0.05,
      **gate,
    },
  )
  return cfg


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_lift_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """HipZone (cylinder wheels) with dgv2's straight branch letting one wheel up
  briefly (11-27, rough_mdp.diagonal_gait_v2_lift_gated): a lift of <= 0.25 s
  scores min(3 s mean of the old score, the last all-down score) instead of 0.
  Same reward key "dgv2" and the same critic state, so the warm start is unchanged.
  """
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg(play=play)
  dgv2 = cfg.rewards["dgv2"]
  assert dgv2.func is rough_mdp.diagonal_gait_v2_gated, dgv2.func
  cfg.rewards["dgv2"] = replace(
    dgv2,
    func=rough_mdp.diagonal_gait_v2_lift_gated,
    params={**dgv2.params, "history": 3.0, "max_air": 0.25},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """FLAT Dgv2-M22-LowNoise with dgv2 swapped for diagonal_gait_v2_lift_gated, no
  terrain gate (11-27). Lives here, not in go2w/, because go2w/ cannot import
  rough_mdp (circular). The task defaults are not the recipe: launch it with
  scripts/train_flat_ht0003_en.sh (FLAT_TASK=...), which sets dgv2 0.5 / bp2 /
  alldown and the rest; history / max_air come from here.
  """
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg(play=play)
  dgv2 = cfg.rewards["dgv2"]
  cfg.rewards["dgv2"] = replace(
    dgv2,
    func=rough_mdp.diagonal_gait_v2_lift_gated,
    params={**dgv2.params, "history": 3.0, "max_air": 0.25},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_pull_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """FLAT Lift plus a sideways wheel pull and the terms to undo it by a step (11-27).

  - lateral_wheel_pull (step event): every U(3, 5) s, on a straight command, one
    wheel on the ground is pulled outward with mu * load + U(5, 15) N (so it always
    slides) until it has moved U(2, 8) cm out or U(0.1, 0.3) s have passed.
  - hip_splay_zone as HipZone0 (inward_tol 0, outward x4, weight -5), no terrain gate.
  - wheel_lat_slip -2: sideways scrub of the wheels on the ground, straight steps
    only, the pulled wheel left out: dragging a wheel back costs, lifting it back
    (dgv2's lift branch, <= 0.25 s on one wheel) does not.
  Launch with scripts/train_flat_ht0003_en.sh (FLAT_TASK=...).
  """
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_env_cfg(play=play)
  cfg.rewards["hip_splay_zone"] = RewardTermCfg(
    func=rough_mdp.hip_splay_zone,
    weight=-5.0,
    params={
      "command_name": "twist",
      "inward_tol": 0.0,
      "outward_scale": 4.0,
      "step_threshold": 0.05,
      "posture_terrains": None,
      "scan_sensor_name": None,
      "flat_std": 0.0,
      "outward_tol_rear": 0.0,
    },
  )
  cfg.rewards["wheel_lat_slip"] = RewardTermCfg(
    func=rough_mdp.wheel_lateral_slip,
    weight=-2.0,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "step_threshold": 0.05,
    },
  )
  cfg.events["lateral_wheel_pull"] = EventTermCfg(
    mode="step",
    func=rough_mdp.lateral_wheel_pull,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "cooldown_s": (3.0, 5.0),
      "duration_s": (0.1, 0.3),
      "extra_force": (5.0, 15.0),
      "max_move": (0.02, 0.08),
      "step_threshold": 0.05,
      "grace_s": 0.1,
    },
  )
  return cfg



def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_slip_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Lift-Pull with the pull swapped for slip-then-stick (11-27): every U(3, 5) s, on a
  vx-only command, the front or the rear wheel pair ramps linearly to friction 0.1
  over 1 s (legs splay under their own weight, no push), then 2.0 for 1 s (wheels
  stay splayed), then back. Everything else (hip zone, wheel_lat_slip, dgv2 lift) as
  Lift-Pull, so Lift-Pull runs warm-start it.
  """
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_pull_env_cfg(play=play)
  cfg.events.pop("lateral_wheel_pull")
  cfg.events["wheel_slip"] = EventTermCfg(
    mode="step",
    func=rough_mdp.wheel_pair_slip,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "cooldown_s": (3.0, 5.0),
      "slip_s": (1.0, 1.0),
      "slip_mu": 0.1,
      "lock_s": (1.0, 1.0),
      "lock_mu": 2.0,
      "ramp_s": 1.0,
      "min_vx": 0.05,
      "step_threshold": 0.05,
      "grace_s": 0.1,
    },
  )
  return cfg

def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """HipZone with the wheels colliding as the wheel.stl convex hull (as the flat
  HullWheel task: spec only, condim 3, contacts and friction unchanged)."""
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg(play=play)
  cfg.scene.entities["robot"] = replace(
    cfg.scene.entities["robot"], spec_fn=get_spec_m22_hull_wheels
  )
  return cfg


def _hipzone_no_inward(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """hip_splay_zone with inward_tol 0 (11-27): every deviation from the default hip
  angle costs, out^2 inward and 4 * out^2 outward. Nothing else changes."""
  hz = cfg.rewards["hip_splay_zone"]
  assert hz.params["inward_tol"] == 0.05, hz.params
  cfg.rewards["hip_splay_zone"] = replace(
    hz, params={**hz.params, "inward_tol": 0.0}
  )
  return cfg


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """HipZone (cylinder wheels) with no inward allowance (inward_tol 0)."""
  return _hipzone_no_inward(
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg(play=play)
  )


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """HipZone-HullWheel with no inward allowance (inward_tol 0)."""
  return _hipzone_no_inward(
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_env_cfg(
      play=play
    )
  )


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_fast_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """HipZone0-HullWheel, faster on flat / random_rough, self collisions on (11-30).

  - Bucket command (flat and random_rough columns only): lin_vel_x (-1, 1) ->
    (-2, 2), so the vx bucket is +-U(0.3, 2) and combo vx U(-2, 2); slow bucket,
    vy and wz unchanged. Slopes and stairs keep straight vx U(0.3, 1), forward only.
  - Robot colliders get conaffinity 1, so the robot collides with itself (MuJoCo
    still skips parent-child pairs). Contact sensors only look at the terrain, so
    no reward or termination changes. Terrain size unchanged (8 m tiles).
  Warm start: hipzone0 mesh model_11000 (same obs / action dims).
  """
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_env_cfg(
    play=play
  )
  twist = cfg.commands["twist"]
  assert twist.ranges.lin_vel_x == (-1.0, 1.0), twist.ranges.lin_vel_x
  assert twist.straight_lin_vel_x == (0.3, 1.0), twist.straight_lin_vel_x
  cfg.commands["twist"] = replace(
    twist, ranges=replace(twist.ranges, lin_vel_x=(-2.0, 2.0))
  )
  robot = cfg.scene.entities["robot"]
  assert len(robot.collisions) == 1 and robot.collisions[0].conaffinity == 0
  cfg.scene.entities["robot"] = replace(
    robot, collisions=(replace(robot.collisions[0], conaffinity=1),)
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_toer_hipzone0_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """FLAT Dgv2-M22-LowNoise with the rear wheels toed out 0.25 deg + HipZone0 (12-01).

  For resuming the flat en5e4 run (11-24 ht0003push10-m22-lownoise-en5e4-n4096
  @7999). The 0.25 deg rear toe-out reproduces the real robot's rear-hip load on a
  long straight (7-8 N·m, sim square wheels ~4). hip_splay_zone is HipZone0 as in
  Lift-Pull (inward_tol 0, outward x4, weight -5, no terrain gate). Obs unchanged.
  Launch with scripts/train_flat_ht0003_en.sh (FLAT_TASK=...) for the en5e4 recipe.
  """
  return _toer_hipzone0_cmdvx30(
    unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg(play=play)
  )


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """ToeR-HipZone0 on top of FLAT Lift (dgv2 -> diagonal_gait_v2_lift_gated,
  history 3 s, max_air 0.25 s): a brief one-wheel lift on a straight is not
  penalised, so the policy may lift to reset the toe-out side load (12-01).
  Same reward key "dgv2", same critic: resumes from the flat en5e4 @7999 as-is.
  """
  return _toer_hipzone0_cmdvx30(
    unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_env_cfg(play=play)
  )


def _toer_hipzone0_cmdvx30(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Rear toe-out 0.25 deg + HipZone0 + the 12-01 command mix (see ToeR-HipZone0)."""
  from mjlab_playground.velocity.config.go2w_rough.toe import with_toe

  ent = cfg.scene.entities["robot"]
  cfg.scene.entities["robot"] = replace(
    ent, spec_fn=with_toe(ent.spec_fn, rear_deg=0.25)
  )
  cfg.rewards["hip_splay_zone"] = RewardTermCfg(
    func=rough_mdp.hip_splay_zone,
    weight=-5.0,
    params={
      "command_name": "twist",
      "inward_tol": 0.0,
      "outward_scale": 4.0,
      "step_threshold": 0.05,
      "posture_terrains": None,
      "scan_sensor_name": None,
      "flat_std": 0.0,
      "outward_tol_rear": 0.0,
    },
  )
  # Command mix (12-01): more long vx-only driving, forward 2:1 over backward, and
  # longer segments (the real rear-hip load builds over ~2.5 s / 2.5 m).
  tw = cfg.commands["twist"]
  assert set(tw.p) == {"standing", "vx", "vy", "wz", "slow", "combo"}, tw.p
  cfg.commands["twist"] = replace(
    tw,
    p={"standing": 0.1, "vx": 0.3, "vy": 0.1, "wz": 0.1, "slow": 0.2, "combo": 0.2},
    vx_forward_prob=2.0 / 3.0,
    resampling_time_range=(5.0, 12.0),
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Lift-ToeR-HipZone0 plus a straight-line term (12-01): on a vx-only segment,
  -0.3 * min(|heading - heading at segment start| / 0.3 rad, 1) (rough_mdp.
  straight_heading_hold; weight as Straight-H6's heading_drift, tolerance 0.3 rad
  instead of 0.8: flat @7999 drifts ~3 deg mean per segment, 0.8 rad pays ~0.02).
  No critic obs added, so it resumes from the flat en5e4 @7999 as-is.
  """
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_env_cfg(
    play=play
  )
  cfg.rewards["straight_heading"] = RewardTermCfg(
    func=rough_mdp.straight_heading_hold,
    weight=-0.3,
    params={
      "command_name": "twist",
      "tolerance": 0.3,
      "step_threshold": 0.05,
      "min_vx": 0.05,
    },
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Lift-ToeR-HipZone0-Straight with the 12-01 evening command mix: vx back to 10%
  (forward:backward 1:1) and a 20% "long" bucket (vx only, +-U(0.8, 1.0), held to
  the episode end) for more long straights. dgv2 weight comes from the launch
  script (DGV2_W), swept 0.2 / 0.3 / 0.4 from scratch.
  """
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_env_cfg(
    play=play
  )
  tw = cfg.commands["twist"]
  cfg.commands["twist"] = replace(
    tw,
    p={
      "standing": 0.1, "vx": 0.1, "vy": 0.1, "wz": 0.1,
      "slow": 0.2, "combo": 0.2, "long": 0.2,
    },
    vx_forward_prob=0.5,
    long_speed=(0.8, 1.0),
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_hull_thighzone_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-Long (12-02) with (1) the wheels colliding as the wheel.stl convex
  hull (get_spec_m22_hull_wheels), rear toe-out 0.25 deg kept on top, and (2) a
  thigh zone of the same form as HipZone0 (weight -5, both directions x1, same
  vx-only / standing gate). dgv2 weight from the launch script (DGV2_W).
  """
  from mjlab_playground.velocity.config.go2w_rough.toe import with_toe

  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_env_cfg(
    play=play
  )
  cfg.scene.entities["robot"] = replace(
    cfg.scene.entities["robot"],
    spec_fn=with_toe(get_spec_m22_hull_wheels, rear_deg=0.25),
  )
  cfg.rewards["thigh_zone"] = RewardTermCfg(
    func=rough_mdp.thigh_zone,
    weight=-5.0,
    params={
      "command_name": "twist",
      "forward_scale": 1.0,
      "backward_scale": 1.0,
      "step_threshold": 0.05,
    },
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_hull_vxstep_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-Long on hull wheels (rear toe-out 0.25 deg kept) with the dgv2 trot
  and the swing clearance also asked for on vx-only driving (12-02, "trot first,
  then turn it off"): rough_mdp.diagonal_gait_v2_vxstep / feet_swing_clearance_vxstep.
  Default alpha 1 = always trot when moving (stage A). Stage B anneals alpha from a
  stage-A checkpoint with CLI overrides on both terms' params (alpha0, alpha1,
  ramp_start, ramp_end in env steps, 24 per iteration; dgv2 end_mode lift|free).
  No thigh zone (it would charge every swing). dgv2 weight from DGV2_W.
  """
  from mjlab_playground.velocity.config.go2w_rough.toe import with_toe

  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_env_cfg(
    play=play
  )
  cfg.scene.entities["robot"] = replace(
    cfg.scene.entities["robot"],
    spec_fn=with_toe(get_spec_m22_hull_wheels, rear_deg=0.25),
  )
  sched = {"vx_step_min": 0.2, "alpha0": 1.0, "alpha1": 1.0, "ramp_start": 0, "ramp_end": 0}
  dg = cfg.rewards["dgv2"]
  assert dg.func is rough_mdp.diagonal_gait_v2_lift_gated, dg.func
  cfg.rewards["dgv2"] = replace(
    dg,
    func=rough_mdp.diagonal_gait_v2_vxstep,
    params={**dg.params, **sched, "end_mode": "lift"},
  )
  fsc = cfg.rewards["foot_swing_clearance"]
  cfg.rewards["foot_swing_clearance"] = replace(
    fsc,
    func=rough_mdp.feet_swing_clearance_vxstep,
    params={**fsc.params, **sched},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_hull_vxstep2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """VxStep + dense diagonal-swing shaping on vx-only driving (diag_swing_vxstep,
  weight 0.5, same alpha schedule params as dgv2 / fsc; override all three for B)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_hull_vxstep_env_cfg(
    play=play
  )
  cfg.rewards["diag_swing"] = RewardTermCfg(
    func=rough_mdp.diag_swing_vxstep,
    weight=0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "target_air": 0.25,
      "air_sigma": 0.1,
      "straight_threshold": 1e-3,
      "vx_step_min": 0.2,
      "alpha0": 1.0,
      "alpha1": 1.0,
      "ramp_start": 0,
      "ramp_end": 0,
    },
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_vxstep2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Hull-VxStep2 with the Straight-Long robot back (cylinder wheels, rear toe-out
  0.25 deg). 12-02: hull wheels chatter (5-8 short contact losses/s on a straight)
  and a policy can use the polygon to unload; train the anneal on cylinders."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_hull_vxstep2_env_cfg(
    play=play
  )
  base = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_env_cfg(
    play=play
  )
  cfg.scene.entities["robot"] = base.scene.entities["robot"]
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_vxstep2_calfzone_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Cyl-VxStep2 + calf_zone (-5, vx-only / standing), to polish C1's calf offset."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_vxstep2_env_cfg(
    play=play
  )
  cfg.rewards["calf_zone"] = RewardTermCfg(
    func=rough_mdp.calf_zone,
    weight=-5.0,
    params={"command_name": "twist", "forward_scale": 1.0, "backward_scale": 1.0, "step_threshold": 0.05},
  )
  # Off by default; -1 makes a 100 deg/s hip snap cost ~0.3 (C1 + calf zone snaps
  # again at ~80 deg/s, 12-02).
  cfg.rewards["hip_vel_straight"] = RewardTermCfg(
    func=rough_mdp.hip_vel_straight,
    weight=0.0,
    params={"command_name": "twist", "straight_threshold": 1e-3, "vx_min": 0.2},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_liftq_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Straight-Long (cylinder wheels, toe 0.25) + "natural lift" terms on vx-only
  driving (12-02): straight_lift_quality (~0.2 s lift earns, <0.1 s flick
  costs) and hip_vel_straight. Meant to fine-tune the 12-01 Straight
  w0.5 policy, whose snap is a 40-60 ms flick with a ~100 deg/s hip swing."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_env_cfg(
    play=play
  )
  # Per-landing terms are x step_dt (0.02) like every term: weight 20 makes a
  # flick ~-0.4 and a 0.2 s lift ~+0.12 (bump_gain 0.3), vs ~1/s of tracking.
  cfg.rewards["lift_quality"] = RewardTermCfg(
    func=rough_mdp.straight_lift_quality,
    weight=20.0,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "target_air": 0.2,
      "air_sigma": 0.07,
      "flick_max": 0.1,
      "flick_cost": 1.0,
      "bump_gain": 0.3,
      "straight_threshold": 1e-3,
      "vx_min": 0.2,
    },
  )
  # A 100 deg/s hip snap over ~0.1 s costs ~0.3 at -1.
  cfg.rewards["hip_vel_straight"] = RewardTermCfg(
    func=rough_mdp.hip_vel_straight,
    weight=-1.0,
    params={"command_name": "twist", "straight_threshold": 1e-3, "vx_min": 0.2},
  )
  return cfg


def unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_lift_toer_straight_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Rough HipZone0 (cylinder wheels) with the flat Lift-ToeR-HipZone0-Straight
  changes (12-01), for a warm start from that flat run @10998 (57 -> 342 via
  tools/warmstart_ckpt.py):
  - rear wheels toed out 0.25 deg (toe.with_toe);
  - dgv2 -> diagonal_gait_v2_lift_gated (history 3 s, max_air 0.25 s), terrain gate kept;
  - straight_heading_hold -0.3, tolerance 0.3 rad, on every vx-only segment (slopes and
    stairs keep heading_drift as well);
  - bucket mix as the flat run: 10% each from slow / combo to vx, vx forward 2:1,
    segments 5-12 s (slope / stair straight commands unchanged).
  hip_splay_zone stays the rough HipZone0 one (inward_tol 0, flat-ground gate).
  """
  from mjlab_playground.velocity.config.go2w_rough.toe import with_toe

  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_env_cfg(play=play)
  ent = cfg.scene.entities["robot"]
  cfg.scene.entities["robot"] = replace(
    ent, spec_fn=with_toe(ent.spec_fn, rear_deg=0.25)
  )
  dgv2 = cfg.rewards["dgv2"]
  assert dgv2.func is rough_mdp.diagonal_gait_v2_gated, dgv2.func
  cfg.rewards["dgv2"] = replace(
    dgv2,
    func=rough_mdp.diagonal_gait_v2_lift_gated,
    params={**dgv2.params, "history": 3.0, "max_air": 0.25},
  )
  cfg.rewards["straight_heading"] = RewardTermCfg(
    func=rough_mdp.straight_heading_hold,
    weight=-0.3,
    params={
      "command_name": "twist",
      "tolerance": 0.3,
      "step_threshold": 0.05,
      "min_vx": 0.05,
    },
  )
  tw = cfg.commands["twist"]
  assert tw.p == {
    "standing": 0.1, "vx": 0.1, "vy": 0.1, "wz": 0.1, "slow": 0.3, "combo": 0.3
  }, tw.p
  cfg.commands["twist"] = replace(
    tw,
    p={"standing": 0.1, "vx": 0.3, "vy": 0.1, "wz": 0.1, "slow": 0.2, "combo": 0.2},
    vx_forward_prob=2.0 / 3.0,
    resampling_time_range=(5.0, 12.0),
  )
  return cfg


def _add_rear_toe_random(cfg: ManagerBasedRlEnvCfg, total_range=(0.0, 1.0)) -> None:
  """Per-env rear toe-out U(total_range) deg, RR / RL drawn independently at every
  reset, on top of the 0.25 deg baked into the spec (12-02 morning)."""
  cfg.events["rear_toe_random"] = EventTermCfg(
    mode="reset",
    func=rough_mdp.rear_toe_random,
    params={"total_range": total_range, "baked_deg": 0.25},
  )


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_toerand_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Lift-ToeR-HipZone0-Straight (the 10998 that went on the dog) with the rear
  toe-out randomised per env U(0, 1) deg instead of fixed 0.25 (12-02, R1)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_env_cfg(
    play=play
  )
  _add_rear_toe_random(cfg)
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Cyl-VxStep2 (S1A trots on vx) with the trot replaced by a hip-triggered
  alternating diagonal step (12-02, T1): rough_mdp.diag_step_trig (weight 0.5,
  rear hip dev sum 3 deg -> step the diagonal of the larger one). dgv2 vx branch
  off (alpha 0, end free), diag_swing removed; swing clearance kept on vx landings."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_vxstep2_env_cfg(
    play=play
  )
  off = {"alpha0": 0.0, "alpha1": 0.0, "ramp_start": 0, "ramp_end": 0}
  dg = cfg.rewards["dgv2"]
  cfg.rewards["dgv2"] = replace(dg, params={**dg.params, **off, "end_mode": "free"})
  cfg.rewards.pop("diag_swing")
  cfg.rewards["diag_trig"] = RewardTermCfg(
    func=rough_mdp.diag_step_trig,
    weight=0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "sum_deg": 3.0,
      "target_air": 0.25,
      "air_sigma": 0.1,
      "min_air": 0.12,
      "land_bonus": 10.0,
      "reset_sigma": 0.5,
      "straight_threshold": 1e-3,
      "vx_step_min": 0.2,
      "owed_pay": 1.0,
      "done_dev_max": 99.0,
      "unowed_lift_pay": 0.0,
      "min_gap_s": 0.0,
      "owed_idle_pay": 0.0,
      "owed_grace_s": 1e9,
      "settle_s": 0.0,
      "gap_target_s": 0.0,
      "gap_sigma_s": 0.3,
      "per_leg_deg": 0.0,
      "swing_vmax": 0.0,
      "swing_vsigma": 100.0,
      "single_leg": False,
      "ref_T": 0.0,
      "ref_amp_deg": 10.0,
      "ref_sigma_deg": 4.0,
      "ref_w": 1.0,
      "air_q_target": 0.0,
      "air_q_sigma": 0.08,
      "gap_diag_s": 0.0,
      "h_target": 0.0,
      "h_sigma": 0.02,
      "h_eq_sigma": 0.01,
      "alt_only": False,
      "h_dense_w": 0.0,
      "h_dense_T": 0.22,
      "h_dense_peak": 0.05,
      "h_dense_sigma": 0.015,
      "h_dense_gap_s": 0.0,
      "h_dense_pair_s": 0.0,
      "h_dense_shape": "sin",
      "to_dead": 0.0,
      "to_sigma": 0.0,
      "tr_dead": 0.0,
      "tr_sigma": 0.0,
    },
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_toerand_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Cyl-Trig + per-env rear toe-out U(0, 1) deg (12-02, T2)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg(
    play=play
  )
  _add_rear_toe_random(cfg)
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_clock_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Cyl-Trig with the hip trigger replaced by a gait clock (12-02, C1): actor and
  critic get (sin, cos) of a 2 s phase as their LAST 2 obs (warm-start by padding
  the first layer with zero columns), rough_mdp.diag_step_clock rewards FL+RR in
  the air at phase [0, 0.1), FR+RL at [0.5, 0.6), all down otherwise."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg(
    play=play
  )
  cfg.rewards.pop("diag_trig")
  cfg.rewards["diag_clock"] = RewardTermCfg(
    func=rough_mdp.diag_step_clock,
    weight=1.0,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "period_s": 2.0,
      "swing_frac": 0.1,
      "swing_gain": 1.0,
      "hip_gate_deg": 0.0,
      "hip_pen_per_deg": 0.0,
      "hip_tau_pen": 0.0,
      "reset_gain": 0.0,
      "reset_sigma_deg": 0.5,
      "straight_threshold": 1e-3,
      "vx_step_min": 0.2,
    },
  )
  for group in ("actor", "critic"):
    cfg.observations[group].terms["gait_clock"] = ObservationTermCfg(
      func=rough_mdp.gait_clock, params={"period_s": 2.0}
    )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_clock_trig_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Clock obs layout but the clock fed zeros and diag_trig (hip-triggered) back
  instead of diag_clock (12-02, H): warm-start from a C run, which already takes
  clean single-diagonal steps, so the hip trigger only has to teach WHEN."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_clock_env_cfg(
    play=play
  )
  trig = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg(
    play=play
  ).rewards["diag_trig"]
  cfg.rewards.pop("diag_clock")
  cfg.rewards["diag_trig"] = trig
  for group in ("actor", "critic"):
    t = cfg.observations[group].terms["gait_clock"]
    cfg.observations[group].terms["gait_clock"] = replace(t, params={"period_s": 0.0})
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_event_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Clock task with the clock driven by the rear hips (12-02, E): rough_mdp.event_clock
  rests (quiet) until a rear hip is >= thr_deg off and the wheels have been down
  settle_s, then runs one diagonal window. Same obs layout as Clock, so C ckpts load
  as is; diag_clock reward unchanged (it reads the same phase)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_clock_env_cfg(
    play=play
  )
  for group in ("actor", "critic"):
    cfg.observations[group].terms["gait_clock"] = ObservationTermCfg(
      func=rough_mdp.event_clock,
      params={"period_s": 2.0, "thr_deg": 2.0, "settle_s": 0.3, "straight_threshold": 1e-3,
              "vx_step_min": 0.2, "command_name": "twist", "sensor_name": "feet_ground_contact",
              "lead": 0.05},
    )
  # 12-02 J runs: leg (hip/thigh/calf) joint acceleration cost against the jerky step; 0 = off.
  cfg.rewards["leg_joint_acc"] = RewardTermCfg(
    func=envs_mdp.joint_acc_l2,
    weight=0.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_(hip|thigh|calf)_joint",))},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_thigh_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Cyl-Trig (T1b) + thigh_zone (12-02 evening): T1b steps with big thigh swings
  (11-21 deg) and leaves the thighs offset +-8-15 deg after the double step. Hold the
  thighs near default so the wheel is lifted with the calf; rear hips may splay
  (hip_splay_zone outward_tol_rear, set on the CLI) instead of the thighs compensating.
  thigh_zone weight is set on the CLI (default -5)."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg(
    play=play
  )
  cfg.rewards["thigh_zone"] = RewardTermCfg(
    func=rough_mdp.thigh_zone,
    weight=-5.0,
    params={
      "command_name": "twist",
      "forward_scale": 1.0,
      "backward_scale": 1.0,
      "step_threshold": 0.05,
    },
  )
  cfg.rewards["swing_leg_vel"] = RewardTermCfg(
    func=rough_mdp.swing_leg_vel,
    weight=0.0,
    params={"sensor_name": "feet_ground_contact", "command_name": "twist", "straight_threshold": 1e-3, "vx_min": 0.2},
  )
  cfg.rewards["grf_dev"] = RewardTermCfg(  # 12-03: push-off / slam penalty, weight on the CLI
    func=rough_mdp.grf_total_dev,
    weight=0.0,
    params={"sensor_name": "feet_ground_contact", "command_name": "twist", "ema_s": 1.0, "deadband": 0.15, "clip": 1.5},
  )
  cfg.rewards["leg_tau_rate"] = RewardTermCfg(  # 12-03: leg torque smoothness, weight on the CLI
    func=rough_mdp.leg_tau_rate,
    weight=0.0,
    params={"command_name": "twist", "scale": 100.0, "dead": 0.0},
  )
  cfg.rewards["soft_landing_vx"] = RewardTermCfg(  # 12-03: soft_landing on vx-only driving only, weight on the CLI
    func=rough_mdp.soft_landing_vx,
    weight=0.0,
    params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
  )
  cfg.rewards["action_rate_vx"] = RewardTermCfg(  # 12-03: smoothness on vx-only driving only, weight on the CLI
    func=rough_mdp.action_rate_vx,
    weight=0.0,
    params={"command_name": "twist"},
  )
  cfg.rewards["soft_takeoff"] = RewardTermCfg(  # 12-03: unload before liftoff, weight on the CLI
    func=rough_mdp.soft_takeoff,
    weight=0.0,
    params={"sensor_name": "feet_ground_contact", "command_name": "twist", "hist": 3, "ema_s": 1.0},
  )
  return cfg


def unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_thigh_toerand_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Trig-Thigh (K1) with RR / RL toe-out drawn independently per env U(0, 1) deg (12-02
  evening): on the dog K1 only ever stepped FR+RL (RL hip drifting out ~1 deg/s, RR sitting
  at 1.5 deg) and turned left 1.4-1.8 deg/s; in sim both diagonals step evenly."""
  cfg = unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_thigh_env_cfg(
    play=play
  )
  _add_rear_toe_random(cfg)
  return cfg
