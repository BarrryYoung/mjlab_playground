"""Go2W rough + ledges: rough en5e4 with a high-platform and a long-bar column.

Design (11-26):
  - Base: rough Straight-H6-LowNoise-Ht0003 with leg_energy -5e-4 (= the en5e4
    run, warm start from its model_13998). Off the ledge zone everything is that
    task, unchanged.
  - Terrain: its 6 columns + high_platform + bar (25% of the envs each, as
    Bar2), 10 rows, row r = 20 + 5 r cm +- 2 cm (18-22 ... 63-67 cm).
  - Climb bit = ledge_zone (ledge_mdp): on a ledge column and a riser within
    0.40 m ahead / 0.45 m behind the base centre. Appended to actor (57 -> 58 per
    frame, 6 frames: 348) and critic.
  - Inside the zone: rough's tracking / upright / pose / dgv2 / swing clearance
    off; yaw-frame planar tracking 2.0 and world yaw-rate tracking 1.0 (as v6b);
    roll -0.7 (g_y^2), hip band -0.1 (free from 0 to 0.15 rad inward), wheel
    height sync -0.7 per pair. Pitch is not charged. Everything else (action
    rate, hip torques, leg energy, contacts, wheel creep) as rough, everywhere.
  - Command on the ledge columns: vx 0.3-0.8, heading square to the nearest
    wall +-10 deg (v6b).
  - Fell over: 80 deg on the ledge columns (v6b), 60 elsewhere (rough).
  - v2: height gain 15 / m of new episode-max base height on the ledge columns
    (v1 learned to park at the wall).
  - v3: height gain on the wheels instead, each capped at ledge top + wheel
    radius - 2 cm (v2 over-lifted the front wheels by ~40 cm); bar width 0.35-0.45
    m (was 0.15-0.8); stuck terminations on the ledge columns: < 0.2 m net travel
    in 3 s, or trunk on the terrain > 1 s.
  - v4: v3 without the 3 s stall termination (the trunk one stays).
"""

import math
from dataclasses import fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ObjRef, RayCastSensorCfg

from mjlab_playground.asset_zoo.robots.unitree_go2w.go2w_constants import BASE_BODY
from mjlab_playground.velocity.config.go2w.terrains import HIGHPLATFORM_TERRAINS_CFG
from mjlab_playground.velocity.config.go2w_climb import climb_mdp
from mjlab_playground.velocity.config.go2w_rough.env_cfgs import (
  unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg,
)

from . import ledge_mdp
from .ledge_mdp import LEDGE_TERRAINS

PLATFORM, BAR = LEDGE_TERRAINS
_LEG_ENERGY = -5e-4
_ROWS = 10
_HEIGHT_GAIN = 15.0


def _ledge_terrains(base):
  hp = HIGHPLATFORM_TERRAINS_CFG.sub_terrains[PLATFORM]
  hp_fields = {f.name: getattr(hp, f.name) for f in fields(hp)}
  hp_fields.pop("step_height_range")
  hp_fields["proportion"] = 0.25
  platform = ledge_mdp.RowLedgeStairsTerrainCfg(**hp_fields, num_rows=_ROWS)
  bar = ledge_mdp.RowBarTerrainCfg(
    proportion=0.25, bar_width_range=(0.35, 0.45), ring_distance=2.0, num_rows=_ROWS
  )
  subs = {**base.sub_terrains, PLATFORM: platform, BAR: bar}
  assert base.num_rows == _ROWS
  return replace(base, num_cols=len(subs), sub_terrains=subs)


def _ledge_scan() -> RayCastSensorCfg:
  # 21 x 5 rays, 5 cm, x in [-0.5, 0.5] along the heading, y in [-0.1, 0.1];
  # origins 1 m above the base so a 67 cm riser is below them.
  return RayCastSensorCfg(
    name="ledge_scan",
    frame=ObjRef(type="body", name=BASE_BODY, entity="robot"),
    ray_alignment="yaw",
    pattern=climb_mdp.RaisedGridPatternCfg(size=(1.0, 0.2), resolution=0.05, z_offset=1.0),
    max_distance=5.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # terrain only
    debug_vis=False,
  )


_OFF = {
  "track_linear_velocity": ledge_mdp.track_linear_velocity_terrain_off,
  "track_angular_velocity": ledge_mdp.track_angular_velocity_terrain_off,
  "upright": ledge_mdp.upright_off,
  "pose": ledge_mdp.variable_posture_off,
  "dgv2": ledge_mdp.diagonal_gait_v2_gated_off,
  "foot_swing_clearance": ledge_mdp.feet_swing_clearance_gated_off,
}


def unitree_go2w_rough_ledge_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg(play=play)

  # -- Scene ------------------------------------------------------------------
  gen = cfg.scene.terrain.terrain_generator
  cfg.scene.terrain.terrain_generator = _ledge_terrains(gen)
  cfg.scene.sensors = cfg.scene.sensors + (_ledge_scan(),)

  # -- Observations: climb bit appended last ------------------------------------
  for group in ("actor", "critic"):
    cfg.observations[group].terms["climb_mode"] = ObservationTermCfg(
      func=ledge_mdp.ledge_zone_obs
    )

  # -- Command ----------------------------------------------------------------
  old = cfg.commands["twist"]
  cfg.commands["twist"] = ledge_mdp.LedgeAwareCommandCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)},
  )

  # -- Rewards ----------------------------------------------------------------
  r = cfg.rewards
  r["leg_energy"].weight = _LEG_ENERGY
  for name, func in _OFF.items():
    assert r[name].weight != 0.0, name
    r[name] = replace(r[name], func=func)
  r["ledge_track_lin_vel"] = RewardTermCfg(
    func=ledge_mdp.ledge_track_lin_vel,
    weight=2.0,
    params={"command_name": "twist", "std": 0.5},
  )
  r["ledge_track_ang_vel"] = RewardTermCfg(
    func=ledge_mdp.ledge_track_ang_vel,
    weight=1.0,
    params={"command_name": "twist", "std": math.sqrt(0.5)},
  )
  r["ledge_roll"] = RewardTermCfg(func=ledge_mdp.ledge_roll, weight=-0.7)
  r["ledge_hip_band"] = RewardTermCfg(
    func=ledge_mdp.ledge_hip_band,
    weight=-0.1,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"),
        preserve_order=True,
      ),
      "inward": 0.15,
    },
  )
  r["ledge_wheel_sync"] = RewardTermCfg(
    func=ledge_mdp.ledge_wheel_sync,
    weight=-0.7,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        body_names=("FL_wheel_link", "FR_wheel_link", "RL_wheel_link", "RR_wheel_link"),
        preserve_order=True,
      )
    },
  )
  # Height gain (v3): 15 per metre of rise, as the mean of the four wheels' records,
  # each capped at ledge top + wheel radius - 2 cm (v2 paid the base height, and
  # over-lifted wheels / rearing paid early).
  r["ledge_height_gain"] = RewardTermCfg(
    func=ledge_mdp.ledge_wheel_height_gain,
    weight=_HEIGHT_GAIN,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        body_names=("FL_wheel_link", "FR_wheel_link", "RL_wheel_link", "RR_wheel_link"),
        preserve_order=True,
      ),
      "wheel_radius": 0.086,
      "margin": 0.02,
    },
  )
  cfg.metrics["ledge_zone"] = MetricsTermCfg(func=ledge_mdp.ledge_zone_frac)

  # -- Terminations -------------------------------------------------------------
  lim = cfg.terminations["fell_over"].params["limit_angle"]
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=ledge_mdp.bad_orientation_by_terrain,
    params={"limit_angle": lim, "ledge_limit_angle": math.radians(80.0)},
  )
  # Trunk resting on the terrain for > 1 s on a ledge column ends the episode as
  # a failure (v3). v3's stall rule (< 0.2 m net travel in 3 s) is dropped in v4:
  # at 35 cm+ it ended 50-78% of the episodes while the robot was still retrying.
  # Training only: in play a stuck robot stays stuck, where it can be seen.
  if not play:
    cfg.terminations["ledge_belly_rest"] = TerminationTermCfg(
      func=ledge_mdp.ledge_belly_rest,
      params={"sensor_name": "trunk_ground_touch", "max_time": 1.0},
    )
  return cfg
