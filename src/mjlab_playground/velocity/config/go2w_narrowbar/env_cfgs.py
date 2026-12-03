"""Go2W climbing column + flat: HipZone rough on flat, one climbing column (11-27).

Two tasks, the same recipe on a different climbing column:
  - NarrowBar: the v3/v4 ring of bars around the spawn point, bar width
    0.35-0.45 m (column "bar").
  - Pit: the v4 climbing pit (inverted pyramid, two rises, 1 m treads; column
    "high_platform").

Design:
  - Base: rough HipZone (Straight-H6-LowNoise-Ht0003 + hip_splay_zone) with
    leg_energy -5e-4, i.e. the HipZone run's recipe (train_rough_hipzone.sh cyl),
    warm start from its model_13998.
  - Terrain: two columns only. flat (70% of the envs) and the climbing column
    (30%), rise height by row 25 + 5 r cm +- 2 cm (r = 0..9: 25 ... 70 cm),
    rough's distance curriculum.
  - Spawn yaw +-5 deg (was +-180): on the climbing column the robot faces the +x
    side square on. Flat is yaw invariant.
  - Command on the climbing column: vx U(0.3, 0.8), vy = wz = 0, no heading
    control (rough's straight branch); heading_drift -0.3 and the critic
    heading_err moved onto it. Flat: HipZone's bucket command, unchanged.
  - Climb bit = ledge_zone (go2w_ledge): climbing column and a riser within
    0.40 m ahead / 0.45 m behind the base centre. Appended to actor and critic.
  - In the zone: rough's tracking / upright / pose / dgv2 / swing clearance off;
    v4's yaw-frame vx tracking 2.0, yaw-rate tracking 1.0 (command 0), roll
    -0.7, wheel height sync -0.7. v4's hip band is dropped.
  - Climbing column, whole tile: v4's wheel height gain 15 / m; positive leg
    posture terms (narrowbar_mdp): hip pose 1.0, hip left/right symmetry 0.5,
    thigh left/right sync 0.5, calf left/right sync 0.5; HipZone's
    hip_splay_zone off there.
  - Terminations: v4's (tilt 80 deg on the climbing column, 60 elsewhere; trunk
    on the terrain > 1 s on the climbing column, training only).
"""

import math
from dataclasses import fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.velocity.config.go2w.terrains import HIGHPLATFORM_TERRAINS_CFG
from mjlab_playground.velocity.config.go2w_ledge import ledge_mdp
from mjlab_playground.velocity.config.go2w_ledge.env_cfgs import _OFF, _ledge_scan
from mjlab_playground.velocity.config.go2w_rough import rough_mdp
from mjlab_playground.velocity.config.go2w_rough.env_cfgs import (
  unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg,
)

from . import narrowbar_mdp
from .narrowbar_mdp import leg_joints

PIT, BAR = ledge_mdp.LEDGE_TERRAINS  # "high_platform", "bar"
_LEG_ENERGY = -5e-4
_ROWS = 10
_HEIGHT_GAIN = 15.0
_WHEELS = SceneEntityCfg(
  "robot",
  body_names=("FL_wheel_link", "FR_wheel_link", "RL_wheel_link", "RR_wheel_link"),
  preserve_order=True,
)

# The rough terms replaced in the zone, and the class each one must be now.
_OFF_PARENT = {
  "track_linear_velocity": rough_mdp.track_linear_velocity_terrain,
  "track_angular_velocity": rough_mdp.track_angular_velocity_terrain,
  "dgv2": rough_mdp.diagonal_gait_v2_gated,
  "foot_swing_clearance": rough_mdp.feet_swing_clearance_gated,
}


def _terrains(base, kind: str):
  flat = replace(base.sub_terrains["flat"], proportion=0.7)
  rows = {"num_rows": _ROWS, "h0": 0.25, "dh": 0.05, "jitter": 0.02}
  if kind == BAR:
    col = ledge_mdp.RowBarTerrainCfg(
      proportion=0.3, bar_width_range=(0.35, 0.45), ring_distance=2.0, **rows
    )
  else:
    assert kind == PIT, kind
    hp = HIGHPLATFORM_TERRAINS_CFG.sub_terrains[PIT]
    hp_fields = {f.name: getattr(hp, f.name) for f in fields(hp)}
    hp_fields.pop("step_height_range")
    hp_fields["proportion"] = 0.3
    col = ledge_mdp.RowLedgeStairsTerrainCfg(**hp_fields, **rows)
  assert base.num_rows == _ROWS and base.curriculum
  return replace(base, num_cols=2, sub_terrains={"flat": flat, kind: col})


def _climb_column_env_cfg(play: bool, kind: str) -> ManagerBasedRlEnvCfg:
  col = (kind,)
  cfg = unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg(play=play)

  # -- Scene ------------------------------------------------------------------
  gen = cfg.scene.terrain.terrain_generator
  cfg.scene.terrain.terrain_generator = _terrains(gen, kind)
  cfg.scene.sensors = cfg.scene.sensors + (_ledge_scan(),)

  # -- Spawn: face +x square on ---------------------------------------------------
  pose = cfg.events["reset_base"].params["pose_range"]
  pose["yaw"] = (-math.radians(5.0), math.radians(5.0))

  # -- Observations: climb bit appended last ------------------------------------
  for group in ("actor", "critic"):
    cfg.observations[group].terms["climb_mode"] = ObservationTermCfg(
      func=ledge_mdp.ledge_zone_obs
    )
  cfg.observations["critic"].terms["heading_err"].params["terrains"] = col

  # -- Command: vx only on the climbing column -------------------------------------
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, rough_mdp.TerrainAwareBucketVelocityCommandCfg), type(cmd)
  cfg.commands["twist"] = replace(
    cmd,
    straight_terrains=col,
    straight_lin_vel_x=(0.3, 0.8),
    straight_backward_prob=0.0,
    straight_hold_heading=False,
  )

  # -- Rewards ----------------------------------------------------------------
  r = cfg.rewards
  r["leg_energy"].weight = _LEG_ENERGY
  for name, func in _OFF.items():
    assert r[name].weight != 0.0, name
    if name in _OFF_PARENT:
      assert r[name].func is _OFF_PARENT[name], (name, r[name].func)
    r[name] = replace(r[name], func=func)
  r["heading_drift"].params["terrains"] = col
  assert r["hip_splay_zone"].func is rough_mdp.hip_splay_zone
  r["hip_splay_zone"] = replace(
    r["hip_splay_zone"],
    func=narrowbar_mdp.hip_splay_zone_off,
    params={**r["hip_splay_zone"].params, "off_terrains": col},
  )

  # v4's zone terms (hip band dropped).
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
  r["ledge_wheel_sync"] = RewardTermCfg(
    func=ledge_mdp.ledge_wheel_sync, weight=-0.7, params={"asset_cfg": _WHEELS}
  )
  r["ledge_height_gain"] = RewardTermCfg(
    func=ledge_mdp.ledge_wheel_height_gain,
    weight=_HEIGHT_GAIN,
    params={"asset_cfg": _WHEELS, "wheel_radius": 0.086, "margin": 0.02},
  )

  # Leg posture on the whole climbing column, positive.
  r["bar_hip_pose"] = RewardTermCfg(
    func=narrowbar_mdp.bar_hip_pose,
    weight=1.0,
    params={
      "asset_cfg": leg_joints("hip"),
      "std": 0.1,
      "inward_tol": 0.05,
      "outward_scale": 4.0,
      "terrains": col,
    },
  )
  r["bar_hip_sym"] = RewardTermCfg(
    func=narrowbar_mdp.bar_hip_sym,
    weight=0.5,
    params={"asset_cfg": leg_joints("hip"), "std": 0.05, "terrains": col},
  )
  r["bar_thigh_sync"] = RewardTermCfg(
    func=narrowbar_mdp.bar_pair_sync,
    weight=0.5,
    params={"asset_cfg": leg_joints("thigh"), "std": 0.1, "terrains": col, "name": "thigh"},
  )
  r["bar_calf_sync"] = RewardTermCfg(
    func=narrowbar_mdp.bar_pair_sync,
    weight=0.5,
    params={"asset_cfg": leg_joints("calf"), "std": 0.1, "terrains": col, "name": "calf"},
  )
  cfg.metrics["ledge_zone"] = MetricsTermCfg(func=ledge_mdp.ledge_zone_frac)

  # -- Terminations -------------------------------------------------------------
  lim = cfg.terminations["fell_over"].params["limit_angle"]
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=ledge_mdp.bad_orientation_by_terrain,
    params={
      "limit_angle": lim,
      "ledge_limit_angle": math.radians(80.0),
      "terrains": col,
    },
  )
  if not play:
    cfg.terminations["ledge_belly_rest"] = TerminationTermCfg(
      func=ledge_mdp.ledge_belly_rest,
      params={"sensor_name": "trunk_ground_touch", "max_time": 1.0, "terrains": col},
    )
  return cfg


def unitree_go2w_narrowbar_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _climb_column_env_cfg(play, BAR)


def unitree_go2w_pit_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _climb_column_env_cfg(play, PIT)


def unitree_go2w_pit_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v2 (11-27): the climb paid only for symmetric pairs.

  pit-v1@14400 climbs 40-50 cm every time but one leg at a time; its sync terms
  (exp(-d^2 / 0.1^2)) are ~0 and flat at 50-125 deg of left / right difference.
  Changes on top of Pit:
    - ledge_height_gain -> narrowbar_mdp.sym_wheel_height_gain, weight 20: each
      wheel's rise paid times 0.3 + 0.7 q, q = pair quality (thigh + calf L/R
      difference, wheel height difference, roll), so a pair rising together and
      level earns ~2.5x a wheel rising alone.
    - zone_pair_sync 0.25 (L1 kernel, 0.5 rad) and zone_level 0.25 (g_y, 0.15),
      in the ledge zone only: dense hints, small so that parking at the wall in a
      tidy pose does not pay.
  Warm start from pit-v1 (same observations).
  """
  cfg = _climb_column_env_cfg(play, PIT)
  col = (PIT,)
  r = cfg.rewards
  assert r["ledge_height_gain"].func is ledge_mdp.ledge_wheel_height_gain
  r["ledge_height_gain"] = RewardTermCfg(
    func=narrowbar_mdp.sym_wheel_height_gain,
    weight=20.0,
    params={
      "asset_cfg": _WHEELS,
      "thigh_cfg": leg_joints("thigh"),
      "calf_cfg": leg_joints("calf"),
      "joint_std": 0.5,
      "z_std": 0.1,
      "roll_std": 0.15,
      "floor": 0.3,
      "wheel_radius": 0.086,
      "margin": 0.02,
      "terrains": col,
    },
  )
  r["zone_pair_sync"] = RewardTermCfg(
    func=narrowbar_mdp.zone_pair_sync,
    weight=0.25,
    params={"thigh_cfg": leg_joints("thigh"), "calf_cfg": leg_joints("calf"), "std": 0.5},
  )
  r["zone_level"] = RewardTermCfg(
    func=narrowbar_mdp.zone_level, weight=0.25, params={"std": 0.15}
  )
  return cfg


def unitree_go2w_pit_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v3 (11-27): Pit (v1) + pair-symmetric leg actions in the ledge zone +
  the symmetric-quality height gain.

  pit-v1 / v2 climb one leg at a time (lift-off 0.14 / 0.18 s apart, L/R thigh
  p95 100 deg); v2's reward changes did not move that, and v2 then parked at the
  wall (15400: no climbing at all): its zone-only sync / level terms and the zone
  vx tracking (0.37 of the maximum at vx = 0) paid a tidy stop, its gain paid
  a one-leg climb only 0.3, and its entropy 0.005 let the std fall to 0.32.
  Here:
    - in the zone the raw leg actions go through narrowbar_mdp.pair_symmetrize:
      the left / right antisymmetric part of thigh and calf x 0.15, the common
      part of the hips x 0.5 (abduction mirror symmetric);
    - ledge_height_gain -> sym_wheel_height_gain, weight 20, floor 0.5 (a
      one-leg climb still earns 10, as v1's 15 x ~2/3; a level pair up to 20);
    - no zone-only dense terms; entropy 0.0075 (registry).
  Warm start from pit-v2@14850 (before its collapse; same observations).
  """
  cfg = _climb_column_env_cfg(play, PIT)
  r = cfg.rewards
  assert r["ledge_height_gain"].func is ledge_mdp.ledge_wheel_height_gain
  r["ledge_height_gain"] = RewardTermCfg(
    func=narrowbar_mdp.sym_wheel_height_gain,
    weight=20.0,
    params={
      "asset_cfg": _WHEELS,
      "thigh_cfg": leg_joints("thigh"),
      "calf_cfg": leg_joints("calf"),
      "joint_std": 0.5,
      "z_std": 0.1,
      "roll_std": 0.15,
      "floor": 0.5,
      "wheel_radius": 0.086,
      "margin": 0.02,
      "terrains": (PIT,),
    },
  )
  old = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = narrowbar_mdp.ZoneSymJointPositionActionCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)},
    alpha_leg=0.15,
    alpha_hip=0.5,
  )
  return cfg


def unitree_go2w_pit_v4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v4 (11-27): Pit v3 + base pitch in the ledge zone, for a calmer climb.

  pit-v3 learned the wanted climb (front pair lifts together, then the rear
  pair; lift-off 0.00-0.02 s apart, thigh L/R p95 ~25 deg), but the base pitch
  p95 in the zone rose 35 -> 48 deg as it moved up the rows. Here, in the zone:
    - zone_pitch_excess -10: (|pitch| - 30 deg)^2 past 30 deg (48 deg: -1 / s);
    - zone_pitch_rate -0.05: w_y^2 (a 3 rad/s jerk: -0.45 / s).
  Entropy 0.005 (registry; v3 0.0075 let the std rise 0.48 -> 0.64 in 950
  iterations). Fine-tune from a pit-v3 checkpoint (same observations / actions).
  """
  cfg = unitree_go2w_pit_v3_env_cfg(play)
  r = cfg.rewards
  r["zone_pitch_excess"] = RewardTermCfg(
    func=narrowbar_mdp.zone_pitch_excess, weight=-10.0, params={"tol_deg": 30.0}
  )
  r["zone_pitch_rate"] = RewardTermCfg(func=narrowbar_mdp.zone_pitch_rate, weight=-0.05)
  return cfg


def unitree_go2w_pit_v5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v5 (11-27): v4 with a rise-height pitch tolerance, stronger.

  pit-v4 (pitch past a flat 30 deg, -10) held the zone pitch p95 at 37-40 deg
  while the curriculum was low (16000), then the high rows (60-70 cm, where a
  big pitch is needed) brought the rearing back on every row: 16400 p95 46-56
  deg, 47 deg on the 25 cm row. Here zone_pitch_excess_h: tol = 10 deg + 60
  deg / m * rise (25 cm: 25, 40 cm: 34, 70 cm: 52 deg), weight -20 (20 deg
  over: -2.4 / s). Pitch rate -0.05 and entropy 0.005 as v4.
  """
  cfg = unitree_go2w_pit_v4_env_cfg(play)
  r = cfg.rewards
  r["zone_pitch_excess"] = RewardTermCfg(
    func=narrowbar_mdp.zone_pitch_excess_h,
    weight=-20.0,
    params={"tol0_deg": 10.0, "tol_deg_per_m": 60.0},
  )
  return cfg


def unitree_go2w_pit_v6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v6 (11-27): v5 + the height gain paid by the base pitch.

  pit-v5's pitch penalty is paid only over the brief rearing peak (16800: zone
  mean excess 1 deg, episode sum -0.005), so the climb is unchanged: on the
  25 cm row the front wheels are thrown 18-27 cm above the tread, pitch 40 deg,
  vx 1.3 m/s. Here the height gain (the climb's main reward, earned exactly in
  that moment) is paid x pfloor + (1 - pfloor) exp(-(ex / 0.15)^2), ex = |pitch|
  past v5's rise-height tolerance, pfloor 0.3 (10 deg over: x0.48, 20 deg: x0.31).
  Pitch rate -0.1 (v5 -0.05). Fine-tune from pit-v5.
  """
  cfg = unitree_go2w_pit_v5_env_cfg(play)
  r = cfg.rewards
  g = r["ledge_height_gain"]
  assert g.func is narrowbar_mdp.sym_wheel_height_gain
  r["ledge_height_gain"] = replace(
    g,
    func=narrowbar_mdp.sym_pitch_wheel_height_gain,
    params={
      **g.params,
      "tol0_deg": 10.0,
      "tol_deg_per_m": 60.0,
      "pitch_std": 0.15,
      "pfloor": 0.3,
    },
  )
  r["zone_pitch_rate"].weight = -0.1
  return cfg


def unitree_go2w_pit_v7_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v7 (11-27): v6 + a penalty on wheels thrown above the step.

  pit-v6@17400 climbs 34-71 cm 100 %, but the zone pitch p95 is 51-64 deg: the
  front pair is thrown 0.25-0.37 m above what the tread needs for ~0.4 s per
  rise (33.5 cm row: front wheels at 0.89 m for a 0.42 m tread), the pitch
  peaks 53-65 deg there; the stance between front-up and rear-up is ~25 deg
  (the rise itself). The gain is paid before that (its pitch factor ~0.98).
  Here zone_wheel_overshoot -10: per wheel, height above the highest ledge_scan
  terrain from 0.10 m behind to 0.30 m ahead of it + radius + 8 cm, summed
  (linear; that throw: ~-2.4 per rise against a ~5.4 gain at 33.5 cm).
  """
  cfg = unitree_go2w_pit_v6_env_cfg(play)
  cfg.rewards["zone_wheel_overshoot"] = RewardTermCfg(
    func=narrowbar_mdp.zone_wheel_overshoot,
    weight=-10.0,
    params={"asset_cfg": _WHEELS, "back": 0.10, "ahead": 0.30, "slack": 0.08},
  )
  return cfg


def unitree_go2w_pit_v8_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v8 (11-27): v7 with the overshoot and pitch penalties 2.5x.

  pit-v7@17800 (curriculum still low) climbed 25-49 cm with zone pitch p95
  29-38 deg, the front wheels near the tread; by 18200, with the high rows
  trained, it climbs 24-69 cm 100 % but has gone back to throwing the front
  pair 0.28-0.31 m over the tread (pitch p95 42-57 deg): -10 is outweighed.
  Here zone_wheel_overshoot -25 and zone_pitch_excess_h -50: that throw now
  costs ~6.5 per rise against a ~5.8 gain at 36 cm, so the climb must change.
  """
  cfg = unitree_go2w_pit_v7_env_cfg(play)
  r = cfg.rewards
  r["zone_wheel_overshoot"].weight = -25.0
  r["zone_pitch_excess"].weight = -50.0
  return cfg


def unitree_go2w_pit_v9_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v9 (11-27): v8 on a lower pit, rises 25 + 2.5 r cm (25 ... 47.5 cm).

  The actor is blind to the rise height (only the climb bit), so one lift has
  to clear the tallest row it is trained on: v8b@18200 throws the front pair to
  ~0.70 m on the 26 cm row as on the 41 cm one (0.27 m over the tread there,
  pitch p95 43 deg). This checks how calm the climb gets when the curriculum
  stops at 47.5 cm.
  """
  cfg = unitree_go2w_pit_v8_env_cfg(play)
  gen = cfg.scene.terrain.terrain_generator
  col = gen.sub_terrains[PIT]
  assert isinstance(col, ledge_mdp.RowLedgeStairsTerrainCfg) and col.dh == 0.05
  gen.sub_terrains = {**gen.sub_terrains, PIT: replace(col, dh=0.025, jitter=0.01)}
  return cfg


def unitree_go2w_pit_v10_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v10 (11-27): v8 (rows 25 ... 70 cm) + a "high climb" bit, actor and critic.

  v9 (rows <= 47.5 cm) climbs calmly (pitch p95 29-32 deg) but the full-range
  runs throw the front pair for the tallest row on every row, since the actor
  only sees the climb bit. climb_high = climb bit AND rise > 47.5 cm (rows
  5-9), appended after climb_mode, so the low rows can keep v9's lift and the
  tall rows learn a bigger one. Deploy: climb_high = climb_mode while the
  operator holds "high climb" (rise above ~47 cm), else 0.
  Warm start from v9 (tools/warmstart_ckpt.py: the new columns start at zero).
  """
  cfg = unitree_go2w_pit_v8_env_cfg(play)
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    assert list(terms)[-1] == "climb_mode"
    terms["climb_high"] = ObservationTermCfg(func=narrowbar_mdp.climb_high_obs)
  return cfg


def unitree_go2w_pit_v11_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v11 (11-27): v10 with half of the pit resets on a random row.

  pit-v10@19200 climbs 27-63 cm 100 % but the low rows went back to the tall
  rows' throw (pitch p95 39-45 deg at 27-45 cm, v9: 27-36): the curriculum had
  most pit envs on rows 7-9, the low rows were hardly trained. Same rewards and
  bits as v10; curriculum terrain_levels_vel_mix (p_random 0.5 on the pit).
  """
  cfg = unitree_go2w_pit_v10_env_cfg(play)
  c = cfg.curriculum.get("terrain_levels")
  if c is not None:
    assert c.func is rough_mdp.terrain_levels_vel_on, c.func
    cfg.curriculum["terrain_levels"] = replace(
      c,
      func=narrowbar_mdp.terrain_levels_vel_mix,
      params={**c.params, "mix_terrains": (PIT,), "p_random": 0.5},
    )
  return cfg


def unitree_go2w_pit_v12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v12 (11-27): v11 with a tighter rise-height pitch tolerance.

  The zone pitch settles a few deg past the tolerance tol = 10 + 60 deg / m *
  rise (25 cm: 25, 40 cm: 34, 70 cm: 52 deg): pit-v9 drifts from p95 29-32
  deg (18600) to 30-41 (20249) on 25-47 cm, pit-v11a@19050 31-39 there and
  43-57 on 50-66 cm. Here tol = 0 + 65 deg / m * rise (25 cm: 16, 40 cm: 26,
  55 cm: 36, 70 cm: 45.5 deg) for both the pitch penalty and the pitch-gated
  height gain; v9@18600 shows ~30 deg is enough up to 47 cm.
  """
  cfg = unitree_go2w_pit_v11_env_cfg(play)
  r = cfg.rewards
  for name, func in (
    ("zone_pitch_excess", narrowbar_mdp.zone_pitch_excess_h),
    ("ledge_height_gain", narrowbar_mdp.sym_pitch_wheel_height_gain),
  ):
    t = r[name]
    assert t.func is func and t.params["tol0_deg"] == 10.0, (name, t.func, t.params)
    r[name] = replace(t, params={**t.params, "tol0_deg": 0.0, "tol_deg_per_m": 65.0})
  return cfg


def unitree_go2w_pit_v13_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v13 (11-27): v12 with the pitch tolerance 58 deg / m * rise (v12: 65).

  pit-v12@19600 climbs 25-70 cm 100 %, no falls, pitch p95 22-33 deg up to
  44 cm and 47-55 on 51-70 cm (tol 33-45.5 there). Here tol 25 cm: 14.5,
  40 cm: 23, 55 cm: 32, 70 cm: 40.6 deg. Registered with entropy 0.0025
  (v12: 0.005): the action std still creeps up (v12 0.40 -> 0.49, v11a 0.50,
  v8b 0.55) and the climb degrades with it.
  """
  cfg = unitree_go2w_pit_v12_env_cfg(play)
  r = cfg.rewards
  for name in ("zone_pitch_excess", "ledge_height_gain"):
    t = r[name]
    assert t.params["tol_deg_per_m"] == 65.0, (name, t.params)
    r[name] = replace(t, params={**t.params, "tol_deg_per_m": 58.0})
  return cfg


def unitree_go2w_pit_v14_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v14 (11-27): v12 with the climb_high threshold random per episode.

  Training only: climb_high = climb bit AND rise > U(0.40, 0.55) m, so the
  38-57 cm rows are climbed in both modes and a wrong guess near the threshold
  is trained. The play env (eval / export) keeps v12's fixed 47.5 cm.
  Registered with entropy 0.0025 (v12@20200 already worse than 19600 as the
  std grew 0.40 -> 0.51).
  """
  cfg = unitree_go2w_pit_v12_env_cfg(play)
  if not play:
    for group in ("actor", "critic"):
      t = cfg.observations[group].terms["climb_high"]
      assert t.func is narrowbar_mdp.climb_high_obs
      cfg.observations[group].terms["climb_high"] = replace(
        t, func=narrowbar_mdp.climb_high_rand_obs, params={"lo": 0.40, "hi": 0.55}
      )
  return cfg


def unitree_go2w_pit_v15_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v15 (11-27): v13 (tol 58 deg / m) + v14's random climb_high threshold.

  pit-v13@20800: 23-69 cm 100 %, no falls, pitch p95 20-28 deg up to 45 cm,
  35-52 deg on 50-69 cm. pit-v14@20400 (v12 + threshold U(0.40, 0.55)): the
  bit forced on climbs 30-70 cm 100 % (v12: 25 % falls at 36 cm), forced off
  55 cm 100 %. Training only, as v14; play keeps 47.5 cm. Entropy 0.0025.
  """
  cfg = unitree_go2w_pit_v13_env_cfg(play)
  if not play:
    for group in ("actor", "critic"):
      t = cfg.observations[group].terms["climb_high"]
      assert t.func is narrowbar_mdp.climb_high_obs
      cfg.observations[group].terms["climb_high"] = replace(
        t, func=narrowbar_mdp.climb_high_rand_obs, params={"lo": 0.40, "hi": 0.55}
      )
  return cfg


def unitree_go2w_pit_v16y_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v16y (11-27): v13 with the spawn yaw +-35 deg (v13: +-5). Control run.

  pit-v13@21599 driven into the pit at a fixed yaw (vx 0.5, 16 per row): 15 deg
  62-100 % top, 0-19 % falls (roll max ~75 deg); 30 deg 0-62 % top, 19-62 %
  falls, the low rows worst (the front pair meets the riser one wheel first).
  The goal is every rise up to 30 deg. Nothing else changed: does the yaw
  alone teach it (e.g. squaring up on its own)?
  """
  cfg = unitree_go2w_pit_v13_env_cfg(play)
  pose = cfg.events["reset_base"].params["pose_range"]
  assert tuple(pose["yaw"]) == (-math.radians(5.0), math.radians(5.0)), pose["yaw"]
  pose["yaw"] = (-math.radians(35.0), math.radians(35.0))
  return cfg


def unitree_go2w_pit_v16_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v16 (11-27): v16y + square up at the riser.

  Wanted (user): an angled approach is fine, the climb itself square on, the
  robot turning square by itself. The actor stays blind (it can only feel the
  first wheel meeting the riser); the climb, its symmetric leg actions and the
  posture terms stay as v13 (square on, they still fit). In the zone:
    - zone_square_up 1.0: exp(-(e / 0.2)^2), e = heading off the riser normal;
    - ledge_track_ang_vel (yaw rate 0 in the zone) dropped, so turning is free;
    - heading_drift: error min(to the spawn heading, to the riser normal), so
      having squared up is not pushed back on the treads / the top.
  Critic: + wall_heading_err (appended last; warm start with
  tools/warmstart_ckpt.py, the new column starts at zero).
  """
  cfg = unitree_go2w_pit_v16y_env_cfg(play)
  r = cfg.rewards
  assert r["ledge_track_ang_vel"].weight == 1.0
  r.pop("ledge_track_ang_vel")
  t = r["heading_drift"]
  assert t.func is rough_mdp.heading_drift_penalty, t.func
  r["heading_drift"] = replace(t, func=narrowbar_mdp.heading_drift_or_square)
  r["zone_square_up"] = RewardTermCfg(
    func=narrowbar_mdp.zone_square_up, weight=1.0, params={"std": 0.2}
  )
  terms = cfg.observations["critic"].terms
  assert list(terms)[-1] == "climb_high"
  terms["wall_heading_err"] = ObservationTermCfg(
    func=narrowbar_mdp.wall_heading_err_obs, params={"terrains": (PIT,)}
  )
  return cfg


def unitree_go2w_pit_v17a_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v17a (11-27): v16 with zone_square_up std 0.2 -> 0.5 rad, weight 1 -> 2.

  pit-v16@22950 at a fixed 30 deg yaw (E 16): 50-100 % top, 0-25 % falls (roll).
  Heading off the riser normal when the first wheel is up on rise 1: 20-28 deg on
  24-55 cm (it climbs rise 1 at an angle, squared by rise 2); on 58-69 cm it is
  stopped by the riser 2-3 s and squared by it (3-11 deg). exp(-(e / 0.2)^2) is
  ~0.002 at 28 deg: no gradient where it is needed. std 0.5: 0.38 at 28 deg,
  0.88 at 10 deg. Same observations as v16 (warm start from it).
  """
  cfg = unitree_go2w_pit_v16_env_cfg(play)
  t = cfg.rewards["zone_square_up"]
  assert t.weight == 1.0 and t.params == {"std": 0.2}, (t.weight, t.params)
  cfg.rewards["zone_square_up"] = replace(t, weight=2.0, params={"std": 0.5})
  return cfg


def unitree_go2w_pit_v17_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v17 (11-27): v17a + the climb paid only square on.

  ledge_height_gain -> sym_pitch_yaw_wheel_height_gain: each centimetre times
  0.3 + 0.7 exp(-(e / 0.25)^2), e = heading off the riser normal (1 square on,
  0.74 at 10 deg, 0.31 at 28 deg), on top of v13's pair and pitch factors. Each
  centimetre is paid once, so one climbed at an angle is lost.
  """
  cfg = unitree_go2w_pit_v17a_env_cfg(play)
  t = cfg.rewards["ledge_height_gain"]
  assert t.func is narrowbar_mdp.sym_pitch_wheel_height_gain, t.func
  cfg.rewards["ledge_height_gain"] = replace(
    t,
    func=narrowbar_mdp.sym_pitch_yaw_wheel_height_gain,
    params={**t.params, "yaw_std": 0.25, "yfloor": 0.3},
  )
  return cfg


def _yaw_mix(cfg: ManagerBasedRlEnvCfg) -> None:
  """reset_base -> narrowbar_mdp.reset_root_state_yaw_mix: half the episodes
  |yaw| ~ U(20, 35) deg, the other half v16's U(-35, 35)."""
  t = cfg.events["reset_base"]
  assert t.func.__name__ == "reset_root_state_uniform", t.func
  assert tuple(t.params["pose_range"]["yaw"]) == (-math.radians(35.0), math.radians(35.0))
  cfg.events["reset_base"] = replace(
    t,
    func=narrowbar_mdp.reset_root_state_yaw_mix,
    params={
      **t.params,
      "p_wide": 0.5,
      "wide_yaw": (math.radians(20.0), math.radians(35.0)),
    },
  )


def unitree_go2w_pit_v18a_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v18a (11-27): v17a + half the episodes spawned at |yaw| 20-35 deg.

  pit-v17a@23700 / pit-v17@23700 at a fixed 30 deg (E 16): top 91 / 86 %, falls
  6 / 10 % (v16@22950: 78 / 11), but rise 1 is still climbed at an angle on
  24-55 cm (heading off the riser normal 17-27 / 13-25 deg when the first wheel
  is up). With U(-35, 35) only ~30 % of the episodes start at >= 25 deg.
  """
  cfg = unitree_go2w_pit_v17a_env_cfg(play)
  _yaw_mix(cfg)
  return cfg


def unitree_go2w_pit_v18_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v18 (11-27): v17 + v18a's yaw mix + the heading factor floor 0.3 -> 0:
  a centimetre climbed at 28 deg off square earns ~2 % of it (10 deg: 63 %)."""
  cfg = unitree_go2w_pit_v17_env_cfg(play)
  _yaw_mix(cfg)
  t = cfg.rewards["ledge_height_gain"]
  assert t.params["yfloor"] == 0.3, t.params
  cfg.rewards["ledge_height_gain"] = replace(t, params={**t.params, "yfloor": 0.0})
  return cfg


def unitree_go2w_pit_v19_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v19 (11-27): v18 with the heading factor yaw_std 0.25 -> 0.15 rad.

  pit-v18@24050 at a fixed 30 deg (E 16): top 96 %, falls 3 % (v18a 88 / 10: the
  heading factor is what helps). 56-69 cm are squared to 1-4 deg before rise 1,
  but 24-49 cm still climb it 17-27 deg off square (49 cm: 19 % falls). Factor
  exp(-(e / 0.15)^2): 10 deg 0.26, 17 deg 0.02 (0.25: 0.62, 0.24).
  """
  cfg = unitree_go2w_pit_v18_env_cfg(play)
  t = cfg.rewards["ledge_height_gain"]
  assert t.params["yaw_std"] == 0.25 and t.params["yfloor"] == 0.0, t.params
  cfg.rewards["ledge_height_gain"] = replace(t, params={**t.params, "yaw_std": 0.15})
  return cfg


def unitree_go2w_pit_v20_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v20 (11-27): v19 + the zone velocity target slowed while off square.

  pit-v19@24450 (E 48): square on 0 falls up to 64 cm; 30 deg top 95 %, falls
  3.6 %, but 25-51 cm still climb rise 1 13-22 deg off square (the front pair is
  lifted on the zone bit, before the riser is felt) and 39-51 cm fall 4-10 %
  (roll). ledge_track_lin_vel (2.0, std 0.5) pays charging the riser at vx; here
  its target is cmd * exp(-(e / 0.35)^2) (narrowbar_mdp.ledge_track_lin_vel_square).
  """
  cfg = unitree_go2w_pit_v19_env_cfg(play)
  t = cfg.rewards["ledge_track_lin_vel"]
  assert t.func is ledge_mdp.ledge_track_lin_vel and t.weight == 2.0, t
  cfg.rewards["ledge_track_lin_vel"] = replace(
    t, func=narrowbar_mdp.ledge_track_lin_vel_square, params={**t.params, "sq_std": 0.35}
  )
  return cfg


def unitree_go2w_pit_v21_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v21 (11-27): v19 with the heading factor yaw_std 0.15 -> 0.10 rad.

  E 48, vx 0.5: pit-v19@24900 square on 0 / 432 falls up to 67 cm, 70 cm 96 %;
  30 deg top 97 %, falls 2 % (10 / 432 up to 67 cm), rise 1 climbed 14-17 deg
  off square on 24-36 cm, 4-8 deg on 46-54 cm (v18@24450: 21-23 / 8-16), so
  narrowing 0.25 -> 0.15 helped. (v20, the zone velocity target slowed off
  square, lost the 70 cm row: 25 % top square on.) Factor exp(-(e / 0.10)^2):
  5 deg 0.47, 10 deg 0.05.
  """
  cfg = unitree_go2w_pit_v19_env_cfg(play)
  t = cfg.rewards["ledge_height_gain"]
  assert t.params["yaw_std"] == 0.15 and t.params["yfloor"] == 0.0, t.params
  cfg.rewards["ledge_height_gain"] = replace(t, params={**t.params, "yaw_std": 0.10})
  return cfg


def unitree_go2w_pit_v22_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v22 (11-27): v21 with the pit's forward command U(0.3, 0.8) -> U(0.2, 0.8).

  E 48, 30 deg off square, pit-v21@25300: vx 0.5 top 96 % / falls 2 %, vx 0.8
  97 / 2, vx 0.3 (T 25 s) 79 / 16. Slow, the front legs are already up when
  the wheels reach the riser (touch -> first wheel up 0.12-0.28 s vs 0.32-0.56
  s at 0.5), so the riser never squares the base: rise 1 climbed 16-21 deg off
  square on 25-60 cm (vx 0.5: 3-18). Square on, vx 0.3 is fine (96 %). Only a
  fifth of the pit commands were below 0.4; now a third, down to 0.2.
  """
  cfg = unitree_go2w_pit_v21_env_cfg(play)
  cmd = cfg.commands["twist"]
  assert cmd.straight_lin_vel_x == (0.3, 0.8), cmd.straight_lin_vel_x
  cfg.commands["twist"] = replace(cmd, straight_lin_vel_x=(0.2, 0.8))
  return cfg


def unitree_go2w_pit_v22b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v22b (11-27): v19 (yaw_std 0.15) with v22's pit forward command U(0.2, 0.8).

  E 48, 30 deg off square, vx 0.3, T 25 s: pit-v19@25649 top 92 % / falls 7 %
  (rise 1 climbed 9-12 deg off square on 46-63 cm), pit-v21@25550 (yaw_std
  0.10) 88 / 10.5 (13-16 deg): the narrower factor did not help slow
  approaches, so v22's command change is also tried on v19.
  """
  cfg = unitree_go2w_pit_v19_env_cfg(play)
  cmd = cfg.commands["twist"]
  assert cmd.straight_lin_vel_x == (0.3, 0.8), cmd.straight_lin_vel_x
  cfg.commands["twist"] = replace(cmd, straight_lin_vel_x=(0.2, 0.8))
  return cfg


def _far_zone(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """The actor's climb bits (climb_mode, climb_high) and the action's left/right
  projection turn on U(0.40, 0.95) m before a riser (0.40 m in a quarter of the
  episodes) instead of 0.40 m; the rewards keep the 0.40 m ledge zone. A second
  scan, zone_scan (ledge_scan 2 m long), finds the riser that far ahead."""
  from mjlab.managers.event_manager import EventTermCfg

  (ls,) = [s for s in cfg.scene.sensors if s.name == "ledge_scan"]
  assert tuple(ls.pattern.size) == (1.0, 0.2) and ls.pattern.resolution == 0.05, ls.pattern
  cfg.scene.sensors = cfg.scene.sensors + (
    replace(ls, name="zone_scan", pattern=replace(ls.pattern, size=(2.0, 0.2))),
  )
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    t = terms["climb_mode"]
    assert t.func is ledge_mdp.ledge_zone_obs and not t.params, (t.func, t.params)
    terms["climb_mode"] = replace(t, func=narrowbar_mdp.ledge_zone_far_obs)
    t = terms["climb_high"]
    assert t.func is narrowbar_mdp.climb_high_obs and not t.params, (t.func, t.params)
    terms["climb_high"] = replace(t, func=narrowbar_mdp.climb_high_far_obs)
  old = cfg.actions["joint_pos"]
  assert type(old) is narrowbar_mdp.ZoneSymJointPositionActionCfg, type(old)
  cfg.actions["joint_pos"] = narrowbar_mdp.FarZoneSymJointPositionActionCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)}
  )
  assert "zone_front" not in cfg.events
  cfg.events["zone_front"] = EventTermCfg(
    func=narrowbar_mdp.sample_zone_front,
    mode="reset",
    params={"lo": 0.40, "hi": 0.95, "p_base": 0.25},
  )
  return cfg


def unitree_go2w_pit_v23_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v23 (11-27): v22 (yaw_std 0.10, vx U(0.2, 0.8)) + the climb bit on a
  random U(0.40, 0.95) m before the riser (_far_zone).

  pit-v19@24900, E 16, 30 deg off square: bit on at 0.40 m 97 % top / 1.8 %
  falls, at 0.80 m 66 / 25 (square on: 99 / 0.6 and 98 / 0). The operator's
  press is not at 0.40 m; an early bit, like a slow approach, lifts the front
  legs before the riser can square the base. Trained with the bit's lead
  random, the lift has to come from the riser contact, not from the bit's age.
  """
  return _far_zone(unitree_go2w_pit_v22_env_cfg(play))


def unitree_go2w_pit_v23b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pit v23b (11-27): v22b (v19, yaw_std 0.15, vx U(0.2, 0.8)) + _far_zone."""
  return _far_zone(unitree_go2w_pit_v22b_env_cfg(play))


##
# Bar (11-27 evening): the pit recipe on the bar ring, up and over, <= 45 deg
##


def _swap_terrain_params(params: dict, old: tuple, new: tuple) -> None:
  for k, v in params.items():
    if isinstance(v, (tuple, list)) and tuple(v) == old:
      params[k] = new


def _to_bar(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """A pit-v21-lineage cfg moved onto the bar ring (column "bar", rows 25 + 5 r
  cm +- 2, bar 0.35-0.45 m deep, inner face 2 m from the tile centre).

    - every (PIT,) terrain parameter -> (BAR,);
    - the rise height read as rise_h (bar: h0 + dh * row) in the pitch penalty,
      the height gain and climb_high; the heading off square as heading_err_x
      (heading off +x) in the height gain, square-up, heading drift and the
      critic's wall_heading_err (same observation size: warm start as is);
    - reset_base -> reset_root_state_aim: yaw U(-45, 45) deg, half the episodes
      |yaw| U(25, 45); on the bar the base is put 0.8-1.2 m before the +x face
      and shifted in y so its heading line meets the face near the middle.
  """
  cfg.scene.terrain.terrain_generator = _terrains(cfg.scene.terrain.terrain_generator, BAR)
  old, new = (PIT,), (BAR,)
  for group in ("actor", "critic"):
    for t in cfg.observations[group].terms.values():
      _swap_terrain_params(t.params, old, new)
  for mgr in (cfg.rewards, cfg.terminations, cfg.curriculum):
    for t in mgr.values():
      _swap_terrain_params(t.params, old, new)
  cmd = cfg.commands["twist"]
  assert tuple(cmd.straight_terrains) == old, cmd.straight_terrains
  cfg.commands["twist"] = replace(cmd, straight_terrains=new)

  r = cfg.rewards
  swaps = {
    "zone_pitch_excess": (narrowbar_mdp.zone_pitch_excess_h, narrowbar_mdp.zone_pitch_excess_hx),
    "ledge_height_gain": (
      narrowbar_mdp.sym_pitch_yaw_wheel_height_gain,
      narrowbar_mdp.bar_sym_pitch_yaw_wheel_height_gain,
    ),
    "zone_square_up": (narrowbar_mdp.zone_square_up, narrowbar_mdp.zone_square_up_x),
    "heading_drift": (narrowbar_mdp.heading_drift_or_square, narrowbar_mdp.heading_drift_or_square_x),
  }
  for name, (f_old, f_new) in swaps.items():
    assert r[name].func is f_old, (name, r[name].func)
    r[name] = replace(r[name], func=f_new)
  for group in ("actor", "critic"):
    t = cfg.observations[group].terms["climb_high"]
    assert t.func is narrowbar_mdp.climb_high_obs and not t.params, (t.func, t.params)
    cfg.observations[group].terms["climb_high"] = replace(t, func=narrowbar_mdp.climb_high_h_obs)
  t = cfg.observations["critic"].terms["wall_heading_err"]
  assert t.func is narrowbar_mdp.wall_heading_err_obs and t.params == {"terrains": new}, t.params
  cfg.observations["critic"].terms["wall_heading_err"] = replace(t, func=narrowbar_mdp.heading_err_x_obs)

  t = cfg.events["reset_base"]
  assert t.func is narrowbar_mdp.reset_root_state_yaw_mix, t.func
  pr = {k: v for k, v in t.params["pose_range"].items() if k != "yaw"}
  cfg.events["reset_base"] = replace(
    t,
    func=narrowbar_mdp.reset_root_state_aim,
    params={
      "pose_range": pr,
      "velocity_range": t.params.get("velocity_range", {}),
      "max_yaw": math.radians(45.0),
      "p_wide": 0.5,
      "wide_yaw": (math.radians(25.0), math.radians(45.0)),
      "aim_terrains": new,
      "face_x": 2.0,
      "x0": (0.8, 1.2),
      "y_jitter": 0.2,
    },
  )
  return cfg


def unitree_go2w_bar_v1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v1 (11-27): pit-v22 (v21: yaw_std 0.10; vx U(0.2, 0.8)) on the bar ring.

  User: a narrow platform (~40 cm, the earlier bar), climbed up and over, the
  approach up to 45 deg off square, squaring up by itself. Nothing is added for
  the way down: the zone (and the bit) covers 0.40 m before the near face to
  0.45 m past the far face, its pitch tolerance (58 deg / m * h) caps a nose
  dive, the tilt (80 deg) and belly-rest terminations stay. Warm start from a
  pit-v21 / v22 checkpoint (same observations).
  """
  return _to_bar(unitree_go2w_pit_v22_env_cfg(play))


def unitree_go2w_bar_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v2 (11-27): v1 + climbing askew costs: the height gain is paid times
  fp * fy - 0.5 * clip((|e| - 12 deg) / 15 deg, 0, 1) (bar_signed_yaw_wheel_
  height_gain), i.e. a wheel lifted onto the bar with the heading >= 27 deg off
  square costs half what a square one earns. v1@26750 at 45 deg: on 25-45 cm it
  climbs as soon as a wheel touches, still 26-36 deg off, falls 25-75 % (all on
  the way up); the actor cannot see the angle, it has to push the face first.
  Same observations as v1."""
  cfg = unitree_go2w_bar_v1_env_cfg(play)
  t = cfg.rewards["ledge_height_gain"]
  assert t.func is narrowbar_mdp.bar_sym_pitch_yaw_wheel_height_gain, t.func
  assert t.params["yaw_std"] == 0.10 and t.params["yfloor"] == 0.0, t.params
  cfg.rewards["ledge_height_gain"] = replace(
    t,
    func=narrowbar_mdp.bar_signed_yaw_wheel_height_gain,
    params={**t.params, "yneg": 0.5, "e0_deg": 12.0, "e1_deg": 27.0},
  )
  return cfg


def _zone_smooth(cfg: ManagerBasedRlEnvCfg, acc_w: float, rate_w: float) -> ManagerBasedRlEnvCfg:
  legs = SceneEntityCfg(
    "robot", joint_names=tuple(f"{l}_{k}_joint" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf"))
  )
  cfg.rewards["zone_joint_acc"] = RewardTermCfg(
    func=narrowbar_mdp.zone_joint_acc_l2, weight=acc_w, params={"asset_cfg": legs}
  )
  cfg.rewards["zone_action_rate"] = RewardTermCfg(func=narrowbar_mdp.zone_action_rate_l2, weight=rate_w)
  return cfg


def unitree_go2w_bar_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3 (11-30): v1 + smoothness inside the zone. User on the v1-distilled
  student in sim2sim: "the leg lift is too violent, not elegant". v1, the student
  and pit v19 alike, in the zone: thigh / calf speed p95 9-10 / 15 rad/s, the
  raw action jumps 2.1-2.9 per step (max over 16, p95); the only smoothness term
  was action_rate -0.01 everywhere. Adds in the zone: leg joint acceleration
  -2.5e-7 (sum of squares, the 12 leg joints) and action rate -0.05 (on top of
  the global -0.01). Same observations as v1 (warm start from v1@27650)."""
  return _zone_smooth(unitree_go2w_bar_v1_env_cfg(play), -2.5e-7, -0.05)


def unitree_go2w_bar_v3b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3b (11-30): v3 with 4x the joint acceleration (-1e-6) and 2x the zone
  action rate (-0.1): the stronger end of the bracket."""
  return _zone_smooth(unitree_go2w_bar_v1_env_cfg(play), -1e-6, -0.1)


def unitree_go2w_bar_v3c_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3c (11-30): v3b's zone smoothness (acc -1e-6, action rate -0.1) + a
  zone timeout: the climb bit on for > 8 s in a row ends the episode (training
  only). v3b@28000 parked in front of every >= 50 cm bar (over 0 %, never
  touched the face) and climbed the rest; v3 (the weaker -2.5e-7 / -0.05) still
  climbs all rows."""
  cfg = unitree_go2w_bar_v3b_env_cfg(play)
  if not play:
    cfg.terminations["zone_timeout"] = TerminationTermCfg(
      func=narrowbar_mdp.ledge_zone_timeout, params={"max_time": 8.0}
    )
  return cfg


def unitree_go2w_bar_v3d_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3d (11-30): v3's zone smoothness (acc -2.5e-7, action rate -0.05) +
  v3c's zone timeout (8 s). v3 too parked in front of every >= 50 cm bar by
  28250 (climbed all rows at 28000). Warm start from v3@28000."""
  cfg = unitree_go2w_bar_v3_env_cfg(play)
  if not play:
    cfg.terminations["zone_timeout"] = TerminationTermCfg(
      func=narrowbar_mdp.ledge_zone_timeout, params={"max_time": 8.0}
    )
  return cfg


def _zone_timeout_penalty(cfg: ManagerBasedRlEnvCfg, play: bool, penalty: float) -> ManagerBasedRlEnvCfg:
  if not play:
    assert "zone_timeout" in cfg.terminations
    cfg.rewards["zone_timeout_penalty"] = RewardTermCfg(
      func=narrowbar_mdp.termination_hit,
      weight=-penalty / (cfg.decimation * cfg.sim.mujoco.timestep),  # reward = value * weight * dt
      params={"term": "zone_timeout"},
    )
  return cfg


def unitree_go2w_bar_v3e_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3e (11-30): v3d + a one-off -20 when the zone timeout fires (an episode
  returns ~65). v3d@28250 still parked in front of every >= 50 cm bar: parked in
  the zone it keeps square-up / hip / pair-sync pay, so ending the episode at 8 s
  cost little. Warm start from v3@28000."""
  return _zone_timeout_penalty(unitree_go2w_bar_v3d_env_cfg(play), play, 20.0)


def _engage_timeout(cfg: ManagerBasedRlEnvCfg, play: bool, max_time: float, penalty: float) -> ManagerBasedRlEnvCfg:
  if not play:
    cfg.terminations["zone_timeout"] = TerminationTermCfg(
      func=narrowbar_mdp.ledge_engage_timeout, params={"max_time": max_time, "off_reset": 1.5}
    )
  return _zone_timeout_penalty(cfg, play, penalty)


def unitree_go2w_bar_v3f_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3f (11-30): v3's zone smoothness (acc -2.5e-7, action rate -0.05) +
  an approach timeout (ledge_engage_timeout: 10 s from the bit first on, cleared
  only by 1.5 s off) that ends the episode with a one-off -20 (training only).
  v3 / v3b parked in front of >= 50 cm bars, v3c (bit on 8 s in a row) dithered
  at the zone's edge to dodge the clock. Warm start from v3@28000."""
  return _engage_timeout(unitree_go2w_bar_v3_env_cfg(play), play, 10.0, 20.0)


def unitree_go2w_bar_v3g_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3g (11-30): v3f with v3b's 4x / 2x smoothness (acc -1e-6, action rate -0.1)."""
  return _engage_timeout(unitree_go2w_bar_v3b_env_cfg(play), play, 10.0, 20.0)


_BUDGET_GATED = ("bar_hip_pose", "bar_hip_sym", "bar_thigh_sync", "bar_calf_sync", "zone_square_up")


def _budget_gate(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
  if not play:
    assert cfg.terminations["zone_timeout"].func is narrowbar_mdp.ledge_engage_timeout
    for k in _BUDGET_GATED:
      t = cfg.rewards[k]
      cfg.rewards[k] = replace(
        t, func=narrowbar_mdp.engage_budget_gated, params={**t.params, "inner": t.func, "t0": 2.0, "dist": 1.5}
      )
  return cfg


def unitree_go2w_bar_v3i_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3i (11-30): v3g (zone smoothness acc -1e-6, action rate -0.1, approach
  timeout 10 s / -20) + the zone posture pay (hip pose / sym, thigh / calf sync,
  square-up) only within the approach budget 2 + 1.5 / vx s
  (engage_budget_gated). v1 per pass at vx 0.5 (terms x dt): posture ~30 of
  ~40; smoothness at v3g weights only ~-1.7. v3g@28200 still parked at >= 50 cm.
  Warm start from v3@28000."""
  return _budget_gate(unitree_go2w_bar_v3g_env_cfg(play), play)


def unitree_go2w_bar_v3h_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Bar v3h (11-30): v3f (zone smoothness acc -2.5e-7, action rate -0.05,
  approach timeout 10 s / -20) + v3i's posture-pay budget. v3f@28300 parked
  again at 50-65 cm (25-38 % over). Warm start from v3@28000."""
  return _budget_gate(unitree_go2w_bar_v3f_env_cfg(play), play)
