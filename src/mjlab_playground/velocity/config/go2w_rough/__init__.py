from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_playground.velocity.config.go2w.rl_cfg import unitree_go2w_ppo_runner_cfg

from .env_cfgs import (
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_thigh_env_cfg,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg,
  unitree_go2w_rough_straight_h6_env_cfg,
  unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg,
  unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg,
  unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_env_cfg,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_env_cfg,
  unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_env_cfg,
  unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_env_cfg,
)


def _rl_cfg(name: str):
  cfg = unitree_go2w_ppo_runner_cfg()
  cfg.experiment_name = name
  cfg.wandb_project = name
  return cfg


def _gru_rl_cfg(name: str):
  """Actor: obs -> GRU(128) -> h; MLP(512-256-128) on [obs, h] (see SkipRNNModel).
  The critic stays an MLP. Truncated BPTT over each 24-step rollout."""
  cfg = _rl_cfg(name)
  cfg.actor = replace(
    cfg.actor,
    class_name="mjlab_playground.rl.skip_rnn:SkipRNNModel",
    rnn_type="gru",
    rnn_hidden_dim=128,
    rnn_num_layers=1,
  )
  return cfg


for task_id, make_cfg, experiment, make_rl in (
  (
    "Playground-Velocity-Rough-Straight-H6-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_env_cfg,
    "playground_go2w_rough_straight_h6_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_lownoise_ht0003_env_cfg,
    "playground_go2w_rough_straight_h6_lownoise_ht0003_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_env_cfg,
    "playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone-HullWheel-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_env_cfg,
    "playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone_hullwheel_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone0-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_env_cfg,
    "playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-Straight-H6-LowNoise-Ht0003-HipZone0-HullWheel-Unitree-Go2W",
    unitree_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_env_cfg,
    "playground_go2w_rough_straight_h6_lownoise_ht0003_hipzone0_hullwheel_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise-Lift-ToeR-HipZone0-Straight",
    unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_env_cfg,
    "playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise-Lift-ToeR-HipZone0-Straight-Long-Cyl-Trig",
    unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_env_cfg,
    "playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise-Lift-ToeR-HipZone0-Straight-Long-Cyl-Trig-Thigh",
    unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_thigh_env_cfg,
    "playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_lift_toer_hipzone0_straight_long_cyl_trig_velocity",
    _rl_cfg,
  ),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=make_cfg(),
    play_env_cfg=make_cfg(play=True),
    rl_cfg=make_rl(experiment),
    runner_cls=VelocityOnPolicyRunner,
  )
