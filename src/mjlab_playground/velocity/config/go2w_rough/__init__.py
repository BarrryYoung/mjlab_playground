from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_playground.velocity.config.go2w.rl_cfg import unitree_go2w_ppo_runner_cfg

from .env_cfgs import (
  unitree_go2w_flat_hipstep_h6_env_cfg,
  unitree_go2w_flat_hipstep_h6_sim2real_env_cfg,
  unitree_go2w_flat_hipstep_h6_sim2real_rt40_env_cfg,
  unitree_go2w_flat_hipstep_h6_sim2real_l2_env_cfg,
  unitree_go2w_flat_hipstep_h6_sim2real_l2_level_env_cfg,
  unitree_go2w_flat_hipstep_h6_sim2real_l2_level_aligned_env_cfg,
  unitree_go2w_flat_hipstep_h6_v7_curr_env_cfg,
  unitree_go2w_flat_hipstep_h6_stage1_curr_env_cfg,
  unitree_go2w_rough_hipstep_h6_v7_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8a_curr_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8b_curr_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8a_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8b_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8c_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8d_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8e_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8f_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8g_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8h_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8i_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8j_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8k_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8m_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v8n_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v9_s1_env_cfg,
  unitree_go2w_flat_hipstep_h6_v9a_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v9b_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v9c_s2_env_cfg,
  unitree_go2w_flat_hipstep_h6_v9d_s2_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8b_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8c_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8d_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8e_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8f_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8g_env_cfg,
  unitree_go2w_rough_hipstep_h6_v8h_env_cfg,
  unitree_go2w_flat_hipstep_h6_wheeldisp_env_cfg,
  unitree_go2w_flat_hipstep_v1_env_cfg,
  unitree_go2w_flat_hipstep_v2_env_cfg,
  unitree_go2w_flat_hipstep_v3_env_cfg,
  unitree_go2w_flat_hipstep_v3_toerand_env_cfg,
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


def _sym_rl_cfg(name: str):
  """Actor MLP + native rsl_rl mirror symmetry loss (exact on local-frame actor obs)."""
  from dataclasses import asdict

  from .symmetry import RslRlPpoSymmetryAlgorithmCfg

  cfg = _rl_cfg(name)
  alg_kwargs = asdict(cfg.algorithm)
  cfg.algorithm = RslRlPpoSymmetryAlgorithmCfg(
    **alg_kwargs,
    symmetry_cfg={
      "use_data_augmentation": False,
      "use_mirror_loss": True,
      "mirror_loss_coeff": 1.0,
      "data_augmentation_func": "mjlab_playground.velocity.config.go2w_rough.symmetry:mirror_go2w_h6",
    },
  )
  return cfg


def _sym_soft_rl_cfg(name: str):
  """Actor MLP + gentle mirror symmetry loss (coeff=0.05): aligns left/right kinematics
  and vy/wz symmetry without overpowering straight-line diagonal symmetry-breaking."""
  from dataclasses import asdict

  from .symmetry import RslRlPpoSymmetryAlgorithmCfg

  cfg = _rl_cfg(name)
  alg_kwargs = asdict(cfg.algorithm)
  cfg.algorithm = RslRlPpoSymmetryAlgorithmCfg(
    **alg_kwargs,
    symmetry_cfg={
      "use_data_augmentation": False,
      "use_mirror_loss": True,
      "mirror_loss_coeff": 0.05,
      "data_augmentation_func": "mjlab_playground.velocity.config.go2w_rough.symmetry:mirror_go2w_h6",
    },
  )
  return cfg


def _sym_soft_anchor_rl_cfg(name: str):
  """SoftSym (0.05) + height-scan-gated online Flat Teacher Anchor PPO."""
  from dataclasses import asdict

  from mjlab_playground.rl.teacher_anchor_ppo import RslRlPpoTeacherAnchorAlgorithmCfg

  cfg = _rl_cfg(name)
  alg_kwargs = asdict(cfg.algorithm)
  alg_kwargs.pop("class_name", None)
  cfg.algorithm = RslRlPpoTeacherAnchorAlgorithmCfg(
    **alg_kwargs,
    symmetry_cfg={
      "use_data_augmentation": False,
      "use_mirror_loss": True,
      "mirror_loss_coeff": 0.05,
      "data_augmentation_func": "mjlab_playground.velocity.config.go2w_rough.symmetry:mirror_go2w_h6",
    },
  )
  return cfg


def _sym_aug_rl_cfg(name: str):
  """Actor MLP + native rsl_rl mirror DATA AUGMENTATION (no mirror_loss penalty at
  symmetric straight-line states, so diagonal symmetry-breaking is preserved while
  both diagonals get identical mirrored training experience)."""
  from dataclasses import asdict

  from .symmetry import RslRlPpoSymmetryAlgorithmCfg

  cfg = _rl_cfg(name)
  alg_kwargs = asdict(cfg.algorithm)
  cfg.algorithm = RslRlPpoSymmetryAlgorithmCfg(
    **alg_kwargs,
    symmetry_cfg={
      "use_data_augmentation": True,
      "use_mirror_loss": False,
      "mirror_loss_coeff": 0.0,
      "data_augmentation_func": "mjlab_playground.velocity.config.go2w_rough.symmetry:mirror_go2w_h6",
    },
  )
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
  (
    "Playground-Velocity-Flat-HipStep-V1-Unitree-Go2W",
    unitree_go2w_flat_hipstep_v1_env_cfg,
    "playground_go2w_flat_hipstep_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-V2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_v2_env_cfg,
    "playground_go2w_flat_hipstep_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-V3-Unitree-Go2W",
    unitree_go2w_flat_hipstep_v3_env_cfg,
    "playground_go2w_flat_hipstep_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-V3-ToeRand-Unitree-Go2W",
    unitree_go2w_flat_hipstep_v3_toerand_env_cfg,
    "playground_go2w_flat_hipstep_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-Sym-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-Sym-Sim2Real-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-Sim2Real-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SoftSym-Sim2Real-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SoftSym-RT40-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_rt40_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SoftSym-L2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_l2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SoftSym-L2-Level-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_l2_level_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SoftSym-L2-Level-Aligned-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_l2_level_aligned_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V7-Curr-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v7_curr_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-Stage1-Curr-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_stage1_curr_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V7-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v7_env_cfg,
    "playground_go2w_rough_hipstep_h6_v7_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8a-Curr-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8a_curr_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8b-Curr-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8b_curr_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8a-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8a_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8b-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8b_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8c-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8c_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8d-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8d_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8e-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8e_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8f-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8f_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8g-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8g_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8h-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8h_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8i-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8i_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8j-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8j_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8k-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8k_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8m-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8m_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V8n-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v8n_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V9-S1-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v9_s1_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V9a-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v9a_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V9b-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v9b_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V9c-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v9c_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-V9d-S2-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_v9d_s2_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8b-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8b_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8c-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8c_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8d-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8d_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8e-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8e_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8f-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8f_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8g-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8g_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8h-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8h_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V7-Anchor-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v7_env_cfg,
    "playground_go2w_rough_hipstep_h6_v7_velocity",
    _sym_soft_anchor_rl_cfg,
  ),
  (
    "Playground-Velocity-Rough-HipStep-H6-V8f-Anchor-Unitree-Go2W",
    unitree_go2w_rough_hipstep_h6_v8f_env_cfg,
    "playground_go2w_rough_hipstep_h6_v8_velocity",
    _sym_soft_anchor_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-WheelDisp-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_wheeldisp_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_soft_rl_cfg,
  ),
  (
    "Playground-Velocity-Flat-HipStep-H6-SymAug-Sim2Real-Unitree-Go2W",
    unitree_go2w_flat_hipstep_h6_sim2real_env_cfg,
    "playground_go2w_flat_hipstep_h6_velocity",
    _sym_aug_rl_cfg,
  ),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=make_cfg(),
    play_env_cfg=make_cfg(play=True),
    rl_cfg=make_rl(experiment),
    runner_cls=VelocityOnPolicyRunner,
  )
