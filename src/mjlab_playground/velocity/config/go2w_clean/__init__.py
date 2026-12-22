"""Clean two-stage Go2W task registration."""

from dataclasses import asdict

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_playground.rl.teacher_anchor_ppo import RslRlPpoTeacherAnchorAlgorithmCfg
from mjlab_playground.velocity.config.go2w.rl_cfg import unitree_go2w_ppo_runner_cfg
from mjlab_playground.velocity.config.go2w_rough.symmetry import RslRlPpoSymmetryAlgorithmCfg

from .env_cfgs import unitree_go2w_flat_clean_env_cfg, unitree_go2w_rough_clean_env_cfg

_SYM_CFG = {
  "use_data_augmentation": False,
  "use_mirror_loss": True,
  "mirror_loss_coeff": 0.05,
  "data_augmentation_func": "mjlab_playground.velocity.config.go2w_rough.symmetry:mirror_go2w_h6",
}


def _clean_flat_rl_cfg():
  cfg = unitree_go2w_ppo_runner_cfg()
  cfg.experiment_name = "playground_go2w_flat_clean_velocity"
  cfg.wandb_project = cfg.experiment_name
  cfg.algorithm = RslRlPpoSymmetryAlgorithmCfg(**asdict(cfg.algorithm), symmetry_cfg=_SYM_CFG)
  return cfg


def _clean_rough_anchor_rl_cfg():
  cfg = unitree_go2w_ppo_runner_cfg()
  cfg.experiment_name = "playground_go2w_rough_clean_velocity"
  cfg.wandb_project = cfg.experiment_name
  alg_kwargs = asdict(cfg.algorithm)
  alg_kwargs.pop("class_name", None)
  alg_kwargs["entropy_coef"] = 0.004
  cfg.algorithm = RslRlPpoTeacherAnchorAlgorithmCfg(
    **alg_kwargs,
    symmetry_cfg=_SYM_CFG,
    anchor_coeff=0.24,
    flat_std=0.006,
    anchor_loss_type="kl_mean",
    min_std=0.15,
    max_std=1.0,
  )
  return cfg


register_mjlab_task(
  task_id="Playground-Velocity-Flat-Clean-Unitree-Go2W",
  env_cfg=unitree_go2w_flat_clean_env_cfg(),
  play_env_cfg=unitree_go2w_flat_clean_env_cfg(play=True),
  rl_cfg=_clean_flat_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Playground-Velocity-Rough-Clean-Anchor-Unitree-Go2W",
  env_cfg=unitree_go2w_rough_clean_env_cfg(),
  play_env_cfg=unitree_go2w_rough_clean_env_cfg(play=True),
  rl_cfg=_clean_rough_anchor_rl_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
