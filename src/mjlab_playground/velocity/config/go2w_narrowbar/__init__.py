from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_playground.velocity.config.go2w.rl_cfg import unitree_go2w_ppo_runner_cfg

from .env_cfgs import (
  unitree_go2w_pit_v13_env_cfg,
  unitree_go2w_pit_v19_env_cfg,
  unitree_go2w_bar_v1_env_cfg,
)


def _rl_cfg(name: str):
  cfg = unitree_go2w_ppo_runner_cfg()
  cfg.experiment_name = name
  cfg.wandb_project = name
  return cfg


def _rl_cfg_lowent(name: str, entropy_coef: float):
  """v1's PPO with a smaller entropy bonus: pit-v1's action std rose 0.48 -> 0.80
  in 600 iterations (v4: 1.08, with the flat tracking down 0.93 -> 0.79)."""
  cfg = _rl_cfg(name)
  cfg.algorithm.entropy_coef = entropy_coef
  return cfg


register_mjlab_task(
  task_id="Playground-Velocity-Pit-V13-Unitree-Go2W",
  env_cfg=unitree_go2w_pit_v13_env_cfg(),
  play_env_cfg=unitree_go2w_pit_v13_env_cfg(play=True),
  rl_cfg=_rl_cfg_lowent("playground_go2w_pit_velocity", 0.0025),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="Playground-Velocity-Pit-V19-Unitree-Go2W",
  env_cfg=unitree_go2w_pit_v19_env_cfg(),
  play_env_cfg=unitree_go2w_pit_v19_env_cfg(play=True),
  rl_cfg=_rl_cfg_lowent("playground_go2w_pit_velocity", 0.0025),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="Playground-Velocity-Bar-V1-Unitree-Go2W",
  env_cfg=unitree_go2w_bar_v1_env_cfg(),
  play_env_cfg=unitree_go2w_bar_v1_env_cfg(play=True),
  rl_cfg=_rl_cfg_lowent("playground_go2w_bar_velocity", 0.0025),
  runner_cls=VelocityOnPolicyRunner,
)
