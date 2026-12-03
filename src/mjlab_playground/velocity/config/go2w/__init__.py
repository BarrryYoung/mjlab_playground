from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_env_cfg,
  unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg,
  unitree_go2w_flat_isaacobs_cmd_m22_env_cfg,
  unitree_go2w_flat_isaacobs_yaw2_fb_low_m22_env_cfg,
)
from .rl_cfg import unitree_go2w_ppo_runner_cfg


_flat_isaacobs_cmd_dgv2_m22_rl_cfg = unitree_go2w_ppo_runner_cfg()
_flat_isaacobs_cmd_dgv2_m22_rl_cfg.experiment_name = (
  "playground_go2w_flat_isaacobs_cmd_dgv2_m22_velocity"
)
_flat_isaacobs_cmd_dgv2_m22_rl_cfg.wandb_project = (
  "playground_go2w_flat_isaacobs_cmd_dgv2_m22_velocity"
)

register_mjlab_task(
  task_id="Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22",
  env_cfg=unitree_go2w_flat_isaacobs_cmd_dgv2_m22_env_cfg(),
  play_env_cfg=unitree_go2w_flat_isaacobs_cmd_dgv2_m22_env_cfg(play=True),
  rl_cfg=_flat_isaacobs_cmd_dgv2_m22_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)

_flat_isaacobs_cmd_dgv2_m22_lownoise_rl_cfg = unitree_go2w_ppo_runner_cfg()
_flat_isaacobs_cmd_dgv2_m22_lownoise_rl_cfg.experiment_name = (
  "playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_velocity"
)
_flat_isaacobs_cmd_dgv2_m22_lownoise_rl_cfg.wandb_project = (
  "playground_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_velocity"
)

register_mjlab_task(
  task_id="Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise",
  env_cfg=unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg(),
  play_env_cfg=unitree_go2w_flat_isaacobs_cmd_dgv2_m22_lownoise_env_cfg(play=True),
  rl_cfg=_flat_isaacobs_cmd_dgv2_m22_lownoise_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)


_flat_isaacobs_cmd_m22_rl_cfg = unitree_go2w_ppo_runner_cfg()
_flat_isaacobs_cmd_m22_rl_cfg.experiment_name = (
  "playground_go2w_flat_isaacobs_cmd_m22_velocity"
)
_flat_isaacobs_cmd_m22_rl_cfg.wandb_project = (
  "playground_go2w_flat_isaacobs_cmd_m22_velocity"
)
_flat_isaacobs_cmd_m22_rl_cfg.max_iterations = 4000

register_mjlab_task(
  task_id="Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-M22",
  env_cfg=unitree_go2w_flat_isaacobs_cmd_m22_env_cfg(),
  play_env_cfg=unitree_go2w_flat_isaacobs_cmd_m22_env_cfg(play=True),
  rl_cfg=_flat_isaacobs_cmd_m22_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)


_flat_isaacobs_yaw2_fb_low_m22_rl_cfg = unitree_go2w_ppo_runner_cfg()
_flat_isaacobs_yaw2_fb_low_m22_rl_cfg.experiment_name = (
  "playground_go2w_flat_isaacobs_yaw2_fb_low_m22_velocity"
)
_flat_isaacobs_yaw2_fb_low_m22_rl_cfg.wandb_project = (
  "playground_go2w_flat_isaacobs_yaw2_fb_low_m22_velocity"
)

register_mjlab_task(
  task_id="Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Yaw2-FB-Low-M22",
  env_cfg=unitree_go2w_flat_isaacobs_yaw2_fb_low_m22_env_cfg(),
  play_env_cfg=unitree_go2w_flat_isaacobs_yaw2_fb_low_m22_env_cfg(play=True),
  rl_cfg=_flat_isaacobs_yaw2_fb_low_m22_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)
