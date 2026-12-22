"""Flat en5e4 recipe with vx dgv2 disabled and vx swing clearance enabled."""

from dataclasses import replace

from mjlab.tasks.registry import (
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
  register_mjlab_task,
)

from mjlab_playground.velocity.config.go2w_rough import rough_mdp

BASE_TASK = "Playground-Velocity-Flat-Unitree-Go2W-IsaacObs-Cmd-Dgv2-M22-LowNoise"
TASK = BASE_TASK + "-Dgv2Off-FscVx"
TASK_ORIGINAL_FSC = BASE_TASK + "-Dgv2Off"


def env_cfg(play=False, fsc_vx=True):
  cfg = load_env_cfg(BASE_TASK, play=play)
  dg = cfg.rewards["dgv2"]
  cfg.rewards["dgv2"] = replace(
    dg,
    func=rough_mdp.diagonal_gait_v2_vxstep,
    params={
      **dg.params,
      "history": 3.0,
      "max_air": 0.25,
      "vx_step_min": 0.2,
      "alpha0": 0.0,
      "alpha1": 0.0,
      "ramp_start": 0,
      "ramp_end": 0,
      "end_mode": "free",
    },
  )
  if not fsc_vx:
    return cfg
  fsc = cfg.rewards["foot_swing_clearance"]
  cfg.rewards["foot_swing_clearance"] = replace(
    fsc,
    func=rough_mdp.feet_swing_clearance_vxstep,
    params={
      **fsc.params,
      "vx_step_min": 0.2,
      "alpha0": 1.0,
      "alpha1": 1.0,
      "ramp_start": 0,
      "ramp_end": 0,
    },
  )
  return cfg


register_mjlab_task(
  task_id=TASK,
  env_cfg=env_cfg(),
  play_env_cfg=env_cfg(play=True),
  rl_cfg=load_rl_cfg(BASE_TASK),
  runner_cls=load_runner_cls(BASE_TASK),
)

register_mjlab_task(
  task_id=TASK_ORIGINAL_FSC,
  env_cfg=env_cfg(fsc_vx=False),
  play_env_cfg=env_cfg(play=True, fsc_vx=False),
  rl_cfg=load_rl_cfg(BASE_TASK),
  runner_cls=load_runner_cls(BASE_TASK),
)
