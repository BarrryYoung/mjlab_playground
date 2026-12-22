from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def joint_pos_rel_without_wheel(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, biased: bool = False
) -> torch.Tensor:
  """joint_pos_rel with wheel entries zeroed (robot_lab's term of the same name).

  Wheel angle is unbounded, so the slot is kept only to match robot_lab's 16-wide
  layout; it carries no information.
  """
  asset = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  q = asset.data.joint_pos_biased if biased else asset.data.joint_pos
  out = q[:, ids] - asset.data.default_joint_pos[:, ids]
  wheel_cols = [i for i, n in enumerate(asset_cfg.joint_names) if "wheel" in n]
  out[:, wheel_cols] = 0.0
  return out


class wheel_disp_sum:
  """Signed cumulative wheel rotation over the past `window` control steps (rad).

  Approximates net displacement / average wheel velocity over the window while staying
  bounded (unlike raw unbounded wheel joint angles). Positive = forward, negative = backward.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self._env = env
    self._window = int(cfg.params.get("window", 6))
    self._asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset = env.scene[self._asset_cfg.name]
    self._ids = self._asset_cfg.joint_ids
    n_w = len(self._ids) if not isinstance(self._ids, slice) else asset.num_joints
    # Ring buffer of wheel joint positions (N, window + 1, n_w) so buf[cur] - buf[oldest]
    # is exact signed cumulative wheel rotation over the past `window` steps.
    self._buf = torch.zeros((env.num_envs, self._window + 1, n_w), device=env.device)
    self._ptr = 0
    self._initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self._initialized[:] = False
    else:
      self._initialized[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    window: int = 6,
  ) -> torch.Tensor:
    del window
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    need_init = ~self._initialized
    if need_init.any():
      self._buf[need_init] = q[need_init, None, :]
      self._initialized[need_init] = True
    self._ptr = (self._ptr + 1) % (self._window + 1)
    self._buf[:, self._ptr, :] = q
    oldest = (self._ptr + 1) % (self._window + 1)
    return q - self._buf[:, oldest, :]


def dgv2_state(env: ManagerBasedRlEnv, reward_name: str = "dgv2") -> torch.Tensor:
  """diagonal_gait_v2's window summary (5 values), critic only.

  The observation manager is built before the reward manager and calls each term
  once for its size, so zeros are returned until the reward exists.
  """
  reward_manager = getattr(env, "reward_manager", None)
  if reward_manager is None:
    return torch.zeros((env.num_envs, 5), device=env.device)
  return reward_manager.get_term_cfg(reward_name).func.state()
