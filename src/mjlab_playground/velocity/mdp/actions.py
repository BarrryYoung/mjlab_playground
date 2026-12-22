"""Joint actions that honor `preserve_order`, with optional burst action drop/hold."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions import (
  JointPositionAction,
  JointPositionActionCfg,
  JointVelocityAction,
  JointVelocityActionCfg,
)


def _reorder(ids: list[int], names: list[str], cfg) -> tuple[list[int], list[str]]:
  if not cfg.preserve_order:
    return ids, names
  rank = {n: i for i, n in enumerate(cfg.actuator_names)}
  missing = [n for n in names if n not in rank]
  assert not missing, f"preserve_order needs exact names, got patterns for {missing}"
  pairs = sorted(zip(ids, names, strict=True), key=lambda p: rank[p[1]])
  return [p[0] for p in pairs], [p[1] for p in pairs]


class _DropHoldMixin:
  """Hold previous processed action on synchronized per-env burst drops (#8/#9)."""

  def _init_drop_state(self) -> None:
    self._has_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._prev_processed = torch.zeros_like(self._processed_actions)

  def _get_drop_mask(self) -> torch.Tensor | None:
    prob = getattr(self.cfg, "drop_prob", 0.0)
    max_steps = getattr(self.cfg, "drop_max_steps", 0)
    if prob <= 0.0 or max_steps <= 0:
      return None
    env = self._env
    step = getattr(env, "common_step_counter", -1)
    if getattr(env, "_action_drop_step", -2) != step:
      rem = getattr(env, "_action_drop_rem", None)
      if rem is None or rem.shape[0] != self.num_envs:
        rem = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        env._action_drop_rem = rem
      rem = (rem - 1).clamp(min=0)
      idle = rem == 0
      trig = idle & (torch.rand(self.num_envs, device=self.device) < prob)
      if trig.any():
        dur = torch.randint(
          1, max_steps + 1, (self.num_envs,), device=self.device, dtype=torch.int32
        )
        rem = torch.where(trig, dur, rem)
      env._action_drop_rem = rem
      env._action_drop_mask = rem > 0
      env._action_drop_step = step
    return env._action_drop_mask

  def _apply_drop_hold(self) -> None:
    mask = self._get_drop_mask()
    if mask is not None:
      hold = mask & self._has_prev
      if hold.any():
        self._processed_actions = torch.where(
          hold.unsqueeze(1), self._prev_processed, self._processed_actions
        )
    self._prev_processed.copy_(self._processed_actions)
    self._has_prev.fill_(True)

  def _reset_drop_state(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if hasattr(self, "_has_prev"):
      self._has_prev[env_ids] = False
    rem = getattr(self._env, "_action_drop_rem", None)
    if rem is not None:
      rem[env_ids] = 0


class OrderedJointPositionAction(_DropHoldMixin, JointPositionAction):
  def __init__(self, cfg: OrderedJointPositionActionCfg, env):
    super().__init__(cfg, env)
    self._init_drop_state()

  def _find_targets(self, cfg):
    return _reorder(*super()._find_targets(cfg), cfg)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    self._apply_drop_hold()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._reset_drop_state(env_ids)


class OrderedJointVelocityAction(_DropHoldMixin, JointVelocityAction):
  def __init__(self, cfg: OrderedJointVelocityActionCfg, env):
    super().__init__(cfg, env)
    self._init_drop_state()

  def _find_targets(self, cfg):
    return _reorder(*super()._find_targets(cfg), cfg)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    self._apply_drop_hold()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._reset_drop_state(env_ids)


@dataclass(kw_only=True)
class OrderedJointPositionActionCfg(JointPositionActionCfg):
  drop_prob: float = 0.0
  drop_max_steps: int = 0

  def build(self, env) -> OrderedJointPositionAction:
    return OrderedJointPositionAction(self, env)


@dataclass(kw_only=True)
class OrderedJointVelocityActionCfg(JointVelocityActionCfg):
  drop_prob: float = 0.0
  drop_max_steps: int = 0

  def build(self, env) -> OrderedJointVelocityAction:
    return OrderedJointVelocityAction(self, env)
