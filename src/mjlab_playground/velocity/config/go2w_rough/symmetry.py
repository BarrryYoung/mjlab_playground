"""Left-right (XZ-plane) mirror symmetry for Go2W H6 IsaacObs tasks.

Actor observation layout (57 dims/frame, per-term flattened history of length H):
  - base_ang_vel       (H * 3):  [wx, wy, wz] -> [-wx, +wy, -wz]
  - projected_gravity  (H * 3):  [gx, gy, gz] -> [+gx, -gy, +gz]
  - command            (H * 3):  [vx, vy, wz] -> [+vx, -vy, -wz]
  - joint_pos          (H * 16): preserve_order FR(h,t,c), FL(h,t,c), RR(h,t,c), RL(h,t,c),
                                 FR_w, FL_w, RR_w, RL_w
  - joint_vel          (H * 16): same order as joint_pos
  - actions            (H * 16): same order as joint_pos

All 4 hip joints rotate about +x (roll), so L<->R mirroring swaps FR<->FL and RR<->RL
and flips hip signs. Thigh, calf, and wheel joints rotate about +y (pitch), so L<->R
mirroring swaps FR<->FL and RR<->RL while preserving sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from mjlab.rl import RslRlPpoAlgorithmCfg
from tensordict import TensorDict

# Action / actor joint order:
#   0:FR_h  1:FR_t  2:FR_c  3:FL_h  4:FL_t  5:FL_c
#   6:RR_h  7:RR_t  8:RR_c  9:RL_h 10:RL_t 11:RL_c
#  12:FR_w 13:FL_w 14:RR_w 15:RL_w
_ACT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
_ACT_SIGN = (-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

# Critic XML joint order (preserve_order=False):
#   12 leg joints: FL(h,t,c), FR(h,t,c), RL(h,t,c), RR(h,t,c)
_XML12_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_XML12_SIGN = (-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0)
#   16 all joints: FL(h,t,c,w), FR(h,t,c,w), RL(h,t,c,w), RR(h,t,c,w)
_XML16_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
_XML16_SIGN = (
  -1.0, 1.0, 1.0, 1.0,
  -1.0, 1.0, 1.0, 1.0,
  -1.0, 1.0, 1.0, 1.0,
  -1.0, 1.0, 1.0, 1.0,
)

# Foot sensors: FR(0), FL(1), RR(2), RL(3)
_FOOT_PERM = (1, 0, 3, 2)
# dgv2_state: [L_A, L_B, U, cur_A, cur_B] -> swap diag A (FL+RR) <-> diag B (FR+RL)
_DGV2_PERM = (1, 0, 2, 4, 3)


@dataclass
class RslRlPpoSymmetryAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """RslRlPpoAlgorithmCfg with rsl_rl's native symmetry_cfg field exposed."""

  symmetry_cfg: dict[str, Any] | None = None


def _mirror_vec3_seq(x: torch.Tensor, signs: tuple[float, float, float]) -> torch.Tensor:
  b = x.shape[0]
  h = x.shape[1] // 3
  s = x.new_tensor(signs)
  return (x.view(b, h, 3) * s).reshape(b, -1)


def _mirror_joint_seq(
  x: torch.Tensor,
  perm: tuple[int, ...],
  signs: tuple[float, ...],
) -> torch.Tensor:
  b = x.shape[0]
  d = len(perm)
  h = x.shape[1] // d
  p = torch.tensor(perm, device=x.device, dtype=torch.long)
  s = x.new_tensor(signs)
  return (x.view(b, h, d)[..., p] * s).reshape(b, -1)


def mirror_actions_go2w(actions: torch.Tensor) -> torch.Tensor:
  p = torch.tensor(_ACT_PERM, device=actions.device, dtype=torch.long)
  s = actions.new_tensor(_ACT_SIGN)
  return actions[..., p] * s


def mirror_actor_obs_go2w(actor_obs: torch.Tensor) -> torch.Tensor:
  dim = actor_obs.shape[-1]
  extra_wheel_disp = False
  extra_phase_h6 = False
  if dim == 354:  # 342 (H6) + 12 (H6 x 2-dim [sin(phi), cos(phi)] unload_phase)
    extra_phase_h6 = True
    core = actor_obs[:, :342]
    phase = actor_obs[:, 342:354]
    wdisp = None
  elif dim == 346:  # 342 (H6) + 4 (signed 6-frame wheel displacement FR/FL/RR/RL)
    extra_wheel_disp = True
    core = actor_obs[:, :342]
    wdisp = actor_obs[:, 342:]
    phase = None
  elif dim % 57 == 0:
    core = actor_obs
    wdisp = None
    phase = None
  else:
    raise ValueError(f"Expected Go2W IsaacObs actor dim multiple of 57 (or 346/354), got {dim}")
  h = core.shape[-1] // 57
  chunks = torch.split(core, [3 * h, 3 * h, 3 * h, 16 * h, 16 * h, 16 * h], dim=-1)
  ang_vel = _mirror_vec3_seq(chunks[0], (-1.0, 1.0, -1.0))
  grav = _mirror_vec3_seq(chunks[1], (1.0, -1.0, 1.0))
  cmd = _mirror_vec3_seq(chunks[2], (1.0, -1.0, -1.0))
  q = _mirror_joint_seq(chunks[3], _ACT_PERM, _ACT_SIGN)
  dq = _mirror_joint_seq(chunks[4], _ACT_PERM, _ACT_SIGN)
  act = _mirror_joint_seq(chunks[5], _ACT_PERM, _ACT_SIGN)
  out = torch.cat([ang_vel, grav, cmd, q, dq, act], dim=-1)
  if extra_wheel_disp and wdisp is not None:
    fp = torch.tensor(_FOOT_PERM, device=actor_obs.device, dtype=torch.long)
    out = torch.cat([out, wdisp[..., fp]], dim=-1)
  if extra_phase_h6 and phase is not None:
    out = torch.cat([out, -phase], dim=-1)
  return out


def mirror_critic_obs_go2w(critic_obs: torch.Tensor) -> torch.Tensor:
  if critic_obs.shape[-1] != 85:
    return critic_obs.clone()
  chunks = torch.split(
    critic_obs,
    [3, 3, 3, 12, 16, 16, 3, 4, 4, 4, 12, 5],
    dim=-1,
  )
  lin_vel = _mirror_vec3_seq(chunks[0], (1.0, -1.0, 1.0))
  ang_vel = _mirror_vec3_seq(chunks[1], (-1.0, 1.0, -1.0))
  grav = _mirror_vec3_seq(chunks[2], (1.0, -1.0, 1.0))
  q12 = _mirror_joint_seq(chunks[3], _XML12_PERM, _XML12_SIGN)
  dq16 = _mirror_joint_seq(chunks[4], _XML16_PERM, _XML16_SIGN)
  act16 = mirror_actions_go2w(chunks[5])
  cmd = _mirror_vec3_seq(chunks[6], (1.0, -1.0, -1.0))
  fp = torch.tensor(_FOOT_PERM, device=critic_obs.device, dtype=torch.long)
  f_h = chunks[7][..., fp]
  f_air = chunks[8][..., fp]
  f_cnt = chunks[9][..., fp]
  f_frc = chunks[10].view(critic_obs.shape[0], 4, 3)[:, fp, :].reshape(critic_obs.shape[0], 12)
  dp = torch.tensor(_DGV2_PERM, device=critic_obs.device, dtype=torch.long)
  dgv2 = chunks[11][..., dp]
  return torch.cat(
    [lin_vel, ang_vel, grav, q12, dq16, act16, cmd, f_h, f_air, f_cnt, f_frc, dgv2],
    dim=-1,
  )


def mirror_go2w_h6(
  env: Any,
  obs: TensorDict | None = None,
  actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
  """rsl_rl data_augmentation_func: returns [orig, mirror] concatenated along batch dim."""
  del env
  obs_aug: TensorDict | None = None
  if obs is not None:
    mirrored: dict[str, torch.Tensor] = {}
    for key in obs.keys():
      val = obs[key]
      if key == "actor":
        m = mirror_actor_obs_go2w(val)
      elif key == "critic":
        m = mirror_critic_obs_go2w(val)
      else:
        m = val.clone()
      mirrored[key] = torch.cat([val, m], dim=0)
    obs_aug = TensorDict(mirrored, batch_size=[obs.batch_size[0] * 2], device=obs.device)

  actions_aug: torch.Tensor | None = None
  if actions is not None:
    actions_aug = torch.cat([actions, mirror_actions_go2w(actions)], dim=0)

  return obs_aug, actions_aug
