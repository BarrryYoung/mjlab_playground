"""Unit tests for TeacherAnchorPPO height-scan flat detection and KL-mean anchor."""

import torch

from mjlab_playground.rl.teacher_anchor_ppo import TeacherAnchorPPO


def _make_dummy_anchor(flat_std: float = 0.005) -> TeacherAnchorPPO:
  obj = object.__new__(TeacherAnchorPPO)
  obj.hs_start = 85
  obj.hs_end = 85 + 187
  obj.hs_inv_scale = 5.0
  obj.hs_max_distance = 5.0
  obj.flat_std = flat_std
  return obj


def test_flat_mask_from_critic_distinguishes_flat_and_2cm_step():
  alg = _make_dummy_anchor(flat_std=0.005)
  critic_obs = torch.zeros((4, 273), dtype=torch.float32)

  # Env 0: perfectly flat ground (sensor 1.4m above ground -> scaled 0.28 everywhere)
  critic_obs[0, 85 : 85 + 187] = 1.40 / 5.0

  # Env 1: flat ground with 10 missed rays (scaled 1.0 == max_distance 5.0)
  critic_obs[1, 85 : 85 + 187] = 1.40 / 5.0
  critic_obs[1, 85 : 85 + 10] = 1.0

  # Env 2: 2 cm first stair step entering 15% of the scan grid (ptp = 0.02m >= 0.0125m)
  critic_obs[2, 85 : 85 + 187] = 1.40 / 5.0
  critic_obs[2, 85 : 85 + 28] = (1.40 - 0.02) / 5.0

  # Env 3: 5% slope across 1.6m scan window
  xs = torch.linspace(-0.8, 0.8, 187)
  critic_obs[3, 85 : 85 + 187] = (1.40 - 0.05 * xs) / 5.0

  mask = alg._flat_mask_from_critic(critic_obs)
  assert mask.tolist() == [True, True, False, False]
