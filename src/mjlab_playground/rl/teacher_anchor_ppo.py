"""PPO with online teacher anchoring by terrain scan or command range.

The optional old_cmd_all_terrain mode preserves a rough teacher's command
range on every terrain. The default flat_scan mode works as follows.

Prevents catastrophic forgetting of fine flat-ground gaits (e.g. triggered
diagonal hip-stepping ``diag_trig`` and turn/strafe stepping ``dgv2``) during
Rough terrain RL fine-tuning without needing an offline dataset:

1. Local flat detection uses the exact same height-scan criterion as
   ``rough_mdp.flat_ground_mask``: valid ``terrain_scan`` ray heights inside
   the critic's noiseless ``height_scan`` observation term have standard
   deviation ``< flat_std`` (default 0.01 m = 1 cm).
2. On locally flat transitions (``is_flat == True``), an auxiliary distillation
   loss anchors the student's deterministic mean action ``mu_student(obs)`` to a
   frozen copy of the flat teacher ``mu_teacher(obs)``:
     - ``"kl_mean"`` (default): ``sum_j (mu_s,j - mu_t,j)^2 / (2 * sigma_t,j^2)``,
       matching PPO's per-joint natural precision ``1 / sigma^2`` (tighter on
       hips than wheels).
     - ``"mse"``: ``mean_j (mu_s,j - mu_t,j)^2``.
3. Wherever a stair step, slope, or rough bump (>= ``flat_std``) enters the
   1.6 m x 1.0 m scan grid around the robot, ``is_flat`` automatically turns
   ``False`` and pure PPO optimizes obstacle traversal freely.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab_playground.velocity.config.go2w_rough.symmetry import (
  RslRlPpoSymmetryAlgorithmCfg,
)


@dataclass
class RslRlPpoTeacherAnchorAlgorithmCfg(RslRlPpoSymmetryAlgorithmCfg):
  """PPO + symmetry + frozen teacher anchor."""

  class_name: str = "mjlab_playground.rl.teacher_anchor_ppo:TeacherAnchorPPO"
  teacher_ckpt: str = ""
  anchor_coeff: float = 0.08
  flat_std: float = 0.005
  anchor_loss_type: str = "kl_mean"
  anchor_action_dims: int = 0
  min_std: float = 0.15
  max_std: float = 1.0
  anchor_mode: str = "flat_scan"
  old_cmd_vx_range: tuple[float, float] = (-1.02, 1.02)


class TeacherAnchorPPO(PPO):
  """PPO augmented with a masked frozen teacher anchor."""

  def __init__(
    self,
    *args: Any,
    teacher_ckpt: str = "",
    anchor_coeff: float = 0.08,
    flat_std: float = 0.005,
    anchor_loss_type: str = "kl_mean",
    anchor_action_dims: int = 0,
    min_std: float = 0.15,
    max_std: float = 1.0,
    anchor_mode: str = "flat_scan",
    old_cmd_vx_range: tuple[float, float] = (-1.02, 1.02),
    _hs_meta: dict[str, Any] | None = None,
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    if _hs_meta is None:
      raise ValueError("TeacherAnchorPPO must be constructed via construct_algorithm")
    if anchor_loss_type not in ("kl_mean", "mse"):
      raise ValueError(f"Unsupported anchor_loss_type: {anchor_loss_type}")

    if anchor_mode not in ("flat_scan", "old_cmd_all_terrain"):
      raise ValueError(f"Unsupported anchor_mode: {anchor_mode}")
    self.anchor_mode = anchor_mode
    self.old_cmd_vx_range = old_cmd_vx_range
    self.cmd_start = _hs_meta.get("cmd_start")
    self.anchor_coeff = float(anchor_coeff)
    self.anchor_action_dims = int(anchor_action_dims)
    self.flat_std = float(flat_std)
    self.anchor_loss_type = anchor_loss_type
    self.min_std = float(min_std)
    self.max_std = float(max_std)
    self.hs_start = int(_hs_meta["hs_start"])
    self.hs_end = int(_hs_meta["hs_end"])
    self.hs_inv_scale = float(_hs_meta["hs_inv_scale"])
    self.hs_max_distance = float(_hs_meta["hs_max_distance"])

    self.teacher_actor = copy.deepcopy(self.actor).to(self.device)
    self.teacher_actor.eval()
    for p in self.teacher_actor.parameters():
      p.requires_grad_(False)
    self.teacher_var = torch.ones(1, device=self.device)
    self.teacher_loaded = False
    self.teacher_ckpt_cfg = teacher_ckpt

    if teacher_ckpt:
      self._load_teacher_from_path(teacher_ckpt)

    print(
      f"[TeacherAnchorPPO] mode={self.anchor_mode}, coeff={self.anchor_coeff}, loss={self.anchor_loss_type}, "
      f"flat_std={self.flat_std}m, critic height_scan=[{self.hs_start}:{self.hs_end}] "
      f"(inv_scale={self.hs_inv_scale}, max_dist={self.hs_max_distance})"
    )

  def _set_teacher_state_dict(self, actor_sd: dict[str, torch.Tensor], source: str) -> None:
    self.teacher_actor.load_state_dict(actor_sd, strict=True)
    self.teacher_actor.eval()
    for p in self.teacher_actor.parameters():
      p.requires_grad_(False)
    dist = getattr(self.teacher_actor, "distribution", None)
    if dist is not None:
      if dist.std_type == "scalar":
        std = dist.std_param.detach().abs()
      else:
        std = torch.exp(dist.log_std_param.detach())
      self.teacher_var = std.clamp(min=0.05).square().to(self.device)
    else:
      self.teacher_var = torch.ones(1, device=self.device)
    self.teacher_loaded = True
    print(
      f"[TeacherAnchorPPO] Loaded frozen teacher from {source} "
      f"(std min/max={self.teacher_var.sqrt().min().item():.3f}/"
      f"{self.teacher_var.sqrt().max().item():.3f})"
    )

  def _load_teacher_from_path(self, ckpt_path: str) -> None:
    p = Path(ckpt_path)
    if not p.is_file():
      raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    ck = torch.load(p, map_location=self.device, weights_only=False)
    actor_sd = ck.get("actor_state_dict") or {
      k[len("actor.") :]: v
      for k, v in ck["model_state_dict"].items()
      if k.startswith("actor.")
    }
    self._set_teacher_state_dict(actor_sd, str(p))

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    res = super().load(loaded_dict, load_cfg, strict)
    if not self.teacher_loaded:
      ws_src = (loaded_dict.get("infos") or {}).get("warmstart_from")
      if ws_src and Path(ws_src).is_file():
        self._load_teacher_from_path(str(ws_src))
      elif "actor_state_dict" in loaded_dict:
        self._set_teacher_state_dict(loaded_dict["actor_state_dict"], "warmstart_init_actor")
    return res

  def train_mode(self) -> None:
    super().train_mode()
    self.teacher_actor.eval()

  def _flat_mask_from_critic(self, critic_obs: torch.Tensor) -> torch.Tensor:
    """Reconstruct flat-ground mask from critic's height_scan slice (std & peak-to-peak)."""
    hs = critic_obs[:, self.hs_start : self.hs_end]
    z_rel = hs * self.hs_inv_scale
    valid_b = z_rel < (self.hs_max_distance - 1e-3)
    valid = valid_b.float()
    n_valid = valid.sum(dim=1)
    denom = n_valid.clamp(min=1.0)
    z_mean = (z_rel * valid).sum(dim=1) / denom
    z_var = (((z_rel - z_mean.unsqueeze(1)).square()) * valid).sum(dim=1) / denom
    z_max = torch.where(valid_b, z_rel, torch.full_like(z_rel, -1e6)).amax(dim=1)
    z_min = torch.where(valid_b, z_rel, torch.full_like(z_rel, 1e6)).amin(dim=1)
    ptp_ok = (z_max - z_min) < (2.5 * self.flat_std)
    return (z_var.sqrt() < self.flat_std) & ptp_ok & (n_valid > 0.5)

  @staticmethod
  def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
    u = env.unwrapped
    om = u.observation_manager
    names = list(om.active_terms["critic"])
    dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["critic"]]
    tcfgs = list(om._group_obs_term_cfgs["critic"])
    if "height_scan" not in names:
      raise ValueError(
        f"TeacherAnchorPPO requires 'height_scan' in critic observations, got {names}"
      )
    idx = names.index("height_scan")
    hs_start = sum(dims[:idx])
    hs_end = hs_start + dims[idx]
    tcfg = tcfgs[idx]
    scale = float(tcfg.scale) if tcfg.scale is not None else 1.0
    sensor_name = tcfg.params["sensor_name"]
    max_distance = float(u.scene[sensor_name].cfg.max_distance)
    cmd_idx = names.index("command") if "command" in names else None
    if cfg["algorithm"].get("anchor_mode") == "old_cmd_all_terrain":
      if cmd_idx is None or dims[cmd_idx] < 3:
        raise ValueError("old_cmd_all_terrain requires a 3-axis critic command")
    cfg["algorithm"]["_hs_meta"] = {
      "cmd_start": sum(dims[:cmd_idx]) if cmd_idx is not None else None,
      "hs_start": hs_start,
      "hs_end": hs_end,
      "hs_inv_scale": 1.0 / scale,
      "hs_max_distance": max_distance,
    }
    return PPO.construct_algorithm(obs, env, cfg, device)

  def update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_rnd_loss = 0.0 if self.rnd else None
    mean_symmetry_loss = 0.0 if self.symmetry else None
    mean_anchor_loss = 0.0
    mean_flat_rmse = 0.0
    mean_flat_frac = 0.0

    if self.actor.is_recurrent or self.critic.is_recurrent:
      generator = self.storage.recurrent_mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    else:
      generator = self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1e-8
          )

      if self.symmetry and self.symmetry["use_data_augmentation"]:
        data_augmentation_func = self.symmetry["data_augmentation_func"]
        batch.observations, batch.actions = data_augmentation_func(
          env=self.symmetry["_env"],
          obs=batch.observations,
          actions=batch.actions,
        )
        num_aug = int(batch.observations.batch_size[0] / original_batch_size)
        batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
        batch.values = batch.values.repeat(num_aug, 1)
        batch.advantages = batch.advantages.repeat(num_aug, 1)
        batch.returns = batch.returns.repeat(num_aug, 1)

      # Keep slice of un-augmented batch before mirror_loss augments batch.observations
      orig_obs = batch.observations[:original_batch_size]

      self.actor(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
      )
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(
        batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
      )
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )
          kl_mean = torch.mean(kl)
          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
      surrogate = -torch.squeeze(batch.advantages) * ratio
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy.mean()
      )

      # Keep the historical flat_* metric keys for both anchor modes.
      if self.anchor_mode == "flat_scan":
        anchor_mask = self._flat_mask_from_critic(orig_obs["critic"])
      else:
        assert self.cmd_start is not None
        cmd = orig_obs["critic"][:, self.cmd_start : self.cmd_start + 3]
        lo, hi = self.old_cmd_vx_range
        anchor_mask = (cmd[:, 0] >= lo) & (cmd[:, 0] <= hi)
      flat_frac = anchor_mask.float().mean().item()
      if self.teacher_loaded and self.anchor_coeff > 0.0 and anchor_mask.any():
        student_mean = distribution_params[0][anchor_mask]
        with torch.no_grad():
          teacher_mean = self.teacher_actor(orig_obs[anchor_mask])
        diff = student_mean - teacher_mean
        tvar = self.teacher_var
        if self.anchor_action_dims > 0:
          diff = diff[:, : self.anchor_action_dims]
          if torch.is_tensor(tvar) and tvar.numel() > 1:
            tvar = tvar[..., : self.anchor_action_dims]
        flat_rmse = diff.square().mean().sqrt().item()
        if self.anchor_loss_type == "kl_mean":
          anchor_loss = (diff.square() / (2.0 * tvar)).sum(dim=-1).mean()
        else:
          anchor_loss = diff.square().mean()
        loss = loss + self.anchor_coeff * anchor_loss
      else:
        anchor_loss = loss.new_zeros(())
        flat_rmse = 0.0

      if self.symmetry:
        if not self.symmetry["use_data_augmentation"]:
          data_augmentation_func = self.symmetry["data_augmentation_func"]
          batch.observations, _ = data_augmentation_func(
            obs=batch.observations, actions=None, env=self.symmetry["_env"]
          )
        mean_actions = self.actor(batch.observations.detach().clone())
        action_mean_orig = mean_actions[:original_batch_size]
        _, actions_mean_symm = data_augmentation_func(
          obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
        )
        mse_loss = nn.MSELoss()
        symmetry_loss = mse_loss(
          mean_actions[original_batch_size:],
          actions_mean_symm.detach()[original_batch_size:],
        )
        if self.symmetry["use_mirror_loss"]:
          loss = loss + self.symmetry["mirror_loss_coeff"] * symmetry_loss
        else:
          symmetry_loss = symmetry_loss.detach()

      if self.rnd:
        with torch.no_grad():
          rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])
          rnd_state = self.rnd.state_normalizer(rnd_state)
        predicted_embedding = self.rnd.predictor(rnd_state)
        target_embedding = self.rnd.target(rnd_state).detach()
        mseloss = nn.MSELoss()
        rnd_loss = mseloss(predicted_embedding, target_embedding)

      self.optimizer.zero_grad()
      loss.backward()
      if self.rnd:
        self.rnd_optimizer.zero_grad()
        rnd_loss.backward()

      if self.is_multi_gpu:
        self.reduce_parameters()

      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      dist = getattr(self.actor, "distribution", None)
      if dist is not None:
        if dist.std_type == "scalar":
          dist.std_param.data.clamp_(self.min_std, self.max_std)
        elif dist.std_type == "log":
          dist.log_std_param.data.clamp_(math.log(self.min_std), math.log(self.max_std))
      if self.rnd_optimizer:
        self.rnd_optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      if mean_rnd_loss is not None:
        mean_rnd_loss += rnd_loss.item()
      if mean_symmetry_loss is not None:
        mean_symmetry_loss += symmetry_loss.item()
      mean_anchor_loss += anchor_loss.item()
      mean_flat_rmse += flat_rmse
      mean_flat_frac += flat_frac

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    if mean_rnd_loss is not None:
      mean_rnd_loss /= num_updates
    if mean_symmetry_loss is not None:
      mean_symmetry_loss /= num_updates
    mean_anchor_loss /= num_updates
    mean_flat_rmse /= num_updates
    mean_flat_frac /= num_updates

    self.storage.clear()

    loss_dict: dict[str, float] = {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
      "flat_anchor": mean_anchor_loss,
      "flat_action_rmse": mean_flat_rmse,
      "flat_frac": mean_flat_frac,
    }
    if self.rnd and mean_rnd_loss is not None:
      loss_dict["rnd"] = mean_rnd_loss
    if self.symmetry and mean_symmetry_loss is not None:
      loss_dict["symmetry"] = mean_symmetry_loss

    return loss_dict
