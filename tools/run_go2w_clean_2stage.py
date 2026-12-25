#!/usr/bin/env python3
"""Sequential two-stage Go2W Clean training & screening pipeline driver.

Automates:
  1. Stage-1 from-scratch training (`Playground-Velocity-Flat-Clean-Unitree-Go2W`, 0 -> 7500 iters)
  2. Stage-1 local multi-ckpt screening (mu=1.0 & mu=1.5 yaw/vx, 4-substep 200Hz TD ||F||_2 P95 +
     predicted PhysX 1.85x, step period s on slow & combo_fast, straight air s & lift cm,
     hip inward, calf pose, hip heat) + `check-gait` -> `flat_clean_stage1_best.pt` + JSON
  3. Critic expansion (`89 -> 277`) via `tools/warmstart_ckpt.py`
  4. Stage-2 single-ramp `TeacherAnchorPPO` training (`+7201` iters anchored to Stage-1 winner)
  5. Stage-2 local multi-ckpt screening (flat force/cadence/yaw + 240-env all-levels rough
     including actual `stairs_up` climb progress m & dz) + `check-gait` -> `rough_clean_stage2_best.pt`

Usage:
  .venv/bin/python tools/run_go2w_clean_2stage.py --stage all --tag v11_clean --dry-run
  .venv/bin/python tools/run_go2w_clean_2stage.py --stage 1 --tag v11_clean --stage1-iters 7500
  .venv/bin/python tools/run_go2w_clean_2stage.py --stage 2 --tag v11_clean --stage1-ckpt checkpoints/clean_v11_pipeline/flat_clean_stage1_best.pt
  .venv/bin/python tools/run_go2w_clean_2stage.py --screen-stage1 <run_dir> --ckpts 5000
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import inspect
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VENV_TRAIN = REPO_ROOT / ".venv" / "bin" / "train"

STAGE1_TASK = "Playground-Velocity-Flat-Clean-Unitree-Go2W"
STAGE2_TASK = "Playground-Velocity-Rough-Clean-Anchor-Unitree-Go2W"
STAGE1_EXP = "playground_go2w_flat_clean_velocity"
STAGE2_EXP = "playground_go2w_rough_clean_velocity"
PHYSX_IMPACT_RATIO = 1.85
_CKPT_RE = re.compile(r"model_(\d+)\.pt$")


def _find_latest_run_dir(exp_name: str, run_name: str) -> Path | None:
  base = REPO_ROOT / "logs" / "rsl_rl" / exp_name
  if not base.is_dir():
    return None
  cands = sorted(
    [p for p in base.iterdir() if p.is_dir() and p.name.endswith(f"_{run_name}")],
    key=lambda p: p.stat().st_mtime,
  )
  return cands[-1] if cands else None


def _list_checkpoints(run_dir: Path, requested_steps: list[int] | None = None) -> list[Path]:
  found: list[tuple[int, Path]] = []
  for p in run_dir.glob("model_*.pt"):
    m = _CKPT_RE.match(p.name)
    if m:
      found.append((int(m.group(1)), p))
  found.sort()
  if requested_steps:
    step_map = dict(found)
    out = [step_map[s] for s in requested_steps if s in step_map]
    if out:
      return out
  # Default: pick up to last 5 checkpoints (e.g., 5500, 6000, 6500, 7000, 7499).
  return [p for _, p in found[-5:]]


def _run_cmd(cmd: list[str], log_path: Path | None = None, dry_run: bool = False) -> int:
  cmd_str = " ".join(str(c) for c in cmd)
  print(f"[pipeline] CMD: {cmd_str}", flush=True)
  if dry_run:
    return 0
  env = dict(**__import__("os").environ)
  env["PYTHONUNBUFFERED"] = "1"
  if log_path is not None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[pipeline] LOG: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as f:
      proc = subprocess.Popen(
        cmd, cwd=str(REPO_ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
      )
      assert proc.stdout is not None
      for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        f.write(line)
        f.flush()
      return proc.wait()
  return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False).returncode


def _load_actor_for_env(vec_env, rl_cfg, ckpt_path: Path, device: str):
  import torch
  from rsl_rl.models import MLPModel

  obs0, _ = vec_env.reset()
  ck = torch.load(ckpt_path, map_location=device, weights_only=False)
  valid = set(inspect.signature(MLPModel.__init__).parameters) - {
    "self", "obs", "obs_groups", "obs_set", "output_dim"
  }
  raw = rl_cfg.actor.to_dict() if hasattr(rl_cfg.actor, "to_dict") else asdict(rl_cfg.actor)
  actor_cfg = {k: v for k, v in raw.items() if k in valid and v is not None}
  actor = MLPModel(obs0, {"actor": ["actor"]}, "actor", vec_env.num_actions, **actor_cfg).to(device)
  sd = ck.get("actor_state_dict") or {
    k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")
  }
  actor.load_state_dict(sd, strict=True)
  actor.eval()
  return actor


def _strip_rough_for_flat_eval(env_cfg) -> None:
  if env_cfg.scene.terrain is not None and env_cfg.scene.terrain.terrain_type == "generator":
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.scene.sensors = tuple(
      s for s in (env_cfg.scene.sensors or ())
      if s.name not in ("terrain_scan", "thigh_ground_touch", "shank_ground_touch", "trunk_ground_touch")
    )
    for k in ("height_scan", "heading_err", "dgv2", "hip_unload"):
      env_cfg.observations["critic"].terms.pop(k, None)
    for rk in (
      "non_wheel_contact", "heading_drift", "dgv2", "hip_thermal", "smooth_hip_guard",
      "hip_unload_step", "base_height_zone", "stair_anti_crouch", "rough_swing_clearance",
      "soft_contact_force_substep", "soft_landing_velocity",
    ):
      env_cfg.rewards.pop(rk, None)
    if "upright" in env_cfg.rewards:
      env_cfg.rewards["upright"].params.pop("terrain_sensor_names", None)
      env_cfg.rewards["upright"].params.pop("stair_terrains", None)
    if "track_angular_velocity" in env_cfg.rewards:
      env_cfg.rewards["track_angular_velocity"].params.pop("stair_terrains", None)
    if "twist" in env_cfg.commands:
      if hasattr(env_cfg.commands["twist"], "straight_terrains"):
        env_cfg.commands["twist"].straight_terrains = ()
      if hasattr(env_cfg.commands["twist"], "straight_hold_heading"):
        env_cfg.commands["twist"].straight_hold_heading = False


def evaluate_flat_checkpoint(
  task: str,
  ckpt_path: Path,
  device: str = "cuda:0",
  frictions: tuple[float, ...] = (1.0, 1.5),
) -> dict[str, Any]:
  """Local deterministic flat diagnostic measuring tracking, 200Hz 4-substep TD impact,
  pre-TD v_z, step period on slow & combo_fast, straight air/lift, hip inward, calf pose & heat."""
  import numpy as np
  import torch
  import mjlab_playground  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  scenarios = [
    ("FWD_1.0", (1.0, 0.0, 0.0), 25.0),
    ("STR_0.5", (0.0, 0.5, 0.0), 8.0),
    ("wzn_slow", (0.0, 0.0, 0.6), 8.0),
    ("TURN_1.8", (0.0, 0.0, 1.8), 6.0),
    ("COMBO_FAST", (0.8, 0.4, 1.2), 8.0),
  ]

  rl_cfg = load_rl_cfg(task)
  by_fric: dict[str, Any] = {}

  for mu in frictions:
    env_cfg = load_env_cfg(task, play=True)
    _strip_rough_for_flat_eval(env_cfg)
    env_cfg.scene.num_envs = len(scenarios)
    env_cfg.episode_length_s = 30.0
    if "foot_friction" in env_cfg.events:
      env_cfg.events["foot_friction"].params["ranges"] = (mu, mu)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    actor = _load_actor_for_env(vec_env, rl_cfg, ckpt_path, device)

    sensor = env.scene["feet_ground_contact"]
    names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
    robot = env.scene["robot"]
    hip_ids = [robot.joint_names.index(f"{l}_hip_joint") for l in ("FR", "FL", "RR", "RL")]
    calf_ids = [robot.joint_names.index(f"{l}_calf_joint") for l in ("FR", "FL", "RR", "RL")]
    hip_act_ids = robot.find_actuators([f"{l}_hip_joint" for l in ("FR", "FL", "RR", "RL")], preserve_order=True)[0]
    w_ids = [robot.find_bodies(f"{l}_wheel_link")[0][0] for l in names]
    side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
    dt = env.step_dt
    cmd_term = env.command_manager.get_term("twist")

    obs, _ = vec_env.reset()
    n_envs = len(scenarios)
    max_steps = int(round(max(s[2] for s in scenarios) / dt))
    scen_steps = [int(round(s[2] / dt)) for s in scenarios]

    vx_errs = [[] for _ in range(n_envs)]
    vy_errs = [[] for _ in range(n_envs)]
    wz_errs = [[] for _ in range(n_envs)]
    td_forces = [[] for _ in range(n_envs)]
    pre_td_vz = [[] for _ in range(n_envs)]
    hip_in_vals = [[] for _ in range(n_envs)]
    calf_err_vals = [[] for _ in range(n_envs)]
    hip_heat_vals = [[] for _ in range(n_envs)]
    td_times = [[[] for _ in range(4)] for _ in range(n_envs)]
    air_events = [[] for _ in range(n_envs)]
    lift_events = [[] for _ in range(n_envs)]

    prev_in_air = [[False] * 4 for _ in range(n_envs)]
    air_start = [[0.0] * 4 for _ in range(n_envs)]
    z0_foot = [[0.0] * 4 for _ in range(n_envs)]
    zpk_foot = [[0.0] * 4 for _ in range(n_envs)]
    prev_vz = np.zeros((n_envs, 4), dtype=np.float32)

    for st in range(max_steps):
      for i, (_, (vx, vy, wz), _) in enumerate(scenarios):
        cmd_term.vel_command_b[i, 0] = vx
        cmd_term.vel_command_b[i, 1] = vy
        cmd_term.vel_command_b[i, 2] = wz
        if hasattr(cmd_term, "is_standing_env"):
          cmd_term.is_standing_env[i] = False
      with torch.no_grad():
        act = actor(obs)
      obs, _, _, _ = vec_env.step(act)
      t = (st + 1) * dt

      lin_v = robot.data.root_link_lin_vel_b.cpu().numpy()
      ang_v = robot.data.root_link_ang_vel_b.cpu().numpy()
      fh = sensor.data.force_history
      if fh is not None:
        f_pk = torch.linalg.norm(fh, dim=-1).max(dim=-1).values.cpu().numpy()
      else:
        f_pk = torch.linalg.norm(sensor.data.force, dim=-1).cpu().numpy()
      in_air_now = (sensor.data.found == 0).cpu().numpy()
      w_pos_z = robot.data.body_link_pos_w[:, w_ids, 2].cpu().numpy()
      w_vel_z = robot.data.body_link_lin_vel_w[:, w_ids, 2].cpu().numpy()
      q_hip = (robot.data.joint_pos[:, hip_ids] - robot.data.default_joint_pos[:, hip_ids])
      hip_in_deg = ((-side * q_hip).max(dim=1).values * 57.2958).cpu().numpy()
      q_calf_err = (robot.data.joint_pos[:, calf_ids] - robot.data.default_joint_pos[:, calf_ids]).abs().mean(dim=1).cpu().numpy()
      tau_hip = robot.data.actuator_force[:, hip_act_ids]
      hip_w = (0.53 * tau_hip.square()).max(dim=1).values.cpu().numpy()

      for i, (_, (vx, vy, wz), _) in enumerate(scenarios):
        if st >= scen_steps[i]:
          continue
        if t >= 1.0:
          vx_errs[i].append(abs(lin_v[i, 0] - vx))
          vy_errs[i].append(abs(lin_v[i, 1] - vy))
          wz_errs[i].append(abs(ang_v[i, 2] - wz))
          hip_in_vals[i].append(float(hip_in_deg[i]))
          calf_err_vals[i].append(float(q_calf_err[i]))
          hip_heat_vals[i].append(float(hip_w[i]))
        for j in range(4):
          now_air = bool(in_air_now[i, j])
          was_air = prev_in_air[i][j]
          if now_air and not was_air:
            air_start[i][j] = t
            z0_foot[i][j] = float(w_pos_z[i, j])
            zpk_foot[i][j] = float(w_pos_z[i, j])
          elif now_air and was_air:
            zpk_foot[i][j] = max(zpk_foot[i][j], float(w_pos_z[i, j]))
          elif (not now_air) and was_air:
            air_s = t - air_start[i][j]
            if t >= 1.0 and air_s >= 0.06:
              td_forces[i].append(float(f_pk[i, j]))
              pre_td_vz[i].append(float(prev_vz[i, j]))
              td_times[i][j].append(t)
              air_events[i].append(air_s)
              lift_events[i].append((zpk_foot[i][j] - z0_foot[i][j]) * 100.0)
          prev_in_air[i][j] = now_air
      prev_vz = w_vel_z

    env.close()

    scen_out: dict[str, Any] = {}
    for i, (label, _, _) in enumerate(scenarios):
      periods = []
      for j in range(4):
        ts = td_times[i][j]
        for k in range(1, len(ts)):
          dt_step = ts[k] - ts[k - 1]
          if 0.15 <= dt_step <= 2.0:
            periods.append(dt_step)
      f_p95 = float(np.percentile(td_forces[i], 95)) if td_forces[i] else 0.0
      vz_p95 = float(np.percentile([-v for v in pre_td_vz[i]], 95)) if pre_td_vz[i] else 0.0
      scen_out[label] = {
        "vx_mae": round(float(np.mean(vx_errs[i])), 4),
        "vy_mae": round(float(np.mean(vy_errs[i])), 4),
        "wz_mae": round(float(np.mean(wz_errs[i])), 4),
        "td_n": len(td_forces[i]),
        "td_force_p95_n": round(f_p95, 1),
        "pred_physx_p95_n": round(f_p95 * PHYSX_IMPACT_RATIO, 1),
        "pre_td_vz_p95_mps": round(vz_p95, 3),
        "step_period_p50_s": round(float(np.median(periods)), 3) if periods else None,
        "air_p50_s": round(float(np.median(air_events[i])), 3) if air_events[i] else None,
        "lift_p50_cm": round(float(np.median(lift_events[i])), 2) if lift_events[i] else None,
        "hip_in_p95_deg": round(float(np.percentile(hip_in_vals[i], 95)), 2) if hip_in_vals[i] else 0.0,
        "calf_err_rad": round(float(np.mean(calf_err_vals[i])), 4) if calf_err_vals[i] else 0.0,
        "hip_heat_w": round(float(np.mean(hip_heat_vals[i])), 3) if hip_heat_vals[i] else 0.0,
      }
    by_fric[f"mu_{mu:.1f}"] = scen_out

  # Compute concise headline summary.
  m10 = by_fric.get("mu_1.0", {})
  m15 = by_fric.get("mu_1.5", m10)
  step_f_p95 = max(
    m10.get("STR_0.5", {}).get("td_force_p95_n", 0.0),
    m10.get("COMBO_FAST", {}).get("td_force_p95_n", 0.0),
    m10.get("TURN_1.8", {}).get("td_force_p95_n", 0.0),
  )
  combo_f_p95 = m10.get("COMBO_FAST", {}).get("td_force_p95_n", 0.0)
  st_f_p95 = m10.get("FWD_1.0", {}).get("td_force_p95_n", 0.0)
  step_lifts = [
    m10.get(k, {}).get("lift_p50_cm")
    for k in ("wzn_slow", "STR_0.5", "TURN_1.8", "COMBO_FAST")
    if m10.get(k, {}).get("lift_p50_cm") is not None
  ]
  step_lift_min = round(min(step_lifts), 2) if step_lifts else None
  step_lift_p50 = round(float(np.median(step_lifts)), 2) if step_lifts else None
  summary = {
    "ckpt": str(ckpt_path),
    "mu15_wz_mae_combo": m15.get("COMBO_FAST", {}).get("wz_mae", 9.9),
    "mu15_vx_mae_combo": m15.get("COMBO_FAST", {}).get("vx_mae", 9.9),
    "mu15_wz_mae_turn": m15.get("TURN_1.8", {}).get("wz_mae", 9.9),
    "mu10_step_td_p95_n": round(step_f_p95, 1),
    "mu10_combo_td_p95_n": round(combo_f_p95, 1),
    "pred_physx_step_n": round(step_f_p95 * PHYSX_IMPACT_RATIO, 1),
    "mu10_straight_td_p95_n": round(st_f_p95, 1),
    "pred_physx_straight_n": round(st_f_p95 * PHYSX_IMPACT_RATIO, 1),
    "period_slow_s": m10.get("wzn_slow", {}).get("step_period_p50_s"),
    "period_combo_s": m10.get("COMBO_FAST", {}).get("step_period_p50_s"),
    "step_lift_min_cm": step_lift_min,
    "step_lift_p50_cm": step_lift_p50,
    "straight_air_s": m10.get("FWD_1.0", {}).get("air_p50_s"),
    "straight_lift_cm": m10.get("FWD_1.0", {}).get("lift_p50_cm"),
    "hip_in_p95_straight_deg": m10.get("FWD_1.0", {}).get("hip_in_p95_deg", 0.0),
    "hip_in_p95_combo_deg": m10.get("COMBO_FAST", {}).get("hip_in_p95_deg", 0.0),
    "calf_err_rad": m10.get("COMBO_FAST", {}).get("calf_err_rad", 0.0),
    "hip_heat_straight_w": m10.get("FWD_1.0", {}).get("hip_heat_w", 0.0),
    "by_friction": by_fric,
  }
  return summary


def evaluate_rough_240env(
  ckpt_path: Path,
  device: str = "cuda:0",
  phase_s: float = 3.5,
) -> dict[str, Any]:
  """240-env all-levels rough diagnostic (6 terrains x 10 rows x 4 envs) across 4 mini-phases:
  `fwd (+0.8)`, `bwd (-0.8)`, `strafe_turn (vy=0.4, wz=1.0)`, `stand (0.0)`.
  Measures survival, vx/vy/wz MAE, stand drift, unwanted body contact time, and fwd/bwd stair progress."""
  import torch
  import mjlab_playground  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  phases = [
    ("fwd", (0.8, 0.0, 0.0)),
    ("bwd", (-0.8, 0.0, 0.0)),
    ("strafe_turn", (0.0, 0.4, 1.0)),
    ("stand", (0.0, 0.0, 0.0)),
  ]

  env_cfg = load_env_cfg(STAGE2_TASK, play=True)
  env_cfg.scene.num_envs = 240
  env_cfg.scene.terrain.num_envs = 240
  env_cfg.episode_length_s = phase_s + 2.0
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  rl_cfg = load_rl_cfg(STAGE2_TASK)
  vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
  actor = _load_actor_for_env(vec_env, rl_cfg, ckpt_path, device)

  terrain = env.scene.terrain
  subs = list(env_cfg.scene.terrain.terrain_generator.sub_terrains.keys())
  n_cols = len(subs)
  n_rows = env_cfg.scene.terrain.terrain_generator.num_rows
  assert n_cols * n_rows * 4 == 240, (n_cols, n_rows)

  types = torch.arange(240, device=device) // (n_rows * 4)
  rows = (torch.arange(240, device=device) // 4) % n_rows
  terrain.terrain_types[:] = types
  terrain.terrain_levels[:] = rows
  terrain.env_origins[:] = terrain.terrain_origins[rows, types]

  robot = env.scene["robot"]
  cmd_term = env.command_manager.get_term("twist")
  dt = env.step_dt
  n_steps = int(round(phase_s / dt))
  track_warmup_s = 0.8
  stand_warmup_s = 0.5

  contact_sensors = []
  for s_name in ("thigh_ground_touch", "shank_ground_touch", "trunk_ground_touch"):
    try:
      contact_sensors.append(env.scene[s_name])
    except (KeyError, AttributeError):
      pass

  vx_err_sum = torch.zeros(240, device=device)
  vy_err_sum = torch.zeros(240, device=device)
  wz_err_sum = torch.zeros(240, device=device)
  track_steps = torch.zeros(240, device=device)
  contact_time = torch.zeros(240, device=device)
  surv_sum = torch.zeros(240, device=device)
  stand_drift = torch.zeros(240, device=device)
  min_h_global = torch.full((240,), 10.0, device=device)
  phase_stats: dict[str, dict[str, torch.Tensor]] = {}

  for p_name, (vx_cmd, vy_cmd, wz_cmd) in phases:
    terrain.terrain_types[:] = types
    terrain.terrain_levels[:] = rows
    terrain.env_origins[:] = terrain.terrain_origins[rows, types]
    obs, _ = vec_env.reset()

    start_pos = robot.data.root_link_pos_w.clone()
    q0 = robot.data.root_link_quat_w
    yaw0 = torch.atan2(
      2.0 * (q0[:, 0] * q0[:, 3] + q0[:, 1] * q0[:, 2]),
      1.0 - 2.0 * (q0[:, 2] * q0[:, 2] + q0[:, 3] * q0[:, 3]),
    )
    fwd_dir = torch.stack([torch.cos(yaw0), torch.sin(yaw0)], dim=1)
    cmd_sgn = 1.0 if vx_cmd >= 0.0 else -1.0

    survived = torch.ones(240, dtype=torch.bool, device=device)
    max_prog = torch.full((240,), -1e3, device=device)
    max_dz = torch.full((240,), -1e3, device=device)
    stand_ref_xy: torch.Tensor | None = None
    is_stand = p_name == "stand"

    for st in range(n_steps):
      cmd_term.vel_command_b[:, 0] = vx_cmd
      cmd_term.vel_command_b[:, 1] = vy_cmd
      cmd_term.vel_command_b[:, 2] = wz_cmd
      if hasattr(cmd_term, "is_standing_env"):
        cmd_term.is_standing_env[:] = is_stand
      with torch.no_grad():
        act = actor(obs)
      obs, _, _, _ = vec_env.step(act)
      t = (st + 1) * dt
      fell = env.termination_manager.get_term("fell_over")
      survived &= ~fell

      pos = robot.data.root_link_pos_w
      delta_xy = pos[:, :2] - start_pos[:, :2]
      signed_prog = (delta_xy * fwd_dir).sum(dim=1) * cmd_sgn
      dz = pos[:, 2] - start_pos[:, 2]
      max_prog = torch.where(survived, torch.maximum(max_prog, signed_prog), max_prog)
      max_dz = torch.where(survived, torch.maximum(max_dz, dz), max_dz)

      scan = env.scene["terrain_scan"].data
      gz = torch.median(scan.hit_pos_w[:, :, 2], dim=1).values
      rel_h = pos[:, 2] - gz
      min_h_global = torch.where(survived, torch.minimum(min_h_global, rel_h), min_h_global)

      if contact_sensors:
        touched = torch.zeros(240, dtype=torch.bool, device=device)
        for cs in contact_sensors:
          touched |= (cs.data.found > 0).any(dim=1)
        contact_time += (touched & survived).float() * dt

      if is_stand and t >= stand_warmup_s:
        if stand_ref_xy is None:
          stand_ref_xy = pos[:, :2].clone()
        drift_now = torch.norm(pos[:, :2] - stand_ref_xy, dim=1)
        stand_drift = torch.where(survived, torch.maximum(stand_drift, drift_now), stand_drift)

      if t >= track_warmup_s:
        lin_v = robot.data.root_link_lin_vel_b
        ang_v = robot.data.root_link_ang_vel_b
        sf = survived.float()
        vx_err_sum += torch.where(survived, (lin_v[:, 0] - vx_cmd).abs(), torch.zeros_like(sf))
        vy_err_sum += torch.where(survived, (lin_v[:, 1] - vy_cmd).abs(), torch.zeros_like(sf))
        wz_err_sum += torch.where(survived, (ang_v[:, 2] - wz_cmd).abs(), torch.zeros_like(sf))
        track_steps += sf

    surv_sum += survived.float()
    max_prog = torch.where(max_prog < -1e2, torch.zeros_like(max_prog), max_prog)
    max_dz = torch.where(max_dz < -1e2, torch.zeros_like(max_dz), max_dz)
    phase_stats[p_name] = {"prog": max_prog, "dz": max_dz, "surv": survived.float()}

  env.close()

  n_ph = float(len(phases))
  per_terrain: dict[str, Any] = {}
  for c, name in enumerate(subs):
    m = types == c
    denom = track_steps[m].clamp(min=1.0)
    fwd_prog = float(phase_stats["fwd"]["prog"][m].mean().item())
    bwd_prog = float(phase_stats["bwd"]["prog"][m].mean().item())
    fwd_dz = float(phase_stats["fwd"]["dz"][m].mean().item())
    bwd_dz = float(phase_stats["bwd"]["dz"][m].mean().item())
    per_terrain[name] = {
      "surv_pct": round(float((surv_sum[m] / n_ph).mean().item()) * 100.0, 1),
      "prog_m": round(fwd_prog, 2),
      "fwd_prog_m": round(fwd_prog, 2),
      "bwd_prog_m": round(bwd_prog, 2),
      "max_dz_m": round(fwd_dz, 3),
      "fwd_dz_m": round(fwd_dz, 3),
      "bwd_dz_m": round(bwd_dz, 3),
      "min_h_p10_m": round(float(torch.quantile(min_h_global[m], 0.10).item()), 3),
      "vx_mae": round(float((vx_err_sum[m] / denom).mean().item()), 3),
      "vy_mae": round(float((vy_err_sum[m] / denom).mean().item()), 3),
      "wz_mae": round(float((wz_err_sum[m] / denom).mean().item()), 3),
      "stand_drift_m": round(float(stand_drift[m].mean().item()), 3),
      "unwanted_contact_s": round(float(contact_time[m].mean().item()), 3),
    }
  return {"ckpt": str(ckpt_path), "per_terrain": per_terrain}


def _score_stage1(m: dict[str, Any]) -> float:
  """Higher is better: balances soft landing <= 185N, cadence 0.50-0.60s, yaw/vx tracking, hip & heat."""
  score = 100.0
  # Impact force penalty (target MuJoCo TD P95 <= 180N -> PhysX <= 333N)
  f_step = m["mu10_step_td_p95_n"]
  score -= max(0.0, f_step - 180.0) * 0.25
  f_st = m["mu10_straight_td_p95_n"]
  score -= max(0.0, f_st - 175.0) * 0.15
  # Cadence penalty (target 0.52..0.60s)
  for k in ("period_slow_s", "period_combo_s"):
    p = m.get(k)
    if p is None:
      score -= 10.0
    elif p < 0.45:
      score -= (0.45 - p) * 60.0
    elif p > 0.62:
      score -= (p - 0.62) * 80.0
  # Step lift height across slow/med/fast turns (target >= 1.55 cm inside [1.5, 6.0] cm)
  sl_p50 = m.get("step_lift_p50_cm")
  sl_min = m.get("step_lift_min_cm")
  if sl_p50 is None or sl_min is None:
    score -= 12.0
  else:
    if sl_p50 < 1.55:
      score -= (1.55 - sl_p50) * 20.0
    if sl_min < 1.45:
      score -= (1.45 - sl_min) * 15.0
    if sl_p50 > 5.5:
      score -= (sl_p50 - 5.5) * 15.0
  # Straight air & lift
  air = m.get("straight_air_s")
  if air is None or air < 0.14 or air > 0.34:
    score -= 8.0
  lift = m.get("straight_lift_cm")
  if lift is None or lift < 1.8 or lift > 5.5:
    score -= 8.0
  # High-friction tracking
  score -= m["mu15_wz_mae_combo"] * 35.0
  score -= m["mu15_vx_mae_combo"] * 35.0
  score -= m["mu15_wz_mae_turn"] * 25.0
  # Hip inward, calf pose & sustained hip heat
  score -= max(0.0, m["hip_in_p95_straight_deg"] - 3.5) * 4.0
  score -= max(0.0, m["hip_in_p95_combo_deg"] - 10.0) * 2.5
  score -= max(0.0, m.get("calf_err_rad", 0.0) - 0.18) * 15.0
  score -= max(0.0, m["hip_heat_straight_w"] - 1.0) * 10.0
  return round(score, 2)


def screen_stage1(
  run_dir: Path,
  out_dir: Path,
  requested_steps: list[int] | None = None,
  device: str = "cuda:0",
  save_winner: bool = True,
) -> tuple[Path, dict[str, Any]]:
  ckpts = _list_checkpoints(run_dir, requested_steps)
  assert ckpts, f"No checkpoints found in {run_dir}"
  results = []
  print(f"\n=== STAGE-1 SCREENING ({len(ckpts)} ckpts from {run_dir.name}) ===", flush=True)
  for ck in ckpts:
    m = evaluate_flat_checkpoint(STAGE1_TASK, ck, device=device)
    m["composite_score"] = _score_stage1(m)
    results.append(m)
    print(
      f"  {ck.name:14s} | score={m['composite_score']:6.2f} | "
      f"TD_P95={m['mu10_step_td_p95_n']:5.1f}N (cmb={m['mu10_combo_td_p95_n']:5.1f}N, PhysX~{m['pred_physx_step_n']:5.1f}N) "
      f"st={m['mu10_straight_td_p95_n']:5.1f}N | "
      f"T_slow={m['period_slow_s']}s T_cmb={m['period_combo_s']}s | "
      f"step_h={m['step_lift_min_cm']}/{m['step_lift_p50_cm']}cm | "
      f"air={m['straight_air_s']}s lift={m['straight_lift_cm']}cm | "
      f"mu1.5 wz={m['mu15_wz_mae_combo']:.3f} vx={m['mu15_vx_mae_combo']:.3f} | "
      f"hip_in={m['hip_in_p95_straight_deg']:.1f}/{m['hip_in_p95_combo_deg']:.1f}deg calf={m['calf_err_rad']:.3f} heat={m['hip_heat_straight_w']:.2f}W",
      flush=True,
    )

  results.sort(key=lambda r: r["composite_score"], reverse=True)
  best = results[0]
  best_src = Path(best["ckpt"])
  print(f"[stage1] WINNER: {best_src.name} (score={best['composite_score']})", flush=True)

  # Run deterministic check-gait on winner.
  _run_cmd([str(VENV_PYTHON), str(REPO_ROOT / "tools" / "clean_ops.py"), "check-gait", STAGE1_TASK, str(best_src)])

  if not save_winner:
    return best_src, {"winner": best, "candidates": results}

  out_dir.mkdir(parents=True, exist_ok=True)
  dst = out_dir / "flat_clean_stage1_best.pt"
  shutil.copy2(best_src, dst)
  meta = {
    "stage": 1,
    "task": STAGE1_TASK,
    "source_ckpt": str(best_src.resolve()),
    "run_dir": str(run_dir.resolve()),
    "saved_at": datetime.now().isoformat(timespec="seconds"),
    "winner_metrics": best,
    "all_candidates": results,
  }
  (out_dir / "flat_clean_stage1_best.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  print(f"[stage1] Saved winner -> {dst}", flush=True)
  return dst, meta


def screen_stage2(
  run_dir: Path,
  out_dir: Path,
  requested_steps: list[int] | None = None,
  device: str = "cuda:0",
  save_winner: bool = True,
) -> tuple[Path, dict[str, Any]]:
  ckpts = _list_checkpoints(run_dir, requested_steps)
  assert ckpts, f"No checkpoints found in {run_dir}"
  results = []
  print(f"\n=== STAGE-2 SCREENING ({len(ckpts)} ckpts from {run_dir.name}) ===", flush=True)
  for ck in ckpts:
    mf = evaluate_flat_checkpoint(STAGE1_TASK, ck, device=device)
    mr = evaluate_rough_240env(ck, device=device)
    pt = mr["per_terrain"]
    rough_surv = sum(v["surv_pct"] for v in pt.values()) / max(len(pt), 1)
    su = pt.get("stairs_up", {})
    sd = pt.get("stairs_down", {})
    s1 = _score_stage1(mf)
    flat_pen = (
      max(0.0, mf["hip_in_p95_straight_deg"] - 3.8) * 4.0
      + max(0.0, mf["hip_heat_straight_w"] - 1.0) * 10.0
    )
    nonflat = [v for k, v in pt.items() if k != "flat"]
    nf_vx = sum(v.get("vx_mae", 0.0) for v in nonflat) / max(len(nonflat), 1)
    nf_vy = sum(v.get("vy_mae", 0.0) for v in nonflat) / max(len(nonflat), 1)
    nf_wz = sum(v.get("wz_mae", 0.0) for v in nonflat) / max(len(nonflat), 1)
    nf_contact = sum(v.get("unwanted_contact_s", 0.0) for v in nonflat) / max(len(nonflat), 1)
    nf_drift = sum(v.get("stand_drift_m", 0.0) for v in nonflat) / max(len(nonflat), 1)
    rough_score = (
      rough_surv
      + 8.0 * su.get("fwd_prog_m", su.get("prog_m", 0.0))
      + 8.0 * su.get("bwd_prog_m", 0.0)
      + 12.0 * max(0.0, su.get("fwd_dz_m", su.get("max_dz_m", 0.0)))
      + 12.0 * max(0.0, su.get("bwd_dz_m", 0.0))
      - 30.0 * nf_vx
      - 35.0 * nf_vy
      - 20.0 * nf_wz
      - 6.0 * nf_contact
      - 25.0 * nf_drift
    )
    comp = round(0.45 * (s1 - flat_pen) + 0.55 * rough_score, 2)
    entry = {"ckpt": str(ck), "composite_score": comp, "flat": mf, "rough_240env": pt}
    results.append(entry)
    print(
      f"  {ck.name:14s} | comp={comp:6.2f} | flat_s={s1:5.1f} TD={mf['mu10_step_td_p95_n']:5.1f}N "
      f"hip={mf['hip_in_p95_straight_deg']:.1f}deg heat={mf['hip_heat_straight_w']:.2f}W | "
      f"surv={rough_surv:5.1f}% nf_mae=({nf_vx:.3f},{nf_vy:.3f},{nf_wz:.3f}) "
      f"ct={nf_contact:.2f}s drift={nf_drift:.3f}m | "
      f"stairs_up: surv={su.get('surv_pct')}% fwd={su.get('fwd_prog_m')}m/{su.get('fwd_dz_m')}m "
      f"bwd={su.get('bwd_prog_m')}m/{su.get('bwd_dz_m')}m | "
      f"stairs_dn: surv={sd.get('surv_pct')}% h_p10={sd.get('min_h_p10_m')}m",
      flush=True,
    )

  results.sort(key=lambda r: r["composite_score"], reverse=True)
  best = results[0]
  best_src = Path(best["ckpt"])
  print(f"[stage2] WINNER: {best_src.name} (comp={best['composite_score']})", flush=True)
  _run_cmd([str(VENV_PYTHON), str(REPO_ROOT / "tools" / "clean_ops.py"), "check-gait", STAGE2_TASK, str(best_src)])

  if not save_winner:
    return best_src, {"winner": best, "candidates": results}

  out_dir.mkdir(parents=True, exist_ok=True)
  dst = out_dir / "rough_clean_stage2_best.pt"
  shutil.copy2(best_src, dst)
  meta = {
    "stage": 2,
    "task": STAGE2_TASK,
    "source_ckpt": str(best_src.resolve()),
    "run_dir": str(run_dir.resolve()),
    "saved_at": datetime.now().isoformat(timespec="seconds"),
    "winner_metrics": best,
    "all_candidates": results,
  }
  (out_dir / "rough_clean_stage2_best.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  print(f"[stage2] Saved winner -> {dst}", flush=True)
  return dst, meta


def main() -> int:
  ap = argparse.ArgumentParser(description="Go2W Clean 2-Stage Training & Screening Pipeline")
  ap.add_argument("--stage", choices=("1", "2", "all"), default="all")
  ap.add_argument("--tag", default="v11_clean")
  ap.add_argument("--stage1-iters", type=int, default=8500)
  ap.add_argument("--stage2-iters", type=int, default=6001)
  ap.add_argument("--stage1-ckpt", type=str, default=None)
  ap.add_argument("--out-dir", type=str, default="checkpoints/clean_v11_pipeline")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--save-interval", type=int, default=500)
  ap.add_argument("--device", type=str, default="cuda:0")
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--screen-stage1", type=str, default=None, help="Run Stage-1 screening only on existing run_dir")
  ap.add_argument("--screen-stage2", type=str, default=None, help="Run Stage-2 screening only on existing run_dir")
  ap.add_argument("--ckpts", type=int, nargs="*", default=None, help="Specific model step numbers to screen")
  ap.add_argument("--no-save", action="store_true", help="Do not overwrite stage*_best.pt during standalone screen")
  args = ap.parse_args()

  out_dir = (REPO_ROOT / args.out_dir).resolve()

  if args.screen_stage1:
    screen_stage1(
      Path(args.screen_stage1).resolve(), out_dir,
      requested_steps=args.ckpts, device=args.device, save_winner=not args.no_save,
    )
    return 0
  if args.screen_stage2:
    screen_stage2(
      Path(args.screen_stage2).resolve(), out_dir,
      requested_steps=args.ckpts, device=args.device, save_winner=not args.no_save,
    )
    return 0

  stage1_best = Path(args.stage1_ckpt).resolve() if args.stage1_ckpt else (out_dir / "flat_clean_stage1_best.pt")

  # ---- STAGE 1 ----
  if args.stage in ("1", "all"):
    s1_run_name = f"flat_clean_{args.tag}"
    s1_log = REPO_ROOT / "logs" / "rsl_rl" / f"{s1_run_name}.log"
    s1_cmd = [
      str(VENV_TRAIN), STAGE1_TASK,
      "--env.scene.num-envs", str(args.num_envs),
      "--agent.run-name", s1_run_name,
      "--agent.max-iterations", str(args.stage1_iters),
      "--agent.save-interval", str(args.save_interval),
      "--agent.seed", str(args.seed),
      "--agent.logger", "tensorboard",
    ]
    print(f"\n[pipeline] === STAGE 1: From-Scratch Flat Clean ({args.stage1_iters} iters) ===", flush=True)
    rc = _run_cmd(s1_cmd, log_path=s1_log, dry_run=args.dry_run)
    if rc != 0:
      print(f"[pipeline] Stage-1 training failed with exit code {rc}", file=sys.stderr)
      return rc
    if args.dry_run:
      print(f"[pipeline] DRY-RUN: would screen {s1_run_name} -> {stage1_best}", flush=True)
    else:
      run_dir = _find_latest_run_dir(STAGE1_EXP, s1_run_name)
      assert run_dir is not None, f"Could not locate Stage-1 run dir for {s1_run_name}"
      stage1_best, _ = screen_stage1(run_dir, out_dir, requested_steps=args.ckpts, device=args.device)

  # ---- STAGE 2 ----
  if args.stage in ("2", "all"):
    if not args.dry_run and not stage1_best.is_file():
      raise FileNotFoundError(f"Stage-1 checkpoint not found: {stage1_best}")
    ws_run_name = f"warmstart_{args.tag}"
    ws_dir = REPO_ROOT / "logs" / "rsl_rl" / STAGE2_EXP / ws_run_name
    ws_ckpt_name = "model_stage1_ws.pt"
    ws_path = ws_dir / ws_ckpt_name
    ws_cmd = [
      str(VENV_PYTHON), str(REPO_ROOT / "tools" / "warmstart_ckpt.py"),
      str(stage1_best), "--task", STAGE2_TASK, "--out", str(ws_path),
    ]
    print("\n[pipeline] === STAGE 2A: Warmstart Critic Expansion (89 -> 277) ===", flush=True)
    rc = _run_cmd(ws_cmd, dry_run=args.dry_run)
    if rc != 0:
      print(f"[pipeline] warmstart_ckpt.py failed with exit code {rc}", file=sys.stderr)
      return rc

    s2_run_name = f"rough_clean_{args.tag}"
    s2_log = REPO_ROOT / "logs" / "rsl_rl" / f"{s2_run_name}.log"
    s2_cmd = [
      str(VENV_TRAIN), STAGE2_TASK,
      "--env.scene.num-envs", str(args.num_envs),
      "--agent.run-name", s2_run_name,
      "--agent.max-iterations", str(args.stage2_iters),
      "--agent.save-interval", str(args.save_interval),
      "--agent.seed", str(args.seed),
      "--agent.logger", "tensorboard",
      "--agent.resume", "True",
      "--agent.load-run", ws_run_name,
      "--agent.load-checkpoint", ws_ckpt_name,
      "--agent.algorithm.teacher-ckpt", str(stage1_best),
    ]
    print(f"\n[pipeline] === STAGE 2B: Single-Ramp Rough Clean TeacherAnchorPPO (+{args.stage2_iters} iters) ===", flush=True)
    rc = _run_cmd(s2_cmd, log_path=s2_log, dry_run=args.dry_run)
    if rc != 0:
      print(f"[pipeline] Stage-2 training failed with exit code {rc}", file=sys.stderr)
      return rc
    if args.dry_run:
      print(f"[pipeline] DRY-RUN: would screen {s2_run_name} -> {out_dir / 'rough_clean_stage2_best.pt'}", flush=True)
    else:
      run_dir = _find_latest_run_dir(STAGE2_EXP, s2_run_name)
      assert run_dir is not None, f"Could not locate Stage-2 run dir for {s2_run_name}"
      screen_stage2(run_dir, out_dir, requested_steps=args.ckpts, device=args.device)

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
