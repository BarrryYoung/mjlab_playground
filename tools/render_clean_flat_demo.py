#!/usr/bin/env python3
"""Render a 29-second multi-scenario demo video for Stage-1 Go2W Flat-Clean Best.

Scenarios (deterministic, Real-ID friction, plane ground, 12 orthogonal rewards):
  1. Stand Still (3.5s): zero wheel drift, quiet upright posture
  2. Fast Straight (1.0 m/s, 8.0s): two full 3.4s periods of alternating FL+RR <-> FR+RL hip-release
  3. Slow Cruise (+0.4) -> Reverse (-0.8) (7.0s): symmetrical unload forward & reverse
  4. Pure Lateral Strafe (+0.5 <-> -0.5 m/s, 5.0s)
  5. Fast In-Place Spin (1.8 rad/s) & Omni Arc (5.5s)

Usage:
  MUJOCO_GL=egl .venv/bin/python tools/render_clean_flat_demo.py [ckpt.pt] [out.mp4]
"""
from __future__ import annotations

import contextlib
import inspect
import io
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import mjlab_playground  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.models import MLPModel

from mjlab_playground.velocity import mdp

TASK = "Playground-Velocity-Flat-Clean-Unitree-Go2W"


def _load_actor(vec_env, rl_cfg, ckpt_path: Path, device: str):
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


def _overlay_label(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
  try:
    from PIL import Image, ImageDraw, ImageFont
  except ImportError:
    return frame
  img = Image.fromarray(frame)
  draw = ImageDraw.Draw(img, "RGBA")
  try:
    f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
  except OSError:
    f1 = f2 = ImageFont.load_default()
  w = max(500, int(max(draw.textlength(title, font=f1), draw.textlength(subtitle, font=f2))) + 40)
  draw.rounded_rectangle([(18, 16), (18 + w, 76)], radius=8, fill=(15, 18, 24, 175))
  draw.text((30, 24), title, fill=(245, 248, 252, 255), font=f1)
  draw.text((30, 50), subtitle, fill=(170, 210, 255, 255), font=f2)
  return np.asarray(img)


def main() -> int:
  ckpt = Path(
    sys.argv[1] if len(sys.argv) > 1 else "checkpoints/clean_final/flat_clean_best.pt"
  ).resolve()
  out = Path(
    sys.argv[2] if len(sys.argv) > 2 else "logs/videos/clean_flat_best_demo.mp4"
  ).resolve()
  out.parent.mkdir(parents=True, exist_ok=True)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  cfg.episode_length_s = 1e6
  cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
  cfg.events.pop("push_robot", None)
  cfg.events.pop("rear_toe_random", None)
  cfg.observations["actor"].enable_corruption = False
  cfg.viewer.env_idx = 0
  cfg.viewer.max_extra_envs = 0
  cfg.viewer.distance = 2.35
  cfg.viewer.elevation = -14.0
  cfg.viewer.azimuth = 115.0
  cfg.viewer.width, cfg.viewer.height = 960, 540

  with contextlib.redirect_stdout(io.StringIO()):
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  rl_cfg = load_rl_cfg(TASK)
  vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
  actor = _load_actor(vec, rl_cfg, ckpt, device)

  robot = env.scene["robot"]
  term = env.command_manager.get_term("twist")
  hip_ids = [robot.joint_names.index(f"{leg}_hip_joint") for leg in ("FR", "FL", "RR", "RL")]
  side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
  dt = env.step_dt
  render_stride = 2  # 50 Hz sim -> 25 fps crisp video
  fps = int(round(1.0 / (dt * render_stride)))

  # (title, dur_s, cmd_fn(t) -> (vx, vy, wz), dist, az, elev)
  scenarios = [
    ("1/5 Stand Still · Zero Wheel Drift", 3.5, lambda t: (0.0, 0.0, 0.0), 2.2, 132.0, -16.0),
    ("2/5 Fast Straight (1.0 m/s) · 1-2 Alternating Hip-Release", 8.0, lambda t: (1.0, 0.0, 0.0), 2.35, 110.0, -13.0),
    (
      "3/5 Slow Cruise (+0.4) -> Reverse (-0.8) · Symmetrical Unload", 7.0,
      lambda t: (0.4, 0.0, 0.0) if t < 3.2 else (-0.8, 0.0, 0.0), 2.4, 105.0, -14.0,
    ),
    (
      "4/5 Pure Lateral Strafe (+0.5 <-> -0.5 m/s)", 5.0,
      lambda t: (0.0, 0.5, 0.0) if t < 2.5 else (0.0, -0.5, 0.0), 2.4, 148.0, -18.0,
    ),
    (
      "5/5 Fast In-Place Spin (1.8 rad/s) & Omni Arc", 5.5,
      lambda t: (0.0, 0.0, 1.8) if t < 2.5 else (0.85, 0.25, -1.0), 2.5, 135.0, -20.0,
    ),
  ]

  cmd_proc = subprocess.Popen(
    [
      "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", "960x540", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
      "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
      "-movflags", "+faststart", str(out),
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
  )
  assert cmd_proc.stdin is not None
  total_frames = 0

  for title, dur_s, cmd_fn, dist, az, elev in scenarios:
    if getattr(env, "_offline_renderer", None) is not None:
      env._offline_renderer._cam.distance = dist
      env._offline_renderer._cam.azimuth = az
      env._offline_renderer._cam.elevation = elev
    vec.reset()
    st = robot.data.default_root_state.clone()
    st[:, 0:2] = 0.0
    st[:, 7:] = 0.0
    robot.write_root_state_to_sim(st)
    robot.write_joint_state_to_sim(
      robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
    )
    vx0, vy0, wz0 = cmd_fn(0.0)
    term.vel_command_b[:, 0] = vx0
    term.vel_command_b[:, 1] = vy0
    term.vel_command_b[:, 2] = wz0
    if hasattr(term, "time_left"):
      term.time_left[:] = 1e6
    if hasattr(term, "is_standing_env"):
      term.is_standing_env[:] = (vx0 == 0.0 and vy0 == 0.0 and wz0 == 0.0)
    env.sim.forward()
    env.observation_manager.reset()
    obs = vec.get_observations()

    n_steps = int(round(dur_s / dt))
    hip_in_peak = 0.0
    with torch.no_grad():
      for step_i in range(n_steps):
        t = step_i * dt
        vx, vy, wz = cmd_fn(t)
        term.vel_command_b[:, 0] = vx
        term.vel_command_b[:, 1] = vy
        term.vel_command_b[:, 2] = wz
        if hasattr(term, "time_left"):
          term.time_left[:] = 1e6
        if hasattr(term, "is_standing_env"):
          term.is_standing_env[:] = (vx == 0.0 and vy == 0.0 and wz == 0.0)
        act = actor(obs)
        obs, _, _, _ = vec.step(act)
        if step_i % render_stride == 0:
          frame = env.render()
          if frame is not None:
            q_hip = robot.data.joint_pos[0, hip_ids] - robot.data.default_joint_pos[0, hip_ids]
            inward_deg = max(0.0, (-side * q_hip).max().item() * 57.2958)
            hip_in_peak = max(hip_in_peak, inward_deg)
            v_b = robot.data.root_link_lin_vel_b[0]
            w_b = robot.data.root_link_ang_vel_b[0]
            sub = (
              f"Flat-Clean Best (12r, 66.4%) | cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) "
              f"| vel=({v_b[0].item():+.2f},{v_b[1].item():+.2f},{w_b[2].item():+.2f}) "
              f"| hip_in={inward_deg:3.1f}° | t={t:3.1f}s"
            )
            frame = _overlay_label(frame, title, sub)
            cmd_proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            total_frames += 1
    dx, dy, dz = robot.data.root_link_pos_w[0].cpu().tolist()
    print(f"[video] rendered {title} ({dur_s:.1f}s) final=({dx:+.2f}, {dy:+.2f}, {dz:+.2f})m hip_in_peak={hip_in_peak:.1f}°", flush=True)

  cmd_proc.stdin.close()
  stderr = cmd_proc.stderr.read().decode("utf-8", errors="ignore") if cmd_proc.stderr else ""
  rc = cmd_proc.wait()
  env.close()
  if rc != 0:
    print(f"ffmpeg failed (rc={rc}):\n{stderr}", file=sys.stderr)
    return rc
  print(f"[video] wrote {out} ({total_frames} frames @ {fps} fps = {total_frames/fps:.1f}s, {out.stat().st_size/1e6:.2f} MB)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
