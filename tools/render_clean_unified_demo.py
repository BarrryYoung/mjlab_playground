#!/usr/bin/env python3
"""Render a 30-second multi-scenario demo video for the unified Go2W Rough-Clean policy.

Scenarios (all driven by ONE unified checkpoint, deterministic, Real-ID friction):
  1. Flat Straight (vx=0.9, 6.0s): periodic alternating FL+RR <-> FR+RL hip-release steps
  2. Flat Agile Omni (strafe + spin, 5.0s): vy=+0.45 -> wz=+1.6 -> vy=-0.45
  3. Slopes (hf_pyramid_slope_inv row 4, vx=0.75, 5.0s)
  4. Random Rough (random_rough row 4, vx=0.75, 5.0s)
  5. Stairs Up (stairs_down / inverted pit row 4, vx=0.70, 4.5s)
  6. Stairs Down (stairs_up / pyramid row 4, vx=0.70, 4.5s)

Usage:
  .venv/bin/python tools/render_clean_unified_demo.py <ckpt.pt> [out.mp4]
"""
from __future__ import annotations

import contextlib
import inspect
import io
import math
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

TASK = "Playground-Velocity-Rough-Clean-Anchor-Unitree-Go2W"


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
  if len(sys.argv) < 2:
    print(__doc__)
    return 1
  ckpt = Path(sys.argv[1]).resolve()
  out = Path(sys.argv[2] if len(sys.argv) > 2 else "logs/videos/clean_rough_unified_demo.mp4").resolve()
  out.parent.mkdir(parents=True, exist_ok=True)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 2
  cfg.scene.terrain.num_envs = 2
  cfg.episode_length_s = 1e6
  cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
  cfg.events.pop("push_robot", None)
  cfg.events.pop("rear_toe_random", None)
  cfg.observations["actor"].enable_corruption = False
  cfg.viewer.env_idx = 0
  cfg.viewer.max_extra_envs = 0
  cfg.viewer.distance = 2.6
  cfg.viewer.elevation = -18.0
  cfg.viewer.azimuth = 135.0
  cfg.viewer.width, cfg.viewer.height = 960, 540

  with contextlib.redirect_stdout(io.StringIO()):
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  rl_cfg = load_rl_cfg(TASK)
  vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
  actor = _load_actor(vec, rl_cfg, ckpt, device)

  terrain = env.scene.terrain
  robot = env.scene["robot"]
  subs = list(cfg.scene.terrain.terrain_generator.sub_terrains.keys())
  term = env.command_manager.get_term("twist")
  dt = env.step_dt
  render_stride = 2  # 50 Hz sim -> 25 fps crisp video
  fps = int(round(1.0 / (dt * render_stride)))

  # (label, terrain_col_name, row, duration_s, cmd_fn(t) -> (vx, vy, wz), x0, yaw_deg, azim, elev)
  scenarios = [
    ("1/6 Flat Straight · Alternating Hip-Release", "flat", 0, 6.0, lambda t: (0.9, 0.0, 0.0), 0.0, 0.0, 118.0, -14.0),
    (
      "2/6 Flat Omni · Strafe & Fast Turn", "flat", 0, 5.0,
      lambda t: (0.0, 0.45, 0.0) if t < 1.8 else ((0.0, 0.0, 1.6) if t < 3.4 else (0.0, -0.45, 0.0)),
      0.0, 0.0, 130.0, -20.0,
    ),
    ("3/6 Slope Traversal (Row 4)", "hf_pyramid_slope_inv", 4, 5.0, lambda t: (0.75, 0.0, 0.0), 0.0, 0.0, 120.0, -16.0),
    ("4/6 Random Rough (Row 4)", "random_rough", 4, 5.0, lambda t: (0.75, 0.0, 0.0), 0.0, 0.0, 120.0, -16.0),
    ("5/6 Stairs Climb (Inverted Pyramid, Row 1)", "stairs_down", 1, 5.5, lambda t: (0.95, 0.0, 0.0), 0.5, 0.0, 105.0, -14.0),
    ("6/6 Stairs Descent (Pyramid, Row 4)", "stairs_up", 4, 5.0, lambda t: (0.70, 0.0, 0.0), 0.7, 0.0, 105.0, -14.0),
  ]

  cmd_proc = subprocess.Popen(
    [
      "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
      "-s", "960x540", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
      "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
      "-movflags", "+faststart", str(out),
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
  )
  assert cmd_proc.stdin is not None
  total_frames = 0

  for title, col_name, row, dur_s, cmd_fn, x0, yaw_deg, az, elev in scenarios:
    col = subs.index(col_name)
    if getattr(env, "_offline_renderer", None) is not None:
      env._offline_renderer._cam.azimuth = az
      env._offline_renderer._cam.elevation = elev
    env.reset()
    terrain.terrain_types[:] = col
    terrain.terrain_levels[:] = row
    terrain.env_origins[:] = terrain.terrain_origins[row, col]
    st = robot.data.default_root_state.clone()
    st[:, :3] = terrain.env_origins + torch.tensor([x0, 0.0, 0.43], device=device)
    yaw = math.radians(yaw_deg)
    st[:, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device=device)
    st[:, 7:] = 0.0
    robot.write_root_state_to_sim(st)
    robot.write_joint_state_to_sim(
      robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
    )
    vec.reset()
    # Re-apply exact spawn tile and command state after vec.reset()
    terrain.terrain_types[:] = col
    terrain.terrain_levels[:] = row
    terrain.env_origins[:] = terrain.terrain_origins[row, col]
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
            sub = f"Unified Rough-Clean-Anchor (14 rewards) | cmd=({vx:+.2f}, {vy:+.2f}, {wz:+.2f}) | t={t:4.1f}s"
            frame = _overlay_label(frame, title, sub)
            cmd_proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            total_frames += 1
    dx, dy, dz = (robot.data.root_link_pos_w[0] - terrain.env_origins[0]).cpu().tolist()
    print(f"[video] rendered {title} ({dur_s:.1f}s) final_rel=({dx:+.2f}, {dy:+.2f}, {dz:+.2f})m", flush=True)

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
