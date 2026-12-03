"""Side-view mp4 of a Pit-task policy climbing the pit (11-27).

Env 0 on the pit row whose height is closest to H, at the pit centre facing +x,
vx = VX, vy = wz = 0, deterministic, no pushes; the camera tracks the base.

usage: python tools/pit_video.py <task> <ckpt.pt> <out.mp4>
env:   H (0.4 m)  VX (0.5)  T (10 s)  AZ (90)  ELEV (-10)  DIST (2.5)
       YAW_DEG (0: spawn heading, deg, + = to the left; 11-27 angled approach)
       Bar tasks (no "high_platform" column, 11-27 evening): the bar row closest
         to H, spawned X0 (1.0) m from the tile centre and shifted in y so the
         heading meets the +x face's middle, as tools/bar_eval.py
       FORCE_BIT (unset; 1: ledge_zone forced on everywhere on the pit, i.e. the
         climb button held with no riser near; see tools/bit_hold.py)
"""

import contextlib
import io
import math
import os
import sys
import types
from pathlib import Path

import mediapy
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gait_bench as gb  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers import TerminationTermCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import mjlab_playground  # noqa: E402, F401
from mjlab_playground.velocity import mdp  # noqa: E402

D = "cuda:0"
gb.DEVICE = D
H = float(os.environ.get("H", "0.4"))
VX = float(os.environ.get("VX", "0.5"))
T = float(os.environ.get("T", "10"))
YAW = math.radians(float(os.environ.get("YAW_DEG", "0")))

task, ck, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = 2
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
cfg.viewer.env_idx = 0
cfg.viewer.max_extra_envs = 0
cfg.viewer.distance = float(os.environ.get("DIST", "2.5"))
cfg.viewer.elevation = float(os.environ.get("ELEV", "-10"))
cfg.viewer.azimuth = float(os.environ.get("AZ", "90"))
cfg.viewer.height, cfg.viewer.width = 480, 640
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D, render_mode="rgb_array")
terrain = env.scene.terrain
robot = env.scene["robot"]
subs = cfg.scene.terrain.terrain_generator.sub_terrains
BAR = "high_platform" not in subs
if BAR:
  col = list(subs).index("bar")
  h_rows = torch.tensor([subs["bar"].h0 + subs["bar"].dh * r for r in range(terrain.terrain_origins.shape[0])])
else:
  col = list(subs).index("high_platform")
  h_rows = -terrain.terrain_origins[:, col, 2] / 2
row = int(torch.argmin((h_rows - H).abs()))
term = env.command_manager.get_term("twist")
if os.environ.get("FORCE_BIT"):
  from mjlab_playground.velocity.config.go2w_ledge import ledge_mdp

  ledge_mdp.ledge_zone = lambda env_, **kw: ledge_mdp.terrain_in(env_, ledge_mdp.LEDGE_TERRAINS)


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = VX
  self.vel_command_b[ids, 1:] = 0.0
  self.is_heading_env[ids] = False
  self.is_standing_env[ids] = False
  if hasattr(self, "straight"):
    self.straight[ids] = True
  self.vel_command_w[ids] = self.vel_command_b[ids]


term._resample_command = types.MethodType(_fixed, term)
policy = gb._load_policy(ck)

env.reset()
N = env.num_envs
terrain.terrain_types[:] = col
terrain.terrain_levels[:] = row
terrain.env_origins[:] = terrain.terrain_origins[row, col]
st = robot.data.default_root_state.clone()
st[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, 0.42], device=D)
if BAR:
  x0 = float(os.environ.get("X0", "1.0"))
  st[:, 0] += x0
  st[:, 1] += -(2.0 - x0) * math.tan(YAW)
st[:, 3:7] = torch.tensor([math.cos(YAW / 2), 0.0, 0.0, math.sin(YAW / 2)], device=D)
st[:, 7:] = 0.0
robot.write_root_state_to_sim(st)
robot.write_joint_state_to_sim(
  robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
)
term._resample_command(torch.arange(N, device=D))
obs, *_ = env.step(torch.zeros(N, env.action_manager.total_action_dim, device=D))

frames = []
with torch.no_grad():
  for _ in range(int(T / env.step_dt)):
    obs, *_ = env.step(policy(obs["actor"]))
    frames.append(env.render())
z = (robot.data.root_link_pos_w[0, 2] - terrain.env_origins[0, 2]).item()
mediapy.write_video(out, frames, fps=int(round(1 / env.step_dt)))
print(f"{ck.parent.name}/{ck.name}: row {row} h {h_rows[row].item():.3f} m, base z rel. floor {z:.2f} -> {out}")
