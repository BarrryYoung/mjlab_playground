"""录直行对比视频：站 2 s -> vx 直行 12 s -> 停 3 s，单环境，左侧视 + 右后视拼接。
用法: MUJOCO_GL=egl uv run --no-sync python -I render_run.py <ckpt> <task> <out.mp4> [--vx 1.0] [--mod toe_r0.25] [--label TEXT]"""
import contextlib, io, os, sys
from dataclasses import asdict, replace
import numpy as np, torch, mediapy
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab_playground  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mods  # noqa

a = sys.argv[1:]
def opt(n, d, c=str):
  if n in a:
    i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return c(v)
  return d
VX = opt("--vx", 1.0, float); MOD = opt("--mod", ""); LABEL = opt("--label", ""); EVERY = opt("--every", 2, int)
ckpt, task, out = os.path.abspath(a[0]), a[1], a[2]
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = 1
cfg.episode_length_s = 1e4
for k in list(cfg.events):
  if k in ("push_robot", "lateral_wheel_pull", "wheel_slip"):
    cfg.events.pop(k)
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
pr = cfg.events["reset_base"].params["pose_range"]
pr.update(x=(0.0, 0.0), y=(0.0, 0.0), yaw=(0.0, 0.0))
cfg.viewer = replace(cfg.viewer, height=360, width=480, entity_name="robot", body_name="base_link",
                     origin_type=cfg.viewer.OriginType.ASSET_BODY, distance=1.6, elevation=-15.0, azimuth=90.0,
                     max_extra_envs=0)
mod_step = mods.apply(MOD, cfg) if MOD else None
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped; dt = u.step_dt
cmd = u.command_manager.get_term("twist")
def set_cmd(v):
  cmd.vel_command_b[:] = 0.0; cmd.vel_command_b[:, 0] = v
  for at in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, at): getattr(cmd, at)[:] = False
r = u._offline_renderer
obs, _ = env.reset(); set_cmd(0.0); obs = env.get_observations()
frames = []
T0, T1, T2 = 2.0, 12.0, 3.0
n = int((T0 + T1 + T2) / dt)
for k in range(n):
  t = k * dt
  v = VX if T0 <= t < T0 + T1 else 0.0
  set_cmd(v)
  if mod_step is not None: mod_step(u, t, torch.full((1,), v, device=u.device))
  with torch.no_grad():
    obs, _, _, _ = env.step(policy(obs))
  if k % EVERY == 0:
    views = []
    for az, el, dist in ((90.0, -10.0, 1.5), (0.0, -12.0, 1.4)):
      r._cam.azimuth, r._cam.elevation, r._cam.distance = az, el, dist
      r.update(u.sim.data)
      views.append(r.render())
    frames.append(np.concatenate(views, axis=1))
mediapy.write_video(out, frames, fps=int(round(1 / (EVERY * dt))))
print("wrote", out, len(frames), "frames", LABEL)
