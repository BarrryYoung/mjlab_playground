"""实机 10:39 翻倒复现：原地转 wz -1.6 (3 s) -> 横移 vy (1.5 s) -> 松杆 (2 s)。
用法: uv run --no-sync python -I sim_fall.py <ckpt> <task> [--vy -0.45] [--mod toe_r0.25] [--n 16]"""
import contextlib, io, os, sys
from dataclasses import asdict
import numpy as np, torch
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
VY = opt("--vy", -0.45, float); MOD = opt("--mod", ""); N = opt("--n", 16, int); WZ = opt("--wz", -1.6, float); TL = opt("--tl", 1.5, float)
ckpt, task = os.path.abspath(a[0]), a[1]
cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = N; cfg.episode_length_s = 1e4
for k in list(cfg.events):
  if k in ("push_robot", "lateral_wheel_pull", "wheel_slip"): cfg.events.pop(k)
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
mod_step = mods.apply(MOD, cfg) if MOD else None
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped; dt = u.step_dt; cmd = u.command_manager.get_term("twist"); rob = u.scene["robot"]
names = rob.joint_names; hip = [names.index(f"{l}_hip_joint") for l in ("FR", "FL", "RR", "RL")]
def set_cmd(vx, vy, wz):
  cmd.vel_command_b[:] = 0.0; cmd.vel_command_b[:, 0] = vx; cmd.vel_command_b[:, 1] = vy; cmd.vel_command_b[:, 2] = wz
  for at in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, at): getattr(cmd, at)[:] = False
obs, _ = env.reset(); set_cmd(0, 0, 0); obs = env.get_observations()
T0, T1, T2, T3 = 1.0, 3.0, TL, 2.0
rows = []
for k in range(int((T0 + T1 + T2 + T3) / dt)):
  t = k * dt
  if t < T0: c = (0, 0, 0)
  elif t < T0 + T1: c = (0, 0, WZ)
  elif t < T0 + T1 + T2: c = (0, VY, 0)
  else: c = (0, 0, 0)
  set_cmd(*c)
  if mod_step is not None: mod_step(u, t, torch.zeros(N, device=u.device))
  with torch.no_grad(): obs, _, done, _ = env.step(policy(obs))
  q = rob.data.root_link_quat_w; w, x, y, z = q.unbind(-1)
  roll = torch.rad2deg(torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
  jq = torch.rad2deg(rob.data.joint_pos[:, hip] - rob.data.default_joint_pos[:, hip])
  jt = rob.data.qfrc_actuator[:, hip] if hasattr(rob.data, "qfrc_actuator") else jq * 0
  vb = rob.data.root_link_lin_vel_b
  rows.append(np.concatenate([[t], roll.cpu().numpy(), jq.cpu().numpy().ravel(), jt.cpu().numpy().ravel(), vb[:, 1].cpu().numpy(), done.cpu().numpy().astype(float)]))
R = np.array(rows); t = R[:, 0]; roll = R[:, 1:1 + N]; jq = R[:, 1 + N:1 + 5 * N].reshape(-1, N, 4); jt = R[:, 1 + 5 * N:1 + 9 * N].reshape(-1, N, 4)
vy = R[:, 1 + 9 * N:1 + 10 * N]; dn = R[:, 1 + 10 * N:]
lat = (t >= T0 + T1) & (t < T0 + T1 + T2); aft = t >= T0 + T1 + T2
sgn = np.array([1, -1, 1, -1])  # +往里（与实机图同口径：右腿正=往里? 见下）
print(f"vy cmd {VY}  wz {WZ}  N {N}  terminated envs {int((dn.sum(0) > 0).sum())}")
print(f"横移段 vy 实际均值 {vy[lat].mean():+.2f}   |roll| max 横移 {np.abs(roll[lat]).max():.1f}  松杆后 {np.abs(roll[aft]).max():.1f}  (env 中位数 {np.median(np.abs(roll[lat|aft]).max(0)):.1f})")
for i, l in enumerate(("FR", "FL", "RR", "RL")):
  qq = jq[lat | aft][:, :, i]; tt = jt[lat | aft][:, :, i]
  print(f"  {l} 髋角(相对默认) min {qq.min():+.1f} max {qq.max():+.1f}   髋力矩 min {tt.min():+.1f} max {tt.max():+.1f}")
np.savez((f"simfall_{os.path.basename(os.path.dirname(ckpt))[:24]}_{VY:+.2f}.npz"), t=t, roll=roll, jq=jq, jt=jt, vy=vy, dn=dn)
