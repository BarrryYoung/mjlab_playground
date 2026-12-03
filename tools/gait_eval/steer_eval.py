"""指令跟踪评测：每组指令跑 8 s（丢掉前 2 s），每组 8 个环境。
用法: uv run --no-sync python -I steer_eval.py <ckpt> <task> <out.json>"""
import contextlib, io, json, os, sys
from dataclasses import asdict
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab_playground  # noqa
ckpt, task, out = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
CMDS = [(0.0, 0.0, 1.0), (0.0, 0.0, -2.0), (0.5, 0.0, 1.0), (1.0, 0.0, 0.5), (0.0, 0.3, 0.0), (0.0, -0.5, 0.0),
        (0.5, 0.3, 0.0), (-0.5, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
REP = 8; N = len(CMDS) * REP
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = N; cfg.episode_length_s = 1e4
for k in list(cfg.events):
  if k in ("push_robot", "lateral_wheel_pull", "wheel_slip"): cfg.events.pop(k)
cfg.commands["twist"].resampling_time_range = (1e6, 1e6)
agent = load_rl_cfg(task)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped; dt = u.step_dt; dev = u.device
robot = u.scene["robot"]; cmd = u.command_manager.get_term("twist")
C = torch.tensor(CMDS, device=dev).repeat_interleave(REP, 0)
def set_cmd():
  cmd.vel_command_b[:] = C
  for at in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, at): getattr(cmd, at)[:] = False
obs, _ = env.reset(); set_cmd(); obs = env.get_observations()
fell = torch.zeros(N, dtype=torch.bool, device=dev); err = []; T = int(8.0 / dt)
for k in range(T):
  set_cmd()
  with torch.no_grad():
    obs, _, d, _ = env.step(policy(obs))
  fell |= d.bool()
  if k * dt >= 2.0:
    v = torch.stack([robot.data.root_link_lin_vel_b[:, 0], robot.data.root_link_lin_vel_b[:, 1], robot.data.root_link_ang_vel_b[:, 2]], 1)
    err.append((v - C).abs())
E = torch.stack(err).mean(0).cpu().numpy(); F = fell.cpu().numpy()
res = []
for i, c in enumerate(CMDS):
  s = slice(i * REP, (i + 1) * REP)
  res.append({"cmd": c, "err_vx": float(E[s, 0].mean()), "err_vy": float(E[s, 1].mean()), "err_wz": float(E[s, 2].mean()), "fell": int(F[s].sum())})
json.dump(res, open(out, "w"), indent=1)
for r in res:
  print(f"cmd {str(r['cmd']):18s} |vx| {r['err_vx']:.3f} |vy| {r['err_vy']:.3f} |wz| {r['err_wz']:.3f} fell {r['fell']}")
