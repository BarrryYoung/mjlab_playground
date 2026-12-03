"""阶跃响应评测：每组先给指令 A 3 s，再切到指令 B 3 s，看沿变化轴多久跟到 50% / 90%。
每组 REP 个环境取平均速度曲线再算。另记 B 段前 1 s 的峰值角加速度 / 线加速度。
用法: python resp_eval.py <ckpt> <task> <out.json>"""
import contextlib, io, json, os, sys
from dataclasses import asdict
import numpy as np, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab_playground  # noqa
ckpt, task, out = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
G = [("wz+1.5", (0, 0, 0), (0, 0, 1.5), 2), ("wz-1.5", (0, 0, 0), (0, 0, -1.5), 2),
     ("wz反向", (0, 0, 1.5), (0, 0, -1.5), 2), ("vy+0.5", (0, 0, 0), (0, 0.5, 0), 1),
     ("vy-0.5", (0, 0, 0), (0, -0.5, 0), 1), ("vx起步1.0", (0, 0, 0), (1.0, 0, 0), 0),
     ("vx停车", (1.0, 0, 0), (0, 0, 0), 0)]
REP = 16; N = len(G) * REP; TA = 3.0; TB = 3.0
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
CA = torch.tensor([g[1] for g in G], device=dev, dtype=torch.float).repeat_interleave(REP, 0)
CB = torch.tensor([g[2] for g in G], device=dev, dtype=torch.float).repeat_interleave(REP, 0)
def set_cmd(c):
  cmd.vel_command_b[:] = c
  for at in ("is_heading_env", "is_standing_env"):
    if hasattr(cmd, at): getattr(cmd, at)[:] = False
obs, _ = env.reset(); set_cmd(CA); obs = env.get_observations()
fell = torch.zeros(N, dtype=torch.bool, device=dev); V = []
nA, nB = int(TA / dt), int(TB / dt)
for k in range(nA + nB):
  set_cmd(CA if k < nA else CB)
  with torch.no_grad():
    obs, _, d, _ = env.step(policy(obs))
  fell |= d.bool()
  V.append(torch.stack([robot.data.root_link_lin_vel_b[:, 0], robot.data.root_link_lin_vel_b[:, 1], robot.data.root_link_ang_vel_b[:, 2]], 1).cpu())
V = torch.stack(V).numpy()  # (T, N, 3)
F = fell.cpu().numpy(); res = []
for i, (name, a, b, ax) in enumerate(G):
  s = slice(i * REP, (i + 1) * REP)
  v = V[:, s, ax].mean(1)
  vA = v[nA - int(0.5 / dt):nA].mean()  # 切换前 0.5 s 的实际速度
  p = (v[nA:] - vA) / (b[ax] - vA)
  def t_at(x):
    idx = np.nonzero(p >= x)[0]
    return float(idx[0] * dt) if len(idx) else float("nan")
  acc = np.abs(np.diff(V[nA:nA + int(1.0 / dt), s, ax], axis=0)).max(0).mean() / dt
  res.append({"name": name, "t50": t_at(0.5), "t90": t_at(0.9), "final": float(v[-int(0.5 / dt):].mean()),
              "target": b[ax], "start": float(vA), "peak_acc": float(acc), "fell": int(F[s].sum())})
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
for r in res:
  print(f"{r['name']:8s} t50 {r['t50']:.2f}s t90 {r['t90']:.2f}s 起 {r['start']:+.2f} 终 {r['final']:+.2f}/{r['target']:+.1f} 峰加速度 {r['peak_acc']:.1f} 摔 {r['fell']}")
