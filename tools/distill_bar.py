"""Distil a two-bit climb policy into a student that does not see some actor terms (11-30).

First use: Bar-V1@27650 (sees climb_mode + climb_high) -> a student without
climb_high, i.e. one operator switch. DAgger: the student drives (plus a little
Gaussian noise), the teacher labels every visited step with its deterministic
action on the full actor observation (the true bits from the terrain), the
student regresses on it (MSE on the raw 16-d action). The env is the task's
training cfg as is (curriculum, randomisation, observation noise, the zone's
pair-symmetric action map); only the critic group is dropped.

The student is the teacher's MLP with the dropped columns of the first layer
removed, so it starts as "the teacher with those bits held at 0".

Checkpoints: <log-root>/<date>_<run-name>/model_<it>.pt with ``actor_state_dict``
(mlp.* keys, gait_bench._load_policy reads it) and ``obs_keep`` (indices of the
teacher's actor observation the student reads; tools/bar_eval.py slices by it).

usage: .venv/bin/python tools/distill_bar.py --teacher <ckpt> [--drop climb_high] ...
"""

import argparse
import contextlib
import io
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_playground  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--task", default="Playground-Velocity-Bar-V1-Unitree-Go2W")
p.add_argument("--teacher", required=True)
p.add_argument("--drop", default="climb_high", help="comma-separated actor terms the student does not see")
p.add_argument("--init", default="fold", choices=["fold", "zero"],
               help="fold: climb_high's first-layer columns are added to climb_mode's, i.e. the student "
               "starts as the teacher with climb_high := climb_mode (operator always on 'high'); "
               "zero: those columns are dropped, i.e. climb_high := 0")
p.add_argument("--num-envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=1500)
p.add_argument("--steps", type=int, default=24, help="env steps per iteration")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--minibatches", type=int, default=4)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--noise", type=float, default=0.05, help="std of the Gaussian noise on the executed student action")
p.add_argument("--zone-weight", type=float, default=4.0, help="loss weight of steps with the climb bit on (they are ~2 % of the data)")
p.add_argument("--smooth", type=float, default=0.0,
               help="weight of the student's own action jump |a_s(t+1) - a_s(t)|^2 (mean over the 16) on "
               "consecutive steps of one episode with the climb bit on at either (11-30: the climbing "
               "lift was too violent; RL smoothness penalties made the policy park at the bar)")
p.add_argument("--save-every", type=int, default=100)
p.add_argument("--log-every", type=int, default=10)
p.add_argument("--run-name", default="bar-v1-distill-1bit")
p.add_argument("--log-root", default="logs/rsl_rl/playground_go2w_bar_velocity")
p.add_argument("--device", default="cuda:0")
args = p.parse_args()
D = args.device

cfg = load_env_cfg(args.task)
cfg.scene.num_envs = args.num_envs
cfg.observations.pop("critic", None)
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D)

# Actor observation layout: terms in order, each flattened over its history.
om = env.observation_manager
names = list(om._group_obs_term_names["actor"])
dims = [int(torch.tensor(d).prod()) for d in om._group_obs_term_dim["actor"]]
off = {}
o = 0
for n, d in zip(names, dims):
  off[n] = (o, o + d)
  o += d
drop = [s for s in args.drop.split(",") if s]
for s in drop:
  assert s in off, (s, names)
keep = [i for i in range(o) if not any(off[s][0] <= i < off[s][1] for s in drop)]
keep_t = torch.tensor(keep, device=D)
zone_i = off["climb_mode"][1] - 1  # newest frame of the climb bit
high_i = off["climb_high"][1] - 1
print(f"actor obs {o}: " + ", ".join(f"{n} {d}" for n, d in zip(names, dims)))
print(f"student obs {len(keep)} (drops {drop})")


def mlp_from(sd: dict, in_cols: list[int] | None = None, fold: bool = False) -> nn.Sequential:
  idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith("weight")})
  layers: list[nn.Module] = []
  for j, i in enumerate(idx):
    w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
    if j == 0 and in_cols is not None:
      if fold:  # climb_high frame k -> climb_mode frame k (same history length)
        w = w.clone()
        (m0, m1), (h0, h1) = off["climb_mode"], off["climb_high"]
        assert m1 - m0 == h1 - h0
        w[:, m0:m1] += w[:, h0:h1]
      w = w[:, in_cols]
    lin = nn.Linear(w.shape[1], w.shape[0])
    with torch.no_grad():
      lin.weight.copy_(w)
      lin.bias.copy_(b)
    layers.append(lin)
    if j < len(idx) - 1:
      layers.append(nn.ELU())
  return nn.Sequential(*layers).to(D)


tsd = torch.load(args.teacher, map_location=D, weights_only=False)["actor_state_dict"]
assert not any("normalizer" in k for k in tsd)
assert tsd["mlp.0.weight"].shape[1] == o, (tsd["mlp.0.weight"].shape, o)
teacher = mlp_from(tsd).eval()
for q in teacher.parameters():
  q.requires_grad_(False)
student = mlp_from(tsd, keep, fold=args.init == "fold" and "climb_high" in drop)
opt = torch.optim.Adam(student.parameters(), lr=args.lr)


def student_sd() -> dict:
  # nn.Sequential keys are "<i>.weight"; gait_bench wants "mlp.<i>.weight" with the same indices.
  return {f"mlp.{k}": v.detach().clone() for k, v in student.state_dict().items()}


run_dir = Path(args.log_root) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
(run_dir / "params").mkdir(parents=True, exist_ok=True)
(run_dir / "params" / "distill.json").write_text(
  json.dumps({**vars(args), "obs_names": names, "obs_dims": dims, "obs_keep_len": len(keep)}, indent=2)
)


def save(it: int):
  torch.save(
    {
      "actor_state_dict": student_sd(),
      "obs_keep": keep,
      "teacher": str(args.teacher),
      "drop": drop,
      "optimizer_state_dict": opt.state_dict(),
      "iter": it,
    },
    run_dir / f"model_{it}.pt",
  )


obs, _ = env.reset()
N = env.num_envs
t0 = time.time()
acc: dict[str, float] = {}
n_reset = 0
for it in range(args.iters + 1):
  if it % args.save_every == 0:
    save(it)
  if it == args.iters:
    break
  O, A, Z, H, Dn = [], [], [], [], []
  with torch.no_grad():
    for _ in range(args.steps):
      x = obs["actor"]
      xs = x[:, keep_t]
      a_t = teacher(x)
      a_s = student(xs)
      O.append(xs)
      A.append(a_t)
      Z.append(x[:, zone_i] > 0.5)
      H.append(x[:, high_i] > 0.5)
      act = a_s + args.noise * torch.randn_like(a_s) if args.noise > 0 else a_s
      obs, _, term, trunc, extras = env.step(act)
      done = term | trunc
      Dn.append(done)
      n_reset += int(done.sum())
      for k, v in extras.get("log", {}).items():
        if k.startswith("Episode_Termination/"):
          acc[k] = acc.get(k, 0.0) + float(v)
        elif k.startswith("Curriculum/") or k.startswith("Metrics/"):
          acc[k] = float(v)
  # Consecutive pairs (t, t + 1) of one episode, the climb bit on at either: the smoothness term.
  Os, As, Zs = torch.stack(O), torch.stack(A), torch.stack(Z)
  pm = ~torch.stack(Dn)[:-1] & (Zs[:-1] | Zs[1:])
  Pa, Pb = Os[:-1][pm], Os[1:][pm]
  t_jump = (As[1:][pm] - As[:-1][pm]).pow(2).mean() if pm.any() else torch.tensor(0.0)
  P = Pa.shape[0]
  O, A = torch.cat(O), torch.cat(A)
  Z, H = torch.cat(Z), torch.cat(H)
  M = O.shape[0]
  mb = M // args.minibatches
  tot = 0.0
  for _ in range(args.epochs):
    perm = torch.randperm(M, device=D)
    pperm = torch.randperm(P, device=D)
    for j in range(args.minibatches):
      b = perm[j * mb : (j + 1) * mb]
      w = 1.0 + (args.zone_weight - 1.0) * Z[b].float()
      loss = ((student(O[b]) - A[b]).pow(2).mean(dim=1) * w).sum() / w.sum()
      if args.smooth > 0 and P >= args.minibatches:
        pb = pperm[j * (P // args.minibatches) : (j + 1) * (P // args.minibatches)]
        loss = loss + args.smooth * (student(Pb[pb]) - student(Pa[pb])).pow(2).mean()
      opt.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(student.parameters(), 1.0)
      opt.step()
      tot += loss.item()
  if it % args.log_every == 0:
    with torch.no_grad():
      err = (student(O) - A).pow(2).mean(dim=1)
      s_jump = (student(Pb) - student(Pa)).pow(2).mean() if P else torch.tensor(0.0)
    part = lambda m: f"{err[m].mean().item():.4f} ({100 * m.float().mean().item():.1f}%)" if m.any() else "-"
    terms = {k.split("/", 1)[1]: v for k, v in acc.items() if k.startswith("Episode_Termination/")}
    tsum = sum(terms.values()) or 1.0
    tl = " ".join(f"{k} {100 * v / tsum:.0f}%" for k, v in sorted(terms.items(), key=lambda kv: -kv[1]) if v > 0)
    cur = " ".join(f"{k.split('/')[-1]} {v:.2f}" for k, v in acc.items() if k in ("Curriculum/terrain_levels/bar", "Curriculum/terrain_levels/bar_p90", "Curriculum/terrain_levels/flat"))
    print(
      f"it {it:5d} | loss {tot / (args.epochs * args.minibatches):.4f} | mse off-zone {part(~Z)}"
      f" zone-low {part(Z & ~H)} zone-high {part(Z & H)} | zone jump teacher {t_jump.item():.3f}"
      f" student {s_jump.item():.3f} | resets {n_reset} [{tl}] | {cur}"
      f" | {time.time() - t0:.0f}s",
      flush=True,
    )
    acc = {}
    n_reset = 0
print(f"done: {run_dir}")
