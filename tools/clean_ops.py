#!/usr/bin/env python3
"""Operational helpers for the Go2W Clean pipeline:
  - relay-sync:  mirror a myarch run -> barry-4090 -> evoengine-4090x2 & register /monitor
  - check-gait:  deterministic MuJoCo play rollout verifying paired 1-2 stepping & hip angles
  - eval-job:    submit go2w_rough_fast_beta / go2w_flat_fast_beta job and print comparison table
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

SKILL_SCRIPTS = Path(
  "/home/barry/.t3/userdata/providers/antigravity/"
  "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
  "config/skills/go2w-eval-closed-loop/scripts"
)
EVAL_URL = "https://training-platform.rsiawp.evox-ai.cn"
EVAL_CODE = "/home/barry/debug/go2w-training-platform-local/代码/go2w_terrain_learning"
ROUGH_BASE_EN5E4 = "a66463bed7e641dfb88fd5e833465fcc"
ROUGH_REF_V8H = "06528e3cc2314b1f81757e6afaa18a6a"
FLAT_BASE_EN5E4 = "50251097fa2e45e7acf927fe1c0a5996"
_STEP_RE = re.compile(r"model_(\d+)\.pt$")


_CACHED_TOKEN: str = ""


def _get_json(url: str, timeout: float = 30.0, token: str = ""):
  global _CACHED_TOKEN
  headers = {"Accept-Encoding": "gzip"}
  if not token and ("/api/" in url or "/evaluation/" in url) and not url.endswith("/api/config"):
    if not _CACHED_TOKEN:
      try:
        cfg = _get_json(f"{EVAL_URL}/api/config", timeout=10.0)
        _CACHED_TOKEN = cfg.get("token", "")
      except Exception:
        pass
    token = _CACHED_TOKEN
  if token:
    headers["X-Console-Token"] = token
  req = urllib.request.Request(url, headers=headers)
  with urllib.request.urlopen(req, timeout=timeout) as r:
    raw = r.read()
    if r.headers.get("Content-Encoding", "").lower() == "gzip":
      raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _post_json(path: str, payload: dict, timeout: float = 60.0):
  global _CACHED_TOKEN
  cfg = _get_json(f"{EVAL_URL}/api/config", timeout=10.0)
  token = cfg.get("token", "")
  _CACHED_TOKEN = token
  req = urllib.request.Request(
    f"{EVAL_URL}{path}",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json", "X-Console-Token": token},
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=timeout) as r:
    return json.loads(r.read().decode("utf-8"))


def _pull_latest_from_myarch(remote_host: str, remote_run_dir: str, local_run_dir: Path) -> None:
  local_run_dir.mkdir(parents=True, exist_ok=True)
  subprocess.run(
    [
      "rsync", "-rtz", "--delay-updates",
      "--include=params/", "--include=params/***",
      "--include=events.out.tfevents.*",
      "--exclude=*",
      f"{remote_host}:{remote_run_dir}/",
      f"{local_run_dir}/",
    ],
    check=True,
  )
  ls_out = subprocess.check_output(
    ["ssh", "-o", "BatchMode=yes", remote_host, f"ls -1 '{remote_run_dir}'/model_*.pt 2>/dev/null || true"],
    text=True,
  ).strip()
  if not ls_out:
    return
  ckpts = []
  for line in ls_out.splitlines():
    name = Path(line.strip()).name
    m = _STEP_RE.match(name)
    if m:
      ckpts.append((int(m.group(1)), name))
  if not ckpts:
    return
  ckpts.sort()
  _, latest_name = ckpts[-1]
  dst = local_run_dir / latest_name
  if not dst.exists():
    subprocess.run(
      ["rsync", "-rtz", "--delay-updates", f"{remote_host}:{remote_run_dir}/{latest_name}", str(dst)],
      check=True,
    )
    print(f"[relay] pulled {latest_name} from {remote_host}", flush=True)


def cmd_relay_sync(args: argparse.Namespace) -> int:
  sys.path.insert(0, str(SKILL_SCRIPTS))
  import sync_to_eval  # type: ignore

  local_dir = Path(args.local_dir).expanduser().resolve()
  safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.name.strip())
  eval_remote_dir = f"/home/evoengine/synced_runs/{safe_name}"
  last_sig = None
  registered = False
  print(f"[relay] {args.src_host}:{args.src_dir} -> {local_dir} -> evoengine-4090x2:{eval_remote_dir}", flush=True)
  while True:
    try:
      _pull_latest_from_myarch(args.src_host, args.src_dir, local_dir)
      last_sig, _ = sync_to_eval.sync_once(local_dir, "evoengine-4090x2", eval_remote_dir, last_sig)
      if args.register and not registered and (local_dir / "params" / "env.yaml").is_file():
        res = sync_to_eval.register_monitor(
          EVAL_URL, eval_remote_dir, args.name, args.base_job,
          args.goal, args.suite, args.robot_type, args.device,
        )
        rid = res["run"]["id"]
        print(f"[relay] registered monitor: {rid} -> {EVAL_URL}/monitor/{rid}", flush=True)
        registered = True
    except Exception as exc:
      print(f"[relay] warning: {exc}", file=sys.stderr, flush=True)
    if args.once:
      break
    time.sleep(max(5.0, args.interval))
  return 0


def cmd_check_gait(args: argparse.Namespace) -> int:
  import torch
  import mjlab_playground  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from rsl_rl.runners import OnPolicyRunner
  from tensordict import TensorDict
  from mjlab.rl import RslRlVecEnvWrapper

  device = "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  if env_cfg.scene.terrain is not None and env_cfg.scene.terrain.terrain_type == "generator":
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.scene.sensors = tuple(
      s for s in (env_cfg.scene.sensors or ())
      if s.name not in ("terrain_scan", "thigh_ground_touch", "shank_ground_touch", "trunk_ground_touch")
    )
    env_cfg.observations["critic"].terms.pop("height_scan", None)
    env_cfg.observations["critic"].terms.pop("heading_err", None)
    env_cfg.observations["critic"].terms.pop("dgv2", None)
    env_cfg.observations["critic"].terms.pop("hip_unload", None)
    # Remove rough-only reward terms that depend on terrain_scan / touch sensors
    for rk in ("non_wheel_contact", "heading_drift", "dgv2", "hip_thermal", "smooth_hip_guard", "hip_unload_step"):
      env_cfg.rewards.pop(rk, None)
    if "upright" in env_cfg.rewards:
      env_cfg.rewards["upright"].params.pop("terrain_sensor_names", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  rl_cfg = load_rl_cfg(args.task)
  vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)

  ck = torch.load(args.ckpt, map_location=device, weights_only=False)
  import inspect
  from rsl_rl.models import MLPModel
  obs0, _ = vec_env.reset()
  valid_keys = set(inspect.signature(MLPModel.__init__).parameters) - {"self", "obs", "obs_groups", "obs_set", "output_dim"}
  from dataclasses import asdict as _ad
  raw_cfg = rl_cfg.actor.to_dict() if hasattr(rl_cfg.actor, "to_dict") else _ad(rl_cfg.actor)
  actor_cfg = {k: v for k, v in raw_cfg.items() if k in valid_keys and v is not None}
  actor = MLPModel(obs0, {"actor": ["actor"]}, "actor", vec_env.num_actions, **actor_cfg).to(device)
  model_sd = ck.get("actor_state_dict") or {
    k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")
  }
  actor.load_state_dict(model_sd, strict=True)
  actor.eval()
  policy = lambda o: actor(o)

  sensor = env.scene["feet_ground_contact"]
  names = [s.primary_name.split("_")[0] for s in sensor._slots if s.field_name == "found"]
  robot = env.scene["robot"]
  hip_ids = [robot.joint_names.index(f"{l}_hip_joint") for l in ("FR", "FL", "RR", "RL")]
  w_ids = [robot.find_bodies(f"{l}_wheel_link")[0][0] for l in names]
  side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
  dt = env.step_dt

  scenarios = [
    ("STAND", (0.0, 0.0, 0.0), 5.0),
    ("FWD_1.0", (1.0, 0.0, 0.0), 20.0),
    ("FWD_0.4", (0.4, 0.0, 0.0), 15.0),
    ("REV_-0.8", (-0.8, 0.0, 0.0), 15.0),
    ("STR_0.5", (0.0, 0.5, 0.0), 6.0),
    ("TURN_1.8", (0.0, 0.0, 1.8), 6.0),
  ]

  cmd_term = env.command_manager.get_term("twist")
  print(f"=== GAIT CHECK: {args.ckpt} ({args.task}) | wheel order={names} ===")
  summary = {}
  for label, (vx, vy, wz), dur_s in scenarios:
    obs, _ = vec_env.reset()
    n_steps = int(round(dur_s / dt))
    hip_in_max = 0.0
    events = []
    cur_up = set()
    ev_start = 0.0
    ev_z0 = None
    ev_zpk = None
    for st in range(n_steps):
      cmd_term.vel_command_b[:, 0] = vx
      cmd_term.vel_command_b[:, 1] = vy
      cmd_term.vel_command_b[:, 2] = wz
      if hasattr(cmd_term, "is_standing_env"):
        cmd_term.is_standing_env[:] = (vx == 0.0 and vy == 0.0 and wz == 0.0)
      with torch.no_grad():
        act = policy(obs)
      obs, _, _, _ = vec_env.step(act)
      t = (st + 1) * dt
      q_hip = robot.data.joint_pos[0, hip_ids] - robot.data.default_joint_pos[0, hip_ids]
      inward = (-side * q_hip).max().item() * 57.2958
      if t > 0.5:
        hip_in_max = max(hip_in_max, inward)
      up_mask = (sensor.data.found[0] == 0).cpu().tolist()
      wz_pos = robot.data.body_link_pos_w[0, w_ids, 2].cpu().tolist()
      up_set = {names[i] for i, u in enumerate(up_mask) if u}
      if up_set and not cur_up:
        ev_start = t
        ev_z0 = wz_pos[:]
        ev_zpk = wz_pos[:]
        cur_up = set(up_set)
      elif up_set and cur_up:
        cur_up |= up_set
        ev_zpk = [max(ev_zpk[i], wz_pos[i]) for i in range(4)]
      elif not up_set and cur_up:
        air_s = t - ev_start
        if air_s >= 0.06:
          lifts = {names[i]: round((ev_zpk[i] - ev_z0[i]) * 100.0, 1) for i in range(4) if names[i] in cur_up}
          tag = "A(FL+RR)" if cur_up == {"FL", "RR"} else ("B(FR+RL)" if cur_up == {"FR", "RL"} else "+".join(sorted(cur_up)))
          events.append((round(ev_start, 2), round(air_s, 2), tag, lifts))
        cur_up = set()
    tags = [e[2] for e in events]
    alt_pairs = sum(1 for i in range(len(tags) - 1) if {tags[i], tags[i + 1]} == {"A(FL+RR)", "B(FR+RL)"})
    cnt = dict(Counter(tags))
    print(f"[{label:8s}] {dur_s:4.1f}s | max_hip_in={hip_in_max:5.2f} deg | events={len(events)} {cnt} | alt_pairs={alt_pairs}")
    for e in events[:12]:
      print(f"    t={e[0]:5.2f}s air={e[1]:.2f}s {e[2]:8s} {e[3]}")
    summary[label] = {"hip_in_max": hip_in_max, "events": len(events), "counts": cnt}
  env.close()
  return 0


def _post_bytes(path: str, data: bytes, token: str, timeout: float = 180.0):
  req = urllib.request.Request(
    f"{EVAL_URL}{path}",
    data=data,
    headers={"Content-Type": "application/octet-stream", "X-Console-Token": token},
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=timeout) as r:
    return r.read()


def cmd_eval_job(args: argparse.Namespace) -> int:
  import urllib.parse
  sys.path.insert(0, EVAL_CODE)
  from collections import defaultdict
  from go2w_terrain_learning import holdout_rough_beta as rb
  from go2w_terrain_learning.live_monitor import compute_scorecard_from_summary, compute_diff_vs_base

  # 1. Upload local directory via HTTPS cloud API, or collect remote path on Eval host.
  local_dir = Path(args.remote_dir).expanduser()
  if local_dir.is_dir() and (local_dir / "params" / "env.yaml").is_file():
    token = _get_json(f"{EVAL_URL}/api/config", timeout=15.0).get("token", "")
    uid = _post_json("/api/evaluation/uploads", {}, timeout=30.0)["id"]
    for rel in ("params/env.yaml", "params/agent.yaml", args.ckpt_name):
      p = local_dir / rel
      q = urllib.parse.urlencode({"path": rel})
      _post_bytes(f"/api/evaluation/uploads/{uid}/file?{q}", p.read_bytes(), token)
    col = _post_json(f"/api/evaluation/uploads/{uid}/finish", {
      "robot_type": args.robot_type,
      "selected_models": [args.ckpt_name],
    }, timeout=60.0)
  else:
    col = _post_json("/api/evaluation/collect", {
      "path": args.remote_dir,
      "all_models": False,
      "selected_models": [args.ckpt_name],
      "robot_type": args.robot_type,
    })
  pkg_id = col["id"]
  model_id = col["models"][0]["id"]
  name = args.name or f"{Path(args.remote_dir).name}_{args.ckpt_name} · {args.suite}"
  assert len(name) <= 80, f"Eval job name exceeds 80 chars ({len(name)}): {name}"
  job = _post_json("/api/evaluation/jobs", {
    "package_id": pkg_id,
    "model_ids": [model_id],
    "suite": args.suite,
    "robot_type": args.robot_type,
    "device": args.device,
    "name": name,
    "internal": bool(args.internal),
  })
  jid = job["id"]
  print(f"[eval] submitted job={jid} name={name} suite={args.suite} internal={args.internal}", flush=True)
  print(f"[eval] report_url={EVAL_URL}/evaluation/jobs/{jid}/report.html", flush=True)
  if not args.wait:
    return 0
  while True:
    st = _get_json(f"{EVAL_URL}/api/evaluation/jobs/{jid}", timeout=20.0)
    state = st.get("state")
    if state in ("complete", "failed", "stopped"):
      break
    time.sleep(15.0)
  print(f"[eval] job={jid} finished state={state}", flush=True)
  if state != "complete":
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 1

  summary = _get_json(f"{EVAL_URL}/evaluation/jobs/{jid}/summary.json", timeout=60.0)
  if args.suite.startswith("go2w_rough"):
    def _terrain_stats(s_dict):
      cby = {c["case_id"]: c for c in s_dict["suite"]["cases"]}
      tot, pas = Counter(), Counter()
      for g in s_dict["models"][0]["groups"]:
        c = cby.get(g["case_id"])
        if not c:
          continue
        geom = c.get("geometry_id", "flat")
        ev = rb.evaluate_rough_case(g.get("early_done", 0), g.get("valid_samples", 0), g.get("summary") or {}, c)
        tot[geom] += 1
        if ev.get("ok_all"):
          pas[geom] += 1
      return tot, pas

    tot_c, pas_c = _terrain_stats(summary)
    ov_c = 100.0 * sum(pas_c.values()) / max(sum(tot_c.values()), 1)
    try:
      b_sum = _get_json(f"{EVAL_URL}/evaluation/jobs/{ROUGH_BASE_EN5E4}/summary.json", timeout=60.0)
      v_sum = _get_json(f"{EVAL_URL}/evaluation/jobs/{ROUGH_REF_V8H}/summary.json", timeout=60.0)
      tot_b, pas_b = _terrain_stats(b_sum)
      tot_v, pas_v = _terrain_stats(v_sum)
      ov_b = 100.0 * sum(pas_b.values()) / max(sum(tot_b.values()), 1)
      ov_v = 100.0 * sum(pas_v.values()) / max(sum(tot_v.values()), 1)
      print(f"\n=== ROUGH OVERALL: {ov_c:.1f}% (vs en5e4 {ov_b:.1f}% [{ov_c-ov_b:+.1f}pp], vs V8h {ov_v:.1f}% [{ov_c-ov_v:+.1f}pp]) ===")
      for g in sorted(tot_c):
        rc = 100.0 * pas_c[g] / max(tot_c[g], 1)
        rb_ = 100.0 * pas_b[g] / max(tot_b[g], 1)
        rv = 100.0 * pas_v[g] / max(tot_v[g], 1)
        print(f"  {g:18s}: {rc:5.1f}% ({pas_c[g]:4d}/{tot_c[g]:4d}) | en5e4 {rb_:5.1f}% ({rc-rb_:+5.1f}) | V8h {rv:5.1f}% ({rc-rv:+5.1f})")
    except Exception as exc:
      print(f"\n=== ROUGH OVERALL: {ov_c:.1f}% ({sum(pas_c.values())}/{sum(tot_c.values())}) [baselines unavailable: {exc}] ===")
      for g in sorted(tot_c):
        rc = 100.0 * pas_c[g] / max(tot_c[g], 1)
        print(f"  {g:18s}: {rc:5.1f}% ({pas_c[g]:4d}/{tot_c[g]:4d})")
    sc_flat = compute_scorecard_from_summary(summary)
    print(f"=== FLAT SLICE IN ROUGH: overall={sc_flat['overall']['rate']}% hip_heat={sc_flat['hip_heat']['max_mean_w']}W ===")
    for c in sc_flat["criteria"]:
      print(f"  {c['key']:22s}: {c['rate']}% ({c['pass']}/{c['total']})")
  else:
    sc = compute_scorecard_from_summary(summary)
    try:
      b_sum = _get_json(f"{EVAL_URL}/evaluation/jobs/{FLAT_BASE_EN5E4}/summary.json", timeout=60.0)
      sc_b = compute_scorecard_from_summary(b_sum)
      diff = compute_diff_vs_base(sc, sc_b)
      print(f"\n=== FLAT OVERALL: {diff['overall_cand']}% (vs en5e4 {diff['overall_base']}%, {diff['overall_delta']:+.1f}pp) hip_heat={diff['hip_heat_cand_w']}W ===")
      for row in diff["criteria"]:
        print(f"  {row['key']:22s}: {row['cand_rate']}% (base {row['base_rate']}%, delta {row['delta']:+.1f})")
    except Exception as exc:
      print(f"\n=== FLAT OVERALL: {sc['overall']['rate']}% ({sc['overall']['pass']}/{sc['overall']['total']}) hip_heat={sc['hip_heat']['max_mean_w']}W [baseline unavailable: {exc}] ===")
      for c in sc["criteria"]:
        print(f"  {c['key']:22s}: {c['rate']}% ({c['pass']}/{c['total']})")
  return 0


def main() -> int:
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)

  p1 = sub.add_parser("relay-sync")
  p1.add_argument("src_dir")
  p1.add_argument("--src-host", default="barry@100.121.32.127")
  p1.add_argument("--local-dir", required=True)
  p1.add_argument("--name", required=True)
  p1.add_argument("--register", action="store_true")
  p1.add_argument("--base-job", default=FLAT_BASE_EN5E4)
  p1.add_argument("--goal", default="")
  p1.add_argument("--suite", default="go2w_flat_fast_beta")
  p1.add_argument("--robot-type", default="m22_toer025_cyl_realid")
  p1.add_argument("--device", default="cuda:0")
  p1.add_argument("--interval", type=float, default=15.0)
  p1.add_argument("--once", action="store_true")
  p1.set_defaults(fn=cmd_relay_sync)

  p2 = sub.add_parser("check-gait")
  p2.add_argument("task")
  p2.add_argument("ckpt")
  p2.add_argument("--cpu", action="store_true")
  p2.set_defaults(fn=cmd_check_gait)

  p3 = sub.add_parser("eval-job")
  p3.add_argument("remote_dir")
  p3.add_argument("ckpt_name")
  p3.add_argument("--suite", default="go2w_rough_fast_beta")
  p3.add_argument("--robot-type", default="m22_toer025_cyl_realid")
  p3.add_argument("--device", default="cuda:0")
  p3.add_argument("--name", default="")
  p3.add_argument("--internal", action="store_true")
  p3.add_argument("--wait", action="store_true")
  p3.set_defaults(fn=cmd_eval_job)

  args = ap.parse_args()
  return args.fn(args)


if __name__ == "__main__":
  raise SystemExit(main())
