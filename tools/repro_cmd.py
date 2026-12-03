"""Rebuild the exact training command of a checkpoint from its saved params.

Each checkpoint under checkpoints/ keeps the params/env.yaml and params/agent.yaml
that mjlab's train script dumped for its run. This compares them with the task's
registered defaults and turns every difference into a CLI override, then writes a
train.sh next to the checkpoint that warm starts from the parent checkpoint (also
under checkpoints/) with the same overrides.

usage:
  python tools/repro_cmd.py <ckpt_dir> <task_id> [--parent checkpoints/warmstart/X [--convert]]
  python tools/repro_cmd.py --check <ckpt_dir> <run_dir>   # diff two runs' params

Verification: run the generated train.sh for a few iterations and --check its
params against the checkpoint's; only the run bookkeeping fields may differ.
"""

import argparse
import dataclasses
import shlex
import sys
from pathlib import Path

import yaml

# Fields that describe the run, not the recipe.
SKIP = {
  "agent.run_name",
  "agent.load_run",
  "agent.load_checkpoint",
  "agent.resume",
  "agent.wandb_project",
  "agent.experiment_name",
  "agent.logger",
  "agent.upload_model",
}


class _Loader(yaml.SafeLoader):
  pass


def _any(loader, suffix, node):
  if isinstance(node, yaml.MappingNode):
    return loader.construct_mapping(node, deep=True)
  if isinstance(node, yaml.SequenceNode):
    return tuple(loader.construct_sequence(node, deep=True))
  return f"<{suffix}{loader.construct_scalar(node)}>"


_Loader.add_multi_constructor("", _any)


def load(path):
  return yaml.load(Path(path).read_text(), Loader=_Loader)


def flatten(d, pre, out):
  if isinstance(d, dict):
    if not d:
      out[pre] = {}
    for k, v in d.items():
      flatten(v, f"{pre}.{k}", out)
  else:
    out[pre] = tuple(d) if isinstance(d, list) else d
  return out


def default_params(task):
  import mjlab_playground  # noqa: F401  (registers the tasks)
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  env = yaml.dump(dataclasses.asdict(load_env_cfg(task)))
  agent = yaml.dump(dataclasses.asdict(load_rl_cfg(task)))
  return yaml.load(env, Loader=_Loader), yaml.load(agent, Loader=_Loader)


def fmt(v):
  if isinstance(v, bool) or v is None:
    return str(v)
  if isinstance(v, float):
    return repr(v)
  if isinstance(v, tuple):
    return "(" + ", ".join(fmt(x) for x in v) + ("," if len(v) == 1 else "") + ")"
  return str(v)


def diff(saved_env, saved_agent, def_env, def_agent):
  a = flatten(saved_env, "env", {})
  flatten(saved_agent, "agent", a)
  b = flatten(def_env, "env", {})
  flatten(def_agent, "agent", b)
  over, bad, warn = [], [], []
  newer = {}  # settings added to the code after the run: key -> default value
  for k in sorted(set(a) | set(b)):
    if k in SKIP or a.get(k) == b.get(k):
      continue
    if k not in a:
      newer[k] = b[k]
      continue
    if k not in b:
      term = ".".join(k.split(".")[:3])
      if k.startswith("env.rewards.") and a.get(term + ".weight") in (0, 0.0):
        continue  # a reward term removed since, and it was off in this run
      bad.append(f"{k}: only in the checkpoint (setting removed from the code)")
      continue
    v = a[k]
    if isinstance(v, (dict, tuple)) and any(isinstance(x, dict) for x in v):
      warn.append(f"{k}: structured value differs, not expressible on the CLI ({_short(v, b[k])})")
      continue
    if isinstance(v, str) and v.startswith("<"):
      bad.append(f"{k}: python object {v}")
      continue
    over.append((k, v))
  # A reward term added after the run did not exist then: switch it off. Its other
  # fields are inert once the weight is 0, so only non-reward additions are reported.
  terms = {k.rsplit(".", 1)[0] for k in newer if k.startswith("env.rewards.") and k.endswith(".weight")}
  notes = []
  for k, v in newer.items():
    term = ".".join(k.split(".")[:3])
    if term in terms:
      if k == term + ".weight" and v not in (0, 0.0):
        over.append((k, 0.0))
      continue
    notes.append(f"{k} = {fmt(v)}")
  return over, bad, notes, warn


def _short(x, y):
  """First differing leaf of two structured values, for the warning."""
  fx, fy = flatten({"v": x} if not isinstance(x, tuple) else {str(i): e for i, e in enumerate(x)}, "", {}), {}
  flatten({"v": y} if not isinstance(y, tuple) else {str(i): e for i, e in enumerate(y)}, "", fy)
  for k in sorted(set(fx) | set(fy)):
    if fx.get(k) != fy.get(k):
      return f"{k.lstrip('.')}: checkpoint {fmt(fx.get(k))}, now {fmt(fy.get(k))}"
  return "?"


def cli_path(k):
  # tyro spells field names and dict keys with hyphens; regex keys stay as is.
  return "--" + ".".join(p if any(c in p for c in ".*[]()") else p.replace("_", "-") for p in k.split("."))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("ckpt_dir", nargs="?")
  ap.add_argument("task", nargs="?")
  ap.add_argument("--parent", help="checkpoint dir to warm start from")
  ap.add_argument("--convert", action="store_true", help="parent has fewer inputs (flat -> rough): convert it with tools/warmstart_ckpt.py instead of copying")
  ap.add_argument("--check", nargs=2, metavar=("RUN_A", "RUN_B"))
  args = ap.parse_args()

  if args.check:
    pa, pb = (Path(p) / "params" for p in args.check)
    over, bad, notes, warn = diff(load(pa / "env.yaml"), load(pa / "agent.yaml"), load(pb / "env.yaml"), load(pb / "agent.yaml"))
    rows = [f"{k}: {fmt(v)}" for k, v in over] + bad + warn + [f"only in {args.check[1]}: {n}" for n in notes]
    for r in rows:
      print("DIFF", r)
    print("identical" if not rows else f"{len(rows)} differences")
    return

  d = Path(args.ckpt_dir)
  env, agent = load(d / "params/env.yaml"), load(d / "params/agent.yaml")
  over, bad, notes, warn = diff(env, agent, *default_params(args.task))
  if bad:
    print("cannot reproduce from the CLI:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(1)
  over.sort()

  root = Path(__file__).resolve().parents[1]
  exp = agent["experiment_name"]
  lines = [
    "#!/usr/bin/env bash",
    f"# Reproduce {d.name}: task {args.task}.",
    "# Generated by tools/repro_cmd.py from params/ (all non-default settings).",
    '# Extra arguments are appended (e.g. --env.scene.num-envs 64 --agent.max-iterations 3).',
  ]
  if warn:
    lines += ["# WARNING: not an exact reproduction, these differ and cannot be set here:"]
    lines += [f"#   {w}" for w in warn]
  if notes:
    lines += ["# Settings added to the code after this run (their defaults are assumed to keep", "# the old behaviour):"]
    lines += [f"#   {n}" for n in notes]
  lines += [
    "set -euo pipefail",
    f'cd "$(dirname "$0")/{Path(*[".."] * len(d.resolve().relative_to(root).parts))}"',
  ]
  cmd = [".venv/bin/train", args.task]
  if args.parent:
    p = Path(args.parent)
    ck = sorted(p.glob("model_*.pt"))
    assert len(ck) == 1, f"{p}: expected one model_*.pt"
    warm = f"warm_{p.name}"
    src = f"{p.resolve().relative_to(root)}/{ck[0].name}"
    lines.append(f"mkdir -p logs/rsl_rl/{exp}/{warm}")
    if args.convert:
      lines.append(f".venv/bin/python tools/warmstart_ckpt.py {src} --task {args.task} --out logs/rsl_rl/{exp}/{warm}/{ck[0].name}")
    else:
      lines.append(f"cp {src} logs/rsl_rl/{exp}/{warm}/")
    cmd += ["--agent.resume", "True", "--agent.load-run", warm, "--agent.load-checkpoint", ck[0].name]
  cmd += ["--agent.run-name", f"repro-{d.name}"]
  for k, v in over:
    cmd += [cli_path(k), fmt(v)]
  parts = [shlex.join(cmd[:2])] + [shlex.join(cmd[i : i + 2]) for i in range(2, len(cmd), 2)]
  lines.append(" \\\n  ".join(parts) + ' \\\n  "$@"')
  out = d / "train.sh"
  out.write_text("\n".join(lines) + "\n")
  out.chmod(0o755)
  print(f"{out}: {len(over)} overrides" + (f", {len(notes)} newer settings at default:" if notes else ""))
  for n in notes:
    print("   ", n)
  for w in warn:
    print("    WARNING", w)


if __name__ == "__main__":
  main()
