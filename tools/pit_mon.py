"""Follow a pit training log (logs/nohup/*.log) and print one line every N iterations.

usage: python3 -I tools/pit_mon.py <log> <every N> <run name> [tag]

Fields (from the rsl_rl console block):
  lv / p90   Curriculum/terrain_levels/high_platform (mean / p90)
  fell       Episode_Termination/fell_over / all terminations (whole batch)
  std        Mean action std
  hgain      Episode_Reward/ledge_height_gain
  cq         Metrics/climb_quality
  pitch      Metrics/zone_pitch_deg (zone mean |pitch|)
  wyaw       Metrics/zone_wall_yaw_deg (v16: zone mean |heading off the riser normal|)
  sq / drift Episode_Reward/zone_square_up, heading_drift
  thd / cad  Metrics/bar_thigh_lr_diff_deg, bar_calf_lr_diff_deg
  ltrk       Episode_Metrics/track_lin_vel_err (whole batch)
Prints a Traceback as soon as it shows up and a last line when the train
process (matched by its run name) is gone.
"""

import re
import subprocess
import sys
import time

log, every, run = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tag = f"[{sys.argv[4]}] " if len(sys.argv) > 4 else ""
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KEYS = {
  "lv": "Curriculum/terrain_levels/high_platform",
  "p90": "Curriculum/terrain_levels/high_platform_p90",
  "std": "Mean action std",
  "hgain": "Episode_Reward/ledge_height_gain",
  "cq": "Metrics/climb_quality",
  "pitch": "Metrics/zone_pitch_deg",
  "wyaw": "Metrics/zone_wall_yaw_deg",
  "sq": "Episode_Reward/zone_square_up",
  "drift": "Episode_Reward/heading_drift",
  "thd": "Metrics/bar_thigh_lr_diff_deg",
  "cad": "Metrics/bar_calf_lr_diff_deg",
  "ltrk": "Episode_Metrics/track_lin_vel_err",
}


def fmt(it, blk):
  term = {k: v for k, v in blk.items() if k.startswith("Episode_Termination/")}
  tot = sum(term.values())
  fell = term.get("Episode_Termination/fell_over", 0.0) / tot if tot > 0 else float("nan")
  parts = [f"it {it}:"]
  for short, key in KEYS.items():
    v = blk.get(key)
    parts.append(f"{short}=-" if v is None else f"{short}={v:.3f}")
    if short == "p90":
      parts.append(f"fell={fell:.3f}")
  return tag + " ".join(parts)


def alive():
  r = subprocess.run(["pgrep", "-f", f"run-name {run}"], capture_output=True, text=True)
  return r.returncode == 0


pos, buf, it, blk, last_it, last_blk = 0, "", None, {}, None, {}
idle = 0
while True:
  try:
    with open(log, errors="replace") as f:
      f.seek(pos)
      chunk = f.read()
      pos = f.tell()
  except FileNotFoundError:
    chunk = ""
  if chunk:
    idle = 0
    buf += ANSI.sub("", chunk)
    *lines, buf = buf.split("\n")
    for ln in lines:
      if "Traceback" in ln:
        print(tag + "TRACEBACK in log", flush=True)
      m = re.search(r"Learning iteration (\d+)/(\d+)", ln)
      if m:
        if it is not None:
          last_it, last_blk = it, blk
          if it % every == 0:
            print(fmt(it, blk), flush=True)
        it, blk = int(m.group(1)), {}
        continue
      m = re.match(r"\s*(.+?):\s+(-?[0-9.]+(?:e-?\d+)?)\s*$", ln)
      if m and it is not None:
        try:
          blk[m.group(1).strip()] = float(m.group(2))
        except ValueError:
          pass
  else:
    idle += 1
    if idle >= 6 and not alive():
      if it is not None:
        print(tag + "train process exited, last " + fmt(it, blk), flush=True)
      else:
        print(tag + "train process exited before the first iteration", flush=True)
      sys.exit(0)
  time.sleep(10)
