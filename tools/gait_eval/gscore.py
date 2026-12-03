"""步态全面打分（12-03 夜）。输入 diag.py 的 npz（需 wh/rp 字段），按 vx 分组 + 总体。

好步态定义（用户）：过几秒对角线轮流抬一下，抬的高度相仿。
迈步事件 = 单腿离地 >= 0.1 s。对角事件 = FL+RR（A）或 FR+RL（B）两腿离地区间重叠 >= 0.06 s。
指标：
  rate   对角事件 次/s           gap    相邻对角事件间隔中位 s   gcv  间隔变异系数（越小越均匀）
  alt    相邻对角事件 A/B 交替比例  bal  min(A,B)/max(A,B) 次数   pair 迈步里属于对角事件的比例
  lone   不成对迈步 次/s          flash  闪断（离地 <0.1 s）次/s
  air    对角事件离地时长中位 s     h      抬高峰值中位 cm（轮心高于行驶时基线）
  hcv    四腿抬高中位的 min/max     habA/B 对角 A 和 B 抬高比   hsd  同一腿每次抬高的变异系数
  burst  间隔 < 0.5 s 的比例（连迈）
  vxe    |vx - cmd| 均值            yaw   20 s 偏航（deg）  rp    roll/pitch 标准差 deg
  hipT   后髋 |力矩| 均值 N·m        fell  摔倒数
"""

import sys

import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
A = (1, 2)  # FL+RR
B = (0, 3)  # FR+RL


def lifts(c, t, run):
  ev = []
  i = 1
  n = len(t)
  while i < n:
    if run[i] and c[i - 1] and not c[i]:
      j = i
      while j < n and not c[j]:
        j += 1
      ev.append((i, j))
      i = j
    else:
      i += 1
  return ev


def env_stats(d, e, t0=5.0, t1=23.0):
  t = d["t"]
  dt = t[1] - t[0]
  run = (t > t0) & (t < t1)
  dur = run.sum() * dt
  found = d["found"][:, e] > 0
  wh = d["wh"][:, e]
  base = np.array([np.median(wh[run & found[:, k], k]) if (run & found[:, k]).any() else np.nan for k in range(4)])
  steps = {k: [] for k in range(4)}
  flash = 0
  for k in range(4):
    for i, j in lifts(found[:, k], t, run):
      if (j - i) * dt >= 0.1:
        steps[k].append((i, j, (wh[i:j, k].max() - base[k]) * 100))
      else:
        flash += 1
  used = {k: set() for k in range(4)}
  diag = []
  for name, (a, b) in (("A", A), ("B", B)):
    for ia, (i0, j0, h0) in enumerate(steps[a]):
      for ib, (i1, j1, h1) in enumerate(steps[b]):
        ov = (min(j0, j1) - max(i0, i1)) * dt
        if ov >= 0.06 and ib not in used[b]:
          used[a].add(ia)
          used[b].add(ib)
          diag.append((min(i0, i1), name, max(j0, j1) - min(i0, i1), {a: h0, b: h1}))
          break
  diag.sort()
  nsteps = sum(len(v) for v in steps.values())
  lone = nsteps - sum(len(v) for v in used.values())
  r = dict(dur=dur, nd=len(diag), nA=sum(x[1] == "A" for x in diag), nB=sum(x[1] == "B" for x in diag),
           lone=lone, flash=flash, nsteps=nsteps)
  r["gaps"] = [(y[0] - x[0]) * dt for x, y in zip(diag, diag[1:])]
  r["alt"] = [x[1] != y[1] for x, y in zip(diag, diag[1:])]
  r["air"] = [x[2] * dt for x in diag]
  r["hleg"] = {k: [x[3][k] for x in diag if k in x[3]] for k in range(4)}
  r["hA"] = [np.mean(list(x[3].values())) for x in diag if x[1] == "A"]
  r["hB"] = [np.mean(list(x[3].values())) for x in diag if x[1] == "B"]
  cmd, vx = d["cmd"][:, e], d["vx"][:, e]
  r["vxe"] = np.abs(vx[run] - cmd[run]).mean()
  wz = d["wz"][:, e]
  r["yaw"] = np.degrees(wz[(t >= 3) & (t < 23)].sum() * dt)
  rp = d["rp"][:, e]
  r["roll"] = np.degrees(rp[run, 0].std())
  r["pitch"] = np.degrees(rp[run, 1].std())
  r["hipT"] = np.abs(d["tau"][run, e, 2:4]).mean()
  r["fell"] = bool(d["fell"][e])
  # 落地冲击：每次迈步落地后 0.1 s 内竖直力峰值 / 行驶时该腿竖直力中位
  fz = d["fz"][:, e]
  imp = []
  for k in range(4):
    st = np.median(fz[run & found[:, k], k])
    for i, j, _ in steps[k]:
      imp.append(fz[j:j + int(0.1 / dt), k].max() / max(st, 1.0))
  r["imp"] = imp
  # 停车段（23~28 s）腿是否乱动：任何离地
  stop = t > 24.0
  r["stop_lift"] = int(sum(len(lifts(found[:, k], t, stop)) for k in range(4)))
  return r


def summarize(rs):
  dur = sum(r["dur"] for r in rs)
  g = np.concatenate([r["gaps"] for r in rs]) if any(len(r["gaps"]) for r in rs) else np.array([])
  al = np.concatenate([r["alt"] for r in rs]) if any(len(r["alt"]) for r in rs) else np.array([])
  air = np.concatenate([r["air"] for r in rs]) if any(len(r["air"]) for r in rs) else np.array([])
  nA = sum(r["nA"] for r in rs)
  nB = sum(r["nB"] for r in rs)
  hl = [np.concatenate([r["hleg"][k] for r in rs]) for k in range(4)]
  hmed = [np.median(h) if len(h) else np.nan for h in hl]
  hA = np.concatenate([r["hA"] for r in rs]) if nA else np.array([np.nan])
  hB = np.concatenate([r["hB"] for r in rs]) if nB else np.array([np.nan])
  hsd = np.nanmean([h.std() / max(h.mean(), 1e-3) for h in hl if len(h) > 2]) if any(len(h) > 2 for h in hl) else np.nan
  nst = sum(r["nsteps"] for r in rs)
  out = dict(
    rate=(nA + nB) / dur,
    gap=np.median(g) if len(g) else np.nan,
    gcv=g.std() / g.mean() if len(g) > 2 else np.nan,
    burst=(g < 0.5).mean() if len(g) else np.nan,
    alt=al.mean() if len(al) else np.nan,
    bal=min(nA, nB) / max(nA, nB, 1),
    pair=1 - sum(r["lone"] for r in rs) / max(nst, 1),
    lone=sum(r["lone"] for r in rs) / dur,
    flash=sum(r["flash"] for r in rs) / dur,
    air=np.median(air) if len(air) else np.nan,
    h=np.nanmedian(np.concatenate(hl)) if sum(len(h) for h in hl) else np.nan,
    hcv=np.nanmin(hmed) / np.nanmax(hmed) if np.isfinite(hmed).sum() == 4 else np.nan,
    hAB=np.nanmedian(hA) / np.nanmedian(hB) if nA and nB else np.nan,
    hsd=hsd,
    vxe=np.mean([r["vxe"] for r in rs]),
    yaw=np.mean([abs(r["yaw"]) for r in rs]),
    roll=np.mean([r["roll"] for r in rs]),
    pitch=np.mean([r["pitch"] for r in rs]),
    hipT=np.mean([r["hipT"] for r in rs]),
    fell=sum(r["fell"] for r in rs),
    stopl=sum(r["stop_lift"] for r in rs),
    cyc=np.median(g[g > 0.8]) if (g > 0.8).sum() else np.nan,
    ccv=g[g > 0.8].std() / g[g > 0.8].mean() if (g > 0.8).sum() > 2 else np.nan,
    imp=np.median(np.concatenate([r["imp"] for r in rs])) if any(len(r["imp"]) for r in rs) else np.nan,
  )
  out["hleg"] = hmed
  return out


COLS = ["rate", "gap", "gcv", "burst", "alt", "bal", "pair", "lone", "flash", "air", "h", "hcv", "hAB", "hsd",
        "vxe", "yaw", "roll", "pitch", "hipT", "fell", "stopl", "imp", "cyc", "ccv"]


def fmt(v):
  if isinstance(v, (int, np.integer)):
    return f"{v:6d}"
  return f"{v:6.2f}"


def main():
  paths = sys.argv[1:]
  print(f"{'tag':14s}{'vx':>5s} " + "".join(f"{c:>6s}" for c in COLS) + "   h(FR FL RR RL)cm")
  for p in paths:
    d = np.load(p)
    tag = p.split("/")[-1].replace(".npz", "")
    vxc = d["vxc"]
    rs_all = [env_stats(d, e) for e in range(len(vxc))]
    groups = [(v, [r for r, x in zip(rs_all, vxc) if x == v]) for v in sorted(set(vxc.tolist()))]
    for v, rs in groups + [(-1, rs_all)]:
      s = summarize(rs)
      vs = "all" if v < 0 else f"{v:.1f}"
      print(f"{tag:14s}{vs:>5s} " + "".join(fmt(s[c]) for c in COLS) + "   " + " ".join(f"{x:4.1f}" for x in s["hleg"]))


if __name__ == "__main__":
  main()
