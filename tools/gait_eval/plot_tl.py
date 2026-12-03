"""轮子离地高度时间线：plot_tl.py out.png tag1.npz [tag2.npz ...]  每个 npz 取 vx=1.0 的前 2 个环境，5~23 s。
FL/RR（对角 A）蓝系，FR/RL（对角 B）橙系；实线前腿、虚线后腿。"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, paths = sys.argv[1], sys.argv[2:]
rows = []
for p in paths:
  d = np.load(p)
  es = [e for e in range(len(d["vxc"])) if abs(d["vxc"][e] - 1.0) < 1e-6][:2]
  for e in es:
    rows.append((p.split("/")[-1].replace(".npz", ""), d, e))
fig, axs = plt.subplots(len(rows), 1, figsize=(14, 1.9 * len(rows)), sharex=True)
axs = np.atleast_1d(axs)
sty = {0: ("FR", "#e8710a", "-"), 1: ("FL", "#1a73e8", "-"), 2: ("RR", "#1a73e8", "--"), 3: ("RL", "#e8710a", "--")}
for ax, (tag, d, e) in zip(axs, rows):
  t = d["t"]
  run = (t > 5) & (t < 23)
  for k in range(4):
    found = d["found"][:, e, k] > 0
    base = np.median(d["wh"][run & found, e, k])
    nm, c, ls = sty[k]
    ax.plot(t[run], (d["wh"][run, e, k] - base) * 100, color=c, ls=ls, lw=1.1, label=nm)
  ax.set_ylabel(f"{tag}\nenv{e} cm", fontsize=8)
  ax.set_ylim(-1, 10)
  ax.grid(alpha=0.3)
axs[0].legend(ncol=4, fontsize=8, loc="upper right")
axs[-1].set_xlabel("t (s)  (vx=1.0, 5-23 s)")
plt.tight_layout()
plt.savefig(out, dpi=90)
print(out)
