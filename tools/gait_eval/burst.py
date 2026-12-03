"""抬脚瞬间力矩分析：以离地时刻为 0，对齐 -0.4..+0.5 s 的 hip/thigh/calf 力矩和角速度。"""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from gscore import lifts
J = ("hip", "thigh", "calf")
def ana(path, pre=20, post=25):
  d = np.load(path); t = d["t"]; dt = t[1] - t[0]
  run = (t >= 5.0) & (t < 23.0)
  jt = d["jtau"]; jq = d["jall"]; fd = d["found"] > 0.5
  segs = {j: [] for j in J}; vsegs = {j: [] for j in J}; steady = {j: [] for j in J}
  rate_pk = {j: [] for j in J}
  for e in range(jt.shape[1]):
    if d["fell"][e]: continue
    for k in range(4):
      for i, j2 in lifts(fd[:, e, k], t, run):
        if i - pre < 0 or i + post >= len(t): continue
        for a, jn in enumerate(J):
          c = k * 4 + a
          tau = jt[i - pre:i + post, e, c]
          q = jq[i - pre - 1:i + post, e, c]
          segs[jn].append(tau); vsegs[jn].append(np.diff(q) / dt)
          # 稳态参考：离地前 0.4~0.2 s 的均值
          steady[jn].append(tau[:10].mean())
          rate_pk[jn].append(np.abs(np.diff(tau[pre - 8:pre + 8])).max() / dt)
  out = {}
  for jn in J:
    S = np.array(segs[jn]); V = np.array(vsegs[jn])
    out[jn] = dict(n=len(S), mean=S.mean(0), vmean=V.mean(0),
                   pk=np.abs(S[:, pre - 8:pre + 8]).max(1),  # 离地前后 ±0.16 s 峰值 |tau|
                   base=np.abs(np.array(steady[jn])),
                   rate=np.array(rate_pk[jn]),
                   vpk=np.abs(V[:, pre - 8:pre + 8]).max(1))
  return out, dt, pre
if __name__ == "__main__" and sys.argv[1] != "-l":
  for p in sys.argv[1:]:
    o, dt, pre = ana(p)
    print(f"== {p.split('/')[-1]}  (n={o['hip']['n']} 次抬脚)")
    print(f"{'joint':6s} {'稳态|τ|':>8s} {'离地±0.16s峰|τ|':>14s} {'峰/稳':>6s} {'最大dτ/dt':>10s} {'峰角速度':>8s}")
    for jn in J:
      r = o[jn]
      print(f"{jn:6s} {np.median(r['base']):8.2f} {np.median(r['pk']):14.2f} {np.median(r['pk'])/max(np.median(r['base']),1e-3):6.2f} {np.median(r['rate']):10.0f} {np.median(r['vpk']):8.2f}")
    print("  平均力矩曲线 (每 0.04 s, 0=离地):")
    for jn in J:
      m = o[jn]["mean"]; v = o[jn]["vmean"]
      print(f"  {jn:5s} τ " + " ".join(f"{x:6.1f}" for x in m[::2]))
      print(f"  {'':5s} ω " + " ".join(f"{x:6.1f}" for x in v[::2]))
    print("  t(s)    " + " ".join(f"{(i - pre) * dt:6.2f}" for i in range(0, len(m), 2)))

def line(path):
  """一行：小腿收腿峰角速度 / 小腿最大 dτ/dt / 大腿憋力（离地前 0.3 s 平均力矩最大偏离稳态）/ 三关节峰 |τ|。"""
  o, dt, pre = ana(path)
  d = np.load(path); t = d["t"]; run = (t >= 5.0) & (t < 23.0); fd = d["found"] > 0.5
  P, Z, TL = [], [], []
  for e in range(fd.shape[1]):
    tot = d["fz"][:, e].sum(1)
    for k in range(4):
      for i, j2 in lifts(fd[:, e, k], t, run):
        if i - 20 < 0: continue
        P.append(tot[i - 4:i + 1].max() / tot[i - 20:i - 15].mean())
        Z.append((d["pz"][i, e] - d["pz"][i - 15, e]) * 1000)
        TL.append(d["fz"][i - 3:i, e, k].max() / (tot[max(i - 50, 0):i].mean() / 4))
  th = o["thigh"]["mean"]; pre_dev = np.abs(th[pre - 15:pre] - th[:5].mean()).max()
  return (f"{path.split('/')[-1][:-4]:14s} n={o['calf']['n']:4d}  calfω {np.median(o['calf']['vpk']):4.1f}  calf dτ/dt {np.median(o['calf']['rate']):4.0f}"
          f"  thighω {np.median(o['thigh']['vpk']):4.1f} thigh dτ/dt {np.median(o['thigh']['rate']):4.0f}  憋力 {pre_dev:4.1f}"
          f"  离地负载 {np.median(TL):4.2f}  蹬 {np.median(P):4.2f}× 顶 {np.median(Z):4.1f}mm"
          f"  峰|τ| h/t/c {np.median(o['hip']['pk']):3.1f}/{np.median(o['thigh']['pk']):3.1f}/{np.median(o['calf']['pk']):3.1f}")
if __name__ == "__main__" and sys.argv[1] == "-l":
  for p in sys.argv[2:]: print(line(p))
