"""0-2 仿真改动。apply(name, cfg) 改 cfg，返回每步回调 step(u, t, vcmd) 或 None。

名字可以用 "+" 连多个：
  toe_r<deg>   后轮 toe-out <deg> 度（负数 = toe-in），绕“默认站姿下的竖直轴”转 wheel body
  toe_f<deg>   前轮同上
  impr<x>      impratio 改成 x
  com<dx>      机身质心前后偏移 dx 米（负 = 往后）
"""
from dataclasses import replace

import mujoco
import numpy as np

DEFAULT_Q = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}


def _quat_axis_angle(axis, ang):
  axis = np.asarray(axis, float)
  axis = axis / np.linalg.norm(axis)
  q = np.zeros(4)
  mujoco.mju_axisAngle2Quat(q, axis, ang)
  return q


def _toe_spec_fn(base_fn, toe):  # toe: {leg: deg toe-out}
  def fn():
    spec = base_fn()
    m = spec.compile()
    d = mujoco.MjData(m)
    for j in range(m.njnt):
      nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
      for k, v in DEFAULT_Q.items():
        if nm.endswith(f"_{k}_joint"):
          d.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m, d)
    for leg, deg in toe.items():
      bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel_link")
      pid = m.body_parentid[bid]
      Rp = d.xmat[pid].reshape(3, 3)  # parent (calf) -> world
      zloc = Rp.T @ np.array([0, 0, 1.0])  # world vertical in calf frame
      sgn = -1.0 if leg[1] == "R" else 1.0  # toe-out: right wheel nose to -y, left to +y
      if leg[0] == "R" or leg[0] == "F":
        pass
      dq = _quat_axis_angle(zloc, np.radians(deg) * sgn)
      b = spec.body(f"{leg}_wheel_link")
      q0 = np.array(b.quat, float)
      qn = np.zeros(4)
      mujoco.mju_mulQuat(qn, dq, q0)  # rotate in parent frame
      b.quat = qn
    return spec

  return fn


def apply(name, cfg):
  toe = {}
  for part in name.split("+"):
    if part.startswith("toe_r"):
      v = float(part[5:])
      toe.update(RR=v, RL=v)
    elif part[:6] in ("toe_RL", "toe_RR", "toe_FL", "toe_FR"):  # one wheel, added on top of the others
      leg = part[4:6]
      toe[leg] = toe.get(leg, 0.0) + float(part[6:])
    elif part.startswith("toe_f"):
      v = float(part[5:])
      toe.update(FR=v, FL=v)
    elif part == "hull":
      from mjlab_playground.velocity.config.go2w.env_cfgs import get_spec_m22_hull_wheels
      ent = cfg.scene.entities["robot"]
      cfg.scene.entities["robot"] = replace(ent, spec_fn=get_spec_m22_hull_wheels)
    elif part.startswith("impr"):
      cfg.sim.mujoco.impratio = float(part[4:])
    elif part.startswith("com"):
      dx = float(part[3:])
      ev = cfg.events.get("base_com")
      assert ev is not None, list(cfg.events)
      ev.params["ranges"] = {0: (dx, dx), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    else:
      raise ValueError(f"unknown mod {part}")
  if toe:
    ent = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(ent, spec_fn=_toe_spec_fn(ent.spec_fn, toe))
  return None
