"""Wheel toe angle baked into the robot spec (12-01).

Real Go2W: the rear wheels toe out a little, so on a long straight the ground keeps
pushing them outward and the rear hips hold 7-8 N·m (sim with square wheels: ~4).
Sim reproduces the real torque / hip target / lateral force with a rear toe-out of
0.25 deg (~/heat_1130, docs/go2w_rear_hip_heat_report_1201.html).

Each wheel_link body is rotated about the world vertical (taken at the default
standing pose, expressed in the calf frame) by the toe angle. Rotation is about the
body origin = wheel centre, so the wheel position, mass and the leg chain do not
change; the spin axis, geoms and inertia rotate with the body. Positive = toe-out
(wheel nose pointing away from the body centreline).
"""

from functools import partial

import mujoco
import numpy as np

DEFAULT_Q = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}


def _toed_spec(base_fn, toe_deg: dict[str, float]):
  spec = base_fn()
  m = spec.compile()
  d = mujoco.MjData(m)
  for j in range(m.njnt):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
    for k, v in DEFAULT_Q.items():
      if nm.endswith(f"_{k}_joint"):
        d.qpos[m.jnt_qposadr[j]] = v
  mujoco.mj_forward(m, d)
  for leg, deg in toe_deg.items():
    if deg == 0.0:
      continue
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel_link")
    assert bid >= 0, leg
    Rp = d.xmat[m.body_parentid[bid]].reshape(3, 3)  # calf -> world
    axis = Rp.T @ np.array([0.0, 0.0, 1.0])  # world vertical in the calf frame
    sgn = -1.0 if leg[1] == "R" else 1.0  # toe-out: right nose to -y, left to +y
    dq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, axis / np.linalg.norm(axis), np.radians(deg) * sgn)
    b = spec.body(f"{leg}_wheel_link")
    qn = np.zeros(4)
    mujoco.mju_mulQuat(qn, dq, np.array(b.quat, float))  # rotate in the parent frame
    b.quat = qn
  return spec


def with_toe(base_fn, rear_deg: float = 0.0, front_deg: float = 0.0):
  """spec_fn wrapper: rear / front wheel pair toe-out in degrees (negative = toe-in)."""
  return partial(
    _toed_spec,
    base_fn,
    {"RR": rear_deg, "RL": rear_deg, "FR": front_deg, "FL": front_deg},
  )
