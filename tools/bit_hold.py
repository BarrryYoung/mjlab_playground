"""What a Pit-task policy does with the climb button held and no riser near (11-27).

In training the climb bit (ledge_zone) is 1 only on the pit within 0.40 m before
/ 0.45 m past a riser. Here, for half the envs, ledge_zone is forced to 1 on the
pit everywhere (so climb_mode = 1, climb_high = 1 on rows > 47.5 cm, and the
action's left/right projection is on), the other half keep the real bit. All
spawn at the pit centre facing +x, 2 m before rise 1, command vx = VX_LIST each,
for T s (at vx 0.3 the base stays > 0.8 m short of the riser for 4 s).

Per group, time windows: base pitch (deg, + = nose up), base height above the
pit floor, front / rear wheel lift (wheel centre - radius above the floor, cm),
max |hip - default| (deg), front / rear thigh - default (deg, mean of the pair,
+ = leg swung forward... sign as the joint), x travelled (m), fell (tilt > 80).

usage: python tools/bit_hold.py <task> <ckpt.pt>
env:   T (4)  E (2)  VX_LIST (0,0.3)  H_LIST (0.35,0.60)
"""

import contextlib
import io
import math
import os
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gait_bench as gb  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers import TerminationTermCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import mjlab_playground  # noqa: E402, F401
from mjlab_playground.velocity import mdp  # noqa: E402
from mjlab_playground.velocity.config.go2w_ledge import ledge_mdp  # noqa: E402

D = "cuda:0"
gb.DEVICE = D
T = float(os.environ.get("T", "4"))
E = int(os.environ.get("E", "2"))
VXS = [float(v) for v in os.environ.get("VX_LIST", "0,0.3").split(",")]
HS = [float(v) for v in os.environ.get("H_LIST", "0.35,0.60").split(",")]
R_WHEEL = 0.086
LEGS = ("FL", "FR", "RL", "RR")

task, ck = sys.argv[1], Path(sys.argv[2])
cfg = load_env_cfg(task, play=True)
groups = [(f, vx, h) for f in (0, 1) for vx in VXS for h in HS]
N = len(groups) * E
cfg.scene.num_envs = N
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
cfg.rewards = {}
cfg.observations.pop("critic", None)
assert "zone_front" not in cfg.events, "v23+: not handled"
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device=D)
terrain = env.scene.terrain
robot = env.scene["robot"]
col = list(cfg.scene.terrain.terrain_generator.sub_terrains).index("high_platform")
h_rows = -terrain.terrain_origins[:, col, 2] / 2
g = torch.arange(N, device=D) // E
force = torch.tensor([gr[0] for gr in groups], device=D)[g].bool()
vx_env = torch.tensor([gr[1] for gr in groups], device=D)[g]
row_env = torch.tensor([int(torch.argmin((h_rows - gr[2]).abs())) for gr in groups], device=D)[g]

_zone = ledge_mdp.ledge_zone


def _forced(env_, **kw):
  return _zone(env_, **kw) | (force & ledge_mdp.terrain_in(env_, ledge_mdp.LEDGE_TERRAINS))


ledge_mdp.ledge_zone = _forced  # module global: read at call time by the obs / action / climb_high
term = env.command_manager.get_term("twist")


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = vx_env[ids]
  self.vel_command_b[ids, 1:] = 0.0
  self.is_heading_env[ids] = False
  self.is_standing_env[ids] = False
  if hasattr(self, "straight"):
    self.straight[ids] = True
  self.vel_command_w[ids] = self.vel_command_b[ids]


term._resample_command = types.MethodType(_fixed, term)
policy = gb._load_policy(ck)

jn = list(robot.joint_names)
HIP = [jn.index(f"{leg}_hip_joint") for leg in LEGS]
TH = [jn.index(f"{leg}_thigh_joint") for leg in LEGS]
WB = [robot.body_names.index(f"{leg}_wheel_link") for leg in LEGS]

env.reset()
terrain.terrain_types[:] = col
terrain.terrain_levels[:] = row_env
terrain.env_origins[:] = terrain.terrain_origins[row_env, col]
st = robot.data.default_root_state.clone()
st[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, 0.42], device=D)
st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=D)
st[:, 7:] = 0.0
robot.write_root_state_to_sim(st)
robot.write_joint_state_to_sim(
  robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
)
term._resample_command(torch.arange(N, device=D))
obs, *_ = env.step(torch.zeros(N, env.action_manager.total_action_dim, device=D))
o = terrain.env_origins.clone()
q0 = robot.data.default_joint_pos
x0 = robot.data.root_link_pos_w[:, 0].clone()
i_bit = None

rec = {k: [] for k in ("pitch", "bz", "fw", "rw", "hip", "thF", "thR", "dx", "bit")}
fell = torch.zeros(N, dtype=torch.bool, device=D)
steps = int(T / env.step_dt)
with torch.no_grad():
  for _ in range(steps):
    obs, *_ = env.step(policy(obs["actor"]))
    gv = robot.data.projected_gravity_b
    rec["pitch"].append(torch.rad2deg(torch.atan2(gv[:, 0], -gv[:, 2])))
    rec["bz"].append(robot.data.root_link_pos_w[:, 2] - o[:, 2])
    wz = robot.data.body_link_pos_w[:, WB, 2] - o[:, None, 2] - R_WHEEL
    rec["fw"].append(100 * wz[:, :2].mean(dim=1))
    rec["rw"].append(100 * wz[:, 2:].mean(dim=1))
    q = robot.data.joint_pos - q0
    rec["hip"].append(torch.rad2deg(q[:, HIP].abs().amax(dim=1)))
    rec["thF"].append(torch.rad2deg(q[:, TH[:2]].mean(dim=1)))
    rec["thR"].append(torch.rad2deg(q[:, TH[2:]].mean(dim=1)))
    rec["dx"].append(robot.data.root_link_pos_w[:, 0] - x0)
    rec["bit"].append(ledge_mdp.ledge_zone(env).float())
    fell |= torch.acos((-gv[:, 2]).clamp(-1, 1)) > math.radians(80)
R = {k: torch.stack(v) for k, v in rec.items()}  # [steps, N]
wins = [(0.0, 1.0), (1.0, 2.0), (2.0, T)]
print(f"\n{ck.parent.name} / {ck.name}  E {E}/group, spawn 2 m before rise 1, square on")
print("pitch + = nose up; fw / rw = front / rear wheel lift above the floor (cm); thF / thR = thigh - default (deg)")
for k, (f, vx, h) in enumerate(groups):
  m = g == k
  print(f"\n[{'BUTTON HELD' if f else 'button off '}] vx {vx:.1f}  row h {h_rows[row_env[m][0]].item():.2f} m"
        f"  bit on {100 * R['bit'][:, m].mean().item():.0f}% of steps  fell {int(fell[m].sum())}/{E}")
  for a, b in wins:
    s = slice(int(a / env.step_dt), int(b / env.step_dt))

    def mean(key):
      return R[key][s][:, m].mean().item()

    def mx(key):
      return R[key][s][:, m].amax().item()

    print(f"   {a:.0f}-{b:.0f}s  pitch {mean('pitch'):+5.1f}  base z {mean('bz'):.2f}  fw {mean('fw'):4.1f} (max {mx('fw'):4.1f})"
          f"  rw {mean('rw'):4.1f}  hip {mean('hip'):4.1f}  thF {mean('thF'):+5.1f}  thR {mean('thR'):+5.1f}  dx {R['dx'][s.stop - 1][m].mean().item():.2f}")
