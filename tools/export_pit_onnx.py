"""Export a Pit (V3+) checkpoint to ONNX with the ledge-zone leg symmetrization folded in.

Pit V3+ tasks (go2w_narrowbar) pass the raw leg actions through
narrowbar_mdp.pair_symmetrize while the climb bit is on (ZoneSymJointPositionAction):
a linear map P on the 12 leg actions. The exported graph is

  raw     = actor(obs)
  bit     = obs[:, i_bit]         (newest frame of the climb_mode term; V3-V9: the last
                                   column, V10: followed by climb_high's frames)
  actions = raw with legs := legs + bit * (P legs - legs)   (wheels unchanged)

and has two outputs:
  actions      -> joint targets: default + leg_scale * actions[:12] (SDK order
                  FR FL RR RL x hip thigh calf), wheel velocity = wheel_scale * actions[12:]
  actions_raw  -> what the actor's 'actions' (last action) observation term must be
                  fed next step: training stores the raw output before the projection.

Checks: ONNX vs torch on random inputs with the bit 0 / 1, and a closed loop in
the play env on the pit (rows 0, 3, 6), the env's leg position targets vs the
ONNX 'actions', and obs[:, -1] vs ledge_zone at the projection.
Writes <out_dir>/policy.onnx and interface.json.

V10 appends a second bit, climb_high (the last actor term), read by the actor
only; the check also compares it with the env's climb_high_obs.

usage: python tools/export_pit_onnx.py <task> <ckpt.pt> <out_dir>
"""

import contextlib
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg
from onnx.reference import ReferenceEvaluator

import mjlab_playground  # noqa: F401
from mjlab_playground.velocity import mdp
from mjlab_playground.velocity.config.go2w_ledge.ledge_mdp import ledge_zone
from mjlab_playground.velocity.config.go2w_narrowbar import narrowbar_mdp as nb

task, ck, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
N_LEG = 12

# -- Actor -----------------------------------------------------------------------
sd = torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]
assert not any("normalizer" in k for k in sd), "actor has an obs normalizer: not handled"
idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith("weight")})
layers = []
for n, i in enumerate(idx):
  w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
  lin = torch.nn.Linear(w.shape[1], w.shape[0])
  lin.weight.data.copy_(w)
  lin.bias.data.copy_(b)
  layers.append(lin)
  if n < len(idx) - 1:
    layers.append(torch.nn.ELU())
actor = torch.nn.Sequential(*layers).eval()
obs_dim = layers[0].in_features

# -- Play env: projection parameters, interface, closed-loop check ------------------
cfg = load_env_cfg(task, play=True)
# A tools/distill_bar.py student does not read some actor terms (e.g. climb_high): drop them
# from the play env so its actor observation is the student's input.
for _t in torch.load(ck, map_location="cpu", weights_only=False).get("drop", []):
  cfg.observations["actor"].terms.pop(_t)
jp_cfg = cfg.actions["joint_pos"]
assert isinstance(jp_cfg, nb.ZoneSymJointPositionActionCfg), type(jp_cfg)
actor_terms = list(cfg.observations["actor"].terms)
assert actor_terms[-1] == "climb_mode" or actor_terms[-2:] == ["climb_mode", "climb_high"], actor_terms
HIGH = actor_terms[-1] == "climb_high"
P = nb.pair_symmetrize(torch.eye(N_LEG), jp_cfg.alpha_leg, jp_cfg.alpha_hip)  # legs @ P

cfg.scene.num_envs = 3
cfg.episode_length_s = 1e6
cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
cfg.events.pop("push_robot", None)
cfg.observations["actor"].enable_corruption = False
with contextlib.redirect_stdout(io.StringIO()):
  env = ManagerBasedRlEnv(cfg, device="cpu")
om = env.observation_manager
_hist = [max(1, c.history_length) for c in om._group_obs_term_cfgs["actor"]]
_dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["actor"]]
assert sum(_dims) == obs_dim, (_dims, obs_dim)
_k = om.active_terms["actor"].index("climb_mode")
I_BIT = sum(_dims[: _k + 1]) - 1  # newest frame of climb_mode
I_HIGH = obs_dim - 1 if HIGH else None
assert _dims[_k] == _hist[_k] and (not HIGH or _dims[-1] == _hist[-1])


class PitPolicy(torch.nn.Module):
  def __init__(self, actor, P, i_bit):
    super().__init__()
    self.actor = actor
    self.register_buffer("P", P)
    self.i_bit = i_bit

  def forward(self, obs):
    raw = self.actor(obs)
    bit = obs[:, self.i_bit : self.i_bit + 1]
    legs = raw[:, :N_LEG]
    legs = legs + bit * (legs @ self.P - legs)
    return torch.cat([legs, raw[:, N_LEG:]], dim=1), raw


policy = PitPolicy(actor, P, I_BIT).eval()

onnx_path = out_dir / "policy.onnx"
for f in out_dir.glob("policy.onnx*"):
  f.unlink()
torch.onnx.export(
  policy,
  torch.zeros(1, obs_dim),
  str(onnx_path),
  input_names=["obs"],
  output_names=["actions", "actions_raw"],
  opset_version=17,
)
# go2w_ctrl sizes its tensors from the model's shapes: batch pinned to 1, one file.
m = onnx.load(str(onnx_path))
for t in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
  for d in t.type.tensor_type.shape.dim:
    if d.dim_param:
      d.ClearField("dim_param")
      d.dim_value = 1
onnx.checker.check_model(m)
for f in out_dir.glob("policy.onnx*"):
  f.unlink()
onnx.save_model(m, str(onnx_path), save_as_external_data=False)
ref = ReferenceEvaluator(str(onnx_path))


def run_onnx(x: np.ndarray):
  return ref.run(None, {"obs": x.astype(np.float32)})


rng = np.random.default_rng(0)
err_rand = 0.0
for bit in (0.0, 1.0):
  for _ in range(8):
    x = rng.normal(size=(1, obs_dim)).astype(np.float32)
    x[0, I_BIT] = bit
    if HIGH:
      x[0, I_HIGH] = float(rng.integers(0, 2)) * bit
    with torch.no_grad():
      ya, yr = (t.numpy() for t in policy(torch.from_numpy(x)))
    oa, orr = run_onnx(x)
    err_rand = max(err_rand, float(np.abs(oa - ya).max()), float(np.abs(orr - yr).max()))
assert err_rand < 1e-4, err_rand

# Closed loop: the env (torch actor, its own projection) vs the ONNX outputs.
terrain, robot = env.scene.terrain, env.scene["robot"]
_subs = list(cfg.scene.terrain.terrain_generator.sub_terrains)
col = _subs.index("high_platform" if "high_platform" in _subs else "bar")  # pit / bar ring
term = env.command_manager.get_term("twist")


def _fixed(self, ids):
  self.vel_command_b[ids, 0] = 0.5
  self.vel_command_b[ids, 1:] = 0.0
  self.is_heading_env[ids] = False
  self.is_standing_env[ids] = False
  if hasattr(self, "straight"):
    self.straight[ids] = True
  self.vel_command_w[ids] = self.vel_command_b[ids]


term._resample_command = types.MethodType(_fixed, term)
env.reset()
rows = torch.tensor([0, 3, 6])
terrain.terrain_types[:] = col
terrain.terrain_levels[:] = rows
terrain.env_origins[:] = terrain.terrain_origins[rows, col]
st = robot.data.default_root_state.clone()
st[:, :3] = terrain.env_origins + torch.tensor([0.0, 0.0, 0.42])
st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
st[:, 7:] = 0.0
robot.write_root_state_to_sim(st)
robot.write_joint_state_to_sim(
  robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
)
term._resample_command(torch.arange(3))
jp = env.action_manager.get_term("joint_pos")
wv = env.action_manager.get_term("wheel_vel")
obs, *_ = env.step(torch.zeros(3, env.action_manager.total_action_dim))
err_loop, bit_mismatch, zone_steps, high_steps = 0.0, 0, 0, 0


def _row(x, e):
  return x[e] if torch.is_tensor(x) else x


with torch.no_grad():
  for _ in range(int(9.0 / env.step_dt)):
    o = obs["actor"]
    zone = ledge_zone(env)  # what the projection will read in this step
    bit_mismatch += int((o[:, I_BIT] != zone.float()).sum())
    zone_steps += int(zone.sum())
    if HIGH:
      hi = nb.climb_high_obs(env)[:, 0]
      bit_mismatch += int((o[:, I_HIGH] != hi).sum())
      high_steps += int(hi.sum())
    raw = actor(o)
    obs, *_ = env.step(raw)
    for e in range(3):
      oa, orr = run_onnx(o[e : e + 1].numpy())
      tgt = _row(jp._offset, e) + _row(jp._scale, e) * torch.from_numpy(oa[0, :N_LEG])
      err_loop = max(err_loop, float((jp._processed_actions[e] - tgt).abs().max()))
      err_loop = max(err_loop, float(np.abs(orr[0] - raw[e].numpy()).max()))
top = (robot.data.root_link_pos_w[:, 2] - terrain.env_origins[:, 2]).tolist()
print(
  f"closed loop rows {rows.tolist()}: {zone_steps} zone env-steps ({high_steps} high),"
  f" bit mismatch {bit_mismatch},"
  f" max |env target - onnx| {err_loop:.2e} rad, base z rel. pit floor {[round(z, 2) for z in top]}"
)
assert bit_mismatch == 0 and zone_steps > 0 and err_loop < 1e-4
assert not HIGH or high_steps > 0


# -- Interface ------------------------------------------------------------------
def _plain(o):
  if torch.is_tensor(o):
    o = o.detach().cpu()
    return o.item() if o.numel() == 1 else o.tolist()
  if isinstance(o, (list, tuple)):
    return [_plain(v) for v in o]
  if isinstance(o, dict):
    return {k: _plain(v) for k, v in o.items()}
  return o


group = cfg.observations["actor"]
terms = []
for name, tcfg in zip(om.active_terms["actor"], om._group_obs_term_cfgs["actor"], strict=True):
  terms.append(
    {
      "name": name,
      "dim": int(tcfg.func(env, **tcfg.params).shape[-1]),
      "scale": tcfg.scale if tcfg.scale is not None else 1.0,
      "clip": list(tcfg.clip) if tcfg.clip is not None else None,
    }
  )
hist = group.history_length or 1
assert sum(t["dim"] for t in terms) * hist == obs_dim, (terms, hist, obs_dim)
iface = {
  "task": task,
  "checkpoint": str(ck),
  "obs_dim": obs_dim,
  "history_length": hist,
  "history_layout": "per term: oldest -> newest frames, flattened; terms concatenated in the "
  "order below; after a reset every frame of the buffer is the first observation",
  "terms": terms,
  "outputs": {
    "actions": "leg targets = default_joint_pos + leg_action_scale * actions[:12] (SDK order); "
    "wheel velocity = wheel_action_scale * actions[12:] (rad/s). The ledge-zone symmetrization "
    "is already applied inside the graph.",
    "actions_raw": "feed THIS (not 'actions') to the 'actions' (last action) observation term "
    "next step: training records the raw policy output before the projection.",
  },
  "joint_order_sdk": list(jp._target_names),
  "wheel_order_sdk": list(wv._target_names),
  "default_joint_pos": dict(
    zip(list(robot.joint_names), robot.data.default_joint_pos[0].tolist(), strict=True)
  ),
  "leg_action_scale": float(_row(jp._scale, 0).flatten()[0]) if torch.is_tensor(jp._scale) else jp._scale,
  "wheel_action_scale": float(_row(wv._scale, 0).flatten()[0]) if torch.is_tensor(wv._scale) else wv._scale,
  "climb_mode": "last actor term (1 frame per history step): 1.0 within 0.40 m ahead / 0.45 m "
  "behind a riser >= 12 cm (training: ledge_scan raycast), else 0.0; the graph reads the newest "
  f"frame (obs[{I_BIT}]) for the projection",
  **(
    {
      "climb_high": "last actor term (V10): = climb_mode while the operator selects 'high climb' "
      "(rise above ~47 cm; training: rise > 47.5 cm), else 0.0. Actor input only, the "
      "projection uses climb_mode."
    }
    if HIGH
    else {}
  ),
  "zone_symmetrization": {
    "alpha_leg": jp_cfg.alpha_leg,
    "alpha_hip": jp_cfg.alpha_hip,
    "rule": "per pair (FL/FR, RL/RR): thigh, calf -> mean + alpha_leg * half-difference; "
    "hip -> mirrored half-difference + alpha_hip * common part",
  },
  "command": "[vx, vy, wz] body frame; on the pit the policy was trained on vx U(0.3, 0.8), "
  "vy = wz = 0",
  "check": {
    "onnx_vs_torch_random": err_rand,
    "closed_loop_env_vs_onnx_rad": err_loop,
    "closed_loop_zone_env_steps": zone_steps,
    "closed_loop_high_env_steps": high_steps,
  },
}
(out_dir / "interface.json").write_text(json.dumps(_plain(iface), indent=1, ensure_ascii=False))
print(f"{ck} -> {onnx_path}  (obs {obs_dim}, |onnx - torch| {err_rand:.1e})")
