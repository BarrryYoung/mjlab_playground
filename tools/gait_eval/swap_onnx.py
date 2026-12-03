"""ckpt -> 部署 onnx：以一个同结构（57 维输入、512-256-128 ELU、16 维输出）的已部署 onnx 为模板，
把 actor 权重换成 ckpt 的，再用 onnx.reference 与 torch actor 逐点比对（200 个随机输入）。
模板可用 go2w 仓库 policies/mjlab_go2w_flat_toer_trig_sv15_18696/exported/policy.onnx
（用 SV15 自己的 ckpt 换回去，得到的文件与原 onnx 逐字节一致）。
usage: uv run --no-sync python tools/gait_eval/swap_onnx.py <template.onnx> <model_N.pt> <out.onnx>
"""
import sys, hashlib, onnx, torch, numpy as np
from onnx import numpy_helper
tpl, ck, out = sys.argv[1:4]
m = onnx.load(tpl)
sd = torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]
for init in m.graph.initializer:
  init.CopyFrom(numpy_helper.from_array(sd[init.name].numpy().astype(np.float32), init.name))
onnx.checker.check_model(m)
onnx.save(m, out)
layers = []
for n, i in enumerate([0, 2, 4, 6]):
  w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
  l = torch.nn.Linear(w.shape[1], w.shape[0]); l.weight.data.copy_(w); l.bias.data.copy_(b); layers.append(l)
  if i < 6: layers.append(torch.nn.ELU())
a = torch.nn.Sequential(*layers).eval()
from onnx.reference import ReferenceEvaluator; s = ReferenceEvaluator(out)
err = 0
for _ in range(200):
  x = np.random.randn(1, 57).astype(np.float32)
  err = max(err, np.abs(s.run(None, {"obs": x})[0] - a(torch.from_numpy(x)).detach().numpy()).max())
print(out, "iter", torch.load(ck, map_location="cpu", weights_only=False)["iter"], "max|diff|", f"{err:.2e}", "md5", hashlib.md5(open(out, "rb").read()).hexdigest()[:8])
