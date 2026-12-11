"""Check the NKI tail kernel against the PyTorch tail on CPU (fp32) and time it (eager nki_op call, one core)."""
import os
import sys
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from real_esrgan_neuron.arch import build_model
from real_esrgan_neuron.nki_tail import OUT_CROP, pack_tail_weights, tail_op

name = sys.argv[1] if len(sys.argv) > 1 else "RealESRGAN_x4plus"
h = int(sys.argv[2]) if len(sys.argv) > 2 else 132
dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[sys.argv[3] if len(sys.argv) > 3 else "fp16"]
net, _ = build_model(name, os.path.expanduser(f"~/models/real-esrgan/{name}.pth"))
torch.manual_seed(0)
x = torch.rand(1, 3, 4 * h // (4 // net.scale) if net.scale != 4 else h, h if net.scale == 4 else 4 * h // (4 // net.scale))
with torch.no_grad():  # realistic trunk features for an h x h region
    xin = torch.nn.functional.pixel_unshuffle(x, net.unshuffle) if net.unshuffle > 1 else x
    f = net.conv_first(xin)
    f = f + net.conv_body(net.body(f))
    ref = net.tail(f)[:, :, OUT_CROP:-OUT_CROP, OUT_CROP:-OUT_CROP]
w, b = pack_tail_weights(net)
fd, wd, bd = f.to(dt).to("neuron"), w.to(dt).to("neuron"), b.to("neuron")
t = time.perf_counter()
y = tail_op(fd, wd, bd)
torch.neuron.synchronize()
print(f"first call (compile): {time.perf_counter() - t:.1f}s", flush=True)
for _ in range(3):
    tail_op(fd, wd, bd)
torch.neuron.synchronize()
n = 20
t = time.perf_counter()
for _ in range(n):
    y = tail_op(fd, wd, bd)
torch.neuron.synchronize()
ms = (time.perf_counter() - t) * 1000 / n
y = y.float().cpu()
d = (y.clamp(0, 1) * 255).round() - (ref.clamp(0, 1) * 255).round()
print(f"NKI tail {name} trunk {tuple(f.shape[2:])} -> {tuple(y.shape[2:])}: {ms:.3f} ms/call | "
      f"vs CPU fp32: max abs {(y - ref).abs().max():.4f}, 8-bit mean {d.abs().mean():.4f} max {d.abs().max():.0f}")
