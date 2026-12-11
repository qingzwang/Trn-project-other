"""Check the NKI RRDB kernel against PyTorch on CPU and time it (eager nki_op call on one core)."""
import os
import sys
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from torch_neuronx import nki_op

from real_esrgan_neuron.arch import build_model
from real_esrgan_neuron.nki_rrdb import pack_rrdb_weights, rrdb_kernel

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
H = W = int(sys.argv[2]) if len(sys.argv) > 2 else 128
torch.manual_seed(0)
net, _ = build_model("RealESRGAN_x4plus", os.path.expanduser("~/models/real-esrgan/RealESRGAN_x4plus.pth"))
blk = net.body[5]
# realistic activations: run conv_first + 5 RRDBs on an image crop
import cv2

img = cv2.imread("/tmp/upstream/Real-ESRGAN/inputs/0014.jpg")[:H, :W, ::-1].copy()
img = cv2.resize(img, (W, H)) if img.shape[:2] != (H, W) else img
with torch.no_grad():
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    x = x.repeat(B, 1, 1, 1)
    f = net.conv_first(x)
    for i in range(5):
        f = net.body[i](f)
    ref = blk(f)
    ref_bf16 = blk.to(torch.bfloat16)(f.to(torch.bfloat16)).float()
    blk.float()

w, b = pack_rrdb_weights(blk)
w = w.to(torch.bfloat16)


@nki_op("resr::rrdb_test", mutates_args={})
def rrdb_op(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return rrdb_kernel(x, w, b)


xd, wd, bd = f.to(torch.bfloat16).to("neuron"), w.to("neuron"), b.to("neuron")
t = time.perf_counter()
y = rrdb_op(xd, wd, bd)
torch.neuron.synchronize()
print(f"first call (compile): {time.perf_counter() - t:.1f}s", flush=True)
for _ in range(3):
    rrdb_op(xd, wd, bd)
torch.neuron.synchronize()
n = 20
t = time.perf_counter()
for _ in range(n):
    y = rrdb_op(xd, wd, bd)
torch.neuron.synchronize()
ms = (time.perf_counter() - t) * 1000 / n
y = y.float().cpu()
s = ref.abs().max()
print(f"NKI RRDB B={B} {H}x{W}: {ms:.3f} ms/call -> x69/3 RDBs = body {ms * 23:.1f} ms/call "
      f"({ms * 23 / B:.1f} ms per image)")
print(f"  NKI  vs fp32: max {(y - ref).abs().max() / s:.2e} rel, mean {(y - ref).abs().mean() / ref.abs().mean():.2e} rel")
print(f"  bf16 vs fp32 (CPU reference): max {(ref_bf16 - ref).abs().max() / s:.2e}, "
      f"mean {(ref_bf16 - ref).abs().mean() / ref.abs().mean():.2e}")
