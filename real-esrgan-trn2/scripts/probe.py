"""Quick probe: compile one model/tile/batch/dtype on neuron:0, report compile time, latency, error vs CPU fp32."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from real_esrgan_neuron.arch import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="RealESRGAN_x4plus")
ap.add_argument("--tile", type=int, default=128)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--dtype", default="bf16")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--cc-args", default=None)
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--nki", action="store_true", help="RRDB blocks as NKI kernels")
a = ap.parse_args()
dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]

model, _ = build_model(a.model, os.path.expanduser(f"~/models/real-esrgan/{a.model}.pth"))
torch.manual_seed(0)
x = torch.rand(a.batch, 3, a.tile, a.tile)
ref = model(x)
if a.nki:
    from real_esrgan_neuron.nki_rrdb import use_nki_rrdb

    use_nki_rrdb(model, dt)

dev = torch.device("neuron", a.device)
m = model.to(dev, dt)
opts = {"compiler_args": a.cc_args} if a.cc_args else None
cm = torch.compile(m, backend="neuron", dynamic=False, fullgraph=True, options=opts)
xd = x.to(dev, dt)
with torch.inference_mode():
    t = time.perf_counter()
    y = cm(xd)
    torch.neuron.synchronize()
    print(f"first call (compile+run): {time.perf_counter() - t:.1f}s", flush=True)
    for _ in range(3):
        cm(xd)
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(a.iters):
        y = cm(xd)
    torch.neuron.synchronize()
    ms = (time.perf_counter() - t) * 1000 / a.iters
err = (y.float().cpu() - ref).abs()
mpx = a.batch * a.tile * a.tile / 1e6
print(f"{a.model}{' NKI' if a.nki else ''} tile={a.tile} b={a.batch} {a.dtype}: {ms:.2f} ms/call, {ms / a.batch:.2f} ms/tile, "
      f"{mpx / ms * 1000:.3f} input MPx/s | max_err={err.max():.4f} mean_err={err.mean():.5f} "
      f"(x255: max {err.max() * 255:.1f})")
