"""Bisect which in-graph pre/post-processing op slows the compiled network down."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn as nn

from real_esrgan_neuron.arch import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--tile", type=int, default=128)
ap.add_argument("--cc-args", default=None)
a = ap.parse_args()
v = set(a.variant.split("+"))  # u8in, nhwc_in, crop, u8out, nhwc_out


class W(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        if "nhwc_in" in v:
            x = x.permute(0, 3, 1, 2)
        if "u8in" in v:
            x = x.to(torch.bfloat16) * (1.0 / 255.0)
        y = self.net(x)
        if "crop" in v:
            y = y[:, :, 32:-32, 32:-32]
        if "u8out" in v:
            y = (y.float().clamp(0, 1) * 255).round().to(torch.uint8)
        if "nhwc_out" in v:
            y = y.permute(0, 2, 3, 1).contiguous()
        return y


net, _ = build_model("RealESRGAN_x4plus", os.path.expanduser("~/models/real-esrgan/RealESRGAN_x4plus.pth"))
dev = torch.device("neuron:0")
m = W(net).to(dev, torch.bfloat16)
shape = (a.batch, a.tile, a.tile, 3) if "nhwc_in" in v else (a.batch, 3, a.tile, a.tile)
x = (torch.rand(shape) * 255).to(torch.uint8 if "u8in" in v else torch.bfloat16)
if "u8in" not in v:
    x = x / 255
x = x.to(dev)
opts = {"compiler_args": a.cc_args} if a.cc_args else None
cm = torch.compile(m, backend="neuron", dynamic=False, fullgraph=True, options=opts)
with torch.inference_mode():
    t = time.perf_counter()
    cm(x)
    torch.neuron.synchronize()
    tc = time.perf_counter() - t
    for _ in range(3):
        cm(x)
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        y = cm(x)
    torch.neuron.synchronize()
    ms = (time.perf_counter() - t) * 100
print(f"RESULT variant={a.variant} b={a.batch} cc={a.cc_args}: compile {tc:.0f}s, {ms:.1f} ms/call, {ms / a.batch:.2f} ms/tile")
