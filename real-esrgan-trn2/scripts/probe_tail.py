"""Single-core probe of the x4 tail (conv_up1 / conv_up2 / conv_hr / conv_last) inside a tiled window.

Variants (all on one 160x160 window, pad 16 -> the kept output is the central 512x512):
  full      tail on the whole window, crop afterwards (original)
  crop      crop the trunk features first (TAIL_MARGIN context), tail only where needed
  crop_sub  crop + sub-pixel conv_up1/conv_up2 (4 x 2x2 convs at the lower resolution)
  crop_nki  crop + NKI tail kernel (nki_tail.py)
  trunk     conv_first + body + conv_body only (no tail): tail time = variant - trunk
Prints ms per window and the error of the kept output vs CPU fp32 (8-bit levels).
"""
import argparse
import os
import sys
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn as nn

from real_esrgan_neuron.arch import build_model

ap = argparse.ArgumentParser()
ap.add_argument("variant", choices=["full", "crop", "crop_sub", "crop_nki", "trunk"])
ap.add_argument("--model", default="RealESRGAN_x4plus")
ap.add_argument("--tile", type=int, default=160)
ap.add_argument("--pad", type=int, default=16)
ap.add_argument("--dtype", default="fp16")
ap.add_argument("--no-nki-body", action="store_true")
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--cc-args", default="--model-type=unet-inference -O2")
a = ap.parse_args()
dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]

net, preset = build_model(a.model, os.path.expanduser(f"~/models/real-esrgan/{a.model}.pth"))
oc = a.pad * preset.scale
torch.manual_seed(0)
x = torch.rand(1, 3, a.tile, a.tile)
with torch.no_grad():
    ref = net(x)[:, :, oc:-oc, oc:-oc]


class Trunk(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        n = self.n
        f = n.conv_first(torch.nn.functional.pixel_unshuffle(x, n.unshuffle) if n.unshuffle > 1 else x)
        return f + n.conv_body(n.body(f))


class Variant(nn.Module):
    def __init__(self, n, mode):
        super().__init__()
        self.n, self.mode = n, mode

    def forward(self, x):
        if self.mode == "full":
            return self.n(x)[:, :, oc:-oc, oc:-oc]
        return self.n(x, out_crop=oc)


if a.variant == "crop_sub":
    net.use_subpixel_upconv()
if a.variant == "crop_nki":
    from real_esrgan_neuron.nki_tail import use_nki_tail

    use_nki_tail(net, dt)
if not a.no_nki_body:
    from real_esrgan_neuron.nki_rrdb import use_nki_rrdb

    use_nki_rrdb(net, dt)
mod = Trunk(net) if a.variant == "trunk" else Variant(net, a.variant)
dev = torch.device("neuron", 0)
mod = mod.to(dev, dt)
cm = torch.compile(mod, backend="neuron", dynamic=False, fullgraph=True, options={"compiler_args": a.cc_args})
xd = x.to(dev, dt)
with torch.inference_mode():
    t = time.perf_counter()
    y = cm(xd)
    torch.neuron.synchronize()
    tc = time.perf_counter() - t
    for _ in range(3):
        cm(xd)
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(a.iters):
        y = cm(xd)
    torch.neuron.synchronize()
    ms = (time.perf_counter() - t) * 1000 / a.iters
msg = f"{a.variant:9s} {a.model} tile={a.tile}/{a.pad} {a.dtype}: {ms:6.2f} ms/window (first call {tc:.0f}s)"
if a.variant != "trunk":
    d = (y.float().cpu().clamp(0, 1) * 255).round() - (ref.clamp(0, 1) * 255).round()
    mse = (d ** 2).mean().item()
    msg += f" | vs CPU fp32: PSNR {10 * torch.log10(torch.tensor(255.0 ** 2 / max(mse, 1e-12))).item():.1f} dB, " \
           f"mean {d.abs().mean().item():.3f}, max {d.abs().max().item():.0f}"
print("RESULT " + msg, flush=True)
