"""End-to-end benchmark / demo of NeuronUpscaler.

  python scripts/bench.py --model RealESRGAN_x4plus --size 1024           # tuned defaults (LNC=1, tile 148, pad 10)
  python scripts/bench.py --input in.jpg --output out.png      # upscale a real image
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# LNC=1 (8 independent cores on trn2.3xlarge) is fastest for this model; must be set before importing torch.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
import cv2
import numpy as np
import torch

from real_esrgan_neuron import NeuronUpscaler

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="RealESRGAN_x4plus")
ap.add_argument("--weights", default=None)
ap.add_argument("--tile", type=int, default=148)
ap.add_argument("--pad", type=int, default=10, help="context px per window side (overlap = 2*pad)")
ap.add_argument("--batch", type=int, default=None, help="default: tuned per LNC")
ap.add_argument("--cores", type=int, default=None, help="number of NeuronCores (default: all)")
ap.add_argument("--dtype", default="fp16", choices=["bf16", "fp16", "fp32"])
ap.add_argument("--cc-args", default="auto", help="neuronx-cc flags; 'auto' = tuned per LNC, '' = backend defaults")
ap.add_argument("--input", default=None)
ap.add_argument("--output", default=None)
ap.add_argument("--size", type=int, default=1024, help="synthetic/resized input size (square) when benchmarking")
ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--json", default=None, help="append result as a JSON line to this file")
ap.add_argument("--u8-out", action="store_true", help="quantize to uint8 on device (default: bf16 out, quantize on host)")
ap.add_argument("--workers-per-core", type=int, default=2)
ap.add_argument("--nki", default="auto", choices=["auto", "on", "off"], help="RRDB blocks as NKI kernels")
a = ap.parse_args()

weights = a.weights or os.path.expanduser(f"~/models/real-esrgan/{a.model}.pth")
n = a.cores or torch.neuron.device_count()
up = NeuronUpscaler(a.model, weights, tile=a.tile, pad=a.pad, batch=a.batch,
                    dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype],
                    devices=list(range(n)), compiler_args=a.cc_args or None, u8_out=a.u8_out, workers_per_core=a.workers_per_core,
                    nki={"auto": "auto", "on": True, "off": False}[a.nki])
t_warm = up.warmup()
print(f"warmup (compile or NEFF-cache load + first run on {n} cores): {t_warm:.1f}s", flush=True)

if a.input:
    img = cv2.imread(a.input, cv2.IMREAD_UNCHANGED)
    if a.size and not a.output:
        img = cv2.resize(img, (a.size, a.size), interpolation=cv2.INTER_AREA)
else:
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (a.size, a.size, 3), dtype=np.uint8), (5, 5), 0)

times = []
for _ in range(a.iters):
    t = time.perf_counter()
    out = up.upscale_bgr(img)
    times.append(time.perf_counter() - t)
h, w = img.shape[:2]
st = up.stride
n_tiles = -(-h // st) * -(-w // st)
med = statistics.median(times)
res = dict(model=a.model, nki=up.nki, dtype=a.dtype, u8_out=a.u8_out, wpc=a.workers_per_core, lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"), tile=a.tile, pad=a.pad, batch=up.batch, cores=n, cc_args=a.cc_args,
           in_hw=[h, w], out_hw=list(out.shape[:2]), tiles=n_tiles, warmup_s=round(t_warm, 1),
           median_s=round(med, 4), times_s=[round(x, 4) for x in times],
           ms_per_tile=round(med * 1000 / n_tiles, 2), in_mpx_per_s=round(h * w / 1e6 / med, 3))
print(json.dumps(res))
if a.json:
    with open(a.json, "a") as f:
        f.write(json.dumps(res) + "\n")
if a.output:
    cv2.imwrite(a.output, out)
    print("wrote", a.output, out.shape)
