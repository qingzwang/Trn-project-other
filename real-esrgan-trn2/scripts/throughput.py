"""Steady-state throughput on all NeuronCores: tiles/s (device-only and with host transfer) and 1024^2 images/s.

  tiles  : every worker thread loops on one window batch for --seconds.
           device = input resident on device, output left on device (pure NEFF execution rate);
           e2e    = uint8 upload + run + download + host quantize (NeuronUpscaler._run).
  images : --streams caller threads loop upscale_bgr on a synthetic image (tiling, padding, stitching on host).
"""
import argparse
import json
import os
import threading
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2
import numpy as np
import torch

from real_esrgan_neuron import NeuronUpscaler

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="RealESRGAN_x4plus")
ap.add_argument("--tile", type=int, default=148)
ap.add_argument("--pad", type=int, default=10)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--dtype", default="fp16", choices=["bf16", "fp16", "fp32"])
ap.add_argument("--size", type=int, default=1024)
ap.add_argument("--seconds", type=float, default=600, help="duration of the e2e tile and multi-stream image runs")
ap.add_argument("--short-seconds", type=float, default=120, help="duration of the device-only and 1-stream runs")
ap.add_argument("--streams", default="1,2", help="concurrent image streams to try (1 = single-image latency mode)")
ap.add_argument("--json", default=None)
a = ap.parse_args()

up = NeuronUpscaler(a.model, os.path.expanduser(f"~/models/real-esrgan/{a.model}.pth"), tile=a.tile, pad=a.pad,
                    batch=a.batch, dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype])
up.warmup()
n_cores = len(up.devices)
res = dict(model=a.model, tile=a.tile, pad=a.pad, batch=a.batch, dtype=a.dtype, nki=up.nki, cores=n_cores)


def run_threads(fn, n_threads, seconds):
    """fn(thread_idx, stop_event) -> units done. Returns units/s summed over threads."""
    stop, counts = threading.Event(), [0] * n_threads

    def body(k):
        up._raise_recompile_limit()  # dynamo config is thread-local
        counts[k] = fn(k, stop)

    ths = [threading.Thread(target=body, args=(k,)) for k in range(n_threads)]
    t = time.perf_counter()
    for th in ths:
        th.start()
    time.sleep(seconds)
    stop.set()
    for th in ths:
        th.join()
    return sum(counts) / (time.perf_counter() - t)


x_host = np.random.default_rng(0).integers(0, 256, (a.batch, 3, a.tile, a.tile), dtype=np.uint8)


def tiles_device(k, stop):
    i = up._workers[k]
    n = 0
    with torch.inference_mode():  # same dispatch keys as NeuronUpscaler._run, so the compiled guards match
        # Upload from this thread: torch-neuronx binds a thread's current device on its first transfer, and
        # running a graph on device i with a tensor uploaded by another thread fails ("Inconsistent device IDs").
        x_dev = torch.from_numpy(x_host).to(up.devices[i])
        while not stop.is_set():
            for _ in range(8):  # queue several executions, then wait for the last
                y = up._graphs[i](x_dev)
            y.cpu()  # wait for the queued executions
            n += 8 * a.batch
    return n


def tiles_e2e(k, stop):
    i = up._workers[k]
    n = 0
    while not stop.is_set():
        up._run(i, x_host)
        n += a.batch
    return n


nw = len(up._workers)
res["tiles_per_s_device"] = round(run_threads(tiles_device, nw, a.short_seconds), 1)
res["tiles_per_s_e2e"] = round(run_threads(tiles_e2e, nw, a.seconds), 1)
print(f"tiles/s device-only {res['tiles_per_s_device']}  e2e {res['tiles_per_s_e2e']}", flush=True)

rng = np.random.default_rng(0)
img = cv2.GaussianBlur(rng.integers(0, 256, (a.size, a.size, 3), dtype=np.uint8), (5, 5), 0)
up.upscale_bgr(img)


lat = []


def images(k, stop):
    n = 0
    while not stop.is_set():
        t = time.perf_counter()
        up.upscale_bgr(img)
        lat.append(time.perf_counter() - t)
        n += 1
    return n


for s in [int(v) for v in a.streams.split(",")]:
    lat.clear()
    ips = run_threads(images, s, a.short_seconds if s == 1 else a.seconds)
    q = np.percentile(lat, [50, 99, 100])
    res[f"images_per_s_{s}stream"] = round(ips, 3)
    res[f"latency_s_{s}stream_p50_p99_max"] = [round(v, 3) for v in q]
    print(f"{a.size}^2 images/s with {s} stream(s): {ips:.3f}  ({len(lat)} images, latency p50 {q[0]:.3f} "
          f"p99 {q[1]:.3f} max {q[2]:.3f} s)", flush=True)
print(json.dumps(res))
if a.json:
    with open(a.json, "a") as f:
        f.write(json.dumps(res) + "\n")
