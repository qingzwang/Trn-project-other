"""L40S counterpart of scripts/throughput.py: N model instances (one process each) on one GPU, fp16.

Same work as on Trainium: tile 148 / pad 10 windows at batch 1 (default), uint8 in, cropped uint8 out (the
crop + quantize are inside the compiled graph), 1024^2 synthetic images tiled / reflect-padded /
stitched on the host exactly like NeuronUpscaler.upscale_rgb. The tile graph is
torch.compile(mode="reduce-overhead") (CUDA graphs; fastest variant measured, see gpu_probe.py).

Phases (all instances start together after a barrier and run the same wall-clock duration):
  tiles_device : input resident on GPU, sync every 8 calls        (pure GPU execution rate)
  tiles_e2e    : pinned H2D upload + run + D2H per window          (like NeuronUpscaler._run)
  images       : upscale 1024^2 images end to end, latency per image
A sampler thread logs nvidia-smi power / SM clock / temperature / utilisation every 15 s.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def build(tile, pad, tail="crop"):
    import torch
    import torch.nn as nn

    sys.path.insert(0, HERE)
    from arch import build_model

    torch.backends.cudnn.benchmark = True
    net, preset = build_model("RealESRGAN_x4plus", os.path.join(HERE, "RealESRGAN_x4plus.pth"))
    scale = preset.scale

    class TileGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            x = x.to(torch.float16).contiguous(memory_format=torch.channels_last) * (1.0 / 255.0)
            c = pad * scale
            if tail == "crop":
                y = self.net(x, out_crop=c)
            else:
                y = self.net(x)[:, :, c:-c, c:-c]
            return (y.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    g = TileGraph().cuda().half().eval().to(memory_format=torch.channels_last)
    if tail == "crop":  # crop the trunk features before the x4 tail + sub-pixel up-convs (arch.py; exact)
        net.float().use_subpixel_upconv()  # fold the kernels in fp32 (5-D buffers: not channels_last-able)
        for k in (1, 2):
            setattr(net, f"_up{k}_phase", getattr(net, f"_up{k}_phase").half())
        g = g.half()  # params back to fp16 (memory format is kept)
    return torch.compile(g, mode="reduce-overhead"), scale


def worker(rank, a, barrier, q):
    import torch

    torch.cuda.set_device(0)
    T, p = a.tile, a.pad
    graph, s = build(T, p, a.tail)
    st = T - 2 * p
    pinned = torch.empty((1, 3, T, T), dtype=torch.uint8).pin_memory()

    def run(x_np):  # host uint8 [1,3,T,T] -> host uint8 [1,3,st*s,st*s]
        pinned.numpy()[...] = x_np
        y = graph(pinned.to("cuda", non_blocking=True))
        return y.cpu().numpy()

    rng = np.random.default_rng(rank)
    x_host = rng.integers(0, 256, (1, 3, T, T), dtype=np.uint8)
    # synthetic image like throughput.py (random + 5x5 blur); content does not change CNN speed
    img = rng.integers(0, 256, (a.size, a.size, 3)).astype(np.float32)
    k = np.ones(5, np.float32) / 5
    img = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, img)
    img = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, img).astype(np.uint8)

    def upscale_bgr(bgr):
        rgb = bgr[:, :, ::-1]
        h, w, _ = rgb.shape
        ny, nx = math.ceil(h / st), math.ceil(w / st)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        padded = np.pad(chw, ((0, 0), (p, p + ny * st - h), (p, p + nx * st - w)), mode="reflect")
        out = np.empty((3, ny * st * s, nx * st * s), np.uint8)
        buf = np.zeros((1, 3, T, T), np.uint8)
        for ty in range(ny):
            for tx in range(nx):
                buf[0] = padded[:, ty * st:ty * st + T, tx * st:tx * st + T]
                out[:, ty * st * s:(ty + 1) * st * s, tx * st * s:(tx + 1) * st * s] = run(buf)[0]
        return np.ascontiguousarray(out[:, :h * s, :w * s].transpose(1, 2, 0)[:, :, ::-1])

    with torch.inference_mode():
        for _ in range(5):  # compile + CUDA-graph capture
            run(x_host)
        upscale_bgr(img)
        x_dev = torch.from_numpy(x_host).cuda()
        torch.cuda.synchronize()
        for phase, dur in [("tiles_device", a.short_seconds), ("tiles_e2e", a.seconds), ("images", a.seconds)]:
            barrier.wait()
            t_end = time.perf_counter() + dur
            n, lat = 0, []
            if phase == "tiles_device":
                while time.perf_counter() < t_end:
                    for _ in range(8):
                        graph(x_dev)
                    torch.cuda.synchronize()
                    n += 8
            elif phase == "tiles_e2e":
                while time.perf_counter() < t_end:
                    run(x_host)
                    n += 1
            else:
                while time.perf_counter() < t_end:
                    t = time.perf_counter()
                    upscale_bgr(img)
                    lat.append(time.perf_counter() - t)
                    n += 1
            q.put((rank, phase, n, dur, lat))
    barrier.wait()


def gpu_sampler(stop, log, period=15.0):
    while not stop.wait(period):
        r = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu,"
                            "clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip()
        log.append((time.time(), r))
        print(f"  [gpu] {time.strftime('%H:%M:%S')} power W, sm MHz, temp C, util %, throttle: {r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="1,2,4")
    ap.add_argument("--tile", type=int, default=148)
    ap.add_argument("--pad", type=int, default=10)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--tail", default="crop", choices=["crop", "full"],
                    help="crop: crop before the tail + sub-pixel up-convs (default); full: tail on the whole window")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--short-seconds", type=float, default=120)
    ap.add_argument("--json", default=os.path.join(HERE, "gpu_throughput.jsonl"))
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    for N in [int(v) for v in a.instances.split(",")]:
        barrier, q = ctx.Barrier(N + 1), ctx.Queue()
        procs = [ctx.Process(target=worker, args=(r, a, barrier, q)) for r in range(N)]
        t0 = time.perf_counter()
        for pr in procs:
            pr.start()
        res = dict(gpu="L40S", instances=N, tile=a.tile, pad=a.pad, tail=a.tail, dtype="fp16", batch=1, mode="torch.compile reduce-overhead")
        stop, glog = threading.Event(), []
        for phase in ["tiles_device", "tiles_e2e", "images"]:
            barrier.wait()  # all instances compiled / previous phase done
            if phase == "tiles_device":
                res["setup_s"] = round(time.perf_counter() - t0, 1)
                threading.Thread(target=gpu_sampler, args=(stop, glog), daemon=True).start()
            g0 = len(glog)
            rs = [q.get() for _ in range(N)]
            total = sum(r[2] for r in rs) / rs[0][3]
            g = [list(map(float, x[1].split(",")[:4])) for x in glog[g0:] if x[1]]
            gavg = np.mean(g, axis=0).round(1).tolist() if g else None
            if phase == "images":
                lat = [v for r in rs for v in r[4]]
                q3 = np.percentile(lat, [50, 99, 100]).round(3).tolist()
                res.update(images_per_s=round(total, 3), image_latency_p50_p99_max=q3, n_images=len(lat), gpu_images=gavg)
                print(f"N={N} images: {total:.3f} img/s ({len(lat)} images, latency p50/p99/max {q3})  gpu avg {gavg}", flush=True)
            else:
                res[f"{phase}_per_s"] = round(total, 1)
                res[f"gpu_{phase}"] = gavg
                print(f"N={N} {phase}: {total:.1f} tiles/s  gpu avg [W, MHz, C, %] {gavg}", flush=True)
        barrier.wait()
        stop.set()
        for pr in procs:
            pr.join()
        print(json.dumps(res), flush=True)
        with open(a.json, "a") as f:
            f.write(json.dumps(res) + "\n")
