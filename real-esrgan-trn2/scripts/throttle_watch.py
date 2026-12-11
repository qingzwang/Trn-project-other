"""Device-only tile loop on all cores; every 15 s prints tiles/s with chip temperature, power utilisation and core-0 ham_throttle level (sysfs)."""
import os, sys, threading, time
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch
from real_esrgan_neuron import NeuronUpscaler
up = NeuronUpscaler("RealESRGAN_x4plus", os.path.expanduser("~/models/real-esrgan/RealESRGAN_x4plus.pth"))
up.warmup()
x = np.random.default_rng(0).integers(0, 256, (1, 3, 160, 160), dtype=np.uint8)
cnt = [0]; dev_ms = []; lock = threading.Lock(); stop = threading.Event()
def w(k):
    up._raise_recompile_limit()
    i = up._workers[k]
    with torch.inference_mode():
        xd = torch.from_numpy(x).to(up.devices[i])
        while not stop.is_set():
            for _ in range(4):
                y = up._graphs[i](xd)
            y.cpu()
            with lock: cnt[0] += 4
ths = [threading.Thread(target=w, args=(k,)) for k in range(len(up._workers))]
[t.start() for t in ths]
prev, t0 = 0, time.perf_counter()
for step in range(16):
    time.sleep(15)
    D = "/sys/devices/virtual/neuron_device/neuron0/"
    temp = open(D + "stats/hardware/temperature").read().split()
    pw = open(D + "stats/hardware/power/utilization").read().strip().split(",")
    thr = open(D + "neuron_core0/stats/hardware/ham_throttle/throttle").read().split()[:3]
    c = cnt[0]; print(f"temp={temp} power%[min,max,avg]={pw[2:]} thr0={thr} ", end="");print(f"{(step+1)*15:4d}s  {(c-prev)/15:6.1f} tiles/s  load={os.getloadavg()[0]:.1f} rss={int(open('/proc/self/statm').read().split()[1])*4096>>20}MB", flush=True); prev = c
stop.set(); [t.join() for t in ths]
