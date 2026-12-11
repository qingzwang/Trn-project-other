"""L40S device-only throughput vs batch (tiles per call), fp16, 160x160 windows, torch.compile reduce-overhead."""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # arch.py and RealESRGAN_x4plus.pth sit next to this script
from arch import build_model

torch.backends.cudnn.benchmark = True
net, _ = build_model("RealESRGAN_x4plus", os.path.join(HERE, "RealESRGAN_x4plus.pth"))
net = net.cuda().half().eval().to(memory_format=torch.channels_last)
for b in [1, 2, 4, 8]:
    f = torch.compile(net, mode="reduce-overhead", dynamic=False)
    x = torch.rand(b, 3, 160, 160, device="cuda").half().contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        for _ in range(5):
            f(x)
        torch.cuda.synchronize()
        n = 40
        t = time.perf_counter()
        for _ in range(n):
            f(x)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000 / n
    print(f"L40S b={b}: {ms:.2f} ms/call, {ms / b:.2f} ms/tile, {1000 * b / ms:.1f} tiles/s", flush=True)
    torch._dynamo.reset()
