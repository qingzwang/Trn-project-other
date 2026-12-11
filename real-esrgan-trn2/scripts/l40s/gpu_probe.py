"""Single-process L40S probe: ms per 160x160 window (b=1, fp16) for eager / channels_last / torch.compile."""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # arch.py and RealESRGAN_x4plus.pth sit next to this script
from arch import build_model

torch.backends.cudnn.benchmark = True
net, _ = build_model("RealESRGAN_x4plus", os.path.join(HERE, "RealESRGAN_x4plus.pth"))
net = net.cuda().half().eval()
T = int(os.environ.get("TILE", 160))
x = torch.rand(1, 3, T, T, device="cuda").half()


def bench(f, x, n=50):
    with torch.inference_mode():
        for _ in range(5):
            f(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            y = f(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000 / n, y


ref = None
for name in sys.argv[1:]:
    t0 = time.perf_counter()
    if name == "eager":
        f, xi = net, x
    elif name == "eager_cl":
        f, xi = net.to(memory_format=torch.channels_last), x.contiguous(memory_format=torch.channels_last)
    elif name.startswith("compile"):
        mode = {"compile": "default", "compile_mat": "max-autotune-no-cudagraphs", "compile_ma": "max-autotune", "compile_ro": "reduce-overhead"}[name]
        f, xi = torch.compile(net.to(memory_format=torch.channels_last), mode=mode), x.contiguous(memory_format=torch.channels_last)
    ms, y = bench(f, xi)
    if ref is None:
        ref = y.float()
    print(f"{name:12s} {ms:7.2f} ms/tile  (setup+warm {time.perf_counter() - t0:.0f}s, max diff vs first {(y.float() - ref).abs().max().item():.4f})", flush=True)
