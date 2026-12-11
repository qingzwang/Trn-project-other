import os, sys, time, torch
os.environ["NEURON_RT_VISIBLE_CORES"] = sys.argv[1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from backend_nki import NkiBackend
be = NkiBackend()
for s in [tuple(int(v) for v in a.split("x")) for a in sys.argv[2:]]:
    t0 = time.time(); be.warmup([s]); x = torch.zeros(1, *s, 3, dtype=torch.uint8)
    t1 = time.time()
    for _ in range(10): be.encode(x)
    print(f"SHAPE {s} warm {t1-t0:.0f}s  {100*(time.time()-t1):.1f} ms/chunk (incl. host preprocess)", flush=True)
