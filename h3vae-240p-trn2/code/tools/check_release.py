"""Self-check: re-encode one clip (tiled and full-frame) and compare with previously saved moments.
usage: python tools/check_release.py <frames.npy> <moments_tiled.pt> <moments_fullframe.pt> [core]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from h3_encode import H3Tf32Encoder
fr = np.load(sys.argv[1]); core = int(sys.argv[4]) if len(sys.argv) > 4 else 0
for name, tiling, ref in (("tiled", True, sys.argv[2]), ("full-frame", False, sys.argv[3])):
    enc = H3Tf32Encoder(core=core, tiling=tiling); m = enc.encode_video(fr); r = enc.torch.load(ref).float()
    print(f"CHECK {name}: moments {tuple(m.shape)} rel_fro vs shipped {((m - r).norm() / r.norm()).item():.3e} max_abs {(m - r).abs().max().item():.3e}", flush=True)
