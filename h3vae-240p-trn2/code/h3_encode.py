"""H3 video VAE encoder on Trainium2, TF32 matmuls (everything else fp32).  Simple entry point.

    from h3_encode import H3Tf32Encoder
    enc = H3Tf32Encoder(core=0, tiling=True)      # tiling=True : official HF behaviour (256-px tiles, latent blending)
    moments = enc.encode_video(frames)            # tiling=False: full frame, no spatial tiling
    # frames: uint8 RGB (F, H, W, 3), H and W multiples of 16  ->  moments float32 (48, T', H/16, W/16)
    #         = [mean (24 ch) | logvar (24 ch)];  z = mean + exp(0.5 * logvar) * eps

Temporal semantics (same as the official encode_videos): 17-frame chunks -> 5 latent frames each; an r-frame tail
(r = F mod 17) is padded to 17 frames with the last frame and its first (r+3)//4 latent frames are kept
(F = 17n+5 -> 5n+2 latent frames).  The encoder is causal in time and GroupNorm is per frame, so this is exact.

CLI:  python h3_encode.py --input clip.mp4|clip.npy --out moments.pt [--full-frame] [--core 0]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

SINGLE_NEFF_MAX_SIDE, SINGLE_NEFF_MAX_PIXELS = 448, 448 * 256      # largest full frame validated as one NEFF


class H3Tf32Encoder:
    def __init__(self, core: int | None = None, tiling: bool = True, weights: str | None = None):
        if core is not None:
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)       # must be set before the Neuron runtime starts
        if weights:
            os.environ["H3_WEIGHTS"] = weights
        os.environ.setdefault("H3_MM", "tf32")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import torch
        import pipeline as P
        self.torch, self.P, self.tiling = torch, P, tiling
        self._nki = self._wide = None

    def _chunk_encoder(self, th, tw):
        """-> f(x uint8 (17, th, tw, 3)) -> moments (48, 5, th/16, tw/16)."""
        torch = self.torch
        if max(th, tw) <= SINGLE_NEFF_MAX_SIDE and th * tw <= SINGLE_NEFF_MAX_PIXELS:
            if self._nki is None:
                from backend_nki import NkiBackend
                self._nki = NkiBackend()                    # one NEFF per (17, th, tw)
            return lambda x: self._nki.encode(torch.from_numpy(np.ascontiguousarray(x[None])))[0]
        if self._wide is None:                              # full frames too large for one kernel (480p / 720p): windowed evaluation
            import backend_wide
            self._wide = backend_wide.WideEncoder2() if os.environ.get("H3_WIDE_V", "1") == "2" else backend_wide.WideEncoder()
        return lambda x: self._wide.encode_chunk(np.ascontiguousarray(x))

    def encode_video(self, frames: np.ndarray):
        torch, P = self.torch, self.P
        F, H, W, _ = frames.shape
        n, r = divmod(F, 17)
        plan = P.make_plan(H, W, tiling=self.tiling)
        enc = self._chunk_encoder(plan.th, plan.tw)
        per_tile = []
        for y in plan.y_idx:
            for x in plan.x_idx:
                t = frames[:, y:y + plan.th, x:x + plan.tw]
                parts = [enc(t[c * 17:(c + 1) * 17]) for c in range(n)]
                if r:
                    tail = np.concatenate([t[n * 17:], np.repeat(t[-1:], 17 - r, axis=0)])
                    parts.append(enc(tail)[:, :(r + 3) // 4])
                per_tile.append(torch.cat(parts, dim=1))
        return P.merge_tiles(plan, torch.stack(per_tile)).float().clone()


def read_video(path):
    if path.endswith(".npy"):
        return np.load(path)
    import cv2
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-frame", action="store_true", help="no spatial tiling (default: official 256-px tiling)")
    ap.add_argument("--core", type=int, default=0)
    a = ap.parse_args()
    import time
    enc = H3Tf32Encoder(core=a.core, tiling=not a.full_frame)
    fr = read_video(a.input)
    t0 = time.time(); m = enc.encode_video(fr); t1 = time.time(); m = enc.encode_video(fr); t2 = time.time()
    enc.torch.save(m, a.out)
    print(f"H3ENC {a.input}: frames {fr.shape} -> moments {tuple(m.shape)} | first call (compile/load) {t1-t0:.1f}s, warm {t2-t1:.2f}s", flush=True)
