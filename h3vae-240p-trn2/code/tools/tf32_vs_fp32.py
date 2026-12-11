"""TF32 vs FP32 accuracy: latent error of two moments directories, and optionally the reconstruction PSNR of both.

usage: python tools/tf32_vs_fp32.py <tf32_dir> <fp32_dir> [--clips <clip_dir>] [--csv out.csv] [--device cpu|cuda]

  latent:  relative Frobenius error ||a - b|| / ||b|| over all 48 channels, the 24 mean channels and the 24 logvar channels,
           and the max abs error of the mean channels (b = FP32).
  --clips: also decode both (sampled z = mean + exp(0.5 logvar) eps, the same eps for both; seed from the clip name) with the
           FP32 decoder (decoder.py) and report the video PSNR (MSE over all frames and pixels, 8-bit) against the original clip frames.
"""
import argparse, csv, glob, hashlib, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("tf32_dir"); ap.add_argument("fp32_dir")
ap.add_argument("--clips", default=None, help="directory with the original clips (*.mp4 / *.npy, same names)")
ap.add_argument("--csv", default=None)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()


def rel(x, y):
    return ((x - y).norm() / y.norm()).item()


def sample(m, name):
    g = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    mean, logvar = m[:24], m[24:]
    return mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * torch.randn(mean.shape, generator=g)


def psnr(rec, ref):  # rec float (F, H, W, 3) in [0, 1], ref uint8 -> video PSNR over all frames and pixels (8-bit levels)
    rec8 = (rec * 255.0).round().clamp(0, 255)
    mse = ((rec8 - torch.from_numpy(ref).float()) ** 2).mean().item()
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))


dec = None
if a.clips:
    from decoder import H3Decoder
    from h3_encode import read_video
    dec = H3Decoder(device=a.device)
rows = []
for f in sorted(glob.glob(f"{a.tf32_dir}/*.pt")):
    name = os.path.basename(f)[:-3]
    t, b = torch.load(f, weights_only=True).double(), torch.load(f"{a.fp32_dir}/{name}.pt", weights_only=True).double()
    r = dict(clip=name, shape="x".join(map(str, t.shape)), rel_all=rel(t, b), rel_mean=rel(t[:24], b[:24]), rel_logvar=rel(t[24:], b[24:]),
             max_abs_mean=(t[:24] - b[:24]).abs().max().item())
    if dec is not None:
        cf = (glob.glob(f"{a.clips}/{name}.npy") + glob.glob(f"{a.clips}/{name}.mp4"))[0]
        ref = read_video(cf)
        for k, m in (("tf32", t), ("fp32", b)):
            rec = dec.decode_video(sample(m.float(), name).to(a.device)).cpu()
            r[f"psnr_{k}"] = psnr(rec[: ref.shape[0]], ref)
        r["psnr_diff"] = r["psnr_tf32"] - r["psnr_fp32"]
    rows.append(r)
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
if rows:
    v = lambda k: np.array([r[k] for r in rows])
    print(f"SUMMARY {len(rows)} clips | latent rel err all {v('rel_all').min():.2e}-{v('rel_all').max():.2e} (mean {v('rel_all').mean():.2e}) "
          f"| mean ch {v('rel_mean').min():.2e}-{v('rel_mean').max():.2e} | logvar ch {v('rel_logvar').min():.2e}-{v('rel_logvar').max():.2e}"
          + (f" | PSNR tf32 {v('psnr_tf32').mean():.3f} fp32 {v('psnr_fp32').mean():.3f} |diff| mean {np.abs(v('psnr_diff')).mean():.4f} "
             f"max {np.abs(v('psnr_diff')).max():.4f} dB" if dec is not None else ""), flush=True)
    if a.csv:
        w = csv.DictWriter(open(a.csv, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
