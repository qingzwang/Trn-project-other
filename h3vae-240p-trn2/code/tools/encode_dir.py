"""Encode every clip (*.mp4 or (F, H, W, 3) uint8 *.npy) in a directory -> <out_dir>/<name>.pt moments (48, T', H/16, W/16).

usage: python tools/encode_dir.py <clip_dir> <out_dir> [--full-frame] [--core 0] [--shard i/n]
TF32 kernel by default; run through tools/run_fp32_kernel.sh for the same kernel with pure FP32 matmuls.
"""
import argparse, glob, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("clip_dir"); ap.add_argument("out_dir")
ap.add_argument("--full-frame", action="store_true", help="no spatial tiling (default: official 256-px tiling)")
ap.add_argument("--core", type=int, default=0)
ap.add_argument("--shard", default="0/1", help="i/n: encode every n-th clip starting at i (run n processes on n cores)")
a = ap.parse_args()
from h3_encode import H3Tf32Encoder, read_video  # noqa: E402

si, sn = (int(v) for v in a.shard.split("/"))
files = sorted(glob.glob(f"{a.clip_dir}/*.mp4") + glob.glob(f"{a.clip_dir}/*.npy"))[si::sn]
os.makedirs(a.out_dir, exist_ok=True)
enc = H3Tf32Encoder(core=a.core, tiling=not a.full_frame)
for f in files:
    name = os.path.splitext(os.path.basename(f))[0]; out = f"{a.out_dir}/{name}.pt"
    if os.path.exists(out):
        continue
    fr = read_video(f); t = time.time(); m = enc.encode_video(fr)
    enc.torch.save(m, out)
    print(f"ENC {name}: frames {fr.shape} -> {tuple(m.shape)} {time.time() - t:.1f}s "
          f"({'TF32' if os.environ.get('H3_TF32', '1') == '1' else 'FP32'} matmuls)", flush=True)
print("ENC_DONE", flush=True)
