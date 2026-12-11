"""Upscale the Real-ESRGAN sample images on Neuron and build comparison figures.

For every (image, model) pair this writes, under --out (default results/):
  sr/<name>_<model>.png        full Real-ESRGAN output (alpha / gray / 16-bit preserved like the input)
  compare/<name>_<model>.jpg   full-size side by side: bicubic x4 | Real-ESRGAN x4
and one overview figure gallery.jpg: per row, a detail crop shown as nearest x4 | bicubic x4 | Real-ESRGAN.
The crop is picked automatically (the window with the most high-frequency detail in the input).

Inputs are the sample images shipped with the upstream repo (https://github.com/xinntao/Real-ESRGAN, BSD-3).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2
import numpy as np
import torch

from real_esrgan_neuron import NeuronUpscaler

PHOTO = ["00003.png", "00017_gray.png", "ADE_val_00000114.jpg", "OST_009.png", "wolf_gray.jpg", "children-alpha.png",
         "tree_alpha_16bit.png", "0014.jpg", "0030.jpg"]
JOBS = [(f, "RealESRGAN_x4plus") for f in PHOTO] + [(f, "RealESRGAN_x4plus_anime_6B") for f in ["0014.jpg", "0030.jpg"]]
CROP_OVERRIDE = {"0030.jpg": (20, 70)}  # LR top-left (y, x): show the face rather than the auto-picked armour
SHORT = {"RealESRGAN_x4plus": "x4plus", "RealESRGAN_x4plus_anime_6B": "anime6B"}


def to_bgr8(img):
    """Any cv2 image (gray / BGR / BGRA, 8/16-bit) -> 8-bit BGR, alpha composited on white."""
    if img.dtype == np.uint16:
        img = (img.astype(np.float32) / 257.0).round().astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3] * a + 255.0 * (1 - a)).round().astype(np.uint8)
    return img


def label(img, text):
    bar = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def best_crop(lr, size):
    """Top-left of the size x size window of lr with the most Laplacian energy."""
    g = cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = cv2.boxFilter(np.abs(cv2.Laplacian(g, cv2.CV_32F)), -1, (size, size), normalize=True)
    h, w = g.shape
    r = size // 2
    e = e[r:h - size + r + 1, r:w - size + r + 1]
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return int(y), int(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="/tmp/upstream/Real-ESRGAN/inputs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--weights-dir", default=os.path.expanduser("~/models/real-esrgan"))
    ap.add_argument("--crop", type=int, default=96, help="LR crop size for the overview figure")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "sr"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "compare"), exist_ok=True)
    ups, rows, meta = {}, [], []
    for fname, model in JOBS:
        if model not in ups:
            ups[model] = NeuronUpscaler(model, os.path.join(a.weights_dir, f"{model}.pth"))  # fp16, tile 148/10, NKI
            t = ups[model].warmup()
            print(f"{model}: warmup {t:.1f}s", flush=True)
        up = ups[model]
        src = cv2.imread(os.path.join(a.inputs, fname), cv2.IMREAD_UNCHANGED)
        up.upscale_bgr(src)  # first call for this input size (host-side only; NEFF is shared)
        t = time.perf_counter()
        sr = up.upscale_bgr(src)
        dt = time.perf_counter() - t
        stem = f"{os.path.splitext(fname)[0]}_{SHORT[model]}"
        cv2.imwrite(os.path.join(a.out, "sr", stem + ".png"), sr)

        lr8, sr8 = to_bgr8(src), to_bgr8(sr)
        h, w = lr8.shape[:2]
        bic = cv2.resize(lr8, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
        cmp_img = np.hstack([label(bic, "bicubic x4"), label(sr8, f"Real-ESRGAN {SHORT[model]} x4 (Neuron fp16)")])
        cv2.imwrite(os.path.join(a.out, "compare", stem + ".jpg"), cmp_img, [cv2.IMWRITE_JPEG_QUALITY, 92])

        c = min(a.crop, h, w)
        y, x = CROP_OVERRIDE.get(fname) or best_crop(lr8, c)
        crop = lambda im, s: cv2.resize(im[y * s:(y + c) * s, x * s:(x + c) * s], (a.crop * 4, a.crop * 4),
                                        interpolation=cv2.INTER_NEAREST)
        lr_c = cv2.resize(lr8[y:y + c, x:x + c], (a.crop * 4, a.crop * 4), interpolation=cv2.INTER_NEAREST)
        gap = np.full((a.crop * 4, 8, 3), 255, np.uint8)
        row = np.hstack([lr_c, gap, crop(bic, 4), gap, crop(sr8, 4)])
        txt = f"{fname} ({SHORT[model]})"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(row, (0, 0), (tw + 12, th + 12), (255, 255, 255), -1)
        cv2.putText(row, txt, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(row)
        meta.append(dict(input=fname, model=model, in_hw=list(src.shape[:2]), out_hw=list(sr.shape[:2]),
                         channels=1 if src.ndim == 2 else src.shape[2], dtype=str(src.dtype), seconds=round(dt, 3),
                         crop_lr_yx=[y, x, c]))
        print(f"{fname:24s} {model:28s} {src.shape} -> {sr.shape}  {dt:.3f}s", flush=True)

    W = rows[0].shape[1]
    head = np.full((40, W, 3), 255, np.uint8)
    for i, t in enumerate(["input (nearest x4)", "bicubic x4", "Real-ESRGAN x4 (Neuron fp16)"]):
        cv2.putText(head, t, (10 + i * (a.crop * 4 + 8), 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    sep = np.full((8, W, 3), 255, np.uint8)
    gallery = np.vstack([head] + [np.vstack([r, sep]) for r in rows])
    cv2.imwrite(os.path.join(a.out, "gallery.jpg"), gallery, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(a.out, "gallery.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
