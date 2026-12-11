"""Neuron integration tests (need a Trn2/Trn3 instance). First run compiles; later runs hit the NEFF cache.

Env: REAL_ESRGAN_TEST_MODELS (comma list), REAL_ESRGAN_TEST_DTYPE (bf16|fp16|fp32), REAL_ESRGAN_CC_ARGS,
REAL_ESRGAN_TEST_NKI (auto|on|off: RRDB blocks as NKI kernels).
"""
import os

import cv2
import numpy as np
import pytest
import torch
from conftest import image, weights

from real_esrgan_neuron import NeuronUpscaler

pytestmark = pytest.mark.skipif(not (hasattr(torch, "neuron") and torch.neuron.is_available()),
                                reason="no Neuron device")

MODELS = os.environ.get("REAL_ESRGAN_TEST_MODELS", "RealESRGAN_x4plus,realesr-general-x4v3").split(",")
DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[os.environ.get("REAL_ESRGAN_TEST_DTYPE", "fp16")]
CC_ARGS = os.environ.get("REAL_ESRGAN_CC_ARGS", "auto")
NKI = {"auto": "auto", "on": True, "off": False}[os.environ.get("REAL_ESRGAN_TEST_NKI", "auto")]
TILE, PAD = 148, 10
# Error vs. CPU fp32 in 8-bit levels. bf16 limits are calibrated against CPU bf16 on the same tiles
# (PSNR 49.7 dB, mean 0.35, p99.9 8, max 28): bf16 itself leaves a few outlier pixels on sharp GAN
# texture, so the gate is on PSNR / mean / p99.9 rather than on the single worst pixel.
LIMITS = {torch.bfloat16: dict(psnr=44.0, mean=1.0, p999=16), torch.float16: dict(psnr=52.0, mean=0.2, p999=3),
          torch.float32: dict(psnr=55.0, mean=0.1, p999=2)}

_cache = {}


def upscaler(name):
    if name not in _cache:
        _cache[name] = NeuronUpscaler(name, weights(name), tile=TILE, pad=PAD, dtype=DTYPE,
                                      compiler_args=CC_ARGS or None, nki=NKI)
        _cache[name].warmup()
    return _cache[name]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.parametrize("name", MODELS)
def test_matches_cpu_reference(name, tmp_path):
    img = cv2.imread(image("0014.jpg"))[:256, :320]  # stride 128 -> 2x3 = 6 windows
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ref = NeuronUpscaler(name, weights(name), tile=TILE, pad=PAD, batch=1, dtype=torch.float32,
                         devices="cpu").upscale_rgb(rgb)
    out = upscaler(name).upscale_rgb(rgb)
    assert out.shape == ref.shape
    d = np.abs(out.astype(int) - ref)
    p, lim = psnr(out, ref), LIMITS[DTYPE]
    print(f"\n{name} {DTYPE} nki={upscaler(name).nki}: PSNR={p:.2f}dB mean={d.mean():.3f} max={d.max()} p99.9={np.percentile(d, 99.9)}")
    cv2.imwrite(str(tmp_path / f"{name}_neuron.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    assert p > lim["psnr"] and d.mean() < lim["mean"] and np.percentile(d, 99.9) <= lim["p999"]


@pytest.mark.parametrize("name", MODELS[:1])
def test_multicore_deterministic(name):
    up = upscaler(name)
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (300, 260, 3), dtype=np.uint8), (5, 5), 0)
    a = up.upscale_rgb(img)
    workers = up._workers
    try:
        up._workers = [0]  # single worker on core 0
        b = up.upscale_rgb(img)
    finally:
        up._workers = workers
    assert np.array_equal(a, b)
