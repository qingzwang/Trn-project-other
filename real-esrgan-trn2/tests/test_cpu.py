"""CPU-only tests: architecture, checkpoint loading, tiling exactness."""
import numpy as np
import pytest
import torch
from conftest import weights

from real_esrgan_neuron import PRESETS, NeuronUpscaler, build_model

torch.set_num_threads(4)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_shapes_random_init(name):
    net, p = build_model(name)
    y = net(torch.rand(1, 3, 16, 16))
    assert y.shape == (1, 3, 16 * p.scale, 16 * p.scale)


@pytest.mark.parametrize("name", ["RealESRGAN_x4plus", "RealESRGAN_x2plus", "RealESRGAN_x4plus_anime_6B",
                                  "realesr-animevideov3", "realesr-general-x4v3"])
def test_checkpoint_loads_strict(name):
    build_model(name, weights(name))


def _full_image(net, img):
    with torch.no_grad():
        y = net(torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255)
    return (y.clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).numpy()


@pytest.mark.parametrize("name,scale", [("realesr-animevideov3", 4), ("RealESRGAN_x2plus", 2)])
def test_tiling_is_exact_when_pad_covers_receptive_field(name, scale):
    """With pad >= receptive radius, tiled output must equal full-image output away from the border."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (70, 90, 3), dtype=np.uint8)
    net, _ = build_model(name, weights(name))
    pad = 20 if name == "realesr-animevideov3" else 40  # 18 convs / large RRDB stack (pixel-unshuffled)
    tile = 2 * pad + 16
    up = NeuronUpscaler(name, weights(name), tile=tile, pad=pad, batch=3, dtype=torch.float32, devices="cpu")
    out = up.upscale_rgb(img)
    ref = _full_image(net, img)
    assert out.shape == ref.shape == (70 * scale, 90 * scale, 3)
    b = pad * scale
    if 2 * b < out.shape[0]:
        assert np.abs(out[b:-b, b:-b].astype(int) - ref[b:-b, b:-b]).max() <= 1


def test_odd_sizes_and_channel_modes():
    up = NeuronUpscaler("realesr-animevideov3", None, tile=32, pad=4, batch=2, dtype=torch.float32, devices="cpu")
    rng = np.random.default_rng(1)
    for shape in [(17, 23), (17, 23, 3), (17, 23, 4), (1, 1, 3), (64, 24, 3)]:
        img = rng.integers(0, 256, shape, dtype=np.uint8)
        out = up.upscale_bgr(img)
        assert out.shape == (shape[0] * 4, shape[1] * 4) + shape[2:]
    img16 = rng.integers(0, 65536, (20, 20, 3), dtype=np.uint16)
    assert up.upscale_bgr(img16).dtype == np.uint16
    assert up.upscale_bgr(img16[..., 0], outscale=2).shape == (40, 40)


@pytest.mark.parametrize("subpixel", [False, True])
@pytest.mark.parametrize("out_crop", [8, 9, 16, 30])
def test_crop_before_tail_matches_crop_after(subpixel, out_crop):
    """RRDBNet.forward(out_crop=c) crops the trunk features (TAIL_MARGIN context) before the x4 tail and
    optionally uses the sub-pixel up-convs: the kept output must equal the full output cropped afterwards."""
    torch.manual_seed(0)
    net, _ = build_model("RealESRGAN_x4plus")  # random init: weights don't matter for exactness
    net.body = net.body[:1]
    x = torch.rand(1, 3, 24, 20)
    with torch.no_grad():
        ref = net(x)[:, :, out_crop:-out_crop, out_crop:-out_crop]
        if subpixel:
            net.use_subpixel_upconv()
        y = net(x, out_crop=out_crop)
    assert y.shape == ref.shape
    tol = 1e-5 if subpixel else 0.0  # sub-pixel only re-associates the sums
    assert (y - ref).abs().max().item() <= tol * max(1.0, ref.abs().max().item())
