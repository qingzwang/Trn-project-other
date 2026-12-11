"""Real-ESRGAN generator architectures (RRDBNet, SRVGGNetCompact).

Self-contained re-implementation (no basicsr dependency). Parameter names match the
official checkpoints so ``load_state_dict(strict=True)`` works directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.leaky_relu(self.conv1(x), 0.2)
        x2 = F.leaky_relu(self.conv2(torch.cat((x, x1), 1)), 0.2)
        x3 = F.leaky_relu(self.conv3(torch.cat((x, x1, x2), 1)), 0.2)
        x4 = F.leaky_relu(self.conv4(torch.cat((x, x1, x2, x3), 1)), 0.2)
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """ESRGAN generator. ``scale`` in {1, 2, 4}; x1/x2 use pixel-unshuffle at the input."""

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError(f"unsupported scale {scale}")
        self.scale = scale
        self.unshuffle = {1: 4, 2: 2, 4: 1}[scale]
        self.conv_first = nn.Conv2d(num_in_ch * self.unshuffle**2, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

    def forward(self, x: torch.Tensor, out_crop: int = 0) -> torch.Tensor:
        """``out_crop``: output pixels to drop on every side (tiling). The high-resolution tail is only
        computed where it is needed: the trunk features are cropped first, keeping TAIL_MARGIN trunk
        pixels of context, which covers the tail's receptive field, so the kept output is unchanged."""
        if self.unshuffle > 1:
            x = F.pixel_unshuffle(x, self.unshuffle)
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        cb = out_crop // 4 - TAIL_MARGIN  # the tail upsamples x4 relative to the trunk
        if cb > 0:
            feat = feat[:, :, cb:-cb, cb:-cb]
            out_crop -= 4 * cb
            nki_tail = getattr(self, "nki_tail", None)  # nki_tail.use_nki_tail: computes only the kept pixels
            if nki_tail is not None and out_crop == 4 * TAIL_MARGIN and nki_tail.fits(*feat.shape[-2:]):
                return nki_tail(feat)
        y = self.tail(feat)
        if out_crop:
            y = y[:, :, out_crop:-out_crop, out_crop:-out_crop]
        return y

    def tail(self, feat: torch.Tensor) -> torch.Tensor:
        feat = F.leaky_relu(_up2_conv(feat, self.conv_up1, self._phase_w(1)), 0.2)
        feat = F.leaky_relu(_up2_conv(feat, self.conv_up2, self._phase_w(2)), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(feat), 0.2))

    def _phase_w(self, k: int) -> torch.Tensor | None:
        return getattr(self, f"_up{k}_phase", None)

    def use_subpixel_upconv(self) -> "RRDBNet":
        """Precompute the 2x2 sub-pixel kernels (see _up2_conv): conv_up1/conv_up2 then cost 4/9 of the FLOPs."""
        for k, conv in ((1, self.conv_up1), (2, self.conv_up2)):
            self.register_buffer(f"_up{k}_phase", phase_kernels(conv.weight.detach()), persistent=False)
        return self


# Trunk pixels of context kept around the needed region before the x4 tail. Conv_up1 (3x3 at x2),
# conv_up2 / conv_hr / conv_last (3x3 at x4) reach at most 1 + 3/2 = 2.5 -> within 2 trunk pixels
# after the nearest-neighbour floor (checked exactly in tests/test_cpu.py).
TAIL_MARGIN = 2


def phase_kernels(w: torch.Tensor) -> torch.Tensor:
    """3x3 kernel [O, I, 3, 3] of a conv applied after nearest x2 upsampling -> 4 sub-pixel 2x2 kernels.

    Output pixel (2i+a, 2j+b) of conv(up2(x)) reads x rows {i-1, i} (a=0) or {i, i+1} (a=1), with the
    3 kernel rows folded onto those 2 (a=0: [w0, w1+w2]; a=1: [w0+w1, w2]); same for columns.
    Returns [4, O, I, 2, 2] (phase p = 2a + b), summed in fp32.
    """
    w = w.float()
    fold = (lambda t: torch.stack([t[0], t[1] + t[2]]), lambda t: torch.stack([t[0] + t[1], t[2]]))
    out = []
    for a in (0, 1):
        rows = fold[a](w.permute(2, 0, 1, 3))  # [2, O, I, 3]
        for b in (0, 1):
            k = fold[b](rows.permute(3, 1, 2, 0))  # [2(cols), O, I, 2(rows)]
            out.append(k.permute(1, 2, 3, 0))  # [O, I, rows, cols]
    return torch.stack(out)


def _up2_conv(x: torch.Tensor, conv: nn.Conv2d, phase_w: torch.Tensor | None) -> torch.Tensor:
    """conv(nearest_up2(x)); with phase_w, computed as 4 2x2 convs at the input resolution + pixel shuffle."""
    if phase_w is None:
        return conv(F.interpolate(x, scale_factor=2, mode="nearest"))
    n, c, h, w = x.shape
    xp = F.pad(x, (1, 1, 1, 1))
    w4 = phase_w.to(x.dtype)
    ys = [F.conv2d(xp[:, :, a:a + h + 1, b:b + w + 1], w4[2 * a + b], conv.bias) for a in (0, 1) for b in (0, 1)]
    y = torch.stack(ys, 2).reshape(n, conv.out_channels * 4, h, w)  # channel o*4 + (2a+b)
    return F.pixel_shuffle(y, 2)


class SRVGGNetCompact(nn.Module):
    """Compact VGG-style generator (realesr-animevideov3 / realesr-general-x4v3)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type="prelu"):
        super().__init__()
        self.upscale = upscale

        def act():
            if act_type == "prelu":
                return nn.PReLU(num_parameters=num_feat)
            if act_type == "relu":
                return nn.ReLU()
            if act_type == "leakyrelu":
                return nn.LeakyReLU(0.1)
            raise ValueError(act_type)

        layers: list[nn.Module] = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), act()]
        for _ in range(num_conv):
            layers += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), act()]
        layers.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(layers)  # ModuleList keeps checkpoint key names (body.N.*)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


@dataclass(frozen=True)
class Preset:
    name: str
    scale: int
    url: str
    factory: Callable[[], nn.Module]


_REL = "https://github.com/xinntao/Real-ESRGAN/releases/download"

PRESETS: dict[str, Preset] = {
    p.name: p
    for p in [
        Preset("RealESRGAN_x4plus", 4, f"{_REL}/v0.1.0/RealESRGAN_x4plus.pth", lambda: RRDBNet(scale=4, num_block=23)),
        Preset("RealESRNet_x4plus", 4, f"{_REL}/v0.1.1/RealESRNet_x4plus.pth", lambda: RRDBNet(scale=4, num_block=23)),
        Preset("RealESRGAN_x4plus_anime_6B", 4, f"{_REL}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", lambda: RRDBNet(scale=4, num_block=6)),
        Preset("RealESRGAN_x2plus", 2, f"{_REL}/v0.2.1/RealESRGAN_x2plus.pth", lambda: RRDBNet(scale=2, num_block=23)),
        Preset("realesr-animevideov3", 4, f"{_REL}/v0.2.5.0/realesr-animevideov3.pth", lambda: SRVGGNetCompact(num_conv=16)),
        Preset("realesr-general-x4v3", 4, f"{_REL}/v0.2.5.0/realesr-general-x4v3.pth", lambda: SRVGGNetCompact(num_conv=32)),
    ]
}


def build_model(name: str, weights: str | None = None) -> tuple[nn.Module, Preset]:
    """Instantiate preset ``name``; load ``weights`` (.pth) strictly if given."""
    if name not in PRESETS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(PRESETS)}")
    preset = PRESETS[name]
    model = preset.factory()
    if weights is not None:
        if not os.path.isfile(weights):
            raise FileNotFoundError(weights)
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            ckpt = ckpt.get("params_ema", ckpt.get("params", ckpt))
        model.load_state_dict(ckpt, strict=True)
    return model.eval().requires_grad_(False), preset
