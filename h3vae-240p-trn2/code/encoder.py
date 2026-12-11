"""H3 visual VAE encoder (causal 3D CNN), standalone re-implementation.

State-dict compatible with the official checkpoint (``encoder.*`` / ``quant_conv.*``
keys of ``video_vae/source/model.safetensors``).  Numerically it follows
``EncoderFCN3D`` + ``quant_conv`` of the official bundle:

  * every 3x3x3 conv: reflect padding in space, causal zero padding in time
  * GroupNorm(32, eps=1e-6) with per-frame ("temporally isolated") statistics
  * downsample: asymmetric (right/bottom) reflect pad + stride-2 conv

``conv_mode`` selects how the 3D convolutions are expressed (same math):
  * ``conv3d``  - native F.conv3d on (B, C, T, H, W)
  * ``cat2d``   - frames folded into batch; the 3 temporal taps are concatenated on
                  the channel axis and run as ONE conv2d with 3*C input channels
  * ``sum2d``   - frames folded into batch; 3 conv2d (one per temporal tap), summed
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CH = 128
CH_MULT = (1, 2, 2, 4, 4, 8)
SPACE_DOWN = (2, 2, 2, 2, 1, 1)
TIME_DOWN = (1, 2, 2, 1, 1, 1)
NUM_RES_BLOCKS = 2
Z_CHANNELS = 24
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def reflect_pad(x, lo, hi):
    """Reflect-pad H and W of (N, C, H, W) by (lo, hi) (each 0/1) using slice+concat (no gather)."""
    parts = ([x[:, :, 1:2]] if lo else []) + [x] + ([x[:, :, -2:-1]] if hi else [])
    x = torch.cat(parts, dim=2)
    parts = ([x[:, :, :, 1:2]] if lo else []) + [x] + ([x[:, :, :, -2:-1]] if hi else [])
    return torch.cat(parts, dim=3)


class CausalConv3d(nn.Module):
    """Conv3d weights (O, I, kt, k, k); works on frame-folded (B*T, C, H, W) tensors."""

    def __init__(self, cin, cout, k=3, t_stride=1, s_stride=1, down=False):
        super().__init__()
        self.cin, self.cout, self.k = cin, cout, k
        self.t_stride, self.s_stride, self.down = t_stride, s_stride, down
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k, k))
        self.bias = nn.Parameter(torch.empty(cout))

    def forward(self, x, B, T, mode):
        """x: (B*T, C, H, W) -> (B*T', C', H', W'), returns (y, T')."""
        w, b = self.weight, self.bias
        if self.k == 1:
            return F.conv2d(x, w[:, :, 0], b), T
        if self.down:  # asymmetric right/bottom pad, then VALID stride conv
            if self.s_stride == 2:
                x = reflect_pad(x, 0, 1)
        else:
            x = reflect_pad(x, 1, 1)
        ss, ts = self.s_stride, self.t_stride
        _, C, H, W = x.shape
        if mode == "conv3d":
            x5 = x.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)
            x5 = F.pad(x5, (0, 0, 0, 0, 2, 0))
            y = F.conv3d(x5, w, b, stride=(ts, ss, ss))
            To = y.shape[2]
            y = y.permute(0, 2, 1, 3, 4).reshape(B * To, self.cout, y.shape[3], y.shape[4])
            return y, To
        # frame-folded: causal zero pad of 2 frames in front
        x5 = x.view(B, T, C, H, W)
        x5 = torch.cat([x5.new_zeros(B, 2, C, H, W), x5], dim=1)  # (B, T+2, C, H, W)
        To = (T + 2 - 3) // ts + 1
        taps = [x5[:, k : k + (To - 1) * ts + 1 : ts].reshape(B * To, C, H, W) for k in range(3)]
        if mode == "cat2d":
            xc = torch.cat(taps, dim=1)  # (B*To, 3C, H, W)
            wc = w.permute(0, 2, 1, 3, 4).reshape(self.cout, 3 * C, self.k, self.k)
            return F.conv2d(xc, wc, b, stride=ss), To
        if mode == "sum2d":
            y = F.conv2d(taps[0], w[:, :, 0], b, stride=ss)
            y = y + F.conv2d(taps[1], w[:, :, 1], None, stride=ss)
            y = y + F.conv2d(taps[2], w[:, :, 2], None, stride=ss)
            return y, To
        raise ValueError(mode)


class FrameGroupNorm(nn.Module):
    """GroupNorm(32, eps=1e-6) with per-frame statistics on (B*T, C, H, W)."""

    def __init__(self, ch):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        return F.group_norm(x, 32, self.weight, self.bias, 1e-6)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = FrameGroupNorm(cin)
        self.conv1 = CausalConv3d(cin, cout)
        self.norm2 = FrameGroupNorm(cout)
        self.conv2 = CausalConv3d(cout, cout)
        if cin != cout:
            self.nin_shortcut = CausalConv3d(cin, cout, k=1)

    def forward(self, x, B, T, mode):
        h, _ = self.conv1(F.silu(self.norm1(x)), B, T, mode)
        h, _ = self.conv2(F.silu(self.norm2(h)), B, T, mode)
        if hasattr(self, "nin_shortcut"):
            x, _ = self.nin_shortcut(x, B, T, mode)
        return x + h


class Downsample(nn.Module):
    def __init__(self, ch, t_stride, s_stride):
        super().__init__()
        self.conv = CausalConv3d(ch, ch, t_stride=t_stride, s_stride=s_stride, down=True)

    def forward(self, x, B, T, mode):
        return self.conv(x, B, T, mode)


class Level(nn.Module):
    pass


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        mid = [CH * m for m in CH_MULT]
        cin = [mid[0]] + mid[:-1]
        self.conv_in = CausalConv3d(3, mid[0])
        self.down = nn.ModuleList()
        for i in range(len(CH_MULT)):
            lvl = Level()
            lvl.block = nn.ModuleList(
                ResnetBlock(cin[i] if j == 0 else mid[i], mid[i]) for j in range(NUM_RES_BLOCKS)
            )
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1:
                lvl.downsample = Downsample(mid[i], TIME_DOWN[i], SPACE_DOWN[i])
            self.down.append(lvl)
        self.norm_out = FrameGroupNorm(mid[-1])
        self.conv_out = CausalConv3d(mid[-1], 2 * Z_CHANNELS)

    def forward(self, x, B, T, mode):
        h, _ = self.conv_in(x, B, T, mode)
        for lvl in self.down:
            for blk in lvl.block:
                h = blk(h, B, T, mode)
            if hasattr(lvl, "downsample"):
                h, T = lvl.downsample(h, B, T, mode)
        h, _ = self.conv_out(F.silu(self.norm_out(h)), B, T, mode)
        return h, T


class H3VideoEncoder(nn.Module):
    """uint8/float clip tiles -> latent moments.

    forward(x): x is (B, T, H, W, 3) uint8 (``uint8_input=True``) or
    (B, 3, T, H, W) float32 already ImageNet-normalised.
    Returns moments (B, 48, T/4 (ceil), H/16, W/16): [mean(24) | logvar(24)].
    """

    def __init__(self, conv_mode="conv3d", uint8_input=False):
        super().__init__()
        self.encoder = Encoder()
        self.quant_conv = nn.Conv3d(2 * Z_CHANNELS, 2 * Z_CHANNELS, 1)
        self.conv_mode = conv_mode
        self.uint8_input = uint8_input
        self.register_buffer("px_scale", 1.0 / (255.0 * torch.tensor(IMAGENET_STD)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("px_shift", (-torch.tensor(IMAGENET_MEAN) / torch.tensor(IMAGENET_STD)).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if self.uint8_input:
            B, T, H, W, _ = x.shape
            x = x.reshape(B * T, H, W, 3).permute(0, 3, 1, 2).to(torch.float32)
            x = x * self.px_scale + self.px_shift
        else:
            B, _, T, H, W = x.shape
            x = x.permute(0, 2, 1, 3, 4).reshape(B * T, 3, H, W)
        h, To = self.encoder(x, B, T, self.conv_mode)
        h = F.conv2d(h, self.quant_conv.weight[:, :, 0], self.quant_conv.bias)
        return h.view(B, To, h.shape[1], h.shape[2], h.shape[3]).permute(0, 2, 1, 3, 4)


def load_encoder(weights_path, conv_mode="conv3d", uint8_input=False):
    from safetensors import safe_open

    model = H3VideoEncoder(conv_mode=conv_mode, uint8_input=uint8_input)
    sd = {}
    with safe_open(weights_path, "pt") as f:
        for k in f.keys():
            if k.startswith("encoder.") or k.startswith("quant_conv."):
                sd[k] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)
