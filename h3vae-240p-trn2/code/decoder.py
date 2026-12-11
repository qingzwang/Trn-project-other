"""Standalone fp32 implementation of the H3 VAE decoder (ViT3D, 36 blocks, dim 2048) and of the
official decode pipeline (decode_temporal + tiled_decode + de-normalisation).  Pure torch, no diffusers,
no dependency on the official code; weights are read straight from the official safetensors file.

    dec = H3Decoder()                      # fp32, CPU
    video = dec.decode_video(z)            # z (24, 5n+2, H/16, W/16) fp32 -> (17n+5, H, W, 3) uint8 RGB

Semantics reproduced from the official source (klvae.py / vae_vit.py / base_module.py / attention.py):
  * one tile-clip:  post_quant_conv (1x1x1) -> tokens (t,h,w order) -> Linear(24,2048) -> + 4 register
    tokens + 1 zero "cls" token -> 36 x [RMSNorm, attention(qk RMSNorm, 3D RoPE on 48/64 head dims,
    full non-causal attention), scale1, RMSNorm, gated SiLU FFN, scale2] -> LayerNorm -> Linear(2048,3072)
    -> un-patchify (4 x 16 x 16 pixels per token)
  * temporal: clips of 5+2 latent frames (stride 5); each gives 28 frames = [3 pre-pad | 17 | 3 pre-pad | 5];
    the 5-frame part is linearly cross-faded into the first 5 frames of the next clip
  * spatial: 256-px tiles (16 latent), overlap >= 64 px, linear cross-fade in pixel space
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from pipeline import split_tiles, _blend

import os
WEIGHTS = os.environ.get("H3_WEIGHTS", os.path.expanduser("~/h3_vae/model.safetensors"))
HEADS, DIM_HEAD, LAYERS = 32, 64, 36
DIM = HEADS * DIM_HEAD
ROPE_DIM, ROPE_THETA = 48, 100.0          # int(64 * 0.75)
EPS = 1e-5
PATCH, PATCH_T = 16, 4
TOK_CHUNK, TOK_OVERLAP = 5, 2             # ceil(17/4); (-token_drop) % 5
FRAME_PRE_PAD = 3                         # (-17) % 4
FRAME_OVERLAP = TOK_OVERLAP * PATCH_T - FRAME_PRE_PAD   # 5
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rms_norm(x, weight=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return y if weight is None else y * weight


def rope_cos_sin(t, h, w):
    """length-normalised coords in [-1, 1] per axis; 8 frequencies per axis; suffix tokens get id 0."""
    axes = [2.0 * (torch.arange(0.5, n, dtype=torch.float32) / n) - 1.0 for n in (t, h, w)]
    ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 2)        # (N, 3)
    ids = torch.cat([ids, torch.zeros(5, 3)], dim=0)
    inv_freq = 1 / ROPE_THETA ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32)   # (8,)
    ang = (2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).flatten(1, 2).tile(2)  # (N, 48)
    return torch.cos(ang)[None, None], torch.sin(ang)[None, None]                        # (1, 1, N, 48)


def apply_rope(x, cos, sin):
    """x (B, heads, N, 64): rotate the first 48 dims (pairs are (i, i+24))."""
    r, p = x[..., :ROPE_DIM], x[..., ROPE_DIM:]
    r1, r2 = r.chunk(2, dim=-1)
    r = r * cos + torch.cat((-r2, r1), dim=-1) * sin
    return torch.cat((r, p), dim=-1)


class H3Decoder:
    def __init__(self, weights=WEIGHTS, dtype=torch.float32, device="cpu"):
        self.device = device
        from safetensors import safe_open

        self.p = {}
        with safe_open(weights, "pt") as f:
            for k in f.keys():
                if k.startswith(("decoder.", "post_quant_conv.")):
                    self.p[k] = f.get_tensor(k).to(dtype).to(device)
        assert all(v.dtype == torch.float32 for v in self.p.values())
        self.calls = 0

    # ------------------------------------------------------------------ one tile-clip
    @torch.no_grad()
    def decode_tile(self, z):
        """z (B, 24, t, h, w) fp32 -> (B, 3, 4t, 16h, 16w) fp32, ImageNet-normalised pixel space."""
        p = self.p
        z = z.to(self.device)
        B, C, t, h, w = z.shape
        n = t * h * w
        x = z.permute(0, 2, 3, 4, 1).reshape(B, n, C)
        x = F.linear(x, p["post_quant_conv.weight"].view(24, 24), p["post_quant_conv.bias"])
        x = F.linear(x, p["decoder.x_embedder.weight"], p["decoder.x_embedder.bias"])
        x = torch.cat([x, p["decoder.register_tokens"].expand(B, -1, -1), torch.zeros(B, 1, DIM, device=self.device)], dim=1)
        N = x.shape[1]
        cos, sin = (v.to(self.device) for v in rope_cos_sin(t, h, w))
        for i in range(LAYERS):
            k = f"decoder.transformer_blocks.{i}."
            y = rms_norm(x, p[k + "norm1.weight"])
            qkv = F.linear(y, p[k + "attn.to_qkv.weight"], p[k + "attn.to_qkv.bias"])
            q, key, v = qkv.view(B, N, HEADS, 3 * DIM_HEAD).transpose(1, 2).chunk(3, dim=-1)   # (B, heads, N, 64)
            q, key = apply_rope(rms_norm(q), cos, sin), apply_rope(rms_norm(key), cos, sin)
            a = F.scaled_dot_product_attention(q, key, v).transpose(1, 2).reshape(B, N, DIM)
            a = F.linear(a, p[k + "attn.to_out.weight"], p[k + "attn.to_out.bias"])
            x = x + a * p[k + "scale1"]
            y = rms_norm(x, p[k + "norm2.weight"])
            gate, hid = F.linear(y, p[k + "ff.w1.weight"], p[k + "ff.w1.bias"]).chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * hid, p[k + "ff.w2.weight"], p[k + "ff.w2.bias"])
            x = x + y * p[k + "scale2"]
        x = F.layer_norm(x, (DIM,), p["decoder.norm_out.weight"], p["decoder.norm_out.bias"], EPS)
        x = F.linear(x[:, :n], p["decoder.proj_out.weight"], p["decoder.proj_out.bias"])      # (B, n, 3*4*16*16)
        x = x.view(B, t, h, w, 3, PATCH_T, PATCH, PATCH).permute(0, 4, 1, 5, 2, 6, 3, 7)
        self.calls += B
        return x.reshape(B, 3, t * PATCH_T, h * PATCH, w * PATCH).cpu()

    # ------------------------------------------------------------------ spatial tiling (tiled_decode)
    def decode_clip(self, z, tile_batch=4):
        """z (24, t, H/16, W/16) -> (3, 4t, H, W)."""
        H, W = z.shape[-2] * PATCH, z.shape[-1] * PATCH
        y_idx, y_len, y_ov = split_tiles(H)
        x_idx, x_len, x_ov = split_tiles(W)
        tiles = [z[..., y // PATCH:(y + yl) // PATCH, x // PATCH:(x + xl) // PATCH]
                 for y, yl in zip(y_idx, y_len) for x, xl in zip(x_idx, x_len)]
        dec = []
        for i in range(0, len(tiles), tile_batch):
            dec.extend(self.decode_tile(torch.stack(tiles[i:i + tile_batch])).unbind(0))
        i_max, j_max = len(y_idx), len(x_idx)
        rows = [[dec[i * j_max + j] for j in range(j_max)] for i in range(i_max)]
        out_rows = []
        for i, row in enumerate(rows):
            out = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = _blend(rows[i - 1][j], tile, y_ov[i - 1], -2)
                if j > 0:
                    tile = _blend(row[j - 1], tile, x_ov[j - 1], -1)
                if i < i_max - 1:
                    tile = tile[..., : tile.shape[-2] - y_ov[i], :]
                if j < j_max - 1:
                    tile = tile[..., : tile.shape[-1] - x_ov[j]]
                out.append(tile)
            out_rows.append(torch.cat(out, dim=-1))
        return torch.cat(out_rows, dim=-2)

    # ------------------------------------------------------------------ temporal (decode_temporal)
    def decode_latent(self, z, tile_batch=4, log=None):
        """z (24, T, h, w) -> (3, F, H, W) fp32 normalised pixels.  T = 5n+2 -> F = 17n+5 (native);
        other lengths follow the official decode_temporal: pad with copies of the last token up to 5n+2,
        decode, drop the frames that belong to the padded tokens (1 frame for a chunk-leading token, else 4)."""
        T = z.shape[1]
        pad = (-(T + 3)) % TOK_CHUNK
        pad_frames = sum(1 if (T + k) % TOK_CHUNK == 0 else PATCH_T for k in range(pad))
        if pad:
            z = torch.cat([z, z[:, -1:].repeat(1, pad, 1, 1)], dim=1)
        n = (T + pad + 3) // TOK_CHUNK - 1
        chunk_dec = TOK_CHUNK * PATCH_T    # 20
        parts, overlap = [], None
        for i in range(n):
            clip = self.decode_clip(z[:, i * TOK_CHUNK: i * TOK_CHUNK + TOK_CHUNK + TOK_OVERLAP], tile_batch)  # (3, 28, H, W)
            head = clip[:, FRAME_PRE_PAD:chunk_dec]                 # 17 frames
            if overlap is not None:
                head = _blend(overlap, head, FRAME_OVERLAP, -3)
            parts.append(head)
            overlap = clip[:, chunk_dec + FRAME_PRE_PAD:]           # 5 frames
            if log:
                log(i, n)
        parts.append(overlap)
        out = torch.cat(parts, dim=1)
        return out[:, : out.shape[1] - pad_frames] if pad_frames else out

    def decode_video(self, z, tile_batch=4, log=None):
        """-> (F, H, W, 3) float in [0, 1] (official revert_tensor: de-normalise + clamp)."""
        x = self.decode_latent(z.float(), tile_batch, log)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
        return (x * std + mean).clamp(0, 1).permute(1, 2, 3, 0)


def to_uint8(v):
    return (v * 255.0).round().clamp(0, 255).to(torch.uint8).numpy()
