"""Host-side orchestration that reproduces the official H3 `encode_videos` semantics
(temporal chunking + spatial tiling + latent blending + token drop) around a tile-chunk encoder.

A "tile-chunk" is a uint8 tensor (T, th, tw, 3): one spatial tile of one temporal chunk.
All device work is done on batches of identically shaped tile-chunks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

CLIP_LENGTH = 17      # frames per temporal chunk
TOKENS_PER_CHUNK = 5  # ceil(17 / 4)
TOKEN_DROP = 3        # trailing latent frames dropped by the official pipeline
VAE_RATIO = 16
TILE_SIZE = 256
TILE_OVERLAP_MIN = 64
TAIL_FRAMES = 5       # F = 17 n + 5: the last chunk holds 5 real frames (rest is last-frame padding)
TAIL_TOKENS = TOKENS_PER_CHUNK - TOKEN_DROP  # = 2 tokens survive from the last chunk


def split_tiles(input_len, tile_size=TILE_SIZE, overlap_min=TILE_OVERLAP_MIN):
    """Same arithmetic as AutoencoderKL.split_tiles."""
    if tile_size >= input_len:
        return [0], [input_len], []
    n = math.ceil(input_len / tile_size)
    while True:
        overlaps = [overlap_min] * (n - 1)
        remaining = tile_size * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    for i in range(remaining // VAE_RATIO):
        overlaps[i % (n - 1)] += VAE_RATIO
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n, overlaps


@dataclass(frozen=True)
class TilePlan:
    h: int
    w: int
    y_idx: tuple
    x_idx: tuple
    th: int
    tw: int
    y_ov: tuple  # latent-space overlaps
    x_ov: tuple

    @property
    def num_tiles(self):
        return len(self.y_idx) * len(self.x_idx)


def make_plan(h, w, tiling=True):
    assert h % VAE_RATIO == 0 and w % VAE_RATIO == 0, (h, w)
    if not tiling:
        return TilePlan(h, w, (0,), (0,), h, w, (), ())
    y_idx, y_len, y_ov = split_tiles(h)
    x_idx, x_len, x_ov = split_tiles(w)
    return TilePlan(h, w, tuple(y_idx), tuple(x_idx), y_len[0], x_len[0],
                    tuple(o // VAE_RATIO for o in y_ov), tuple(o // VAE_RATIO for o in x_ov))


def _blend(a, b, extent, dim):
    """Same as AutoencoderKL.blend: linear cross-fade of the first `extent` entries of b with the tail of a."""
    extent = min(a.shape[dim], b.shape[dim], extent)
    pos = torch.arange(extent, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    wb = (pos / extent).view(shape)
    wa = (1 - pos / extent).view(shape)
    blended = a.narrow(dim, a.shape[dim] - extent, extent) * wa + b.narrow(dim, 0, extent) * wb
    if extent < b.shape[dim]:
        return torch.cat([blended, b.narrow(dim, extent, b.shape[dim] - extent)], dim=dim)
    return blended


def merge_tiles(plan: TilePlan, tiles):
    """tiles: (num_tiles, ..., h', w') row-major -> blended (..., H/16, W/16). Mirrors tiled_encode."""
    i_max, j_max = len(plan.y_idx), len(plan.x_idx)
    if i_max * j_max == 1:
        return tiles[0]
    rows = [[tiles[i * j_max + j] for j in range(j_max)] for i in range(i_max)]
    out_rows = []
    for i, row in enumerate(rows):
        out = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(rows[i - 1][j], tile, plan.y_ov[i - 1], -2)
            if j > 0:
                tile = _blend(row[j - 1], tile, plan.x_ov[j - 1], -1)
            if i < i_max - 1:
                tile = tile[..., : tile.shape[-2] - plan.y_ov[i], :]
            if j < j_max - 1:
                tile = tile[..., : tile.shape[-1] - plan.x_ov[j]]
            out.append(tile)
        out_rows.append(torch.cat(out, dim=-1))
    return torch.cat(out_rows, dim=-2)


def num_chunks(num_frames):
    """(#full 17-frame chunks, has 5-frame tail). Official input contract: F = 17 n + 5."""
    n, r = divmod(num_frames, CLIP_LENGTH)
    assert r == TAIL_FRAMES and n >= 1, f"frame count {num_frames} is not 17n+5"
    return n


def latent_frames(num_frames):
    return num_chunks(num_frames) * TOKENS_PER_CHUNK + TAIL_TOKENS


def cut_tile_chunks(frames: np.ndarray, plan: TilePlan):
    """frames (F, H, W, 3) uint8 -> (full, tail)
    full: (n, num_tiles, 17, th, tw, 3) views;  tail: (num_tiles, 5, th, tw, 3).

    The official code pads the last chunk to 17 frames by repeating the last frame and then drops the
    last 3 latent frames.  The encoder is causal in time (and GroupNorm is per-frame), so the 2 surviving
    latent frames only depend on the 5 real frames: encoding just those 5 frames is exact.
    """
    n = num_chunks(frames.shape[0])
    tiles = [frames[:, y : y + plan.th, x : x + plan.tw] for y in plan.y_idx for x in plan.x_idx]
    full = np.stack([np.stack([t[c * CLIP_LENGTH : (c + 1) * CLIP_LENGTH] for t in tiles]) for c in range(n)])
    tail = np.stack([t[n * CLIP_LENGTH :] for t in tiles])
    return full, tail


def assemble(plan: TilePlan, full_m: torch.Tensor, tail_m: torch.Tensor):
    """full_m (n, num_tiles, 48, 5, h', w'), tail_m (num_tiles, 48, 2, h', w') -> moments (48, 5n+2, H/16, W/16)."""
    n = full_m.shape[0]
    per_tile = torch.cat([full_m.permute(1, 2, 0, 3, 4, 5).reshape(plan.num_tiles, 48, n * TOKENS_PER_CHUNK, *full_m.shape[-2:]),
                          tail_m], dim=2)
    return merge_tiles(plan, per_tile)


def sample(moments: torch.Tensor, generator=None):
    """DiagonalGaussianDistribution.sample(): z = mean + std * eps (fp32, CPU)."""
    mean, logvar = torch.chunk(moments.float(), 2, dim=-4)
    std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
    return mean + std * torch.randn(mean.shape, generator=generator)
