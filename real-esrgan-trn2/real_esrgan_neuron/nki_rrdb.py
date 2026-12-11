"""NKI kernel for one RRDB block (3 residual dense blocks + residual), bf16, SBUF-resident.

TensorE time is (#matmul instructions) x (moving free size N); K (contraction partitions) and M
(stationary columns) are free up to 128. The kernel therefore minimises matmul instructions per
output row chunk, zero-padding K and M wherever one instruction can do more work:

Layout (channels on partitions, pixels on the free axis, 1-px zero halo):

    A  (128 lanes): x1 [0:32] | x2 [32:64] | x  [64:128]          (x updated in place per RDB)
    X3 ( 96 lanes): x3 shifted by dx = 0 | 1 | 2  in lanes [0:32] | [32:64] | [64:96]
    X4 ( 96 lanes): x4 shifted by dx = 1 | 0 | 2  in lanes [0:32] | [32:64] | [64:96]

"Shifted by dx" means lane block j stores the zero-haloed map moved left by dx columns, so one
moving window at dx=0 presents three horizontal taps on 96 partitions; stacking the three taps'
weights along K turns 9 matmuls into 3 for the 32-channel inputs x3 and x4. The shifted copies
are made by SBUF->SBUF DMAs (DMA can move data across partitions, compute engines cannot).

Matmuls per chunk (33, vs. 45 without tap stacking and 63 for a conv-by-conv schedule):

    S1  9 x K=A    -> conv1            lanes  0:32  -> lrelu -> A[0:32]            (x1)
    S2  9 x K=A    -> conv2            lanes 32:64  -> lrelu -> A[32:64]           (x2)
    S3  9 x K=A    -> conv3            lanes  0:32  -> lrelu -> X3[0:32] (+2 shifted copies)
                      conv4 (x,x1,x2)  lanes 32:64  partial, stays in PSUM
                      conv5 (x,x1,x2)  lanes 64:128 partial, stays in PSUM
    S4  3 x K=X3   -> conv4 += x3, conv5 += x3     -> lrelu(conv4) -> X4[32:64] (+2 copies)
    S5  3 x K=X4   -> conv5 += x4                  -> next A[64:128]           (next x)

Residuals are folded into the matmul: conv5's centre tap carries 5*I on the x rows, so
0.2*(conv5 + b) + x == 0.2*(psum + b) (exact: 5x fits fp32). The RRDB residual of the third RDB
(0.2*rdb3 + input) is one extra DVE op per chunk.

Stages run as a row-chunk wavefront (stage k handles chunk t - LAG*k at step t): each stage's
1-row halo from the next chunk was evicted in an earlier step, so the five stages of one step are
independent and TensorE does not wait on evictions; S3's PSUM partials live 2*LAG+1 steps.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import torch
import torch.nn as nn

PSUM_N = 512  # fp32 elements per PSUM bank: a chunk is floor(512 / W) output rows
LAG = 2
# per stage: (number of matmuls per chunk, stationary M); S1-S3 are per tap, S4/S5 per dy row
STAGES = ((9, 32), (9, 64), (9, 128), (3, 128), (3, 128))
W_OFF = tuple(int(sum(n * m for n, m in STAGES[:s])) for s in range(5))
WCOLS = sum(n * m for n, m in STAGES)  # 2784 bf16 per partition per RDB
BCOLS = 5  # column k-1: conv k bias at its output lanes (conv5's pre-scaled by 0.2)
X3_DX = (0, 1, 2)  # dx shift stored in lane block j of X3
X4_DX = (1, 0, 2)  # x4 is evicted from PSUM lanes 32:64, so its unshifted copy lives in block 1


def pack_rrdb_weights(rrdb) -> tuple[torch.Tensor, torch.Tensor]:
    """RRDB module -> (w [3, 128, WCOLS] fp32, b [3, 128, BCOLS] fp32) in the kernel layout."""
    ws = np.zeros((3, 128, WCOLS), np.float32)
    bs = np.zeros((3, 128, BCOLS), np.float32)
    out_lane = {1: 0, 2: 32, 3: 0, 4: 32, 5: 64}
    a_lane = {"x": 64, "x1": 0, "x2": 32}
    groups = [("x", 64), ("x1", 32), ("x2", 32), ("x3", 32), ("x4", 32)]
    for r, rdb in enumerate([rrdb.rdb1, rrdb.rdb2, rrdb.rdb3]):
        convs = [rdb.conv1, rdb.conv2, rdb.conv3, rdb.conv4, rdb.conv5]
        st = [np.zeros((128, n, m), np.float32) for n, m in STAGES]  # [K lane, instr, M lane]
        for k, conv in enumerate(convs, start=1):
            w = conv.weight.detach().float().numpy().reshape(conv.out_channels, conv.in_channels, 3, 3)
            co, lo = conv.out_channels, out_lane[k]
            ci = 0
            for g, n in groups[:k]:
                wg = w[:, ci:ci + n]  # [co, n, dy, dx]
                ci += n
                if g in a_lane:
                    s = 0 if k == 1 else 1 if k == 2 else 2
                    la = a_lane[g]
                    for tap in range(9):
                        st[s][la:la + n, tap, lo:lo + co] += wg[:, :, tap // 3, tap % 3].T
                else:
                    s, dxs = (3, X3_DX) if g == "x3" else (4, X4_DX)
                    for dy in range(3):
                        for j, dx in enumerate(dxs):
                            st[s][32 * j:32 * j + n, dy, lo:lo + co] += wg[:, :, dy, dx].T
            assert ci == conv.in_channels
            b = conv.bias.detach().float().numpy()
            if k < 5:
                bs[r, lo:lo + co, k - 1] = b
        st[2][64:128, 4, 64:128] += 5.0 * np.eye(64, dtype=np.float32)  # + 5x on conv5's centre tap
        bs[r, 64:128, 4] = 0.2 * convs[4].bias.detach().float().numpy()
        for s, (n, m) in enumerate(STAGES):
            ws[r, :, W_OFF[s]:W_OFF[s] + n * m] = st[s].reshape(128, n * m)
    return torch.from_numpy(ws), torch.from_numpy(bs)


@nki.jit
def rrdb_kernel(x_hbm, w_hbm, b_hbm):
    """x [B, 64, H, W] bf16|fp16; w [3, 128, WCOLS] same dtype as x; b [3, 128, BCOLS] -> out like x.

    Needs W <= 512 and SBUF for three (H+2)x(W+2) bf16 buffers (windows up to ~160x160).
    """
    B, C, H, W = x_hbm.shape
    out_hbm = nl.ndarray((B, C, H, W), dtype=x_hbm.dtype, buffer=nl.shared_hbm)
    HP, WP = H + 2, W + 2
    ROWS = PSUM_N // W
    n_chunks = (H + ROWS - 1) // ROWS
    chunk_rows = [min(ROWS, H - c * ROWS) for c in range(n_chunks)]

    w_sb = nl.ndarray((128, 3, WCOLS), dtype=w_hbm.dtype, buffer=nl.sbuf)
    b_sb = nl.ndarray((128, 3, BCOLS), dtype=b_hbm.dtype, buffer=nl.sbuf)
    for r in range(3):
        nisa.dma_copy(dst=w_sb[0:128, r, 0:WCOLS], src=w_hbm[r, 0:128, 0:WCOLS])
        nisa.dma_copy(dst=b_sb[0:128, r, 0:BCOLS], src=b_hbm[r, 0:128, 0:BCOLS])

    # One A buffer, updated in place: S5 of chunk c writes the next RDB's x rows of chunk c while S3 (the
    # last reader of x) is already at chunk c + 2*LAG and only reads rows from (c + 2*LAG)*ROWS - 1 on.
    a_buf = nl.ndarray((128, HP, WP), dtype=x_hbm.dtype, buffer=nl.sbuf)
    x3_buf = nl.ndarray((96, HP, WP), dtype=x_hbm.dtype, buffer=nl.sbuf)
    x4_buf = nl.ndarray((96, HP, WP), dtype=x_hbm.dtype, buffer=nl.sbuf)
    for t in (a_buf, x3_buf, x4_buf):
        nisa.memset(dst=t, value=0.0)

    def rows_of(c):
        return c * ROWS, chunk_rows[c]

    def interior(buf, lo, hi, c):
        y0, n = rows_of(c)
        return buf[lo:hi, y0 + 1:y0 + 1 + n, 1:W + 1]

    def shift_copies(buf, base_block, dxs, c):
        """Copy the freshly evicted rows of block `base_block` (dx=0) into the other blocks, shifted."""
        y0, n = rows_of(c)
        lo = 32 * base_block
        for j, dx in enumerate(dxs):
            if dx == 0:
                continue
            nisa.dma_copy(dst=buf[32 * j:32 * j + 32, y0 + 1:y0 + 1 + n, 0:WP - dx],
                          src=buf[lo:lo + 32, y0 + 1:y0 + 1 + n, dx:WP])

    for bi in range(B):
        nisa.dma_copy(dst=a_buf[64:128, 1:H + 1, 1:W + 1], src=x_hbm[bi, 0:64, 0:H, 0:W])
        for r in range(3):
            a_in = a_out = a_buf
            p3 = {}

            def mm(ps, stage, src, k_lanes, c, first):
                y0, n = rows_of(c)
                n_mm, m = STAGES[stage]
                for i in range(n_mm):
                    dy, dx = (i // 3, i % 3) if n_mm == 9 else (i, 0)
                    off = W_OFF[stage] + i * m
                    nisa.nc_matmul(dst=ps[0:m, 0:n, 0:W], stationary=w_sb[0:k_lanes, r, off:off + m],
                                   moving=src[0:k_lanes, y0 + dy:y0 + dy + n, dx:dx + W],
                                   accumulate=(not first) or i > 0)

            def evict_lrelu(ps, lo, hi, dst_buf, c, k):
                n = chunk_rows[c]
                z = nl.ndarray((128, ROWS, W), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=z[lo:hi, 0:n], op=nl.copy, data=ps[lo:hi, 0:n],
                                bias=b_sb[lo:hi, r, k:k + 1], scale=1.0)
                nisa.scalar_tensor_tensor(dst=interior(dst_buf, lo, hi, c), data=z[lo:hi, 0:n], op0=nl.multiply,
                                          operand0=0.2, op1=nl.maximum, operand1=z[lo:hi, 0:n])

            for t in range(n_chunks + 4 * LAG):
                for stage in range(5):
                    c = t - LAG * stage
                    if c < 0 or c >= n_chunks:
                        continue
                    if stage == 0:
                        ps = nl.ndarray((128, ROWS, W), dtype=nl.float32, buffer=nl.psum)
                        mm(ps, 0, a_in, 128, c, True)
                        evict_lrelu(ps, 0, 32, a_in, c, 0)
                    elif stage == 1:
                        ps = nl.ndarray((128, ROWS, W), dtype=nl.float32, buffer=nl.psum)
                        mm(ps, 1, a_in, 128, c, True)
                        evict_lrelu(ps, 32, 64, a_in, c, 1)
                    elif stage == 2:
                        ps = nl.ndarray((128, ROWS, W), dtype=nl.float32, buffer=nl.psum)
                        p3[c] = ps
                        mm(ps, 2, a_in, 128, c, True)
                        evict_lrelu(ps, 0, 32, x3_buf, c, 2)
                        shift_copies(x3_buf, 0, X3_DX, c)
                    elif stage == 3:
                        mm(p3[c], 3, x3_buf, 96, c, False)
                        evict_lrelu(p3[c], 32, 64, x4_buf, c, 3)
                        shift_copies(x4_buf, 1, X4_DX, c)
                    else:
                        ps = p3.pop(c)
                        mm(ps, 4, x4_buf, 96, c, False)
                        y0, n = rows_of(c)
                        if r < 2:
                            nisa.activation(dst=interior(a_out, 64, 128, c), op=nl.copy, data=ps[64:128, 0:n],
                                            bias=b_sb[64:128, r, 4:5], scale=0.2)
                        else:  # out = 0.2 * rdb3 + rrdb_input
                            o = nl.ndarray((128, ROWS, W), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(dst=o[64:128, 0:n], op=nl.copy, data=ps[64:128, 0:n],
                                            bias=b_sb[64:128, r, 4:5], scale=0.2)
                            res = nl.ndarray((128, ROWS, W), dtype=x_hbm.dtype, buffer=nl.sbuf)
                            nisa.dma_copy(dst=res[64:128, 0:n], src=x_hbm[bi, 0:64, y0:y0 + n, 0:W])
                            ob = nl.ndarray((128, ROWS, W), dtype=x_hbm.dtype, buffer=nl.sbuf)
                            nisa.scalar_tensor_tensor(dst=ob[64:128, 0:n], data=o[64:128, 0:n], op0=nl.multiply,
                                                      operand0=0.2, op1=nl.add, operand1=res[64:128, 0:n])
                            nisa.dma_copy(dst=out_hbm[bi, 0:64, y0:y0 + n, 0:W], src=ob[64:128, 0:n])
    return out_hbm


# ----------------------------------------------------------------------------- PyTorch integration
from torch_neuronx import nki_op  # noqa: E402


def _rrdb_fake(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@nki_op("real_esrgan::rrdb", mutates_args={}, fake_fn=_rrdb_fake)
def rrdb_op(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return rrdb_kernel(x, w, b)


class NkiRRDB(nn.Module):
    """Drop-in replacement for arch.RRDB that runs the whole block as one NKI kernel (bf16 or fp16)."""

    def __init__(self, rrdb: nn.Module, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        w, b = pack_rrdb_weights(rrdb)
        self.kdtype = dtype
        self.register_buffer("w", w.float().to(dtype))
        self.register_buffer("b", b)

    def _apply(self, fn, recurse=True):
        # Module.to(dtype) would cast the fp32 biases too; keep them fp32 (they are added in fp32 PSUM eviction).
        b32 = self.b.float()
        super()._apply(fn, recurse)
        self.b = b32.to(self.w.device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = rrdb_op(x.to(self.kdtype).contiguous(), self.w.to(self.kdtype), self.b)
        return y.to(x.dtype)


def use_nki_rrdb(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Replace every RRDB in an RRDBNet's body by NkiRRDB (in place). Other layers stay on the compiler."""
    from .arch import RRDB

    for i, blk in enumerate(model.body):
        if isinstance(blk, RRDB):
            model.body[i] = NkiRRDB(blk, dtype)
    return model
