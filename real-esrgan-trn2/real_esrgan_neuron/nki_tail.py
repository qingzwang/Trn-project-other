"""NKI kernel for the RRDBNet x4 tail: conv_up1(up2) -> lrelu -> conv_up2(up2) -> lrelu -> conv_hr -> lrelu -> conv_last.

Input: the trunk features of one window, already cropped by RRDBNet.forward to the needed region plus
TAIL_MARGIN (=2) trunk pixels of context: [B, 64, h, w]. Output: only the kept pixels,
[B, 3, 4h - 16, 4w - 16] (the 8 output pixels per side that depend on the margin are never computed).

Layout: "column pairs". A 64-channel map M[c, y, x] is stored on 128 partitions as
P[e*64 + c, y, q] = M[c, y, 2q + e]  (e = 0 even column, e = 1 odd column).
With this layout every matmul has K = 128 (two input columns) and M = 128 (two output columns or two
sub-pixel phases), and the PSUM result is already in pair layout for the next stage, so no data ever
has to cross partitions (compute engines cannot do that):

  conv_up*  nearest x2 + 3x3 conv == 4 sub-pixel 2x2 convs at the input resolution (arch.phase_kernels).
            For output index j = 2Q + g (input-column units; g = parity) and phase row a, the PSUM lanes
            are [phase b=0 | phase b=1] = u[2j], u[2j+1]: exactly pair Q'=j of the upsampled map.
            8 matmuls (2 rows x 2 windows, for g = 0 and 1) per output row a.
  conv_hr   out pair Q (columns 2Q, 2Q+1) from input pairs Q-1, Q, Q+1: 9 matmuls per row, each producing
            2 x 64 outputs from 2 x 64 inputs (vs. 9 matmuls with K=M=64 per single column).
  conv_last 3 output channels: M packs G=16 output rows x 3 channels = 48 lanes, so one window (one input
            row x 3 column offsets) feeds up to 3 output rows of 16: (G+2)*3 = 54 matmuls per 16 rows and
            output column parity; the two parities are evicted interleaved into one SBUF row block.

All HBM DMAs move whole contiguous rows (element-strided DMAs of 2-byte data were 5.4 of 6.6 ms in v1).

Schedule: u1 = conv_up1 output (2h x 2w) stays in SBUF; u2 / hr rows go through ring buffers in a row
wavefront (u2 chunk -> every hr row it unlocks -> every 16-row conv_last group they unlock).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import torch
import torch.nn as nn

from .arch import TAIL_MARGIN, phase_kernels

G = 16  # conv_last output rows per group
RING2, RING3 = 24, 48  # ring-buffer rows for u2 (multiple of 6, see U2 chunking) and hr
U2_ROWS = 3  # input rows (i) per conv_up2 chunk -> 6 u2 rows
WOS = ((-1, 0), (0, 1))  # input pair offsets used by output parity g = 0 / 1 of the up-convs
OFF_UP = (0, 16 * 128)
OFF_HR = 32 * 128
LAST_N, LAST_M = (G + 2) * 3 * 2, 3 * G  # (window row, col offset, parity t) x (ch, row)
OFF_LAST = OFF_HR + 9 * 128
NCOL = OFF_LAST + LAST_N * LAST_M
OUT_CROP = 4 * TAIL_MARGIN  # output pixels per side that depend on the margin (= 8)


# Measured on trn2 (fp16): trunk crops up to 152x152 run at full speed (1.70 ms), 160x160 is 4x slower
# (7.2 ms, the allocator spills) and 176x176 fails to compile. sbuf_bytes() is a slight overestimate
# (f2 is dead after conv_up1 and gets reused), so the budget is set from those measurements.
SBUF_BUDGET = 200 * 1024


def sbuf_bytes(h: int, w: int, itemsize: int = 2) -> int:
    """SBUF bytes per partition used by tail_kernel for an h x w trunk crop (f2, u1, u2/hr rings, weights)."""
    return itemsize * (3 * h * w + (RING2 + RING3) * 2 * w + NCOL) + 16


def fits(h: int, w: int) -> bool:
    return w % 2 == 0 and h >= 8 and w >= 8 and sbuf_bytes(h, w) <= SBUF_BUDGET


def _up_index(g, a, dyi, woi):
    return ((g * 2 + a) * 2 + dyi) * 2 + woi


def _last_lane(ch, g):
    return ch * G + g


def pack_tail_weights(net) -> tuple[torch.Tensor, torch.Tensor]:
    """RRDBNet -> (w [128, NCOL] fp32, b [128, 4] fp32) in the kernel layout (see module docstring)."""
    W = np.zeros((128, NCOL), np.float32)
    B = np.zeros((128, 4), np.float32)
    for st, conv in enumerate((net.conv_up1, net.conv_up2)):
        ph = phase_kernels(conv.weight.detach()).numpy()  # [4 (2a+b), O, I, 2 (dyi), 2 (dxi)]
        for g in (0, 1):
            for a in (0, 1):
                for dyi in (0, 1):
                    for woi, wo in enumerate(WOS[g]):
                        col = OFF_UP[st] + _up_index(g, a, dyi, woi) * 128
                        for e in (0, 1):
                            for b in (0, 1):
                                dxi = 2 * wo + e - g + 1 - b  # input col 2(Q+wo)+e, output j=2Q+g reads j-1+b+dxi
                                if 0 <= dxi <= 1:
                                    W[e * 64:(e + 1) * 64, col + b * 64:col + (b + 1) * 64] = ph[2 * a + b][:, :, dyi, dxi].T
        bias = conv.bias.detach().float().numpy()
        B[0:64, st] = B[64:128, st] = bias
    w = net.conv_hr.weight.detach().float().numpy()
    for dy in range(3):
        for woi, wo in enumerate((-1, 0, 1)):
            col = OFF_HR + (dy * 3 + woi) * 128
            for e in (0, 1):
                for t in (0, 1):
                    dx = 2 * wo + e - t + 1  # output col 2Q+t reads 2Q+t-1+dx
                    if 0 <= dx <= 2:
                        W[e * 64:(e + 1) * 64, col + t * 64:col + (t + 1) * 64] = w[:, :, dy, dx].T
    bias = net.conv_hr.bias.detach().float().numpy()
    B[0:64, 2] = B[64:128, 2] = bias
    w = net.conv_last.weight.detach().float().numpy()  # [3, 64, 3, 3]
    bias = net.conv_last.bias.detach().float().numpy()
    for s in range(G + 2):  # window row r0 - 1 + s
        for woi, wo in enumerate((-1, 0, 1)):
            for t in (0, 1):
                col = OFF_LAST + ((s * 3 + woi) * 2 + t) * LAST_M
                for g in range(G):
                    dy = s - g  # output row r0 + g reads r0 + g - 1 + dy
                    if not 0 <= dy <= 2:
                        continue
                    for e in (0, 1):
                        dx = 2 * wo + e - t + 1
                        if 0 <= dx <= 2:
                            for ch in range(3):
                                W[e * 64:(e + 1) * 64, col + _last_lane(ch, g)] = w[ch, :, dy, dx]
    for ch in range(3):
        for g in range(G):
            B[_last_lane(ch, g), 3] = bias[ch]
    return torch.from_numpy(W), torch.from_numpy(B)


@nki.jit
def tail_kernel(f_hbm, w_hbm, b_hbm):
    """f [B, 64, h, w] (w even, h, w >= 8); w [128, NCOL] same dtype; b [128, 4] -> [B, 3, 4h-16, 4w-16]."""
    B, C, hf, wf = f_hbm.shape
    dt = f_hbm.dtype
    Ho, Wo = 4 * hf - 2 * OUT_CROP, 4 * wf - 2 * OUT_CROP
    out_hbm = nl.ndarray((B, 3, Ho, Wo), dtype=dt, buffer=nl.shared_hbm)

    w_sb = nl.ndarray((128, NCOL), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w_hbm)
    b_sb = nl.ndarray((128, 4), dtype=b_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=b_hbm)

    # trunk features: partitions 64:128 hold the map shifted left by one column, so pair q of the column-pair
    # layout is column 2q of f2 (read with stride 2 by the matmuls). Both loads are contiguous rows: an
    # element-strided DMA (2-byte elements) costs ~1.8 ms here, the shifted copy is free.
    f2 = nl.ndarray((128, hf, wf), dtype=dt, buffer=nl.sbuf)
    p1 = nl.ndarray((128, 2 * hf, wf), dtype=dt, buffer=nl.sbuf)        # u1, pair j = trunk col
    p2 = nl.ndarray((128, RING2, 2 * wf), dtype=dt, buffer=nl.sbuf)     # u2 ring, pair j = u1 col
    p3 = nl.ndarray((128, RING3, 2 * wf), dtype=dt, buffer=nl.sbuf)     # hr ring, pair Q (u2 cols 2Q, 2Q+1)
    for t in (p1, p2, p3):
        nisa.memset(dst=t, value=0.0)

    def evict_lrelu(ps, dst, shape, bcol):
        z = nl.ndarray((128,) + shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=z, op=nl.copy, data=ps, bias=b_sb[0:128, bcol:bcol + 1], scale=1.0)
        nisa.scalar_tensor_tensor(dst=dst, data=z, op0=nl.multiply, operand0=0.2, op1=nl.maximum, operand1=z)

    def up_chunk(st, src, dst, i0, ni, g, a, j_lo, j_hi, dst_row0, ss=1):
        """Rows i0..i0+ni-1 of output phase row a, parity g, output index j in [j_lo, j_hi)."""
        q_lo, q_hi = (j_lo - g + 1) // 2, (j_hi - g + 1) // 2
        nq = q_hi - q_lo
        ps = nl.ndarray((128, ni, nq), dtype=nl.float32, buffer=nl.psum)
        k = 0
        for dyi in (0, 1):
            r = i0 + a + dyi - 1
            for woi, wo in enumerate(WOS[g]):
                col = OFF_UP[st] + _up_index(g, a, dyi, woi) * 128
                nisa.nc_matmul(dst=ps[0:128, 0:ni, 0:nq], stationary=w_sb[0:128, col:col + 128],
                               moving=src[0:128, r:r + ni, ss * (q_lo + wo):ss * (q_hi + wo - 1) + 1:ss],
                               accumulate=k > 0)
                k += 1
        dview = dst[0:128, dst_row0:dst_row0 + 2 * (ni - 1) + 1:2, 2 * q_lo + g:2 * (q_hi - 1) + g + 1:2]
        evict_lrelu(ps[0:128, 0:ni, 0:nq], dview, (ni, nq), st)

    nQ = 2 * wf - 6   # hr output pairs [3, 2wf-3)
    nP = 2 * wf - 8   # conv_last output pairs [4, 2wf-4)

    def hr_row(R):
        ps = nl.ndarray((128, nQ), dtype=nl.float32, buffer=nl.psum)
        k = 0
        for dy in range(3):
            slot = (R - 1 + dy) % RING2
            for woi, wo in enumerate((-1, 0, 1)):
                col = OFF_HR + (dy * 3 + woi) * 128
                nisa.nc_matmul(dst=ps[0:128, 0:nQ], stationary=w_sb[0:128, col:col + 128],
                               moving=p2[0:128, slot, 3 + wo:3 + wo + nQ], accumulate=k > 0)
                k += 1
        evict_lrelu(ps[0:128, 0:nQ], p3[0:128, R % RING3, 3:3 + nQ], (nQ,), 2)

    def last_group(bi, r0):
        # one PSUM bank per output column parity t; evicted into the even / odd columns of one SBUF row block
        # so the HBM writes are whole contiguous rows (element-strided HBM writes cost ~3.6 ms per call)
        o = nl.ndarray((LAST_M, 2 * nP), dtype=dt, buffer=nl.sbuf)
        for t in (0, 1):
            ps = nl.ndarray((LAST_M, nP), dtype=nl.float32, buffer=nl.psum)
            k = 0
            for s in range(G + 2):
                slot = (r0 - 1 + s) % RING3
                for woi, wo in enumerate((-1, 0, 1)):
                    col = OFF_LAST + ((s * 3 + woi) * 2 + t) * LAST_M
                    nisa.nc_matmul(dst=ps[0:LAST_M, 0:nP], stationary=w_sb[0:128, col:col + LAST_M],
                                   moving=p3[0:128, slot, 4 + wo:4 + wo + nP], accumulate=k > 0)
                    k += 1
            nisa.activation(dst=o[0:LAST_M, t:2 * nP:2], op=nl.copy, data=ps[0:LAST_M, 0:nP],
                            bias=b_sb[0:LAST_M, 3:4], scale=1.0)
        nrows = min(G, Ho + OUT_CROP - r0)
        for ch in range(3):
            l0 = _last_lane(ch, 0)
            nisa.dma_copy(dst=out_hbm[bi, ch, r0 - OUT_CROP:r0 - OUT_CROP + nrows, 0:Wo], src=o[l0:l0 + nrows, 0:Wo])

    for bi in range(B):
        nisa.dma_copy(dst=f2[0:64, 0:hf, 0:wf], src=f_hbm[bi, 0:64, 0:hf, 0:wf])
        nisa.dma_copy(dst=f2[64:128, 0:hf, 0:wf - 1], src=f_hbm[bi, 0:64, 0:hf, 1:wf])
        # conv_up1: u1 rows [2, 2hf-2) = phase rows of trunk rows i in [1, hf-1); pairs j in [1, wf-1)
        for g in (0, 1):
            nq1 = ((wf - 1 - g + 1) // 2) - ((1 - g + 1) // 2)
            n_i = max(1, min(hf - 2, 512 // nq1))
            for i0 in range(1, hf - 1, n_i):
                ni = min(n_i, hf - 1 - i0)
                for a in (0, 1):
                    up_chunk(0, f2, p1, i0, ni, g, a, 1, wf - 1, 2 * i0 + a, ss=2)
        # conv_up2 -> conv_hr -> conv_last wavefront; u2 rows [6, 4hf-6) from u1 rows i in [3, 2hf-3)
        hr_next, last_next = OUT_CROP - 1, OUT_CROP
        hr_end, last_end = 4 * hf - OUT_CROP + 1, 4 * hf - OUT_CROP
        for i0 in range(3, 2 * hf - 3, U2_ROWS):
            ni = min(U2_ROWS, 2 * hf - 3 - i0)
            for g in (0, 1):
                for a in (0, 1):
                    up_chunk(1, p1, p2, i0, ni, g, a, 3, 2 * wf - 3, (2 * i0 + a) % RING2)
            u2_last = 2 * (i0 + ni - 1) + 1
            while hr_next < hr_end and hr_next + 1 <= u2_last:
                hr_row(hr_next)
                hr_next += 1
            while last_next < last_end and (last_next + G <= hr_next - 1 or hr_next >= hr_end):
                last_group(bi, last_next)
                last_next += G
    return out_hbm


# ----------------------------------------------------------------------------- PyTorch integration
from torch_neuronx import nki_op  # noqa: E402


def _tail_fake(f: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    B, _, h, wd = f.shape
    return f.new_empty((B, 3, 4 * h - 2 * OUT_CROP, 4 * wd - 2 * OUT_CROP))


@nki_op("real_esrgan::tail", mutates_args={}, fake_fn=_tail_fake)
def tail_op(f: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return tail_kernel(f, w, b)


class NkiTail(nn.Module):
    """RRDBNet tail on the margin-cropped trunk features -> kept output pixels only (bf16 / fp16)."""

    def __init__(self, net: nn.Module, dtype: torch.dtype = torch.float16):
        super().__init__()
        w, b = pack_tail_weights(net)
        self.kdtype = dtype
        self.register_buffer("w", w.to(dtype))
        self.register_buffer("b", b)

    def _apply(self, fn, recurse=True):
        b32 = self.b.float()  # keep biases fp32 under Module.to(dtype)
        super()._apply(fn, recurse)
        self.b = b32.to(self.w.device)
        return self

    @staticmethod
    def fits(h: int, w: int) -> bool:
        return fits(h, w)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        y = tail_op(f.to(self.kdtype).contiguous(), self.w.to(self.kdtype), self.b)
        return y.to(f.dtype)


def use_nki_tail(net: nn.Module, dtype: torch.dtype = torch.float16) -> nn.Module:
    """Attach the NKI tail to an RRDBNet (in place); RRDBNet.forward uses it when the crop allows."""
    net.nki_tail = NkiTail(net, dtype)
    return net
