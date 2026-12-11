"""Full-frame (NO spatial tiling) H3 VAE encoder for frames that are too wide / too large for one kernel
(480p, 720p), built from the EXISTING fused NKI kernels (kernel source untouched, TF32 matmuls).

Exactness: a conv output only depends on a 3x3 spatial neighbourhood, so each layer is evaluated on overlapping
windows of the full-frame activation and only the outputs whose neighbourhood lies inside the window (or at a true
frame border, where the kernel's reflect padding is the right thing) are kept.  GroupNorm statistics are taken over
the whole frame (sum / sum-of-squares of the assembled activation), exactly like the untiled reference.

Activations live on the device as lists of non-overlapping column strips [C, T, H, w] (never one 8 GB tensor);
identity-shortcut adds are done on the strips so the residual input can be released strip by strip.

    enc = WideEncoder(WEIGHTS); moments = enc.encode_chunk(x_u8)      # (17, H, W, 3) uint8 -> (48, 5, H/16, W/16) CPU
"""
from __future__ import annotations

import os

import torch
import torch_neuronx

import backend_nki as B
from backend_nki import CH_MULT, NUM_RES_BLOCKS, SPACE_DOWN, TIME_DOWN, WEIGHTS

STREAM_WIN = {0: int(os.environ.get("H3_WIDE_L0WIN", "256")), 1: 128, 2: 128}     # column window per streaming level (same widths the tiled kernels run at)
RES_WIN = {3: 32, 4: 16, 5: 16}           # row/column window of the resident-kernel levels
DOWN_WIN = {0: 256, 1: 128, 2: 128, 3: 32}
HOST_RES_BYTES = float(os.environ.get("H3_WIDE_HOSTRES_GB", "5")) * 2 ** 30   # residual branch is parked on the host above this size


def windows(L, n, margin=1):
    """Stride-1 conv: cover [0, L) with windows of size n.  -> [(start, size, valid_lo, valid_hi)] (absolute coords)."""
    if L <= n:
        return [(0, L, 0, L)]
    out, pos, s = [], 0, 0
    while True:
        v1 = L if s + n >= L else s + n - margin
        out.append((s, n, pos, v1))
        pos = v1
        if v1 >= L:
            return out
        s = min(pos - margin, L - n)


def windows_down(L, n):
    """Stride-2 conv with pad (0, 1): input windows of size n (even start) -> [(start, size, out_lo, out_hi)] in OUTPUT coords."""
    assert L % 2 == 0 and n % 2 == 0
    if L <= n:
        return [(0, L, 0, L // 2)]
    out, pos, s = [], 0, 0
    while True:
        v1 = L // 2 if s + n >= L else (s + n) // 2 - 1      # last output of an interior window would read the pad column
        out.append((s, n, pos, v1))
        pos = v1
        if v1 >= L // 2:
            return out
        s = min(2 * pos, L - n)


class Strips:
    """Full-frame activation [C, T, H, W] stored as non-overlapping column strips on the device."""

    def __init__(self):
        self.t, self.c0 = [], [0]

    def add(self, t):
        self.t.append(t)
        self.c0.append(self.c0[-1] + t.shape[-1])

    @property
    def W(self):
        return self.c0[-1]

    @property
    def H(self):
        return self.t[-1].shape[2]

    def gather(self, a, b, copy=True):
        parts = []
        for i, t in enumerate(self.t):
            lo, hi = self.c0[i], self.c0[i + 1]
            if hi <= a or lo >= b:
                continue
            assert t is not None, "strip was already released"
            parts.append(t if (a <= lo and hi <= b) else t[..., max(a, lo) - lo:min(b, hi) - lo])
        return (parts[0].clone() if copy else parts[0]) if len(parts) == 1 else torch.cat(parts, dim=-1)

    def to(self, device):
        """copy of the activation on another device (used to park a residual branch on the host)."""
        o = Strips()
        for t in self.t:
            o.add(t.to(device))
        return o

    def release(self, upto):
        for i in range(len(self.t)):
            if self.c0[i + 1] <= upto:
                self.t[i] = None

    def stats(self):
        """[C, 1, T, 2] (sum, sum of squares) over the whole frame."""
        s1 = s2 = None
        for t in self.t:
            a, b = t.sum(dim=(2, 3)), t.square().sum(dim=(2, 3))
            s1, s2 = (a, b) if s1 is None else (s1 + a, s2 + b)
        return torch.stack([s1, s2], dim=-1)[:, None]

    def full(self):
        return self.t[0] if len(self.t) == 1 else torch.cat(self.t, dim=-1)


class WideEncoder(B.NkiEncoder):
    def __init__(self, weights_path=WEIGHTS):
        super().__init__(weights_path, whole_graph=False)
        self.kcalls = 0

    # ---- one pre-activated 3x3x3 conv over the full frame (optionally + 1x1 "nin" shortcut inside the kernel)
    def conv(self, level, x: Strips, w, b, sc, sh, res: Strips = None, rw=None, add: Strips = None, out_head=False, release_x=False):
        H, W = x.H, x.W
        out = Strips()
        resident = level >= B.RESIDENT_FROM_LEVEL
        nw = RES_WIN[level] if resident else STREAM_WIN[level]
        wl = windows(W, nw)
        for k, (s, n, v0, v1) in enumerate(wl):
            xin = x.gather(s, s + n)
            rin = res.gather(s, s + n).to(self.dev) if res is not None else None
            if release_x and k + 1 < len(wl):        # the input is a temporary: free the strips no later window needs
                x.release(wl[k + 1][0])
            if not resident:
                y = (B.op_stream_act_nin(xin, w, b, sc, sh, rin, rw) if rin is not None else B.op_stream_act(xin, w, b, sc, sh))[0]
                self.kcalls += 1
                piece = y[..., v0 - s:v1 - s]
            else:
                rows = []
                for (r, m, u0, u1) in windows(H, nw):
                    xr = xin[:, :, r:r + m].clone()
                    if out_head:
                        y = B.op_res_out(xr, w, b, sc, sh)
                    elif rin is not None:
                        y = B.op_res_act_nin(xr, w, b, sc, sh, rin[:, :, r:r + m].clone(), rw)[0]
                    else:
                        y = B.op_res_act(xr, w, b, sc, sh)[0]
                    self.kcalls += 1
                    rows.append(y[:, :, u0 - r:u1 - r, v0 - s:v1 - s])
                piece = rows[0] if len(rows) == 1 else torch.cat(rows, dim=2)
            if add is not None:                      # identity shortcut (fp32 add, same as inside the kernel)
                piece = piece + add.gather(v0, v1, copy=False).to(self.dev)
                add.release(v1)
            else:
                piece = piece.clone()
            out.add(piece)
            del xin, rin, y, piece
            torch_neuronx.synchronize()            # execution is asynchronous: without this the queue runs ahead and frees lag -> device OOM
        return out

    def down(self, level, x: Strips, w, b):
        op = B.op_down_s2t2 if TIME_DOWN[level] == 2 else B.op_down_s2t1
        out = Strips()
        wl = windows_down(x.W, DOWN_WIN[level])
        for k, (s, n, v0, v1) in enumerate(wl):
            y = op(x.gather(s, s + n), w, b)[0]
            self.kcalls += 1
            out.add(y[..., v0 - s // 2:v1 - s // 2].clone())
            x.release(wl[k + 1][0] if k + 1 < len(wl) else x.W)
            del y
            torch_neuronx.synchronize()
        return out

    @torch.no_grad()
    def encode_chunk(self, x_u8):
        """x_u8 (17, H, W, 3) uint8 -> moments (48, 5, H/16, W/16) float32 CPU."""
        return self.encode_xp(self.preprocess(x_u8))

    @torch.no_grad()
    def encode_xp(self, xp):
        """xp = preprocess(x_u8) (host) -> moments CPU."""
        P = self.p
        xp = xp.to(self.dev)                                        # [3, T+2, H+2, W+2], normalised + padded
        T, H, W = xp.shape[1] - 2, xp.shape[2] - 2, xp.shape[3] - 2
        h = Strips()
        for c0 in range(0, W, 256):                                 # conv_in: padding is explicit -> exact on any window
            wc = min(256, W - c0)
            s = min(c0, max(W - 256, 0))
            y = B.op_conv_in(xp[..., s:s + min(256, W) + 2].clone(), P["in.w"], P["in.b"])[0]
            self.kcalls += 1
            h.add(y[..., c0 - s:c0 - s + wc].clone())
        del xp, y
        for i in range(len(CH_MULT)):
            for j in range(NUM_RES_BLOCKS):
                pre = f"down.{i}.block.{j}."
                ci = self.cin[i] if j == 0 else self.mid[i]
                co = self.mid[i]
                sc, sh = self.aff(h.stats(), pre + "norm1.g", pre + "norm1.b", ci, H, W)
                park = 4 * sum(t.numel() for t in h.t) * co // ci > HOST_RES_BYTES          # too big to hold x, conv1(x) and the output on the device
                if park:
                    hc = h.to("cpu")
                    torch_neuronx.synchronize()
                    a = self.conv(i, h, P[pre + "c1.w"], P[pre + "c1.b"], sc, sh, release_x=True)
                    h = hc
                    del hc
                else:
                    a = self.conv(i, h, P[pre + "c1.w"], P[pre + "c1.b"], sc, sh)
                sc, sh = self.aff(a.stats(), pre + "norm2.g", pre + "norm2.b", co, H, W)
                if ci != co:
                    h = self.conv(i, a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, res=h, rw=P[pre + "nin.w"], release_x=park)
                else:
                    h = self.conv(i, a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, add=h, release_x=True)
                del a
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1:
                h = self.down(i, h, P[f"down.{i}.ds.w"], P[f"down.{i}.ds.b"])
                H, W = H // 2, W // 2
        sc, sh = self.aff(h.stats(), "out.g", "out.b", self.mid[-1], H, W)
        m = self.conv(len(CH_MULT) - 1, h, P["out.w"], P["out.bias"], sc, sh, out_head=True)
        return m.full().float().cpu()


class WideBackend(WideEncoder):
    """bench.py interface (use with --no-tiling): full-frame chunks of any size."""

    def warmup(self, shapes, batch=1):
        for (t, th, tw) in shapes:
            for _ in range(2):
                self.encode_chunk(torch.zeros(t, th, tw, 3, dtype=torch.uint8))

    def encode_pre(self, xps):
        return torch.stack([self.encode_xp(xp) for xp in xps])

    def encode(self, x_u8):
        return self.encode_pre([self.preprocess(x_u8[b]) for b in range(x_u8.shape[0])])


# =====================================================================================================================
# Throughput variant: at the streaming levels every activation is kept as the list of OVERLAPPING windows the next
# kernel call consumes (same window grid for all convs of a level), so there is no gather / clone / add between
# kernels: the residual add happens inside the kernel and the only glue is re-stitching the two border columns of
# each window from its neighbours (one cat per window) and the GroupNorm sums.
class Wins:
    def __init__(self, W, n):
        self.grid = windows(W, n)            # (s, n, v0, v1): window [s, s+n), owns columns [v0, v1)
        self.t = [None] * len(self.grid)
        self.Wd = W

    def stats(self):
        s1 = s2 = None
        for (s, n, v0, v1), t in zip(self.grid, self.t):
            o = t if (v0 == s and v1 == s + t.shape[-1]) else t[..., v0 - s:v1 - s]
            a, b = o.sum(dim=(2, 3)), o.square().sum(dim=(2, 3))
            s1, s2 = (a, b) if s1 is None else (s1 + a, s2 + b)
        return torch.stack([s1, s2], dim=-1)[:, None]

    def strips(self):
        o = Strips()
        for (s, n, v0, v1), t in zip(self.grid, self.t):
            o.add(t[..., v0 - s:v1 - s])
        return o


class WideEncoder2(WideEncoder):
    def _ix(self, *v):
        c = self.__dict__.setdefault("_ixc", {})
        if v not in c:
            c[v] = torch.tensor(list(v), device=self.dev)
        return c[v]

    def _stitch(self, grid, raw, k):
        """window k with its two border columns replaced (in place) by the neighbours' interior (exact) values.
        index_select + index_copy_ is the cheapest device formulation (a cat with 1-column pieces costs 2x more)."""
        s, n = grid[k][0], raw[k].shape[-1]
        cols, dst = [], []
        if k > 0:
            cols.append(raw[k - 1].index_select(3, self._ix(s - grid[k - 1][0]))); dst.append(0)
        if k + 1 < len(grid):
            cols.append(raw[k + 1].index_select(3, self._ix(s + n - 1 - grid[k + 1][0]))); dst.append(n - 1)
        if not cols:
            return raw[k]
        return raw[k].index_copy_(3, self._ix(*dst), cols[0] if len(cols) == 1 else torch.cat(cols, dim=-1))

    def conv_w(self, x: Wins, w, b, sc, sh, res: Wins = None, rw=None, free_x=False):
        out = Wins(x.Wd, x.grid[0][1])
        K = len(x.grid)
        raw = [None] * K
        for k in range(K):
            if res is None:
                y = B.op_stream_act(x.t[k], w, b, sc, sh)[0]
            elif rw is None:
                y = B.op_stream_act_res(x.t[k], w, b, sc, sh, res.t[k])[0]
            else:
                y = B.op_stream_act_nin(x.t[k], w, b, sc, sh, res.t[k], rw)[0]
            self.kcalls += 1
            raw[k] = y
            del y
            if free_x:
                x.t[k] = None
            if res is not None:
                res.t[k] = None
            if k >= 1:
                out.t[k - 1] = self._stitch(x.grid, raw, k - 1)
                if k >= 2:
                    raw[k - 2] = None
            torch_neuronx.synchronize()
        out.t[K - 1] = self._stitch(x.grid, raw, K - 1)
        del raw
        return out

    def down_w(self, level, x: Wins, w, b):
        op = B.op_down_s2t2 if TIME_DOWN[level] == 2 else B.op_down_s2t1
        out, pos, K = Strips(), 0, len(x.grid)
        for k, (s, n, v0, v1) in enumerate(x.grid):
            assert s % 2 == 0 and n % 2 == 0
            y = op(x.t[k], w, b)[0]
            self.kcalls += 1
            x.t[k] = None
            hi = (s + n) // 2 if k == K - 1 else (s + n) // 2 - 1       # last output of an interior window reads the pad column
            out.add(y[..., pos - s // 2:hi - s // 2] if (pos - s // 2 or hi - s // 2 != y.shape[-1]) else y)
            pos = hi
            del y
            torch_neuronx.synchronize()
        return out

    def to_wins(self, x: Strips, n):
        o = Wins(x.W, n)
        for k, (s, m, v0, v1) in enumerate(o.grid):
            o.t[k] = x.gather(s, s + m)
        return o

    @torch.no_grad()
    def encode_xp(self, xp):
        P = self.p
        xp = xp.to(self.dev)
        T, H, W = xp.shape[1] - 2, xp.shape[2] - 2, xp.shape[3] - 2
        h = Wins(W, STREAM_WIN[0])
        for k, (s, n, v0, v1) in enumerate(h.grid):                 # conv_in: explicit padding -> every column of a window is exact
            h.t[k] = B.op_conv_in(xp[..., s:s + n + 2].clone(), P["in.w"], P["in.b"])[0]
            self.kcalls += 1
        del xp
        for i in range(len(CH_MULT)):
            stream = i < B.RESIDENT_FROM_LEVEL
            if stream and isinstance(h, Strips):
                h = self.to_wins(h, STREAM_WIN[i])
            for j in range(NUM_RES_BLOCKS):
                pre = f"down.{i}.block.{j}."
                ci = self.cin[i] if j == 0 else self.mid[i]
                co = self.mid[i]
                sc, sh = self.aff(h.stats(), pre + "norm1.g", pre + "norm1.b", ci, H, W)
                if stream:
                    a = self.conv_w(h, P[pre + "c1.w"], P[pre + "c1.b"], sc, sh)
                    sc, sh = self.aff(a.stats(), pre + "norm2.g", pre + "norm2.b", co, H, W)
                    h = self.conv_w(a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, res=h, rw=P[pre + "nin.w"] if ci != co else None, free_x=True)
                else:
                    a = self.conv(i, h, P[pre + "c1.w"], P[pre + "c1.b"], sc, sh)
                    sc, sh = self.aff(a.stats(), pre + "norm2.g", pre + "norm2.b", co, H, W)
                    if ci != co:
                        h = self.conv(i, a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, res=h, rw=P[pre + "nin.w"])
                    else:
                        h = self.conv(i, a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, add=h, release_x=True)
                del a
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1:
                h = self.down_w(i, h, P[f"down.{i}.ds.w"], P[f"down.{i}.ds.b"]) if stream else self.down(i, h, P[f"down.{i}.ds.w"], P[f"down.{i}.ds.b"])
                H, W = H // 2, W // 2
            elif stream:
                h = h.strips()
        sc, sh = self.aff(h.stats(), "out.g", "out.b", self.mid[-1], H, W)
        m = self.conv(len(CH_MULT) - 1, h, P["out.w"], P["out.bias"], sc, sh, out_head=True)
        return m.full().float().cpu()


class WideBackend2(WideEncoder2):
    warmup, encode_pre, encode = WideBackend.warmup, WideBackend.encode_pre, WideBackend.encode
