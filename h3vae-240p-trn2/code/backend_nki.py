"""H3 VAE encoder backend built from the fused NKI kernels (one tile-chunk per chain).

encode(x_u8): uint8 (B, T, th, tw, 3) CPU -> moments float32 CPU (B, 48, T', th/16, tw/16)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoder import CH, CH_MULT, IMAGENET_MEAN, IMAGENET_STD, NUM_RES_BLOCKS, SPACE_DOWN, TIME_DOWN
# The kernel module (nki_kernels/fused_conv.py) reads H3_MM at import time and defaults to fp16 operands; set the
# release default here, before it is imported, so that every entry point (precompile, encode_dir, bench, ...)
# really runs TF32 even when H3_MM is not exported.
os.environ.setdefault("H3_MM", "tf32")
TF32 = os.environ.get("H3_MM", "tf32") == "tf32"      # this release: TF32 matmuls + fp32 everything else
assert TF32, "this release is TF32-only (H3_MM must be unset or tf32)"
if TF32:
    import tf32_patch  # noqa: F401  (re-tags NKI matmuls as FP32r in the generated BIR)
from nki_kernels import fused_conv as K
from torch_neuronx import nki_op

TT = torch.Tensor
# gn_affine is specialised per (stats shape, 1/n): 10 tile-chunk shapes x ~12 distinct call sites
torch._dynamo.config.recompile_limit = 4096
torch._dynamo.config.accumulated_recompile_limit = 65536
RESIDENT_FROM_LEVEL = 3      # levels >= this use the resident kernel (whole input kept in SBUF)


# ------------------------------ NKI ops ------------------------------
@nki_op("h3::conv_in", mutates_args={})
def op_conv_in(xp: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_conv_in(xp, w, b)


@nki_op("h3::stream_act", mutates_args={})
def op_stream_act(x: TT, w: TT, b: TT, sc: TT, sh: TT) -> tuple[TT, TT]:
    return K.k_stream_act(x, w, b, sc, sh)


@nki_op("h3::stream_act_res", mutates_args={})
def op_stream_act_res(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT) -> tuple[TT, TT]:
    return K.k_stream_act_res(x, w, b, sc, sh, res)


@nki_op("h3::stream_act_nin", mutates_args={})
def op_stream_act_nin(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT, rw: TT) -> tuple[TT, TT]:
    return K.k_stream_act_nin(x, w, b, sc, sh, res, rw)


@nki_op("h3::down_s2t1", mutates_args={})
def op_down_s2t1(x: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_down_s2t1(x, w, b)


@nki_op("h3::down_s2t2", mutates_args={})
def op_down_s2t2(x: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_down_s2t2(x, w, b)


@nki_op("h3::res_act", mutates_args={})
def op_res_act(x: TT, w: TT, b: TT, sc: TT, sh: TT) -> tuple[TT, TT]:
    return K.k_res_act(x, w, b, sc, sh)


@nki_op("h3::res_act_res", mutates_args={})
def op_res_act_res(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT) -> tuple[TT, TT]:
    return K.k_res_act_res(x, w, b, sc, sh, res)


@nki_op("h3::res_act_nin", mutates_args={})
def op_res_act_nin(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT, rw: TT) -> tuple[TT, TT]:
    return K.k_res_act_nin(x, w, b, sc, sh, res, rw)


@nki_op("h3::res_out", mutates_args={})
def op_res_out(x: TT, w: TT, b: TT, sc: TT, sh: TT) -> TT:
    return K.k_res_out(x, w, b, sc, sh)


@nki_op("h3::conv_in_h", mutates_args={})
def op_conv_in_h(xp: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_conv_in_h(xp, w, b)


@nki_op("h3::stream_act_h", mutates_args={})
def op_stream_act_h(x: TT, w: TT, b: TT, sc: TT, sh: TT) -> tuple[TT, TT]:
    return K.k_stream_act_h(x, w, b, sc, sh)


@nki_op("h3::stream_act_res_h", mutates_args={})
def op_stream_act_res_h(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT) -> tuple[TT, TT]:
    return K.k_stream_act_res_h(x, w, b, sc, sh, res)


@nki_op("h3::stream_act_nin_h", mutates_args={})
def op_stream_act_nin_h(x: TT, w: TT, b: TT, sc: TT, sh: TT, res: TT, rw: TT) -> tuple[TT, TT]:
    return K.k_stream_act_nin_h(x, w, b, sc, sh, res, rw)


@nki_op("h3::down_s2t1_h", mutates_args={})
def op_down_s2t1_h(x: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_down_s2t1_h(x, w, b)


@nki_op("h3::down_s2t2_h", mutates_args={})
def op_down_s2t2_h(x: TT, w: TT, b: TT) -> tuple[TT, TT]:
    return K.k_down_s2t2_h(x, w, b)


# HBM activation storage: "fp32" = everything fp32;  "mid16" = only the ResBlock-internal tensor (conv1 output)
# of the streaming levels is fp16;  "all16" = every activation of the streaming levels is fp16.
ACT_MODE = os.environ.get("H3_ACT", "fp32")
assert not (TF32 and ACT_MODE != "fp32"), "TF32 mode: everything outside the TF32 matmul operands stays fp32"


def gn_affine(stats, gamma, beta, inv_n: float):
    """Partial (sum, sumsq) statistics [C, NB, T, 2] -> GroupNorm(32, eps=1e-6) affine per (channel, frame)."""
    C, T = stats.shape[0], stats.shape[2]
    g = stats.sum(1).view(32, C // 32, T, 2).sum(1) * inv_n          # [32, T, 2]  (mean, E[x^2])
    mean = g[:, :, 0]
    inv = torch.rsqrt(g[:, :, 1] - mean * mean + 1e-6)               # [32, T]
    scale = gamma.view(32, C // 32, 1) * inv[:, None, :]
    shift = beta.view(32, C // 32, 1) - mean[:, None, :] * scale
    return scale.reshape(C, T), shift.reshape(C, T)


def _mm(w):       # matmul operand storage dtype
    return w.float() if TF32 else w.half()


def _w27(w):   # (O, I, 3, 3, 3) -> [I, 27, O] fp16
    return _mm(w.permute(1, 2, 3, 4, 0).reshape(w.shape[1], 27, w.shape[0]).contiguous())


class NkiEncoder:
    def __init__(self, weights_path, device="neuron", compile_affine=True, whole_graph=False):
        from safetensors import safe_open

        sd = {}
        with safe_open(weights_path, "pt") as f:
            for k in f.keys():
                if k.startswith("encoder.") or k.startswith("quant_conv."):
                    sd[k] = f.get_tensor(k).float()
        dev = device
        self.dev = dev
        g = lambda k: sd["encoder." + k]
        self.p = {}
        P = self.p
        P["in.w"] = _mm(g("conv_in.weight").permute(2, 3, 4, 1, 0).reshape(81, -1).contiguous()).to(dev)
        P["in.b"] = g("conv_in.bias")[:, None].contiguous().to(dev)
        mid = [CH * m for m in CH_MULT]
        cin = [mid[0]] + mid[:-1]
        self.levels = []
        for i in range(len(CH_MULT)):
            for j in range(NUM_RES_BLOCKS):
                pre = f"down.{i}.block.{j}."
                ci = cin[i] if j == 0 else mid[i]
                for n in ("norm1", "norm2"):
                    P[pre + n + ".g"] = g(pre + n + ".weight").to(dev)
                    P[pre + n + ".b"] = g(pre + n + ".bias").to(dev)
                P[pre + "c1.w"] = _w27(g(pre + "conv1.weight")).to(dev)
                P[pre + "c1.b"] = g(pre + "conv1.bias")[:, None].contiguous().to(dev)
                P[pre + "c2.w"] = _w27(g(pre + "conv2.weight")).to(dev)
                b2 = g(pre + "conv2.bias")
                if ci != mid[i]:
                    wn = g(pre + "nin_shortcut.weight")[:, :, 0, 0, 0]            # (O, I)
                    P[pre + "nin.w"] = _mm(wn.t().reshape(ci, 1, mid[i]).contiguous()).to(dev)
                    b2 = b2 + g(pre + "nin_shortcut.bias")
                P[pre + "c2.b"] = b2[:, None].contiguous().to(dev)
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1:
                P[f"down.{i}.ds.w"] = _w27(g(f"down.{i}.downsample.conv.weight")).to(dev)
                P[f"down.{i}.ds.b"] = g(f"down.{i}.downsample.conv.bias")[:, None].contiguous().to(dev)
        P["out.g"] = g("norm_out.weight").to(dev)
        P["out.b"] = g("norm_out.bias").to(dev)
        # fold quant_conv (1x1x1, 48->48) into conv_out:  Wq (Wc x + bc) + bq
        wq = sd["quant_conv.weight"][:, :, 0, 0, 0].double()
        wc = g("conv_out.weight").double()
        wf = torch.einsum("po,oiklm->piklm", wq, wc).float()
        bf = (wq @ g("conv_out.bias").double() + sd["quant_conv.bias"].double()).float()
        P["out.w"] = _w27(wf).to(dev)
        P["out.bias"] = bf[:, None].contiguous().to(dev)
        self.mid, self.cin = mid, cin
        # uint8 -> normalised fp16 lookup table per channel (same fp32 arithmetic as the reference transform)
        v = torch.arange(256, dtype=torch.float32)[None, :] / 255.0
        lut = (v - torch.tensor(IMAGENET_MEAN)[:, None]) / torch.tensor(IMAGENET_STD)[:, None]
        self.lut = (lut if TF32 else lut.half()).numpy()               # [3, 256] fp16 (fp32 in TF32 mode)
        if whole_graph:
            # all kernels + GN glue of one tile-chunk as ONE graph / NEFF (one device launch instead of ~55)
            self._aff = gn_affine
            self.encode_one = torch.compile(self.encode_one, backend="neuron", dynamic=False, fullgraph=True)
        else:
            self._aff = torch.compile(gn_affine, backend="neuron", dynamic=False, fullgraph=True) if compile_affine else gn_affine

    def preprocess(self, x_u8):
        """(T, H, W, 3) uint8 -> [3, T+2, H+2, W+2] fp16: normalise, reflect-pad H/W, 2 zero frames in front."""
        x = x_u8.numpy() if isinstance(x_u8, torch.Tensor) else x_u8
        T, H, W, _ = x.shape
        out = np.zeros((3, T + 2, H + 2, W + 2), dtype=self.lut.dtype)
        for c in range(3):
            o = out[c, 2:]
            o[:, 1:H + 1, 1:W + 1] = self.lut[c][x[..., c]]
            o[:, 0, 1:W + 1] = o[:, 2, 1:W + 1]
            o[:, H + 1, 1:W + 1] = o[:, H - 1, 1:W + 1]
            o[:, :, 0] = o[:, :, 2]
            o[:, :, W + 1] = o[:, :, W - 1]
        return torch.from_numpy(out)

    def aff(self, st, gk, bk, C, H, W):
        return self._aff(st, self.p[gk], self.p[bk], 1.0 / (C // 32 * H * W))

    def encode_one(self, xp):
        """xp: preprocessed tile-chunk on device -> moments [48, T', h, w] on device."""
        P = self.p
        T, H, W = xp.shape[1] - 2, xp.shape[2] - 2, xp.shape[3] - 2
        m16, a16 = ACT_MODE != "fp32", ACT_MODE == "all16"
        h, st = (op_conv_in_h if a16 else op_conv_in)(xp, P["in.w"], P["in.b"])
        for i in range(len(CH_MULT)):
            res_k = i >= RESIDENT_FROM_LEVEL
            for j in range(NUM_RES_BLOCKS):
                pre = f"down.{i}.block.{j}."
                ci = self.cin[i] if j == 0 else self.mid[i]
                co = self.mid[i]
                sc, sh = self.aff(st, pre + "norm1.g", pre + "norm1.b", ci, H, W)
                a, st_a = (op_res_act if res_k else op_stream_act_h if m16 else op_stream_act)(h, P[pre + "c1.w"], P[pre + "c1.b"], sc, sh)
                sc, sh = self.aff(st_a, pre + "norm2.g", pre + "norm2.b", co, H, W)
                if ci != co:
                    h, st = (op_res_act_nin if res_k else op_stream_act_nin_h if a16 else op_stream_act_nin)(a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, h, P[pre + "nin.w"])
                else:
                    h, st = (op_res_act_res if res_k else op_stream_act_res_h if a16 else op_stream_act_res)(a, P[pre + "c2.w"], P[pre + "c2.b"], sc, sh, h)
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1:
                if a16 and i + 1 < RESIDENT_FROM_LEVEL:
                    op = op_down_s2t2_h if TIME_DOWN[i] == 2 else op_down_s2t1_h
                else:
                    op = op_down_s2t2 if TIME_DOWN[i] == 2 else op_down_s2t1
                h, st = op(h, P[f"down.{i}.ds.w"], P[f"down.{i}.ds.b"])
                H, W = H // 2, W // 2
        sc, sh = self.aff(st, "out.g", "out.b", self.mid[-1], H, W)
        return op_res_out(h, P["out.w"], P["out.bias"], sc, sh)

    @torch.no_grad()
    def encode_pre(self, xps):
        """xps: list of preprocess() outputs (host fp16) -> moments CPU (B, 48, T', h, w)."""
        import time as _t
        tp = self.__dict__.setdefault("tprof", [0.0, 0.0, 0.0])      # h2d, launch, wait+d2h seconds (cumulative)
        outs = []
        for xp in xps:
            t0 = _t.time(); xd = xp.to(self.dev); t1 = _t.time(); outs.append(self.encode_one(xd)); t2 = _t.time()
            tp[0] += t1 - t0; tp[1] += t2 - t1
        t0 = _t.time(); res = torch.stack([o.cpu() for o in outs]); tp[2] += _t.time() - t0
        return res

    def encode(self, x_u8):
        return self.encode_pre([self.preprocess(x_u8[b]) for b in range(x_u8.shape[0])])


WEIGHTS = os.environ.get("H3_WEIGHTS", os.path.expanduser("~/h3_vae/model.safetensors"))


class NkiBackend(NkiEncoder):
    """bench.py interface: warmup(shapes, batch) compiles/loads every (T, th, tw) kernel chain, encode(x_u8)."""

    def __init__(self, weights_path=WEIGHTS):
        os.environ.setdefault("TORCH_NEURONX_NEFF_CACHE_DIR", os.path.expanduser("~/neff_cache_tf32"))
        super().__init__(weights_path, whole_graph=os.environ.get("H3_WHOLE_GRAPH", "1") == "1")

    def warmup(self, shapes, batch=1):
        for (t, th, tw) in shapes:
            x = torch.zeros(1, t, th, tw, 3, dtype=torch.uint8)
            for _ in range(2):
                self.encode(x)
