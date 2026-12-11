"""Fused NKI kernels for the H3 VAE encoder (Trainium2).

All activations live in HBM as fp32 [C, T, H, W] (channel on the partition axis).  Every conv kernel
reads its input ~once and writes its output once; everything between two convolutions of the
reference network is fused into the conv itself:

    y = conv3x3x3( pad( act(x) ) ) + bias [+ res | + res_w^T res]      act(x) = silu(x*scale + shift)

  * GN affine + SiLU: one Scalar-Engine `activation` while the freshly loaded slab is moved into the
    conv window (scale/shift are per-(channel, frame) vectors computed from the producer's statistics)
  * reflect padding (H, W): small SBUF-internal copies; causal zero padding (T): taps are skipped
  * 27 taps: nc_matmul moving operands are direct slices of the SBUF window (no im2col copies)
  * bias on PSUM eviction, residual add (optionally through a 1x1 "nin" conv as a 28th tap)
  * per-(channel, frame) sum / sum-of-squares of the output for the next GroupNorm

Matmul operands are fp16 (10-bit mantissa == TF32 mantissa) with fp32 accumulation in PSUM.
Weights arrive already cast to fp16:  w [C_in, 27, C_out], tap = kt*9 + kh*3 + kw.

Statistics output: [C_out, NB, T_out, 2] (sum, sumsq) partial sums per row block / unit; the consumer
sums over NB.  With LNC=2 the two physical cores own alternating row blocks (or (co, t) units).
"""
import os

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
NSLOT = 4          # time ring: frames f-2, f-1, f are in use while frame f+1 is being loaded
PSUM_F = 512
# matmul operand dtype.  "fp16": fp16 operands.  "tf32": fp32 buffers whose matmuls are re-tagged as FP32r (true
# TF32) in the generated BIR by tf32_patch.py; FP32r operands must be written by a compute engine (not DMA).
_DBG = os.environ.get("H3_DBG", "")
_PHASED = os.environ.get("H3_PHASED", "1") == "1"
TF32 = os.environ.get("H3_MM", "fp16") == "tf32"
MM = nl.float32 if TF32 else nl.float16


def _ntiles(c):
    return (c + P - 1) // P


def _tsz(c, i):
    return min(P, c - i * P)


def _load_weights(w, n_ci, C_in, co0, pco, ntap):
    """w[C_in, ntap, C_out] (fp16, HBM) -> list over ci of SBUF [pci, ntap, pco]."""
    out = []
    for ci in range(n_ci):
        pci = _tsz(C_in, ci)
        wt = nl.ndarray((pci, ntap, pco), dtype=MM, buffer=nl.sbuf)
        if TF32:
            wr = nl.ndarray((pci, ntap, pco), dtype=MM, buffer=nl.sbuf)
            nisa.dma_copy(dst=wr, src=w[ci * P:ci * P + pci, 0:ntap, co0:co0 + pco])
            nisa.activation(dst=wt, op=nl.copy, data=wr)
        else:
            nisa.dma_copy(dst=wt, src=w[ci * P:ci * P + pci, 0:ntap, co0:co0 + pco])
        out.append(wt)
    return out


def _zero(view):
    """Zero a slice of a matmul operand buffer.  (An FP32r operand may not be written by Memset/DMA directly.)"""
    z = nl.ndarray(view.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=z, value=0.0)
    nisa.tensor_copy(dst=view, src=z)


def _load_vec(v, n, C, width):
    """v[C, width] (fp32, HBM) -> list of SBUF [p, width]."""
    out = []
    for i in range(n):
        p = _tsz(C, i)
        t = nl.ndarray((p, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=v[i * P:i * P + p, 0:width])
        out.append(t)
    return out


def _stats(st, col, out_view, junk_view):
    """Per-partition sum and sum of squares of out_view -> st[:, col], st[:, col+1]."""
    p = out_view.shape[0]
    nisa.tensor_reduce(dst=st[0:p, col:col + 1], op=nl.add, data=out_view, axis=(1, 2))
    nisa.activation(dst=junk_view, op=nl.square, data=out_view, reduce_op=nl.add,
                    reduce_res=st[0:p, col + 1:col + 2], reduce_cmd=nisa.reduce_cmd.reset_reduce)


# ----------------------------------------------------------------------------------------------
# Streaming kernel: big feature maps (levels 0-2) and the stride-2 downsample convs.
# ----------------------------------------------------------------------------------------------
def _stream_conv(x, w, bias, scale, shift, res, res_w, ts, ss, R, out_dt=nl.float32):
    """
    x [C_in, T, H, W] fp32;  w [C_in, 27, C_out] fp16;  bias [C_out, 1] fp32
    scale/shift [C_in, T] or None (no pre-activation);  res [C_res, T_out, H_out, W_out] or None
    res_w [C_res, 1, C_out] fp16 or None (plain residual add when None)
    ts/ss: temporal / spatial stride (1 or 2).  ss=1: reflect pad (1,1);  ss=2: reflect pad (0,1).
    R: output rows per block.
    """
    C_in, T, H, W = x.shape
    C_out = w.shape[2]
    n_ci, n_co = _ntiles(C_in), _ntiles(C_out)
    preact = scale is not None
    T_out = (T - 1) // ts + 1                     # causal pad 2 in front: (T + 2 - 3)//ts + 1
    H_out, W_out = H // ss, W // ss
    Ww = W + 2 if ss == 1 else W + 1              # padded window width
    # FP32r (TF32) matmuls need an even innermost moving size: odd widths compute one extra (discarded) column
    xc = W_out % 2 if TF32 else 0
    We = W_out + xc
    xw = xc * ss                                   # extra zero columns at the right of the window
    rows_per_tile = max(1, PSUM_F // We)
    n_prg = nl.num_programs()
    prg = nl.program_id(0) if n_prg > 1 else 0
    n_blk = (H_out + R - 1) // R
    Rin = R * ss + 2 if ss == 1 else R * ss + 1   # window rows

    y = nl.ndarray((C_out, T_out, H_out, W_out), dtype=out_dt, buffer=nl.shared_hbm)
    plain_add = res is not None and res_w is None
    ev_dt = nl.float32 if plain_add else out_dt   # PSUM eviction dtype (residual add is done in fp32)
    stats = nl.ndarray((C_out, n_blk, T_out, 2), dtype=nl.float32, buffer=nl.shared_hbm)

    w_sb = [_load_weights(w, n_ci, C_in, co * P, _tsz(C_out, co), 27) for co in range(n_co)]   # [co][ci]
    b_sb = _load_vec(bias, n_co, C_out, 1)
    sc_sb = _load_vec(scale, n_ci, C_in, T) if preact else None
    sh_sb = _load_vec(shift, n_ci, C_in, T) if preact else None
    n_cr = 0
    rw_sb = None
    if res is not None and res_w is not None:
        C_res = res.shape[0]
        n_cr = _ntiles(C_res)
        rw_sb = [_load_weights(res_w, n_cr, C_res, co * P, _tsz(C_out, co), 1) for co in range(n_co)]

    for blk in range(n_blk):
        if blk % n_prg != prg:
            continue
        o0 = blk * R                               # first output row
        Rb = min(R, H_out - o0)
        # input rows needed (unpadded coords): ss=1: o0-1 .. o0+Rb ;  ss=2: 2*o0 .. 2*(o0+Rb)
        want_lo = o0 - 1 if ss == 1 else 2 * o0
        want_hi = o0 + Rb + 1 if ss == 1 else 2 * (o0 + Rb) + 1     # exclusive
        lo, hi = max(want_lo, 0), min(want_hi, H)
        n_in = hi - lo
        off = lo - want_lo                         # window row of first loaded row
        n_win = want_hi - want_lo                  # window rows used
        cl = 1 if ss == 1 else 0                   # window col of input col 0
        # TF32 + stride 2: FP32r matmuls only run at full rate with unit-step moving operands, so the window is
        # kept as 4 de-interleaved phase planes  ph[pr][pc][i, j] = padded[2i + pr, 2j + pc]  (taps become
        # contiguous slices) instead of one full-resolution window read with step 2.
        phased = TF32 and ss == 2 and _PHASED
        win, ph = None, None
        if phased:
            ph = [[[nl.ndarray((_tsz(C_in, ci), NSLOT, R + 1, We + 2), dtype=MM, buffer=nl.sbuf) for _ in range(2)]
                   for _ in range(2)] for ci in range(n_ci)]
            if xc:
                for ci in range(n_ci):
                    for pr in range(2):
                        for pc in range(2):
                            _zero(ph[ci][pr][pc][0:_tsz(C_in, ci), 0:NSLOT, 0:R + 1, W_out + 1 - pc:We + 1])
        else:
            win = [nl.ndarray((_tsz(C_in, ci), NSLOT, Rin, Ww + xw), dtype=MM, buffer=nl.sbuf) for ci in range(n_ci)]
            if xw:
                for ci in range(n_ci):
                    _zero(win[ci][0:_tsz(C_in, ci), 0:NSLOT, 0:Rin, Ww:Ww + xw])
        st = [nl.ndarray((_tsz(C_out, co), T_out * 2), dtype=nl.float32, buffer=nl.sbuf) for co in range(n_co)]
        for f in range(T):
            slot = f % NSLOT
            # ---- load input frame f (rows of this block), pre-activate into the window, pad ----
            for ci in range(n_ci):
                pci = _tsz(C_in, ci)
                raw = nl.ndarray((pci, Rin, W), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=raw[0:pci, 0:n_in, 0:W], src=x[ci * P:ci * P + pci, f, lo:hi, 0:W])
                if phased:                         # (no pre-activation on the stride-2 path)
                    for pr in range(2):
                        ni = (n_in - pr + 1) // 2
                        for pc in range(2):
                            nisa.activation(dst=ph[ci][pr][pc][0:pci, slot, 0:ni, 0:W_out], op=nl.copy,
                                            data=raw[0:pci, pr:n_in:2, pc:W:2])
                    if want_hi > H:                # reflect bottom: padded row 2*Rb := row 2*Rb - 2
                        for pc in range(2):
                            nisa.tensor_copy(dst=ph[ci][0][pc][0:pci, slot, Rb:Rb + 1, 0:W_out],
                                             src=ph[ci][0][pc][0:pci, slot, Rb - 1:Rb, 0:W_out])
                    for pr in range(2):            # reflect right: padded col W := col W - 2
                        nisa.tensor_copy(dst=ph[ci][pr][0][0:pci, slot, 0:Rb + 1 - pr, W_out:W_out + 1],
                                         src=ph[ci][pr][0][0:pci, slot, 0:Rb + 1 - pr, W_out - 1:W_out])
                    continue
                wv = win[ci]
                dst = wv[0:pci, slot, off:off + n_in, cl:cl + W]
                if preact:
                    nisa.activation(dst=dst, op=nl.silu, data=raw[0:pci, 0:n_in, 0:W],
                                    scale=sc_sb[ci][0:pci, f:f + 1], bias=sh_sb[ci][0:pci, f:f + 1])
                else:
                    nisa.activation(dst=dst, op=nl.copy, data=raw[0:pci, 0:n_in, 0:W])
                if off > 0:                        # reflect top: row -1 := row 1
                    nisa.tensor_copy(dst=wv[0:pci, slot, 0:1, cl:cl + W], src=wv[0:pci, slot, 2:3, cl:cl + W])
                if want_hi > H:                    # reflect bottom: row H := row H-2
                    nisa.tensor_copy(dst=wv[0:pci, slot, n_win - 1:n_win, cl:cl + W],
                                     src=wv[0:pci, slot, n_win - 3:n_win - 2, cl:cl + W])
                if ss == 1:                        # reflect left: col -1 := col 1
                    nisa.tensor_copy(dst=wv[0:pci, slot, 0:n_win, 0:1], src=wv[0:pci, slot, 0:n_win, 2:3])
                nisa.tensor_copy(dst=wv[0:pci, slot, 0:n_win, Ww - 1:Ww],          # right: col W := col W-2
                                 src=wv[0:pci, slot, 0:n_win, Ww - 3:Ww - 2])
            if f % ts != 0:
                continue
            to = f // ts
            # ---- residual input for this (block, frame) ----
            res_sb = []
            if res is not None:
                if res_w is None:
                    for co in range(n_co):
                        pco = _tsz(C_out, co)
                        rt = nl.ndarray((pco, R, W_out), dtype=res.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=rt[0:pco, 0:Rb, 0:W_out], src=res[co * P:co * P + pco, to, o0:o0 + Rb, 0:W_out])
                        res_sb.append(rt)
                else:
                    for cr in range(n_cr):
                        pcr = _tsz(res.shape[0], cr)
                        rraw = nl.ndarray((pcr, R, W_out), dtype=res.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=rraw[0:pcr, 0:Rb, 0:W_out], src=res[cr * P:cr * P + pcr, to, o0:o0 + Rb, 0:W_out])
                        rt = nl.ndarray((pcr, R, We), dtype=MM, buffer=nl.sbuf)
                        if xc:
                            _zero(rt[0:pcr, 0:R, W_out:We])
                        nisa.activation(dst=rt[0:pcr, 0:Rb, 0:W_out], op=nl.copy, data=rraw[0:pcr, 0:Rb, 0:W_out])
                        res_sb.append(rt)
            # ---- conv for output frame `to`, output rows o0 .. o0+Rb ----
            for co in range(n_co):
                pco = _tsz(C_out, co)
                out_sb = nl.ndarray((pco, R, W_out), dtype=ev_dt, buffer=nl.sbuf)
                for r in range(0, Rb, rows_per_tile):
                    nr = min(rows_per_tile, Rb - r)
                    ps = nl.ndarray((pco, nr, We), dtype=nl.float32, buffer=nl.psum)
                    first = True
                    for kt in range(3):
                        fi = f - 2 + kt
                        if fi < 0:
                            continue               # causal zero padding
                        fs = fi % NSLOT
                        for ci in range(n_ci):
                            pci = _tsz(C_in, ci)
                            for kh in range(3):
                                for kw in range(3):
                                    r0 = r * ss + kh
                                    if _DBG == "onetap" and not (kt == 2 and kh == 0 and kw == 0):
                                        continue
                                    if phased:
                                        mv = ph[ci][kh % 2][kw % 2][0:pci, fs, r + kh // 2:r + kh // 2 + nr, kw // 2:kw // 2 + We]
                                    elif ss == 1:
                                        mv = win[ci][0:pci, fs, r0:r0 + nr, kw:kw + We]
                                    else:
                                        mv = win[ci][0:pci, fs, r0:r0 + 2 * nr - 1:2, kw:kw + 2 * We - 1:2]
                                    nisa.nc_matmul(dst=ps, stationary=w_sb[co][ci][0:pci, kt * 9 + kh * 3 + kw, 0:pco],
                                                   moving=mv, accumulate=(not first))
                                    first = False
                    if rw_sb is not None:          # 1x1 "nin" shortcut as an extra tap on the raw residual input
                        for cr in range(n_cr):
                            pcr = _tsz(res.shape[0], cr)
                            nisa.nc_matmul(dst=ps, stationary=rw_sb[co][cr][0:pcr, 0, 0:pco],
                                           moving=res_sb[cr][0:pcr, r:r + nr, 0:We], accumulate=True)
                    nisa.activation(dst=out_sb[0:pco, r:r + nr, 0:W_out], op=nl.copy, data=ps[0:pco, 0:nr, 0:W_out], bias=b_sb[co])
                ov = out_sb[0:pco, 0:Rb, 0:W_out]
                if plain_add:
                    o2 = nl.ndarray((pco, R, W_out), dtype=out_dt, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=o2[0:pco, 0:Rb, 0:W_out], data1=ov, data2=res_sb[co][0:pco, 0:Rb, 0:W_out], op=nl.add)
                    ov = o2[0:pco, 0:Rb, 0:W_out]
                junk = nl.ndarray((pco, R, W_out), dtype=nl.float32, buffer=nl.sbuf)
                _stats(st[co], to * 2, ov, junk[0:pco, 0:Rb, 0:W_out])
                nisa.dma_copy(dst=y[co * P:co * P + pco, to, o0:o0 + Rb, 0:W_out], src=ov)
        for co in range(n_co):
            pco = _tsz(C_out, co)
            nisa.dma_copy(dst=stats[co * P:co * P + pco, blk, 0:T_out, 0:2], src=st[co][0:pco, 0:T_out * 2])
    return y, stats


# ----------------------------------------------------------------------------------------------
# Resident kernel: small feature maps (levels 3-5, conv_out). The whole padded input stays in SBUF
# and the C_out groups are looped outermost (weights for one group at a time).
# ----------------------------------------------------------------------------------------------
def _resident_conv(x, w, bias, scale, shift, res, res_w, want_stats):
    C_in, T, H, W = x.shape
    C_out = w.shape[2]
    n_ci, n_co = _ntiles(C_in), _ntiles(C_out)
    preact = scale is not None
    xc = W % 2 if TF32 else 0                      # FP32r matmuls need an even innermost moving size
    We = W + xc
    rows_per_tile = max(1, min(H, PSUM_F // We))
    n_prg = nl.num_programs()
    prg = nl.program_id(0) if n_prg > 1 else 0
    NB = n_co * T                                  # one statistics slot per (co, t) unit

    y = nl.ndarray((C_out, T, H, W), dtype=nl.float32, buffer=nl.shared_hbm)
    stats = nl.ndarray((C_out, 1, T, 2), dtype=nl.float32, buffer=nl.shared_hbm) if want_stats else None

    b_sb = _load_vec(bias, n_co, C_out, 1)
    sc_sb = _load_vec(scale, n_ci, C_in, T) if preact else None
    sh_sb = _load_vec(shift, n_ci, C_in, T) if preact else None

    # ---- whole input: load, pre-activate, pad ----
    win = []
    for ci in range(n_ci):
        pci = _tsz(C_in, ci)
        wv = nl.ndarray((pci, T, H + 2, W + 2 + xc), dtype=MM, buffer=nl.sbuf)
        if xc:
            _zero(wv[0:pci, 0:T, 0:H + 2, W + 2:W + 3])
        for f in range(T):
            raw = nl.ndarray((pci, H, W), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=raw, src=x[ci * P:ci * P + pci, f, 0:H, 0:W])
            dst = wv[0:pci, f, 1:H + 1, 1:W + 1]
            if preact:
                nisa.activation(dst=dst, op=nl.silu, data=raw, scale=sc_sb[ci][0:pci, f:f + 1], bias=sh_sb[ci][0:pci, f:f + 1])
            else:
                nisa.activation(dst=dst, op=nl.copy, data=raw)
            nisa.tensor_copy(dst=wv[0:pci, f, 0:1, 1:W + 1], src=wv[0:pci, f, 2:3, 1:W + 1])
            nisa.tensor_copy(dst=wv[0:pci, f, H + 1:H + 2, 1:W + 1], src=wv[0:pci, f, H - 1:H, 1:W + 1])
            nisa.tensor_copy(dst=wv[0:pci, f, 0:H + 2, 0:1], src=wv[0:pci, f, 0:H + 2, 2:3])
            nisa.tensor_copy(dst=wv[0:pci, f, 0:H + 2, W + 1:W + 2], src=wv[0:pci, f, 0:H + 2, W - 1:W])
        win.append(wv)
    rwin = []
    if res is not None and res_w is not None:
        C_res = res.shape[0]
        for cr in range(_ntiles(C_res)):
            pcr = _tsz(C_res, cr)
            rv = nl.ndarray((pcr, T, H, We), dtype=MM, buffer=nl.sbuf)
            if xc:
                _zero(rv[0:pcr, 0:T, 0:H, W:We])
            for f in range(T):
                rraw = nl.ndarray((pcr, H, W), dtype=res.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=rraw, src=res[cr * P:cr * P + pcr, f, 0:H, 0:W])
                nisa.activation(dst=rv[0:pcr, f, 0:H, 0:W], op=nl.copy, data=rraw)
            rwin.append(rv)

    for co in range(n_co):
        pco = _tsz(C_out, co)
        mine = [t for t in range(T) if (co + t) % n_prg == prg]
        if len(mine) == 0:
            continue
        w_sb = _load_weights(w, n_ci, C_in, co * P, pco, 27)
        rw_sb = _load_weights(res_w, len(rwin), res.shape[0], co * P, pco, 1) if len(rwin) > 0 else None
        st = nl.ndarray((pco, 2), dtype=nl.float32, buffer=nl.sbuf)
        for t in mine:
            out_sb = nl.ndarray((pco, H, W), dtype=nl.float32, buffer=nl.sbuf)
            for r in range(0, H, rows_per_tile):
                nr = min(rows_per_tile, H - r)
                ps = nl.ndarray((pco, nr, We), dtype=nl.float32, buffer=nl.psum)
                first = True
                for kt in range(3):
                    fi = t - 2 + kt
                    if fi < 0:
                        continue
                    for ci in range(n_ci):
                        pci = _tsz(C_in, ci)
                        for kh in range(3):
                            for kw in range(3):
                                nisa.nc_matmul(dst=ps, stationary=w_sb[ci][0:pci, kt * 9 + kh * 3 + kw, 0:pco],
                                               moving=win[ci][0:pci, fi, r + kh:r + kh + nr, kw:kw + We],
                                               accumulate=(not first))
                                first = False
                if rw_sb is not None:
                    for cr in range(len(rwin)):
                        pcr = rwin[cr].shape[0]
                        nisa.nc_matmul(dst=ps, stationary=rw_sb[cr][0:pcr, 0, 0:pco],
                                       moving=rwin[cr][0:pcr, t, r:r + nr, 0:We], accumulate=True)
                nisa.activation(dst=out_sb[0:pco, r:r + nr, 0:W], op=nl.copy, data=ps[0:pco, 0:nr, 0:W], bias=b_sb[co])
            if res is not None and res_w is None:
                rt = nl.ndarray((pco, H, W), dtype=res.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=rt, src=res[co * P:co * P + pco, t, 0:H, 0:W])
                nisa.tensor_tensor(dst=out_sb, data1=out_sb, data2=rt, op=nl.add)
            if want_stats:
                junk = nl.ndarray((pco, H, W), dtype=nl.float32, buffer=nl.sbuf)
                _stats(st, 0, out_sb, junk)
                nisa.dma_copy(dst=stats[co * P:co * P + pco, 0, t, 0:2], src=st)
            nisa.dma_copy(dst=y[co * P:co * P + pco, t, 0:H, 0:W], src=out_sb)
    if want_stats:
        return y, stats
    return y


# ----------------------------------------------------------------------------------------------
# conv_in: C_in = 3.  The 27 taps go into the contraction dim (K = 81) -> ONE matmul per PSUM tile.
# ----------------------------------------------------------------------------------------------
def _conv_in(xp, w, bias, R, out_dt=nl.float32):
    """xp [3, T+2, H+2, W+2] fp16, already normalised and padded (reflect H/W, 2 zero frames in front);
    w [81, C_out] fp16 with row = tap*3 + c;  bias [C_out, 1]."""
    T, H, W = xp.shape[1] - 2, xp.shape[2] - 2, xp.shape[3] - 2
    C_out = w.shape[1]
    rows_per_tile = max(1, PSUM_F // W)
    n_prg = nl.num_programs()
    prg = nl.program_id(0) if n_prg > 1 else 0
    n_blk = (H + R - 1) // R
    y = nl.ndarray((C_out, T, H, W), dtype=out_dt, buffer=nl.shared_hbm)
    stats = nl.ndarray((C_out, n_blk, T, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    w_sb = nl.ndarray((81, C_out), dtype=MM, buffer=nl.sbuf)
    if TF32:
        w_raw = nl.ndarray((81, C_out), dtype=MM, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_raw, src=w[0:81, 0:C_out])
        nisa.activation(dst=w_sb, op=nl.copy, data=w_raw)
    else:
        nisa.dma_copy(dst=w_sb, src=w[0:81, 0:C_out])
    b_sb = nl.ndarray((C_out, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=bias[0:C_out, 0:1])
    for blk in range(n_blk):
        if blk % n_prg != prg:
            continue
        h0 = blk * R
        Rb = min(R, H - h0)
        st = nl.ndarray((C_out, T * 2), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(T):
            col = nl.ndarray((81, R, W), dtype=MM, buffer=nl.sbuf)
            col_dma = nl.ndarray((81, R, W), dtype=MM, buffer=nl.sbuf) if TF32 else col
            for kt in range(3):
                for kh in range(3):
                    for kw in range(3):
                        tap = kt * 9 + kh * 3 + kw
                        nisa.dma_copy(dst=col_dma[tap * 3:tap * 3 + 3, 0:Rb, 0:W],
                                      src=xp[0:3, t + kt, h0 + kh:h0 + kh + Rb, kw:kw + W])
            if TF32:
                nisa.activation(dst=col[0:81, 0:Rb, 0:W], op=nl.copy, data=col_dma[0:81, 0:Rb, 0:W])
            out_sb = nl.ndarray((C_out, R, W), dtype=out_dt, buffer=nl.sbuf)
            for r in range(0, Rb, rows_per_tile):
                nr = min(rows_per_tile, Rb - r)
                ps = nl.ndarray((C_out, nr, W), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=w_sb, moving=col[0:81, r:r + nr, 0:W], accumulate=False)
                nisa.activation(dst=out_sb[0:C_out, r:r + nr, 0:W], op=nl.copy, data=ps, bias=b_sb)
            ov = out_sb[0:C_out, 0:Rb, 0:W]
            junk = nl.ndarray((C_out, R, W), dtype=nl.float32, buffer=nl.sbuf)
            _stats(st, t * 2, ov, junk[0:C_out, 0:Rb, 0:W])
            nisa.dma_copy(dst=y[0:C_out, t, h0:h0 + Rb, 0:W], src=ov)
        nisa.dma_copy(dst=stats[0:C_out, blk, 0:T, 0:2], src=st)
    return y, stats


# ---------------------------------- jit entry points ----------------------------------
R_DEFAULT = 16
R_DOWN = int(os.environ.get("H3_R_DOWN", "8")) if TF32 else R_DEFAULT


@nki.jit
def k_conv_in(xp, w, bias):
    return _conv_in(xp, w, bias, R_DEFAULT)


@nki.jit
def k_stream_act(x, w, bias, scale, shift):                       # resblock conv1
    return _stream_conv(x, w, bias, scale, shift, None, None, 1, 1, R_DEFAULT)


@nki.jit
def k_stream_act_res(x, w, bias, scale, shift, res):              # resblock conv2 + identity shortcut
    return _stream_conv(x, w, bias, scale, shift, res, None, 1, 1, R_DEFAULT)


@nki.jit
def k_stream_act_nin(x, w, bias, scale, shift, res, res_w):       # resblock conv2 + 1x1 shortcut
    return _stream_conv(x, w, bias, scale, shift, res, res_w, 1, 1, R_DEFAULT)


@nki.jit
def k_stream_plain(x, w, bias):                                   # no pre-activation (tests)
    return _stream_conv(x, w, bias, None, None, None, None, 1, 1, R_DEFAULT)


@nki.jit
def k_down_s2t1(x, w, bias):
    return _stream_conv(x, w, bias, None, None, None, None, 1, 2, R_DOWN)


@nki.jit
def k_down_s2t2(x, w, bias):
    return _stream_conv(x, w, bias, None, None, None, None, 2, 2, R_DOWN)


@nki.jit
def k_res_act(x, w, bias, scale, shift):
    return _resident_conv(x, w, bias, scale, shift, None, None, True)


@nki.jit
def k_res_act_res(x, w, bias, scale, shift, res):
    return _resident_conv(x, w, bias, scale, shift, res, None, True)


@nki.jit
def k_res_act_nin(x, w, bias, scale, shift, res, res_w):
    return _resident_conv(x, w, bias, scale, shift, res, res_w, True)


@nki.jit
def k_res_out(x, w, bias, scale, shift):                          # norm_out + SiLU + conv_out (+quant_conv folded)
    return _resident_conv(x, w, bias, scale, shift, None, None, False)


# ---- variants that store their output activation in HBM as fp16 (halves HBM traffic of that tensor) ----
H16 = nl.float16


@nki.jit
def k_conv_in_h(xp, w, bias):
    return _conv_in(xp, w, bias, R_DEFAULT, H16)


@nki.jit
def k_stream_act_h(x, w, bias, scale, shift):
    return _stream_conv(x, w, bias, scale, shift, None, None, 1, 1, R_DEFAULT, H16)


@nki.jit
def k_stream_act_res_h(x, w, bias, scale, shift, res):
    return _stream_conv(x, w, bias, scale, shift, res, None, 1, 1, R_DEFAULT, H16)


@nki.jit
def k_stream_act_nin_h(x, w, bias, scale, shift, res, res_w):
    return _stream_conv(x, w, bias, scale, shift, res, res_w, 1, 1, R_DEFAULT, H16)


@nki.jit
def k_down_s2t1_h(x, w, bias):
    return _stream_conv(x, w, bias, None, None, None, None, 1, 2, R_DOWN, H16)


@nki.jit
def k_down_s2t2_h(x, w, bias):
    return _stream_conv(x, w, bias, None, None, None, None, 2, 2, R_DOWN, H16)
