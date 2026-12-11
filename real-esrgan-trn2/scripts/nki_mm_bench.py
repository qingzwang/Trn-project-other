"""Micro-benchmark TensorE nc_matmul throughput on trn2: dtypes (bf16/fp32/tf32) and row/column tiling.

Each kernel keeps operands in SBUF and issues R matmul groups accumulating into PSUM; per-group time is
(t(R2) - t(R1)) / (R2 - R1), which cancels launch and DMA overhead.
"""
import os
import sys
import time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
import nki
import nki.isa as nisa
import nki.language as nl
import torch
from torch_neuronx import nki_op

N = 512


@nki.jit
def kern(a_hbm, b_hbm, K, M, positions, tf32, reps, sep_banks):
    """positions: tuple of (row, col) tile starts, all issued per rep; K/M = stationary rows/cols.

    Everything that steers tracing is an explicit argument: the NKI trace cache keys on source +
    arguments only, so values captured from a closure would silently hit a stale cache entry.
    """
    if True:
        a = nl.ndarray((128, 128), dtype=a_hbm.dtype, buffer=nl.sbuf)
        b = nl.ndarray((128, N), dtype=b_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a, src=a_hbm)
        nisa.dma_copy(dst=b, src=b_hbm)
        if tf32 == 1:
            a_op, b_op = a.view(nl.tfloat32), b.view(nl.tfloat32)
        elif tf32 == 2:  # cast-copy into tfloat32 tiles
            a_op = nl.ndarray((128, 128), dtype=nl.tfloat32, buffer=nl.sbuf)
            b_op = nl.ndarray((128, N), dtype=nl.tfloat32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=a_op, src=a)
            nisa.tensor_copy(dst=b_op, src=b)
        elif tf32 == 3:  # DMA fp32 HBM straight into tfloat32 tiles
            a_op = nl.ndarray((128, 128), dtype=nl.tfloat32, buffer=nl.sbuf)
            b_op = nl.ndarray((128, N), dtype=nl.tfloat32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a_op, src=a_hbm)
            nisa.dma_copy(dst=b_op, src=b_hbm)
        elif tf32 == 4:  # only the moving tile as float32r
            a_op, b_op = a, b.view(nl.tfloat32)
        elif tf32 == 5:  # only the stationary tile as float32r
            a_op, b_op = a.view(nl.tfloat32), b
        else:
            a_op, b_op = a, b
        ps = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.psum)
        banks = [nl.ndarray((128, N), dtype=nl.float32, buffer=nl.psum) for _ in positions] if sep_banks else None
        for r in range(reps):
            for pi, (row, col) in enumerate(positions):
                kw = {}
                if (K, M) != (128, 128):
                    kw = dict(tile_position=(row, col), tile_size=(max(K, 32), max(M, 32)))
                dst_t = banks[pi] if sep_banks else ps
                nisa.nc_matmul(dst=dst_t[col:col + M, 0:N], stationary=a_op[row:row + K, 0:M],
                               moving=b_op[row:row + K, 0:N], accumulate=(r > 0), **kw)
        out_sb = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_sb, src=ps)
        if sep_banks:
            for bk in banks:
                tmp = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tmp, src=bk)
                nisa.tensor_tensor(dst=out_sb, data1=out_sb, data2=tmp, op=nl.add)
        out = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=out_sb)
        return out


_ops = {}


def run(name, K, M, positions, dtype, mm_dtype, reps, iters=20, sep_banks=False):
    key = (name, reps)
    if key not in _ops:
        pos = tuple(tuple(p) for p in positions)
        tf32 = mm_dtype or 0

        def f(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return kern(a, b, K, M, pos, tf32, reps, sep_banks)

        _ops[key] = nki_op(f"mmb::{name.replace('-', '_')}_{reps}", f, mutates_args={})
    op = _ops[key]
    a = torch.randn(128, 128, dtype=dtype).to("neuron")
    b = torch.randn(128, N, dtype=dtype).to("neuron")
    op(a, b)
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        y = op(a, b)
    torch.neuron.synchronize()
    return (time.perf_counter() - t) / iters, y


CASES = {
    "bf16_128x128": (128, 128, [(0, 0)], torch.bfloat16, None),
    "fp32_128x128": (128, 128, [(0, 0)], torch.float32, None),
    "tf32view_128x128": (128, 128, [(0, 0)], torch.float32, 1),
    "tf32copy_128x128": (128, 128, [(0, 0)], torch.float32, 2),
    "tf32dma_128x128": (128, 128, [(0, 0)], torch.float32, 3),
    "tf32mov_128x128": (128, 128, [(0, 0)], torch.float32, 4),
    "tf32stat_128x128": (128, 128, [(0, 0)], torch.float32, 5),
    "bf16_K128_M32_1": (128, 32, [(0, 0)], torch.bfloat16, None),
    "bf16_K128_M32_col4": (128, 32, [(0, 0), (0, 32), (0, 64), (0, 96)], torch.bfloat16, None),
    "bf16_K32_M32_diag4": (32, 32, [(0, 0), (32, 32), (64, 64), (96, 96)], torch.bfloat16, None),
    "bf16_K32_M32_all16": (32, 32, [(r, c) for r in (0, 32, 64, 96) for c in (0, 32, 64, 96)], torch.bfloat16, None),
    "bf16_K64_M32_x8": (64, 32, [(r, c) for r in (0, 64) for c in (0, 32, 64, 96)], torch.bfloat16, None),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    R1, R2 = 100, 4100
    for name in names:
        sep = name.endswith("_sep")
        K, M, pos, dt, mmdt = CASES[name.removesuffix("_sep")]
        try:
            t1, _ = run(name, K, M, pos, dt, mmdt, R1, sep_banks=sep)
            t2, _ = run(name, K, M, pos, dt, mmdt, R2, sep_banks=sep)
            per = (t2 - t1) / (R2 - R1)
            flops = 2 * K * M * N * len(pos)
            print(f"RESULT {name:22s}: {per * 1e9:8.1f} ns/group ({len(pos)} mm), "
                  f"{flops / per / 1e12:6.1f} TFLOPS, {per * 1e9 / len(pos):7.1f} ns/mm", flush=True)
        except Exception as e:  # keep going on unsupported configs
            print(f"RESULT {name:22s}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
