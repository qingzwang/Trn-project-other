"""Real-ESRGAN inference on AWS Neuron with the native PyTorch backend (torch-neuronx >= 2.13).

Pipeline
--------
1. The image is reflect-padded by ``pad`` px and cut into overlapping windows of
   ``tile x tile`` px with stride ``tile - 2*pad``. Every window has full context, so
   every window's output is cropped identically -> no seams, and the crop happens
   on-device.
2. Windows are batched (fixed ``batch``; the last batch is zero-filled) and sent as
   **uint8 NCHW**. The compiled graph does uint8->float, the network, the crop and
   clamp/round/->uint8. Host<->device traffic is therefore
   1 byte/px instead of 2-4 and only the useful center of each output tile comes back.
   The graph stays NCHW; HWC<->CHW transposes happen on the host (see TileGraph).
3. One replica per NeuronCore (``neuron:0..N-1``) in a single process, each driven by
   its own thread. All replicas share one NEFF (persistent NEFF cache), so the model is
   compiled once per (model, tile, pad, batch, dtype).
"""

from __future__ import annotations

import copy
import math
import os
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn

from .arch import RRDBNet, build_model


class TileGraph(nn.Module):
    """uint8 NCHW window batch -> cropped SR batch (uint8 or ``dtype``) NCHW. Everything here is compiled.

    Layout stays NCHW inside the graph: an in-graph NHWC<->NCHW permute makes neuronx-cc pick a
    poor layout for the whole network (measured 3.2x slower), so HWC<->CHW is done on the host.
    """

    def __init__(self, net: nn.Module, scale: int, crop: int, dtype: torch.dtype, u8_out: bool = True):
        super().__init__()
        self.net, self.scale, self.crop, self.dtype, self.u8_out = net, scale, crop, dtype, u8_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dtype) * (1.0 / 255.0)
        c = self.crop * self.scale
        if isinstance(self.net, RRDBNet):  # crops before the high-resolution tail (see RRDBNet.forward)
            y = self.net(x, out_crop=c)
        else:
            y = self.net(x)
            if c:
                y = y[:, :, c:-c, c:-c]
        if self.u8_out:
            y = (y.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return y


_DEVICE_CLASSES: dict[int, type] = {}


def _per_device_class(index: int) -> type:
    """TileGraph subclass whose ``forward`` has its own code object (one per core).

    Dynamo keeps its compiled-graph cache on the code object. With all replicas sharing
    TileGraph.forward, threads driving different cores look up and update one shared cache
    concurrently, which races: a valid entry is occasionally rejected ("runtime guards failed even
    though they passed during recompilation-reason analysis") and the graph is re-traced (~0.7-2 s,
    then a NEFF-cache hit) - seen as latency spikes during the first images after warmup.
    A private code object per core gives every core its own single-entry cache.
    """
    if index not in _DEVICE_CLASSES:
        f = TileGraph.forward
        code = f.__code__.replace(co_name=f"forward_neuron{index}")
        fn = types.FunctionType(code, f.__globals__, code.co_name, f.__defaults__, f.__closure__)
        fn.__qualname__ = f"TileGraph.forward_neuron{index}"
        _DEVICE_CLASSES[index] = type(f"TileGraph_neuron{index}", (TileGraph,), {"forward": fn})
    return _DEVICE_CLASSES[index]


def logical_nc_config() -> int:
    """LNC of this process (set NEURON_LOGICAL_NC_CONFIG before ``import torch`` to change it)."""
    try:
        from torch_neuronx.utils import get_logical_neuron_cores

        return int(get_logical_neuron_cores())
    except Exception:
        return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def tuned_defaults() -> tuple[int, str | None]:
    """(batch, neuronx-cc flags) measured best for RRDBNet on trn2 at each LNC setting.

    LNC=1: ``--model-type=unet-inference -O2`` at batch 1 (46 ms per 128x128 window per core).
    LNC=2: backend default flags (``--model-type=transformer -O1``) at batch 2 (26.7 ms per window);
    these flags are ~3x slower at batch 1, and unet-inference gets slower with batch > 1.
    """
    if logical_nc_config() == 1:
        return 1, "--model-type=unet-inference -O2"
    return 2, None


class NeuronUpscaler:
    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        weights: str | None = None,
        tile: int = 148,
        pad: int = 10,
        batch: int | None = None,
        dtype: torch.dtype = torch.float16,
        devices: list[int] | str | None = None,
        compiler_args: str | None = "auto",
        u8_out: bool = False,
        workers_per_core: int = 2,
        nki: bool | str = "auto",
    ):
        if tile - 2 * pad <= 0:
            raise ValueError("tile must be > 2*pad")
        if batch is None or compiler_args == "auto":
            b, cc = tuned_defaults()
            batch = b if batch is None else batch
            compiler_args = cc if compiler_args == "auto" else compiler_args
        net, preset = build_model(model_name, weights)
        self.model_name, self.scale = model_name, preset.scale
        if self.scale == 2 and tile % 2 or self.scale == 1 and tile % 4:
            raise ValueError("tile must be divisible by the pixel-unshuffle factor")
        self.tile, self.pad, self.stride, self.batch, self.dtype = tile, pad, tile - 2 * pad, batch, dtype
        # NKI RRDB + tail kernels (see nki_rrdb.py / nki_tail.py): bf16 / fp16, body window <= 160 px (SBUF-resident).
        body = tile // {4: 1, 2: 2, 1: 4}[self.scale]
        nki_ok = isinstance(net, RRDBNet) and dtype in (torch.bfloat16, torch.float16) and devices != "cpu" and body <= 160
        if nki == "auto":
            nki = nki_ok
        elif nki and not nki_ok:
            raise ValueError("nki=True needs an RRDBNet model, bf16/fp16, a Neuron device and tile/unshuffle <= 160")
        self.nki = bool(nki)
        if isinstance(net, RRDBNet):
            net.use_subpixel_upconv()  # compiler tail: 4 sub-pixel 2x2 convs instead of upsample + 3x3
        if self.nki:
            from .nki_rrdb import use_nki_rrdb
            from .nki_tail import use_nki_tail

            use_nki_rrdb(net, dtype)
            use_nki_tail(net, dtype)  # used when the tile crop leaves a trunk region that fits (nki_tail.fits)
        if devices == "cpu":  # eager CPU reference through the identical tiling path (tests)
            self.devices = [torch.device("cpu")]
            self._graphs = [TileGraph(net, self.scale, pad, dtype, u8_out).to(dtype=dtype)]
        else:
            if devices is None:
                devices = list(range(torch.neuron.device_count()))
            self.devices = [torch.device("neuron", i) for i in devices]
            opts = {"compiler_args": compiler_args} if compiler_args else None
            self._graphs = []
            for d in self.devices:
                g = copy.deepcopy(TileGraph(net, self.scale, pad, dtype, u8_out)).to(d, dtype)
                g.__class__ = _per_device_class(d.index)
                self._graphs.append(torch.compile(g, backend="neuron", dynamic=False, fullgraph=True, options=opts))
        # >1 worker per core lets one batch's H2D/D2H and host copies overlap another's compute.
        self._workers = [i for _ in range(workers_per_core) for i in range(len(self.devices))]
        self._pool = ThreadPoolExecutor(len(self._workers), initializer=self._raise_recompile_limit)
        self._raise_recompile_limit()
        self._warm = False

    def _raise_recompile_limit(self) -> None:
        # Safety margin: each core has its own forward code object (see _per_device_class), but the NKI
        # op wrapper and any shared helpers are traced per core too, and fullgraph=True turns hitting the
        # default limit of 8 into a hard error. Dynamo config is thread-local, so set it in every worker thread.
        cfg = torch._dynamo.config
        cfg.recompile_limit = max(cfg.recompile_limit, 4 * len(self.devices))
        cfg.accumulated_recompile_limit = max(cfg.accumulated_recompile_limit, 64 * len(self.devices))

    # ------------------------------------------------------------------ warmup
    def warmup(self) -> float:
        """Compile (or load from the NEFF cache) and run once on every core. Returns seconds."""
        t = time.perf_counter()
        x = np.zeros((self.batch, 3, self.tile, self.tile), np.uint8)
        # Serially, from this thread: core 0 compiles, the other cores load the cached NEFF. Concurrent
        # first calls from several threads race in dynamo's cache and cause spurious recompiles.
        for i in range(len(self.devices)):
            self._run(i, x)
        self._warm = True
        return time.perf_counter() - t

    def _run(self, i: int, x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            xd = torch.from_numpy(x).to(self.devices[i])
            y = self._graphs[i](xd).cpu()
            if y.dtype != torch.uint8:  # float output: finish clamp/round on the host
                y = (y.float().clamp(0, 1) * 255.0).round_().to(torch.uint8)
            return y.numpy()

    # --------------------------------------------------------------- inference
    def upscale_rgb(self, img: np.ndarray) -> np.ndarray:
        """HxWx3 uint8 RGB -> (H*s)x(W*s)x3 uint8 RGB."""
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
        if not self._warm:
            self.warmup()
        h, w, _ = img.shape
        s, st, p, T = self.scale, self.stride, self.pad, self.tile
        ny, nx = math.ceil(h / st), math.ceil(w / st)
        # Reflect-pad: `p` context on each side, plus bottom/right fill up to a whole number of strides.
        chw = np.ascontiguousarray(img.transpose(2, 0, 1))
        padded = np.pad(chw, ((0, 0), (p, p + ny * st - h), (p, p + nx * st - w)), mode="reflect")
        coords = [(ty, tx) for ty in range(ny) for tx in range(nx)]
        out = np.empty((3, ny * st * s, nx * st * s), np.uint8)
        n_batches = math.ceil(len(coords) / self.batch)
        lock = threading.Lock()
        next_batch = iter(range(n_batches))

        def worker(i: int):
            buf = np.zeros((self.batch, 3, T, T), np.uint8)
            while True:
                with lock:
                    b = next(next_batch, None)
                if b is None:
                    return
                chunk = coords[b * self.batch:(b + 1) * self.batch]
                for k, (ty, tx) in enumerate(chunk):
                    buf[k] = padded[:, ty * st:ty * st + T, tx * st:tx * st + T]
                res = self._run(i, buf)
                for k, (ty, tx) in enumerate(chunk):
                    out[:, ty * st * s:(ty + 1) * st * s, tx * st * s:(tx + 1) * st * s] = res[k]

        for f in [self._pool.submit(worker, i) for i in self._workers]:
            f.result()
        return np.ascontiguousarray(out[:, : h * s, : w * s].transpose(1, 2, 0))

    def upscale_bgr(self, img: np.ndarray, outscale: float | None = None) -> np.ndarray:
        """cv2-style image (gray / BGR / BGRA, uint8 or uint16) -> upscaled image of the same kind.

        16-bit inputs are processed at 8-bit precision. Alpha is upscaled with bilinear resize.
        """
        import cv2

        is16 = img.dtype == np.uint16
        if is16:
            img = (img.astype(np.float32) / 257.0).round().astype(np.uint8)
        alpha = None
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            alpha, rgb = img[:, :, 3], cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        sr = self.upscale_rgb(np.ascontiguousarray(rgb))
        h, w = sr.shape[:2]
        if img.ndim == 2:
            out = cv2.cvtColor(sr, cv2.COLOR_RGB2GRAY)
        else:
            out = cv2.cvtColor(sr, cv2.COLOR_RGB2BGR)
            if alpha is not None:
                out = np.dstack([out, cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)])
        if outscale is not None and outscale != self.scale:
            H, W = img.shape[:2]
            out = cv2.resize(out, (int(W * outscale), int(H * outscale)), interpolation=cv2.INTER_LANCZOS4)
        if is16:
            out = out.astype(np.uint16) * 257
        return out
