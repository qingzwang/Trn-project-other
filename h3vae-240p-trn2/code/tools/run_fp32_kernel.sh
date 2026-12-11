#!/bin/bash
# Run a command with the SAME NKI kernels but pure FP32 matmuls (the FP32r/TF32 re-tagging of tf32_patch.py switched off).
# TF32 and FP32 kernels must not share the NKI trace / intermediate caches or the NEFF cache (the cached BIR of the TF32 run is
# already re-tagged), so everything gets its own *_fp32 directory.
#   usage: tools/run_fp32_kernel.sh python tools/encode_dir.py <clip_dir> <out_dir> [--full-frame] [--core N]
export H3_MM=tf32 H3_TF32=0
export TORCH_NEURONX_NEFF_CACHE_DIR=${H3_FP32_NEFF_CACHE:-$HOME/neff_cache_fp32}
export NKI_TRACE_CACHE_URL=/var/tmp/nki-trace-cache-fp32 NKI_COMPILE_CACHE_URL=/var/tmp/nki-intermediate-cache-fp32
cd "$(dirname "$0")/.." && exec "$@"
