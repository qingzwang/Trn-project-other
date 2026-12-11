#!/bin/bash
# Benchmark set behind the README tables (LNC=1 x 8 cores, fp16, tile 148 / pad 10, 1024^2 input unless noted).
# Short runs (5 iterations, ~seconds): these are pre-throttle numbers; see throughput.py for sustained load.
# Results -> logs/final.jsonl, per-run logs -> logs/final_*.log
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
cd /tmp   # neuronx-cc writes scratch files into the working directory
B=$ROOT/scripts/bench.py; L=$ROOT/logs; J=$L/final.jsonl; rm -f "$J"
for m in RealESRGAN_x4plus RealESRGAN_x2plus RealESRGAN_x4plus_anime_6B realesr-general-x4v3 realesr-animevideov3; do
  python "$B" --model $m --json "$J" > "$L/final_$m.log" 2>&1                       # nki=auto (on for RRDBNet)
done
for m in RealESRGAN_x4plus RealESRGAN_x2plus RealESRGAN_x4plus_anime_6B; do
  python "$B" --model $m --nki off --json "$J" > "$L/final_${m}_nonki.log" 2>&1     # compiler-only baseline
done
python "$B" --dtype bf16 --json "$J" > "$L/final_bf16.log" 2>&1
python "$B" --size 2048 --iters 3 --json "$J" > "$L/final_2k.log" 2>&1
grep -l Traceback "$L"/final_*.log
python3 - "$J" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print(f"{r['model']:28s} {r['dtype']} nki={r['nki']!s:5s} in={r['in_hw']} tile={r['tile']}/{r['pad']} windows={r['tiles']}: "
          f"{r['median_s']:.3f} s/img  {r['in_mpx_per_s']} in-MPx/s  warmup {r['warmup_s']} s")
PY
