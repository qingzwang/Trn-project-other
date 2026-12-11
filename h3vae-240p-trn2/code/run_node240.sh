#!/bin/bash
# Whole node (16 cards x 4 logical cores), 240p: one bench per card, EVERY card encodes the full 500-clip set (different shuffle per card),
# synchronised start; pure-device pass, then end-to-end pass.   usage: run_node240.sh <tiled|fullframe> [start_delay_s] [decoders per card]
export PATH=/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin:/opt/aws/neuron/bin:$PATH
export H3_MM=tf32 TORCH_NEURONX_NEFF_CACHE_DIR=${TORCH_NEURONX_NEFF_CACHE_DIR:-$HOME/neff_cache_tf32}
cd "$(dirname "$0")"; L=${H3_LOG_DIR:-$HOME/logs}/node240_$1; mkdir -p $L; X=""; [ "$1" = fullframe ] && X="--no-tiling"
T0=$(python3 -c "import time;print(time.time()+${2:-240})")
for c in $(seq 0 15); do
  OMP_NUM_THREADS=4 python bench.py --backend nki --cores $((4*c))-$((4*c+3)) --mode both $X --seed $c --decoders ${3:-8} --start-at $T0 \
    --data ${H3_DATA_240P:-$HOME/data_240p/vae/240p} --out $L/card$c.json > $L/card$c.log 2>&1 &
done
wait
python3 - $L <<'PY' | tee $L/NODE_SUMMARY.txt
import json, glob, sys
J = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/card*.json"))]
for i, name in ((0, "pure device encode (decode excluded)"), (1, "end-to-end (incl. CPU video decode)")):
    rs = [j["results"][i] for j in J]
    t0 = min(r["t_start"] for r in rs); t1 = max(r["t_end"] for r in rs); t0x = max(r["t_start"] for r in rs); t1n = min(r["t_end"] for r in rs)
    print(f"NODE {name}: cards={len(rs)} clips={sum(r['clips'] for r in rs)} video_s={sum(r['video_s'] for r in rs):.0f}")
    print(f"NODE   sum of per-card rates: {sum(r['video_s_per_s'] for r in rs):.1f} video-s/s/node | {sum(r['clips_per_s'] for r in rs):.2f} clips/s/node | per card mean {sum(r['video_s_per_s'] for r in rs)/len(rs):.2f} video-s/s, {sum(r['clips_per_s'] for r in rs)/len(rs):.3f} clips/s")
    print(f"NODE   all 16 cards running together from {t0x-t0:.1f}s to {t1n-t0:.1f}s of {t1-t0:.1f}s (overlap {(t1n-t0x)/(t1-t0)*100:.0f}%)")
    print("NODE   per-card video-s/s:", " ".join(f"{r['video_s_per_s']:.2f}" for r in rs))
print("NODE warm-up s per card:", " ".join(f"{j['warmup_s']:.0f}" for j in J))
print("NODE peak device memory GB per core:", " ".join(f"{p[2]:.2f}" for j in J for p in j["per_core"]))
PY
