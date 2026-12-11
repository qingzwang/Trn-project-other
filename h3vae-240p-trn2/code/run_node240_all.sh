#!/bin/bash
# Whole-node 240p runs: official tiling first, then full-frame; each with its own device-memory sampler.
cd "$(dirname "$0")"; L=${H3_LOG_DIR:-$HOME/logs}
for m in ${1:-tiled fullframe}; do
  python3 mem_sampler.py $L/mem_node240_$m.json > /dev/null 2>&1 & S=$!
  d=300; [ $m = fullframe ] && d=3300          # start delay must cover warm-up (NKI trace + NEFF load): ~1.5 min tiled, ~26 min (one card) to ~42 min (16 cards at once) full-frame
  ./run_node240.sh $m $d 8 > $L/node240_$m.out 2>&1
  kill $S; pkill -P $S 2>/dev/null
done
echo NODE_ALL_DONE >> $L/node240_fullframe.out
