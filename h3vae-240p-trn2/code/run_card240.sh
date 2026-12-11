#!/bin/bash
# single card (4 logical cores), 240p full set: pure device + end-to-end + serial per-clip latency.  usage: run_card240.sh <tiled|fullframe> <first core>
export PATH=/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin:/opt/aws/neuron/bin:$PATH
export H3_MM=tf32 TORCH_NEURONX_NEFF_CACHE_DIR=${TORCH_NEURONX_NEFF_CACHE_DIR:-$HOME/neff_cache_tf32}
cd "$(dirname "$0")"; L=${H3_LOG_DIR:-$HOME/logs}; X=""; [ "$1" = fullframe ] && X="--no-tiling"
python bench.py --backend nki --cores $2-$(($2+3)) --mode both --then-serial $X --data ${H3_DATA_240P:-$HOME/data_240p/vae/240p} --out $L/card240_$1.json > $L/card240_$1.log 2>&1
