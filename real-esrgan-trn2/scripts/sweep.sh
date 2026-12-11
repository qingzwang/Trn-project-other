#!/bin/bash
# Usage: sweep.sh "name|core|probe args" ...   (runs all in parallel, prints summary)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
cd /tmp
L=$ROOT/logs
for spec in "$@"; do
  IFS='|' read -r name core args <<< "$spec"
  ( eval "NEURON_RT_VISIBLE_CORES=$core ${EXTRA_ENV:-} python $ROOT/scripts/probe.py $args" > $L/sw_$name.log 2>&1 ) &
done
wait
for spec in "$@"; do
  IFS='|' read -r name core args <<< "$spec"
  echo "$name: $(grep -h 'first call' $L/sw_$name.log | cut -d: -f2) | $(grep -h 'ms/call' $L/sw_$name.log | cut -d: -f2 | cut -d'|' -f1) $(grep -q Traceback $L/sw_$name.log && echo FAILED)"
done
