#!/bin/bash
# Usage: sweep_wrap.sh "name|core|args" ...
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
cd /tmp; L=$ROOT/logs
for spec in "$@"; do IFS='|' read -r name core args <<< "$spec"
  ( eval "NEURON_RT_VISIBLE_CORES=$core ${EXTRA_ENV:-} python $ROOT/scripts/probe_wrap.py $args" > $L/wrap_$name.log 2>&1 ) & done
wait
for spec in "$@"; do IFS='|' read -r name core args <<< "$spec"; echo "$name: $(grep -h RESULT $L/wrap_$name.log) $(grep -q Traceback $L/wrap_$name.log && echo FAILED)"; done
