#!/bin/bash
# Run on the GPU box (tested: g6e.2xlarge, 1x L40S, DLAMI with /opt/pytorch = PyTorch 2.14.1+cu130).
# Put this directory there together with real_esrgan_neuron/arch.py, e.g.:
#   scp -r scripts/l40s real_esrgan_neuron/arch.py gpu:~/resr/     (or ssm_run.sh, see README)
# then:  cd ~/resr && bash run_l40s.sh            # ~75 min (1/2/4 models x 2 + 10 + 10 min)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/opt/pytorch/bin/python3}
[ -s RealESRGAN_x4plus.pth ] || curl -fsSL -o RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
echo "99ec365d4afad750833258a1a24f44ca  RealESRGAN_x4plus.pth" | md5sum -c -
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv
$PY gpu_probe.py eager eager_cl compile compile_ro 2>&1 | grep "ms/tile"   # compile modes, 1 tile
$PY gpu_batch.py 2>&1 | grep "L40S b="                                     # batch 1/2/4/8
$PY gpu_throughput.py --instances 1,2,4 2>&1 | tee run_full.log | grep -E "^N=|^\{"   # sustained, 10 min phases
