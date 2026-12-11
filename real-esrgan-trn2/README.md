# Real-ESRGAN on AWS Trainium2（torch-neuronx 2.14 原生后端 + NKI）

在 trn2 上重新实现的 Real-ESRGAN 推理，基于新版 **torch-neuronx 原生后端**（`device="neuron"` +
`torch.compile(backend="neuron")`）。主干网络的 RRDB 块和 x4 高分辨率尾部都用自己写的 **NKI kernel** 实现，通过 `nki_op` 嵌进编译图，
**整个网络仍然只编译成一个 NEFF**。

旧实现（[qingzwang/neuronx-distributed-inference@real-esrgan](https://github.com/qingzwang/neuronx-distributed-inference/tree/real-esrgan/contrib/models/Real-ESRGAN)）
用的是 SDK 2.9 时代的 `torch_neuronx.trace`，本仓库只参考了它，没有复用代码。

## 结论速览

| | 结果 |
|---|---|
| 1024² → 4096²（x4plus，单卡 8 核，fp16，tile 148 / pad 10） | **0.325 s/张**（短测），持续满载 **2.66 张/s** |
| 持续 tile 吞吐（148² tile，10 分钟） | **166.1 tiles/s**（功耗限频后的稳态） |
| 对比 NVIDIA L40S（同参数、同样的尾部裁剪，10 分钟） | trn2 单卡 tile 吞吐 **1.5×**，图片吞吐 **1.6×**（对 L40S 最好的 4 模型配置），单张图延迟 0.42 s 对 0.67 s |
| NKI RRDB + 尾部 kernel | 单核 160² window 84 → **28.6 ms**（2.9×）；148² window 25.0 ms |
| 精度（对 CPU fp32） | **fp16 61.0 dB**、平均误差 0.05 灰度级（bf16 是 46.5 dB / 0.60） |

## 效果图

`scripts/make_gallery.py` 用 Neuron（fp16 + NKI，tile 148 / pad 10）放大官方仓库自带的示例图
（[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) `inputs/`，BSD-3）。每行：输入（最近邻放大）| 双三次插值 ×4 |
Real-ESRGAN ×4。截取区域按细节最丰富的位置自动选取（0030 手动选了脸部）。

![gallery](results/gallery.jpg)

- `results/sr/`：完整的超分输出（PNG，保留 alpha / 灰度 / 16-bit 格式；约 27 MB，没有放进 git，`python scripts/make_gallery.py` 约 1 分钟重新生成）
- `results/compare/`：整图对比（左：双三次 ×4，右：Real-ESRGAN ×4）
- `results/gallery.json`：每张图的尺寸、耗时、截取位置

| 输入 | 模型 | 输入 → 输出 | 耗时（8 核） |
|---|---|---|---:|
| 00003.png | x4plus | 256×512 → 1024×2048 | 0.051 s |
| 00017_gray.png（灰度） | x4plus | 351×500 → 1404×2000 | 0.076 s |
| ADE_val_00000114.jpg | x4plus | 256×256 → 1024×1024 | 0.038 s |
| OST_009.png | x4plus | 640×448 → 2560×1792 | 0.111 s |
| wolf_gray.jpg（灰度） | x4plus | 236×236 → 944×944 | 0.037 s |
| children-alpha.png（RGBA） | x4plus | 350×566 → 1400×2264 | 0.094 s |
| tree_alpha_16bit.png（RGBA 16-bit） | x4plus | 256×342 → 1024×1368 | 0.049 s |
| 0014.jpg / 0030.jpg | x4plus | 179² → 716² / 220² → 880² | 0.037 s / 0.036 s |
| 0014.jpg / 0030.jpg | anime_6B | 179² → 716² / 220² → 880² | 0.017 s / 0.017 s |

小图只有几个 tile，分给不同的核并行，所以耗时基本就是一个 tile 的延迟（单核约 25 ms）加上传输。

## 目录

```
real_esrgan_neuron/
  arch.py          RRDBNet / SRVGGNetCompact（不依赖 basicsr，6 个官方 preset，strict 加载 .pth）
  upscaler.py      NeuronUpscaler：切 tile → 编译后的 TileGraph → 8 核并行 → 拼接
  nki_rrdb.py      整个 RRDB（3 个 dense block + 残差）的 NKI kernel（bf16 / fp16），nki_op 接入 torch.compile
  nki_tail.py      x4 尾部（conv_up1 / conv_up2 / conv_hr / conv_last）的 NKI kernel，只算保留的像素
tests/
  test_cpu.py      架构、checkpoint 加载、切 tile 的精确性、灰度/BGRA/16-bit/任意尺寸（只用 CPU）
  test_neuron.py   Neuron 与 CPU fp32 走同一套切 tile 流程的精度对比；多核结果确定性
scripts/
  setup.sh         下载权重（校验 md5）和官方示例图
  bench.py         端到端 benchmark；也能直接放大一张图片（--input/--output）
  final_bench.sh   生成“端到端结果”表
  throughput.py    长时间满载吞吐（tiles/s、图片/s、延迟分位数）
  throttle_watch.py  满载时每 15 s 打印吞吐、芯片温度、功耗利用率、throttle 档位
  make_gallery.py  效果图
  probe.py         单核探针（编译 flag / batch / dtype / --nki），sweep.sh 并行跑多组
  probe_wrap.py    图内前后处理的单核探针，sweep_wrap.sh 并行跑多组
  test_nki_rrdb.py 单个 RRDB kernel 的精度（对 CPU fp32）和耗时
  test_nki_tail.py 尾部 kernel 的精度和耗时；probe_tail.py 图内对比各种尾部实现（单核）
  nki_mm_bench.py  TensorE matmul 微基准（bf16 / fp32 / 行列 tiling；tf32* case 记录 float32r 的失败）
  l40s/            NVIDIA L40S 对比：gpu_probe.py、gpu_batch.py、gpu_throughput.py、run_l40s.sh、ssm_run.sh
results/           效果图（见上）
logs/              所有实验的原始日志和 JSON 结果，索引见 logs/README.md
```

## 复现步骤

### 1. 环境

- 实例：**trn2.3xlarge**（1 个 Trainium2，8 个物理 NeuronCore），Neuron DLAMI（Ubuntu 24.04）
- 虚拟环境：DLAMI 自带的 `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`
  （torch 2.14.0、torch-neuronx 2.14.3.1.4、neuronx-cc 2.29.16866、NKI 0.8.0、Neuron runtime 2.36.8）
- 额外依赖：`opencv-python`、`numpy`、`pytest`（该 venv 里已经有）

```bash
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
git clone https://github.com/qingzwang/Trn-project-other.git && cd Trn-project-other/real-esrgan-trn2
bash scripts/setup.sh
#   -> 权重下载到 ~/models/real-esrgan/（MODEL_DIR 可改），md5 校验
#   -> 官方仓库 clone 到 /tmp/upstream/Real-ESRGAN（UPSTREAM 可改），固定在 commit a4abfb2
```

如果改了目录，跑测试前设置 `REAL_ESRGAN_MODEL_DIR` 和 `REAL_ESRGAN_INPUT_DIR=$UPSTREAM/inputs`。

### 2. 使用

```bash
# 放大一张图片（首次编译：x4plus 约 75 s，之后命中 NEFF cache 只需几秒）
python scripts/bench.py --input in.jpg --output out.png --iters 1
python scripts/bench.py --model RealESRGAN_x4plus_anime_6B --input anime.png --output out.png --iters 1
```

```python
import os
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")   # 必须在 import torch 之前设置
import cv2
from real_esrgan_neuron import NeuronUpscaler

up = NeuronUpscaler("RealESRGAN_x4plus", "RealESRGAN_x4plus.pth")  # 默认 fp16、tile 148 / pad 10、全部核、nki="auto"
up.warmup()                                                        # 编译或加载 NEFF；不调用的话首次 upscale 时自动执行
out = up.upscale_bgr(cv2.imread("in.png", cv2.IMREAD_UNCHANGED))  # 灰度 / BGR / BGRA，uint8 / uint16
cv2.imwrite("out.png", out)
```

常用参数：`dtype`（fp16 默认 / bf16 / fp32）、`tile`、`pad`、`batch`、`nki`（"auto" / True / False）、
`devices`（核编号列表，或 `"cpu"` 用 CPU eager 跑同一套流程作为参照）。

### 3. 测试

```bash
python -m pytest -q tests/                                              # 27 项，fp16，默认带 NKI，约 1–2 分钟
REAL_ESRGAN_TEST_NKI=off python -m pytest -q tests/test_neuron.py       # 纯编译器路径
REAL_ESRGAN_TEST_DTYPE=bf16 python -m pytest -q -s tests/test_neuron.py # 或 fp32；-s 打印 PSNR
REAL_ESRGAN_TEST_MODELS=RealESRGAN_x2plus,RealESRGAN_x4plus_anime_6B python -m pytest -q -s tests/test_neuron.py -k matches
```

### 4. 每个结果对应的命令

所有 Neuron 命令都建议在 `/tmp` 下执行（neuronx-cc 会在当前目录写临时文件），并且同一时间只跑一个占用全部核的进程。

| 结果 | 命令 | 耗时 |
|---|---|---|
| 端到端结果表 | `bash scripts/final_bench.sh` → `logs/final.jsonl` | ~30 min（含编译） |
| 持续吞吐（trn2） | `python scripts/throughput.py`（batch 2：加 `--batch 2`）→ `logs/throughput.jsonl` | ~25 min |
| 功耗限频曲线 | `python scripts/throttle_watch.py` | 4 min |
| 精度表 | `REAL_ESRGAN_TEST_DTYPE={fp16,bf16,fp32} REAL_ESRGAN_TEST_NKI={auto,off} python -m pytest -s tests/test_neuron.py -k matches` | 每组 1–10 min |
| 单核整网延迟 | `NEURON_RT_VISIBLE_CORES=0 python scripts/probe.py --tile 160 --nki --dtype fp16 --cc-args "--model-type=unet-inference -O2"`（去掉 `--nki` 为纯编译器；`--batch N`） | 每组 1–20 min |
| 单个 RRDB kernel | `NEURON_RT_VISIBLE_CORES=0 python scripts/test_nki_rrdb.py 1 128`（参数：batch、window） | 1 min |
| 尾部 kernel / 图内尾部对比 | `NEURON_RT_VISIBLE_CORES=0 python scripts/test_nki_tail.py RealESRGAN_x4plus 132 fp16`；`python scripts/probe_tail.py {full,crop,crop_sub,crop_nki,trunk}` | 1 / 每个 1 min |
| matmul 微基准 | `NEURON_RT_VISIBLE_CORES=0 NKI_ENABLE_TRACE_CACHE=0 python scripts/nki_mm_bench.py` | 2 min |
| 效果图 | `python scripts/make_gallery.py` → `results/` | 1 min |
| L40S 对比 | 见下 | ~80 min |

**L40S**（g6e.2xlarge，DLAMI 自带 `/opt/pytorch`，PyTorch 2.14.1+cu130）：把 `scripts/l40s/` 和
`real_esrgan_neuron/arch.py` 拷到 GPU 机器的同一个目录，执行 `bash run_l40s.sh`（自动下载权重、跑三项测试）。
本次是从 trn2 机器通过 SSM 远程执行的：`INST=<instance-id> REGION=<region> scripts/l40s/ssm_run.sh <script.sh>`
（把本地脚本 base64 后用 `AWS-RunShellScript` 执行并取回输出）。超过 SSM 超时的长任务要用
`sudo systemd-run --uid=ubuntu ...` 启动，否则 SSM 超时会连带杀掉子进程。

## 结果

### 端到端（trn2.3xlarge，LNC=1 × 8 核，fp16，tile 148 / pad 10，wall time，不含文件读写）

`scripts/final_bench.sh`，5 次取中位数。短时间测试，测到的是功耗限频之前的数值，持续吞吐见下一节。

| 模型 | 路径 | 输入 → 输出 | 每张图 | 输入 MPx/s | 输出 MPx/s | 首次编译* |
|---|---|---|---:|---:|---:|---:|
| RealESRGAN_x4plus | **NKI（默认）** | 1024² → 4096² | **0.325 s** | 3.23 | 51.7 | ~55 s |
| RealESRGAN_x4plus | 纯编译器 | 1024² → 4096² | 0.692 s | 1.52 | 24.2 | ~2.8 min |
| RealESRGAN_x4plus | NKI | 2048² → 8192² | 1.310 s | 3.20 | 51.2 | (cached) |
| RealESRGAN_x4plus | NKI，bf16 | 1024² → 4096² | 0.324 s | 3.23 | 51.7 | ~55 s |
| RealESRGAN_x2plus | **NKI** | 1024² → 2048² | **0.096 s** | 10.90 | 43.6 | ~23 s |
| RealESRGAN_x2plus | 纯编译器 | 1024² → 2048² | 0.202 s | 5.19 | 20.8 | ~4.3 min |
| RealESRGAN_x4plus_anime_6B | **NKI** | 1024² → 4096² | **0.165 s** | 6.37 | 101.8 | ~19 s |
| RealESRGAN_x4plus_anime_6B | 纯编译器 | 1024² → 4096² | 0.287 s | 3.66 | 58.5 | ~1.5 min |
| realesr-general-x4v3 | 编译器 | 1024² → 4096² | 0.164 s | 6.39 | 102.3 | ~21 s |
| realesr-animevideov3 | 编译器 | 1024² → 4096² | 0.145 s | 7.23 | 115.6 | ~13 s |

历史（x4plus NKI / 纯编译器，1024²）：加尾部优化前、160/16：0.442 / 0.810 s（`logs/final_before_tail.jsonl`）；
加尾部优化、160/16：0.362 / 0.769 s（`logs/final_160_16.jsonl`）；加尾部优化、148/10：0.325 / 0.692 s。

\* 首次编译 + 8 个核的首次运行。之后命中 NEFF cache（默认 `/tmp/neff_cache`，重启后清空；
可以用 `TORCH_NEURONX_NEFF_CACHE_DIR` 指向持久目录）。

RRDBNet 系列（x4plus / x2plus / anime_6B）默认走 NKI RRDB + NKI 尾部；SRVGG 系列（general-x4v3 / animevideov3）没有 RRDB，全部交给编译器。

### 持续吞吐（单卡，fp16，x4plus，batch 1）

`scripts/throughput.py`（`logs/throughput_148_10.jsonl`）：

| 指标 | **148 / 10（默认）** | 160 / 16 | 160 / 16，加尾部优化前 | 说明 |
|---|---:|---:|---:|---|
| tile/s，纯设备（2 分钟） | **206.1** | 177.3 | 165.4 | 输入常驻设备，只算 NEFF 执行 |
| **tile/s，端到端（10 分钟）** | **166.1** | 142.9 | 134.5 | 含 uint8 上传、下载、host 量化 |
| 1024² 图片/s，1 路（2 分钟） | 2.35 | 2.06 | 1.90 | |
| 单张延迟 p50 / p99（1 路） | 0.42 / 0.50 s | 0.48 / 0.58 s | 0.52 / 0.61 s | |
| **1024² 图片/s，2 路并发（10 分钟）** | **2.66** | 2.28 | 2.15 | 148/10：1597 张，延迟 p50 0.76 s / p99 0.83 s / 最大 0.85 s |

一张 1024² 图是 64 个 tile，2.66 张/s 约合 170 tiles/s，和 tile 吞吐一致：瓶颈在设备，host 开销可以忽略。
满载下 148/10 比 160/16 多 16–17%，比短测的差距（11%）还大：每个 tile 的计算量少了，在功耗上限下直接变成吞吐。

**功耗限频。** 满载约 2 分钟后吞吐逐步下降约 20% 后稳定（160/16、加尾部优化前测：166 → 130 tiles/s）。纯设备循环的曲线和端到端完全一样，
host 内存和负载平稳，所以原因在设备侧。sysfs（`scripts/throttle_watch.py`）显示芯片功耗利用率
`stats/hardware/power/utilization` 持续 >100%（峰值 132%），每个核的 `ham_throttle` 档位从 63% 降到下限 50%，
吞吐和档位成正比；温度稳定在约 80 °C，不是过热。**容量规划请按 10 分钟稳态：每卡约 166 tiles/s（148²）、约 2.6 张 1024²/s。**

**batch（多个 tile 拼成一次调用，160/16、加尾部 kernel 之前测的）。** 单核独占时 batch 2 比 batch 1 快 15%（34.5 对 40.5 ms/tile；batch 4 持平，batch 8 变慢），
但整卡长测没有收益：8 核同时跑时从一开始就受功耗上限约束（单核独占 40 ms/tile，8 核一起时每核约 48 ms），
batch 2 省掉的是调用之间的空闲，每个 tile 的计算能耗不变。默认保持 batch 1（编译快、延迟低）。

### 对比 NVIDIA L40S（g6e.2xlarge，同样 fp16 / tile 148 / pad 10 / batch 1 / 1024² 输入，各 10 分钟）

L40S 用 PyTorch 2.14.1 + CUDA 13 + `torch.compile(mode="reduce-overhead")`（CUDA Graphs）。这是测过最快的方式
（160² 单 tile：eager 28.1 ms，channels_last 24.2 ms，默认 compile 11.4 ms，max-autotune 10.4 ms，**reduce-overhead 9.2 ms**）。
**L40S 也用同样的“先裁剪再算尾部 + 亚像素卷积”**（`arch.py`，`gpu_throughput.py --tail crop`，默认），只有 NKI kernel 是 trn2 独有的。
裁剪和量化同样放在图内，host 侧切 tile / reflect pad / 拼接和本仓库完全相同。N 个模型 = N 个进程共用一张卡。
结果在 `logs/l40s_throughput_148_10.jsonl`。

| | trn2（1 卡，8 核） | L40S 1 个模型 | L40S 2 个模型 | L40S 4 个模型 |
|---|---:|---:|---:|---:|
| 单 tile 延迟 | 25.0 ms（单核） | 8.4 ms（= 1 / 纯设备吞吐） | | |
| tile/s，纯设备 | 206.1 | 118.6 | 107.4 | 104.7 |
| **tile/s，端到端** | **166.1** | 111.1 | 106.6 | 104.4 |
| **1024² 图片/s** | **2.66**（2 路） | 1.49 | 1.54 | 1.63 |
| 每张图延迟 p50 / p99 | 0.42 / 0.50 s（1 路） | 0.67 / 0.68 s | 1.30 / 1.32 s | 2.46 / 2.53 s |

- 持续吞吐 trn2 单卡是 L40S 的 **1.5×**（tile，166.1 对 111.1）/ **1.6×**（图片，2.66 对 L40S 最好的 1.63）；单张图延迟也更低（64 个 tile 分给 8 个核并行）。
- 单个 tile 的延迟 L40S 快 3 倍：比较的是 1 个 NeuronCore（峰值约 88 TFLOPS）和一整张 L40S（规格约 362 TFLOPS）。
- 尾部裁剪对 L40S 几乎没用：同样 148/10、1 个模型，不裁剪（`--tail full`）111.1 → 110.1 tiles/s、1.49 → 1.47 张/s，只差 1%。
  cuDNN 的高分辨率卷积本来就高效；trn2 上编译器生成的尾部很慢，所以这项优化（加 NKI kernel）收益大得多。
- L40S 一个模型就把 GPU 跑满（利用率 94–100%），多开模型只是分时复用；图片吞吐 +10% 来自 host 拼接和 GPU 计算重叠，代价是延迟成倍增加。
- L40S 全程 SM 2040 MHz、约 270 W（上限 350 W），没有降频。
- 160/16 时的旧对比（trn2 加尾部优化前 134.5 tiles/s、2.15 张/s；L40S 不裁剪 100.9 tiles/s、1.37–1.51 张/s）在 `logs/l40s_throughput.jsonl`。
- L40S batch（160²）：b=1/2/4/8 → 108 / 111 / 74 / 62 tiles/s（纯设备），b≥4 反而变慢。两边都没有用 TensorRT。

### 精度

`0014.jpg`（179×179），和 CPU fp32 走同一套切 tile 流程对比，单位为 8-bit 灰度级。fp16 + NKI 和 general-x4v3 的 fp16 行是 148/10 下测的
（`logs/test_148_10.log`），其余行是 160/16 下测的（同一配置在 148/10 和 160/16 下的结果相差 ≤0.1 dB）：

| | PSNR | 平均误差 | p99.9 | 最大 |
|---|---:|---:|---:|---:|
| Neuron fp32, x4plus | 91.9 dB | 0.000 | 0 | 1 |
| **Neuron fp16 + NKI（RRDB + 尾部）, x4plus（默认）** | **61.0 dB** | **0.051** | **1** | **4** |
| Neuron fp16 + NKI（RRDB + 尾部）, x2plus / anime_6B | 61.4 / 60.6 dB | 0.047 / 0.053 | 1 / 2 | 2 / 10 |
| Neuron fp16 纯编译器, x4plus / x2plus / anime_6B | 59.7 / 59.8 / 59.7 dB | 0.064–0.068 | 1–2 | 3–7 |
| Neuron fp16, general-x4v3 | 61.3 dB | 0.048 | 1 | 2 |
| CPU fp16, x4plus（参照） | 60.5 dB | 0.057 | 1 | 4 |
| Neuron bf16 + NKI, x4plus / x2plus / anime_6B | 46.5 / 48.3 / 45.1 dB | 0.60 / 0.54 / 0.69 | 11 / 7 / 14 | 54 / 15 / 75 |
| Neuron bf16 纯编译器, x4plus | 47.2 dB | 0.55 | 10 | 47 |
| Neuron bf16, general-x4v3 | 49.6 dB | 0.47 | 6 | 16 |
| CPU bf16, x4plus（参照） | 49.7 dB | 0.35 | 8 | 28 |

- fp32 和 CPU 只差舍入，说明编译后的数值是对的。
- **fp16 比 bf16 准约 10 倍，速度一样**：fp16 尾数 10 位（bf16 7 位），TensorE 上同速；网络激活最大只有约 81
  （fp16 上限 65504），不会溢出。所以默认 dtype 是 fp16。Neuron fp16 + NKI 比 CPU fp16 还略好，因为 kernel 内部在 fp32 里累加和加残差。
- **切 tile 的结果和整图推理不同，但看不出接缝。** RRDBNet 感受野有几百像素，任何切法都会改变 GAN 生成的纹理细节：
  OST_009 的 256² 区域（CPU fp32，`logs/seam_quality.log`），与不切 tile 的整图输出相比，128/8 → 28.7 dB、148/10 → 31.2 dB、
  160/16 → 33.0 dB、232/20 → 34.6 dB，即使 pad 20 也有约 28% 的像素差 ≥3 个灰度级（之前在另一块更平滑的区域测到 32.7 / 40.3 dB，
  这个数和图像内容关系很大）。这衡量的是“和整图推理有多不一样”，不是画质高低。接缝处的跳变（相邻两列/行的平均差）
  才对应能不能看出拼接痕迹：pad ≥ 10 时和整图输出同一位置的跳变相差 ≤3%，与非接缝处一致；128/8 高 6%。
  官方 `inference_realesrgan.py` 默认不切 tile（`--tile 0`），`-t` 只是为了防止显存不够，`-t 128` 加默认 `--tile_pad 10`
  等价于本仓库的 tile 148 / pad 10。

## 设计

1. **重叠切 tile，没有接缝。** 整图先 reflect padding（每边 `pad` 像素），再切成 `tile×tile` 的 window，stride 为
   `tile−2·pad`，**相邻 window 重叠 2·pad**。每个 window 只保留中心 stride×stride（每边裁掉 `pad·scale`），
   保留的像素离 window 边缘至少有 `pad` 的上下文，直接拼接即可。旧实现的 demo 用不重叠的 tile，输出里能看到 128 px 的网格。
2. **前后处理放进编译图。** uint8 NCHW 上传，`/255`、网络、裁剪都在同一个 NEFF 里；输出 fp16，在 host 上 clamp/round 转 uint8。
3. **单进程多核。** 每个 NeuronCore 一份模型副本，每核 2 个 worker 线程（一个在传输时另一个在计算）。各副本 HLO 相同，只编译一次。
4. **RRDB 和尾部用 NKI kernel，整网一个 NEFF**（`nki="auto"`：RRDBNet + bf16/fp16 + 主干 window ≤160 时启用）。
5. **按 LNC 自动选参数**（`tuned_defaults()`）：LNC=1 用 `--model-type=unet-inference -O2`、batch 1；LNC=2 用后端默认 flags、batch 2。

### NKI RRDB kernel（`real_esrgan_neuron/nki_rrdb.py`）

x4plus 的 23 个 RRDB 占约 92% 的 FLOPs。RRDB 里的卷积大多只有 32 个输出通道，编译器生成的 matmul 只用到 PE 阵列的 1/4 列，
纯编译器时单核只有 bf16 峰值的约 11%。kernel 把一个 RRDB（15 个卷积 + 2 级残差）整个放在 SBUF 里，中间特征不回 HBM：

- **按 TensorE 代价模型排布**：一条 `nc_matmul` 的时间 ≈ moving 的 free size N（≤512），K（partition）和
  M（stationary 列）在 128 以内不额外花时间（实测：bf16 128×128×512 一条 191 ns；行/列 tiling 模式每条约 645 ns，反而更慢）。
  所以尽量让一条指令做更多事：特征 buffer `A = [x1 | x2 | x]` 占满 128 个 partition，conv3/conv4/conv5 对 (x, x1, x2)
  的部分和用一条 M=128 的 matmul 一起算（输出 lanes 0:32 / 32:64 / 64:128），x3、x4 的贡献之后再累加到同一个 PSUM bank。
- **水平 tap 堆叠**：x3、x4 只有 32 通道，用 SBUF→SBUF DMA 存 3 份分别左移 0/1/2 列的拷贝（96 lanes），把 3 个水平 tap 的权重
  沿 K 叠起来，9 条 matmul 变 3 条。每个 512 像素的 chunk 共 33 条 matmul（逐卷积实现要 63 条）。
- **残差融进权重**：conv5 中心 tap 的 x 行加 5·I，`0.2·(conv5+b)+x = 0.2·(psum+b)`，PSUM eviction 时一条 ACT 指令完成；
  RRDB 外层残差是最后一条 DVE 指令；LeakyReLU = `max(0.2·z, z)` 一条 DVE 指令。
- **行 chunk wavefront**：第 k 级处理第 `t−2k` 个 chunk，每级需要的下一 chunk 的 halo 行都在上一步 evict 完，
  同一步的 5 级互相独立，TensorE 不用等 eviction。x 原地更新，只需 3 个 (H+2)×(W+2) buffer，window 最大约 160×160。
- **接入**：`torch_neuronx.nki_op` 注册成 custom op，`use_nki_rrdb(net, dtype)` 替换 `net.body` 里的 RRDB；其余层仍由编译器生成，
  整网只有一个 NEFF（已核对 NEFF cache 只新增 1 个文件）。

| 单核，x4plus，b=1 | 128² window | 160² window |
|---|---:|---:|
| 单个 RRDB（bf16，eager 调用，含约 0.1 ms 调用开销） | 0.79 ms（v1 逐卷积 1.45 → 合并 M 1.19 → wavefront 1.02 → tap 堆叠 0.79） | 1.20 ms |
| 整网，纯编译器（bf16） | 54.3 ms | 84.2 ms |
| **整网，NKI RRDB（bf16 / fp16）** | **27.1 / 25.6 ms** | **40.4 / 40.5 ms** |

利用率：按 TensorE 忙碌时间算，RRDB 部分约为峰值的 75%；但为了少发指令，K/M 被补到 128，按有效 FLOPs 算 RRDB 约 35%、
整网约 26%（这是加尾部 kernel 之前；当时尾部高分辨率卷积由编译器生成，160² 时约占 1/4 时间，见下一节）。

### 尾部：先裁剪、亚像素卷积、NKI kernel（`arch.py` / `nki_tail.py`）

x4 尾部（nearest ×2 → conv_up1 → nearest ×2 → conv_up2 → conv_hr → conv_last，64 通道，在 2×/4× 分辨率上算）
FLOPs 不多，但编译器生成的代码很慢：单核 160² window 整网 38.0 ms，其中尾部 10.6 ms。三步优化：

1. **先裁剪再算尾部**（`RRDBNet.forward(x, out_crop)`）。tile 输出每边要裁掉 pad·scale = 64 px，原来尾部在整个 640² 上算完再裁。
   现在先把主干特征裁到需要的区域，外加 `TAIL_MARGIN = 2` 个主干像素的上下文（尾部感受野折算到主干分辨率是 2.5 px，
   nearest 取整后 2 px 就够），尾部只算 528²。保留的输出和原来**逐位相同**（`tests/test_cpu.py` 检查）。
2. **亚像素卷积**。nearest ×2 后接 3×3 卷积，等价于在低分辨率上做 4 个 2×2 卷积（每个输出相位一个，权重是 3×3 核按行/列折叠），
   再 pixel_shuffle。FLOPs 降为 4/9，和原来只差浮点结合顺序（fp32 差 3.6e-7）。编译器路径默认启用。
3. **NKI 尾部 kernel**：4 个卷积融在一个 kernel 里，中间特征不出 SBUF。
   - “列对”布局：64 通道的特征图存成 128 partition，`P[e·64+c, y, q] = M[c, y, 2q+e]`（偶数列 / 奇数列各占一半）。
     这样每条 matmul 的 K 和 M 都是 128。亚像素卷积的输出两个列相位正好落在两半 partition，PSUM 里的结果直接是下一级的列对布局，
     数据从不需要跨 partition 移动。
   - conv_last 只有 3 个输出通道：M 维放 16 个输出行 × 3 通道 = 48 lanes，一个输入行窗口同时喂 3 个输出行，
     每 16 行 54 条 matmul（每个列相位一组）。
   - 行 wavefront：u1（conv_up1 的结果）整块留在 SBUF；u2、hr 用环形 buffer，每算完一块 u2 就推进它解锁的 hr 行和 conv_last 行组。
   - **DMA 必须按整行搬**：v1 用逐元素 stride 2 的 DMA 做列交错（读入 1.8 ms、写出 3.6 ms，总共 6.6 ms/调用，计算只有 1.2 ms）。
     v2 读入时把奇数列那一半整体左移一列（两条连续 DMA，matmul 用 stride 2 读 SBUF），写出前在 SBUF 里交错两个列相位，
     HBM 写都是连续整行：**6.6 → 1.28 ms**。
   - 尺寸上限：主干裁剪区域 ≤152²（`nki_tail.fits`；160² 会因为 SBUF 溢出慢 4 倍，176² 编译失败），超出自动回退到编译器路径。

单核，x4plus，fp16，160² window（pad 16），NKI RRDB，`scripts/probe_tail.py`（`logs/probe_tail_v2.log`）：

| 尾部实现 | ms/window | 其中尾部 | PSNR（对 CPU fp32） |
|---|---:|---:|---:|
| 原始（整块算完再裁） | 38.0 | 10.6 | 62.7 dB |
| 先裁剪 | 37.4 | 10.0 | 62.7 dB |
| 先裁剪 + 亚像素（编译器） | 33.6 | 6.2 | 62.4 dB |
| **先裁剪 + NKI 尾部（默认）** | **28.6** | **1.2** | 62.2 dB |
| 只有主干（参照） | 27.4 | — | — |

**为什么单核快 25%，满载吞吐只多 6%（134.5 → 142.9 tiles/s）**：8 核满载时芯片受功耗上限约束（见“功耗限频”）。
推测：省掉的主要是编译器尾部代码里的低效部分（指令开销、等待、内存搬运），这部分时间里芯片功耗本来就低，
所以满载时每个 tile 的能耗下降远小于 25%，功耗上限下吞吐只涨 6%（未做功耗分解测量）。
单核、轻载或者延迟敏感的场景收益更接近 25%（单张 1024² 延迟 0.52 → 0.48 s，短测 0.442 → 0.362 s）。

## 调优记录（每一项都实测过，日志在 `logs/`）

纯编译器阶段，单核探针：x4plus，bf16，128² window，只测设备时间：

| 实验 | 结果 | 结论 |
|---|---|---|
| 后端默认 flags（`--model-type=transformer -O1`），LNC=2，b=1 | 87.6 ms/window | 默认值为 LLM 调优，b=1 很差 |
| `generic -O2` / `unet-inference -O2`，LNC=2，b=1 | 54.4 | `-O3` 也是 54.4，编译时间 2.3 倍 |
| transformer，LNC=2，b=2 / 4 / 8 | 26.7 / 26.4 / 27.9 | LNC=2 下最好（相当于每物理核 53 ms） |
| unet-inference -O2，LNC=2，b=4 / 8 | 43.7 / 75.5 | batch 变大反而变慢 |
| **unet-inference -O2，LNC=1，b=1** | **46.1 / 物理核** | **最好** → 8 个独立核 |
| transformer，LNC=1，b=1 / 2 / 4 | 53.5 / 50.2 / 55.1 | |
| 改写 dense block（按输入分组成宽卷积，去掉 concat） | 37.5–38.9（LNC=2 b=2/4） | 比原结构慢，放弃 |
| 图内 NHWC↔NCHW permute | 26.6 → **86.0** | 编译器给整网选了很差的 layout → 转置放到 host |
| 设备端 uint8 输出（clamp/round 放图内） | +3.4 ms | 默认输出浮点，host 量化（`u8_out=False`） |
| 设备端裁剪 | 无额外开销 | 保留 |

端到端（1024²，bf16）tile/pad 的选择：

| 配置 | 纯编译器 | NKI |
|---|---:|---:|
| tile 128 / pad 8 | 0.750 s | 0.463 s |
| tile 160 / pad 16（旧默认） | 0.776 s | 0.445 s |
| tile 128 / pad 16 | 0.874 s | 0.507 s |
| tile 192 / pad 16 | 0.951 s | —（超出 kernel 的 SBUF 上限，自动回退编译器） |
| tile 256 / pad 8 | 1.14 s | — |

（以上是加尾部 kernel 之前、bf16 测的。）

加尾部 kernel 之后（fp16 + NKI，1024²，`logs/tile_after_tail.jsonl`）：128/8 0.374 s（100 个 tile）、128/16 0.430 s（121 个）、
**148/10 0.328 s**、144/8 0.341 s、160/16 0.368 s（这三个都是 64 个）。关键是 `tile − 2·pad` 能不能整除图像边长：
1024 / 112 要向上取整成 10×10 个 tile。**默认改成 148/10**：和官方 `-t 128`（`--tile_pad` 默认 10）一样，比 160/16 快 11%
（满载 +16%），接缝同样看不出来（见“精度”一节）。官方 PyTorch 脚本默认不切 tile（`--tile 0`），只在显存不够时切；
ncnn-vulkan 版默认按显存自动选 tile 200/100/64/32，外加 10 px prepadding。

**TF32（float32r，已不再考虑）。** 曾尝试在 fp32 和 bf16 之间找折中，当前 SDK 走不通，而 fp16 已经解决了精度问题：
NKI 0.8 中 `nl.tfloat32`（MLIR `!nisa.float32r`）做 `nc_matmul` 操作数时 MLIR verifier 报
`'nisa.matmul' op 'stationary' must be a float type, got '!nisa.float32r'`（各种写法都试过，见 `scripts/nki_mm_bench.py` 的 tf32* case）；
编译器 `--auto-cast=matmult --auto-cast-type=tf32` 对 matmul 有效（18.3 → 57.4 TFLOPS），但遇到卷积会触发编译器内部错误（NCC_IBCG901）。

和旧实现对比（同样 128 tile 不重叠、1024² 输入、8 核、bf16、纯编译器）：本实现端到端 0.539 s；旧 README 报告 forward 447 ms
+ 预处理 31 ms + 拼接和写 PNG 826 ms，稳态约 1.4 s/张。设备侧每 tile 吞吐两者相近，端到端快在 host 侧（uint8 传输、设备端裁剪、多线程）。

## 注意事项

- **LNC 必须在 `import torch` 之前设置**（torch 会自动加载 torch_neuronx）：`NEURON_LOGICAL_NC_CONFIG=1`。脚本和 `tests/conftest.py`
  已经用 `setdefault` 设好；作为库使用时调用方要自己设置。不设置时默认 LNC=2，库会换成 LNC=2 的参数，但慢约 10%。
- 每个 (模型, tile, pad, batch, dtype, flags, nki) 组合对应一个 NEFF。一个进程默认独占全部核；多个进程同时用 Neuron 时
  用 `NEURON_RT_VISIBLE_CORES` 分配核。
- **每个核一个独立的 `forward` code object**（`_per_device_class`）。dynamo 把编译缓存挂在 code object 上；如果 8 个副本共用
  `TileGraph.forward`，驱动不同核的线程会并发读写同一份缓存，偶尔把有效的缓存项判成失效（日志：`runtime guards failed even
  though they passed during recompilation-reason analysis`），重新 trace 一次（0.7–2 s，随后命中 NEFF cache）。表现为进程启动后
  前几张图偶发 1–2 s 的延迟尖峰（150 张里 4–7 次）。拆开后 0 次重编译、0 个尖峰。
- dynamo config 是**线程局部**的：库在每个 worker 线程里提高了 recompile_limit（fullgraph=True 时超限会直接报错）；
  warmup 在主线程里串行执行。
- torch-neuronx 在线程第一次数据传输时绑定该线程的当前设备：在线程 A 上传到 `neuron:i` 的张量，拿到线程 B 去跑 `neuron:i`
  的编译图会报 `Inconsistent device IDs found in kernel outputs`。库里每次都在 worker 线程内上传，不受影响。
- NKI trace cache 只按源码和显式参数做 key：kernel 里用到的配置一定要作为参数传入，不能从闭包里取，否则会命中过期的缓存。
- 16-bit 输入按 8-bit 精度处理；alpha 通道用双线性插值放大（不经过网络）；`outscale` 用 Lanczos 缩放到目标倍率。
- 图像边缘用 reflect padding 补上下文，和不切 tile 的整图推理（卷积零填充）在最外圈 pad 像素内会有差异。

## 后续可以尝试的优化

- RRDB 里 32 输出通道的卷积在补齐的 M 上空转（有效利用率约 35%）；在功耗受限时，减少无效计算比减少指令更重要。
- 单 tile 延迟敏感的场景：一个 tile 拆到多个核（LNC=2 或按行切分），延迟理论上能降一半以上，整卡吞吐不变。

## 许可证与来源

- 网络结构（`arch.py`）按 [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（BSD-3-Clause）重新实现，可严格加载其官方权重；
  权重不包含在本包里，由 `scripts/setup.sh` 从官方 release 下载。
- `results/` 里的输入图片来自官方仓库的 `inputs/`（BSD-3-Clause），输出由本实现生成。
