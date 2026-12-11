# H3 Video VAE Encoder on AWS Trainium2 — 240p（TF32 NKI kernel）

H3 视频 VAE 的 **encoder** 在 trn2 上的实现：整个 encoder 由一组融合的 NKI 卷积 kernel 串成，
TensorE 矩阵乘用 **TF32（FP32r）**，矩阵乘以外全部 FP32。decoder 用独立实现的 FP32 版本（CPU / GPU），只用于精度评测。

- 机型：**trn2.48xlarge**（16 张 Trainium2 卡；LNC=2，每卡 4 个逻辑核，每核一个模型副本）
- 吞吐测试数据：500 条 240p 视频（12 种分辨率，共 6081.1 video-s，按 24 fps 折算，平均每条 12.16 video-s；不包含在本仓库）
- 结果日期：2026-12-05

## 结论速览

| | 官方分 tile（256 px） | 整帧（不分 tile） |
|---|---:|---:|
| **整机吞吐，纯编码**（16 卡实测） | **236.9 video-s/s** | **293.9 video-s/s** |
| 整机吞吐，端到端（含 CPU 视频解码） | 230.0 video-s/s | 291.1 video-s/s |
| 单卡吞吐，纯编码 / 端到端 | 14.62 / 13.69 video-s/s | 18.44 / 18.08 video-s/s |
| 单条 clip 编码耗时 均值 / P90（单卡 4 核） | 0.80 / 1.50 s | 0.75 / 1.37 s |
| 精度：latent 相对 GPU 官方 FP32 的误差（mean 通道 / 全部通道） | 1.9e-4 – 1.1e-3 / 5.3e-5 – 3.6e-4 | |
| 精度：重建 PSNR 与 GPU 官方 FP32 之差 | ≤ 0.0003 dB | |

- 精度数字来自 21 条公开标准测试序列（见第 2 节）。TF32 相对 FP32 的误差在 latent 上是 1e-4 – 1e-3 量级，对重建画质几乎没有影响。

## 1. 吞吐

### 1.1 整机（16 卡同时跑，每卡各自编码完整的 500 条，取 16 卡吞吐之和）

| 编码方式 | 纯编码 video-s/s | 端到端 video-s/s | clips/s 纯编码 / 端到端 | 每卡均值 video-s/s 纯编码 / 端到端 | 16 卡同时运行时间占比 纯编码 / 端到端 |
|---|---:|---:|---:|---:|---:|
| 官方分 tile | **236.9** | **230.0** | 19.48 / 18.91 | 14.81 / 14.37 | 92% / 80% |
| 整帧 | **293.9** | **291.1** | 24.17 / 23.93 | 18.37 / 18.19 | 96% / 86% |

- 每卡吞吐很均匀：分 tile 14.13–15.30，整帧 17.99–18.65 video-s/s（纯编码）。
- 整帧的第一次整机测试起跑没对齐（同时运行只占 28%），结果 294.6 / 290.6，与正式结果一致，保留在 `node_fullframe_run1_partial_overlap/`。

### 1.2 单卡（只跑一张卡，4 个逻辑核）

| 编码方式 | 纯编码 video-s/s | 端到端 video-s/s | clips/s 纯编码 / 端到端 | tile-chunk/s（纯编码） | 单 clip 耗时 均值 / p50 / P90 / 最大 |
|---|---:|---:|---:|---:|---:|
| 官方分 tile | 14.62 | 13.69 | 1.202 / 1.125 | 46.26 | 0.796 / 0.647 / 1.496 / 4.093 s |
| 整帧 | 18.44 | 18.08 | 1.516 / 1.487 | 27.10 | 0.751 / 0.623 / 1.374 / 2.756 s |

- **纯编码**：所有视频预先解码到内存，计时只含编码（主机预处理、送入设备、设备计算、取回 latent、tile 融合与采样）。
  **端到端**：计时包含 CPU 视频解码（cv2）。
- **单 clip 耗时**：一张卡一次只处理一条 clip，从帧送入到 latent 取回（不含视频解码），500 条的统计。日志里另有
  “per-clip latency (under full load, incl. queueing)”，那是饱和负载下含排队的时间，不是单条编码耗时。

### 1.3 每段（17 帧）设备耗时、编译与显存

整帧方式每种分辨率一个 NEFF，单段耗时（单核，含主机预处理，`results/throughput/kernel_precompile/`）：

| 帧形状 T×H×W | ms/段 | | 帧形状 T×H×W | ms/段 |
|---|---:|---|---|---:|
| 17×240×320 | 121.1 | | 17×320×240 | 100.4 |
| 17×240×432 | 210.3 | | 17×432×240 | 149.3 |
| 17×256×384 | 179.0 | | 17×288×288 | 121.7 |
| 17×256×448 | 240.2 | | 17×448×256 | 161.2 |
| 17×224×384 / 224×416 | 166.0 / 190.1 | | 17×320×288 / 416×224 | 124.8 / 136.5 |

5 帧尾段 28.7–68.1 ms。

| | 官方分 tile | 整帧 |
|---|---|---|
| NEFF 个数（本数据集） | 10 个 tile 形状 | 24 个（12 种分辨率 × 17 帧段 / 5 帧尾段） |
| 冷编译 | 约 1.5–3.5 分钟/个（10 个串行共 942 s） | 17 帧段 6–10 分钟/个，5 帧段 2–3 分钟/个 |
| 缓存命中后每个 worker 预热 | 约 75–95 s | 约 26 分钟（16 卡同时预热约 27–40 分钟） |
| 峰值设备内存 / 逻辑核（`neuron-monitor`） | 3.06 GB | 6.02 GB |

- 峰值设备内存是 `mem_sampler.py` 通过 `neuron-monitor` 采样的每逻辑核峰值（权重 + 全部已加载 NEFF + scratch + 张量），
  每逻辑核可用约 21 GB。`NODE_SUMMARY.txt` 里另一行 “peak device memory GB per core 0.69–0.74” 是压测进程自己统计的张量内存，口径不同。
- **功耗限速**：饱和负载 2–3 分钟后芯片触发功耗限速，每段设备时间从约 74 ms 升到约 90 ms。上表所有数字都包含限速后的时段（每次测试 5–7 分钟）。
- 整帧比分 tile 快的原因：240×432 这类帧分 tile 要切成 2 个有重叠的 256 px tile，多算约 19% 的像素；分 tile 时 tile-chunk 数是整帧的 2.15 倍（19242 对 8938）。

## 2. 精度：Trn2 TF32 对 GPU 官方 FP32

21 条公开标准测试序列（Xiph：akiyo、bus、city、coastguard、crew、foreman、fourpeople、harbour、mobile、parkrun、shields、soccer
的不同分辨率版本），Trn2 TF32 encoder 与 GPU 上官方代码的 FP32 encoder 对比；重建用同一个 FP32 decoder（`code/decoder.py`）。
逐条数字：`results/accuracy/real_video_trn2_vs_gpu/trn_vs_gpu.json`。

| 指标（21 条） | 结果 |
|---|---|
| latent（mean 通道）相对误差 | 1.9e-4 – 1.13e-3 |
| latent 全部 48 通道（mean + logvar）相对误差 | 5.3e-5 – 3.6e-4 |
| 重建 PSNR（对原视频）之差 | ≤ 0.0003 dB（21 条最大值） |
| 两边重建帧之间的 PSNR | 63.2 – 68.2 dB |
| 参照：CPU FP32 参考实现（`encoder.py`）相对 GPU FP32 的 latent 相对误差 | 1.7e-6 – 2.5e-6 |

- CPU FP32 参考实现与 GPU FP32 只差 1e-6 量级，说明 Trn2 上 1e-4 – 1e-3 的差异来自 TF32 矩阵乘本身，而不是实现差异。
- TF32 的尾数和 fp16 一样是 10 位，单次乘法的相对误差约 5e-4；经过整个 encoder 累积后 latent 的相对误差仍在 1e-3 量级，
  解码后的画面与 FP32 几乎相同（两边重建帧之间 63–68 dB）。

## 3. 实现

### 3.1 融合 NKI 卷积 kernel（`code/nki_kernels/fused_conv.py`）

encoder 是 3D 卷积网络（ResBlock + GroupNorm + SiLU + 下采样）。参考实现里两次卷积之间的所有操作都融进卷积 kernel：

```
y = conv3x3x3( pad( silu(x·scale + shift) ) ) + bias [+ res | + res_wᵀ·res]
```

- 激活以 FP32 `[C, T, H, W]` 存在 HBM（通道在 partition 维），每个卷积 kernel 只读一次输入、写一次输出。
- GroupNorm 仿射 + SiLU：输入 slab 搬进卷积窗口时用一条 Scalar Engine `activation` 完成；scale / shift 由上一层 kernel 顺带输出的
  每 (通道, 帧) sum / sum² 计算，GroupNorm 不需要再读一遍激活。
- 空间 reflect padding 用 SBUF 内部的小拷贝；时间维的因果零填充直接跳过对应 tap。
- 27 个 tap 的 `nc_matmul` 直接以 SBUF 窗口的切片作 moving 操作数，没有 im2col 拷贝；时间维用 4 帧的 ring buffer（帧 f−2、f−1、f 在用时预取 f+1）。
- bias 在 PSUM eviction 时加；残差相加（必要时经过 1×1 “nin” 卷积，作为第 28 个 tap）也在 kernel 内完成。
- 深层（level ≥ 3）特征图小，用 resident 变体：整个输入常驻 SBUF。LNC=2 时两个物理核分别处理交替的行块（或 (co, t) 单元）。
- 整个 encoder 的一个 tile-chunk（分 tile）或一帧（整帧）串成一个 NEFF（`code/backend_nki.py`），每种形状一个。

### 3.2 TF32（FP32r）怎么打开（`code/tf32_patch.py`）

NKI 0.7 的 MLIR verifier 不接受 `nl.tfloat32` 作为 matmul 操作数（NKI 0.8 也一样），但后端吃的 BIR 指令格式支持 FP32r。做法：

1. kernel 按普通 FP32 操作数编译（`H3_MM=tf32` 时 `MM = nl.float32`；权重 DMA 进 SBUF 后再经一条计算引擎指令写入，因为 FP32r 操作数必须由计算引擎写出）。
2. 拦截 `nki.compiler.driver.compile_mlir_to_bir`，在生成的 BIR json 里把每条 `Matmult` 的输入、以及写这些 buffer 的指令输出改标成 `float32r`；
   PSUM 累加仍是 FP32。需要 `NKI_USE_COLZ=0`（明文 json BIR）。
3. `H3_TF32=0` 关闭改标，即同一套 kernel 的纯 FP32 版本（精度对照用）。TF32 和 FP32 的 BIR 必须用不同的 trace cache / NEFF cache 目录。

kernel 也支持 fp16 操作数（`H3_MM=fp16`，开发阶段用），本项目全部结果都是 TF32，backend 只允许 TF32。

### 3.3 流水线（`code/pipeline.py`、`code/bench.py`）

- 官方 `encode_videos` 语义：17 帧一段（每段 5 个 latent 帧），最后不足 17 帧的 r 帧尾段补到 17 帧、只保留前 (r+3)//4 个 latent 帧
  （encoder 时间上因果、GroupNorm 逐帧，所以精确）；分 tile 时 256 px tile、至少重叠 64 px、latent 域线性融合（HF 配置 `vae_encoder_tiling: 1`）。
- 压测：CPU 解码进程（cv2）→ feeder 把 clip 切成 tile-chunk、相同形状组 batch → 每个逻辑核一个设备 worker 进程（`NEURON_RT_VISIBLE_CORES` 绑核）
  → collector 按 clip 重组（tile 融合）并采样 z。

## 4. 代码（`code/`）

| 文件 | 作用 |
|---|---|
| `h3_encode.py` | 入口：`H3Tf32Encoder(core, tiling=True/False).encode_video(frames)`，或命令行 |
| `backend_nki.py` | encoder：融合 NKI kernel 串成一个 NEFF（每种 tile-chunk / 帧形状一个），TF32 矩阵乘 |
| `nki_kernels/fused_conv.py` | NKI kernel：GroupNorm 仿射 + SiLU + 填充 + 3×3×3 卷积 + 残差 + 下一层 GN 统计量 |
| `tf32_patch.py` | 把 NKI 生成的 BIR 中 Matmult 操作数标成 FP32r（TF32）；`H3_TF32=0` 关闭 |
| `pipeline.py` | 官方 `encode_videos` 语义：17 帧分段、256 px 分 tile、latent 融合、token drop |
| `encoder.py` | CPU FP32 参考实现（对照用） |
| `backend_wide.py` | 480p / 720p 整帧编码的窗口化方案（240p 不需要） |
| `decoder.py` | 独立的 FP32 decoder（ViT3D）+ 官方解码流程，CPU 或 CUDA |
| `bench.py` | 吞吐压测（纯设备 / 端到端 / 单 clip 串行耗时） |
| `run_card240.sh`, `run_node240.sh`, `run_node240_all.sh`, `mem_sampler.py` | 单卡、整机压测与显存采样 |
| `tools/precompile.py` | 预编译指定形状的 NEFF，并打印单段耗时 |
| `tools/check_release.py` | 自检：重新编码一条 clip，与已有 latent 比较 |
| `tools/make_z.py` | moments → 采样 latent z（固定种子） |
| `tools/encode_dir.py` | 批量编码一个目录里的视频（mp4 / npy）→ moments |
| `tools/run_fp32_kernel.sh` | 用同一套 kernel 的纯 FP32 版本运行任意命令（独立的缓存目录） |
| `tools/tf32_vs_fp32.py` | TF32 / FP32 两组 moments 的 latent 误差，可选解码后算重建 PSNR |

## 5. 复现步骤

### 5.1 环境

- trn2.48xlarge，Neuron 运行时：aws-neuronx-runtime-lib 2.35.33.0，aws-neuronx-dkms 2.31.8.0，aws-neuronx-tools 2.33.38.0
- Python 3.12.3，venv `/opt/aws_neuronx_venv_torch_neuronx_2_14_0`：torch 2.14.0，torch_neuronx 2.14.3.0.1，nki 0.7.0，numpy 2.5.4，opencv 5.0.0
- 模型权重：`model.safetensors`（不包含在本仓库，用 `H3_WEIGHTS` 指定路径）

```bash
git clone https://github.com/qingzwang/Trn-project-other.git && cd Trn-project-other/h3vae-240p-trn2/code
export PATH=/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin:/opt/aws/neuron/bin:$PATH
export H3_MM=tf32                                                         # TF32 kernel（backend 也会默认设成 tf32）
export H3_WEIGHTS=/path/to/model.safetensors       # 官方权重
export TORCH_NEURONX_NEFF_CACHE_DIR=$HOME/neff_cache_tf32                 # NEFF 缓存目录（首次为空会触发编译）
export H3_DATA_240P=/path/to/data_240p/vae/240p                           # 500 条 240p mp4
export H3_LOG_DIR=$HOME/logs; mkdir -p $H3_LOG_DIR
```

逻辑核编号：第 N 张卡 = 核 4N … 4N+3。

### 5.2 编码一条视频

```bash
python h3_encode.py --input clip.mp4 --out moments_tiled.pt --core 0                 # 官方分 tile
python h3_encode.py --input clip.mp4 --out moments_full.pt  --core 0 --full-frame    # 整帧
```

输入：mp4，或 `(F, H, W, 3)` uint8 RGB 的 npy，H、W 为 16 的倍数。输出：`(48, T', H/16, W/16)` float32，前 24 通道 mean，后 24 通道 logvar。
第一次遇到新形状会编译 NEFF（见 1.3）。

### 5.3 预编译（建议先做，避免压测时每个 worker 重复编译）

```bash
# 分 tile 的 10 个形状（T×tile高×tile宽）
i=0; for s in 17x224x256 17x240x256 17x256x224 17x256x240 17x256x256 5x224x256 5x240x256 5x256x224 5x256x240 5x256x256; do
  python tools/precompile.py $i $s > $H3_LOG_DIR/pre_tiled_$i.log 2>&1 & i=$((i+1)); done; wait

# 整帧的 24 个形状（12 种分辨率 × T=17、5）
i=0; for hw in 224x384 224x416 240x320 240x432 256x384 256x448 288x288 320x240 320x288 416x224 432x240 448x256; do for t in 17 5; do
  python tools/precompile.py $i ${t}x${hw} > $H3_LOG_DIR/pre_full_$i.log 2>&1 & i=$((i+1)); done; done; wait
grep -h "^SHAPE" $H3_LOG_DIR/pre_*.log      # 每个形状的编译时间与单段耗时（对应 1.3 的表）
```

### 5.4 吞吐（对应第 1 节）

```bash
# 单卡（第 8 张卡 = 核 32–35）：纯设备 + 端到端 + 单 clip 串行耗时
./run_card240.sh tiled 32          # -> $H3_LOG_DIR/card240_tiled.{log,json}
./run_card240.sh fullframe 36      # -> $H3_LOG_DIR/card240_fullframe.{log,json}
grep "^\[bench\]" $H3_LOG_DIR/card240_tiled.log

# 整机 16 卡（先分 tile，再整帧；同时采样显存）
./run_node240_all.sh               # -> $H3_LOG_DIR/node240_{tiled,fullframe}/NODE_SUMMARY.txt, mem_node240_*.json
```

- `run_node240.sh <tiled|fullframe> <起跑延时秒> <每卡解码进程数>`：延时要覆盖预热（分 tile 约 300 s，整帧约 3300 s），否则各卡起跑不同步
  （汇总里打印 16 卡同时运行的时间占比）。
- 日志里 `[bench] pure device encode` / `end-to-end` / `SERIAL latency run` 三行分别对应纯编码、端到端、单 clip 耗时；JSON 里有每条 clip 的耗时。
- 压测进程被 kill 后，`spawn` 出来的 worker 可能残留并占着核（报 `cores busy, ret=-16`），需要按 PID 清掉。

### 5.5 精度：TF32 对 FP32（可在任意视频上做）

`$CLIPS` 是一个放测试视频（mp4，或 `(F, H, W, 3)` uint8 RGB 的 npy，H、W 为 16 的倍数）的目录。

```bash
CLIPS=/path/to/clips; OUT=$HOME/h3_acc
# TF32 kernel（4 个核并行）
for i in 0 1 2 3; do python tools/encode_dir.py $CLIPS $OUT/tf32_tiled --core $i --shard $i/4 & done; wait
for i in 0 1 2 3; do python tools/encode_dir.py $CLIPS $OUT/tf32_full --full-frame --core $i --shard $i/4 & done; wait
# 同一套 kernel 的纯 FP32 版本（独立缓存目录，首次会重新编译）
for i in 0 1 2 3; do tools/run_fp32_kernel.sh python tools/encode_dir.py $CLIPS $OUT/fp32_tiled --core $((4+i)) --shard $i/4 & done; wait
for i in 0 1 2 3; do tools/run_fp32_kernel.sh python tools/encode_dir.py $CLIPS $OUT/fp32_full --full-frame --core $((4+i)) --shard $i/4 & done; wait

# latent 误差 + 解码后重建 PSNR（FP32 decoder，CPU；有 GPU 时加 --device cuda）
python tools/tf32_vs_fp32.py $OUT/tf32_tiled $OUT/fp32_tiled --clips $CLIPS --csv $OUT/tiled.csv
python tools/tf32_vs_fp32.py $OUT/tf32_full  $OUT/fp32_full  --clips $CLIPS --csv $OUT/full.csv
```

这里的 FP32 对照是同一套 kernel 关闭 TF32 改标（`H3_TF32=0`）。`tf32_vs_fp32.py` 最后一行 `SUMMARY` 给出 latent 相对误差范围和
重建 PSNR 差（PSNR 按整段视频的 MSE 计算）。不加 `--clips` 时只算 latent 误差，不需要 decoder。

自检（同一份代码、同一个 NEFF 重新编码应逐位一致）：

```bash
python tools/check_release.py <clip_frames.npy> <moments_tiled.pt> <moments_fullframe.pt> 0
# 期望：两行 CHECK，rel_fro 0.000e+00
```

## 6. 结果文件（`results/`）

```
results/throughput/
  single_card/card240_{tiled,fullframe}.{log,json}, mem_card240_fullframe.json     单卡（1.2 节）
  node_tiled/, node_fullframe/   card0..15.{log,json}, NODE_SUMMARY.txt, mem_node240_*.json   整机（1.1 节）
  node_fullframe_run1_partial_overlap/                                              整帧第一次整机测试（起跑未对齐）
  kernel_precompile/fullframe_24_shapes_cold_compile.txt                            每个形状的冷编译时间与单段耗时
results/accuracy/
  real_video_trn2_vs_gpu/trn_vs_gpu.json  21 条公开测试序列：Trn2 TF32 vs GPU 官方 FP32（第 2 节）
```

没有放进仓库的内容：latent（`*.pt`，约 400 MB）、重建帧（`*.npy`，约 2.8 GB）、对比视频和截图。用第 5 节的命令可以重新生成。

## 7. 已知限制

- 整帧方式每种帧分辨率需要一个 NEFF，新分辨率首次出现要编译 6–10 分钟；整帧 worker 预热长（约 26–40 分钟），主要是 NKI trace 时间。
- 整帧单 NEFF 对宽帧效率偏低（17×240×432 约 210 ms/段，转置后的 17×432×240 约 149 ms/段）。
- 480p / 720p 的整帧编码用 `backend_wide.py` 的窗口化方案，吞吐没有优于分 tile；不在本项目 240p 的结果范围内。
- 只做了视频 VAE 的 encoder；音频 VAE 未涉及。

## 8. 相对原始版本的改动

- `backend_nki.py`：在导入 kernel 之前 `os.environ.setdefault("H3_MM", "tf32")`。原来 kernel 模块的默认值是 fp16，而 backend 的默认值是 tf32：
  没有显式 `export H3_MM=tf32` 时（例如直接跑 `tools/precompile.py`），backend 的 TF32 断言能通过，kernel 却会用 fp16 操作数。
  第 1、2 节的结果都是通过设置了 `H3_MM=tf32` 的脚本跑的，不受影响。本仓库里这个改动没有在硬件上重新跑过（只做了语法检查）。
- 默认路径从固定的用户目录改成 `$HOME` / `~`（`H3_WEIGHTS`、`H3_DATA_240P`、`H3_LOG_DIR` 等环境变量的用法不变）。
- 增加 `tools/make_z.py`、`tools/encode_dir.py`、`tools/run_fp32_kernel.sh`、`tools/tf32_vs_fp32.py`（通用的 TF32 / FP32 精度对比流程）；
  去掉了评测专用脚本、生成对比视频的脚本和所有图片、视频、latent、重建帧；吞吐 JSON 里去掉了逐条 clip 的耗时 / 时长列表（汇总统计保留）。
