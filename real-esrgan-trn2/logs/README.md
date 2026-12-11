# logs 索引

README 表格对应的主要结果文件（其余 `*.log` 是调优过程中各次实验的原始输出，文件名即实验配置）。

| 文件 | 内容 |
|---|---|
| `final.jsonl`, `final_bench_stdout.txt`, `final_*.log` | 端到端结果表（当前默认：fp16，tile 148 / pad 10，NKI RRDB + NKI 尾部） |
| `final_160_16.jsonl`, `final_bench_stdout_160_16.txt` | 同上，tile 160 / pad 16（加尾部优化后） |
| `final_before_tail.jsonl`, `before_tail_*.log` | 同上，tile 160 / pad 16，加尾部优化之前 |
| `throughput_148_10.jsonl` / `.log` | 10 分钟持续吞吐（当前默认） |
| `throughput_tail.jsonl`, `throughput_160_16.jsonl` | 持续吞吐，160 / 16，加尾部优化后 |
| `throughput.jsonl`, `throughput_t160_fp16*.log` | 持续吞吐，160 / 16，加尾部优化前（batch 1 / 2） |
| `l40s_throughput_148_10.jsonl` | L40S 1 / 2 / 4 个模型，148 / 10，尾部裁剪开 / 关 |
| `l40s_throughput.jsonl` | L40S，160 / 16，不裁剪（旧对比） |
| `test_148_10.log`, `test_neuron_tail.log` | Neuron 精度测试（PSNR 等） |
| `seam_quality.log` | 切 tile 与整图推理的差异、接缝跳变（CPU fp32） |
| `tile_after_tail.jsonl`, `tile_after_tail_*.log` | 各 tile / pad 配置的端到端耗时 |
| `probe_tail_v2.log`, `tail_*.log`, `nki_tail_v1.log` | 尾部各实现的单核对比；NKI 尾部 kernel v1 |
| `nki_rrdb_v*.log`, `probe_nki_net.log` | NKI RRDB kernel 各版本 |
| `nki_mm_bench.txt` | TensorE matmul 微基准（含 float32r 失败记录） |
| `sw_*.log`, `flags_*.log`, `e2e*.log/jsonl`, `wrap_*.log` | 编译 flag / LNC / batch / 图内前后处理的调优扫描 |
| `batch_nki_fp16_b*.log` | batch 1/2/4/8 单核对比 |
| `diag_recompile.log` | dynamo 缓存竞争导致重编译的诊断 |
