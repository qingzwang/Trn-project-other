# Trn-project-other

AWS Trainium 上的各类项目，每个项目一个文件夹，各自的 README 里有代码说明、结果和复现步骤。

| 项目 | 说明 |
|---|---|
| [real-esrgan-trn2](real-esrgan-trn2/) | Real-ESRGAN 超分辨率在 trn2 上的实现（torch-neuronx 2.14 原生后端 + NKI kernel），含与 NVIDIA L40S 的吞吐对比 |
| [h3vae-240p-trn2](h3vae-240p-trn2/) | H3 视频 VAE encoder 在 trn2.48xlarge 上的 240p 实现（融合 NKI 卷积 kernel，TF32），吞吐与精度对齐结果 |
