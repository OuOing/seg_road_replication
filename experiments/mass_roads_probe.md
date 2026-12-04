# Massachusetts Roads 首轮真实数据训练

## 数据与模型选择

本机为 RTX 4060 Laptop 8GB。第一轮沿用本仓库小型 Seg-Road，保留 PCS 分支，以便后续研究局部连接证据与路线分数的关系。

数据来自 [作者官网](https://www.cs.toronto.edu/~vmnih/data/)。`code/prepare_mass_roads.py` 从官方 train 随机选 64 张，官方 valid 选全部 14 张，种子 42。原始文件、划分及 SHA256 清单保存在被 Git 忽略的 `data/mass_roads_probe/`。该实验是训练流程和初期学习能力验证，论文的最终结论仍需完整训练划分及独立测试。引用数据时使用 Mnih 2013 年博士论文。

模型参照 [SAM-Road++](https://github.com/earth-insights/samroadplus)，其图节点、边连接分类与评估协议适合后续路线可靠性实验。[Global-Scale](https://github.com/earth-insights/samroadplus) 提供图标注及跨地域研究条件，后续评估需要接入图数据。当前先完成可直接下载的分割训练。

## 命令

在仓库根目录运行，Windows 使用项目虚拟环境。

```powershell
.venv/Scripts/python.exe code/prepare_mass_roads.py
.venv/Scripts/python.exe -u code/train.py --image-dir data/mass_roads_probe/images --mask-dir data/mass_roads_probe/masks --train-list data/mass_roads_probe/splits/train.txt --val-list data/mass_roads_probe/splits/valid.txt --output-dir runs/mass_roads/segroad-s-probe --model-size s --image-height 512 --image-width 512 --epochs 3 --batch-size 2 --learning-rate 0.0003 --seg-pos-weight 5 --pcs-pos-weight 5 --dice-weight 1 --pcs-alpha 0.2 --num-workers 0 --log-interval 8 --device cuda
```

图像和标注按现有数据加载器缩放到 512 x 512，因此本轮不能代表原始分辨率的道路细节质量。初始设置包含 BCE、Dice 及 PCS 损失，后续应保持实验条件一致再做消融。训练状态与指标以运行日志和 checkpoint 为准。

## 2026-12-04 已完成结果

环境为 Python 3.12.16、PyTorch 2.11.0+cu128，CUDA 识别 RTX 4060 Laptop。156 个图像和标注文件已完成读取检查，训练和验证清单无重叠。环境版本清单在 `runs/mass_roads/segroad-s-probe/environment.txt`。

最初三轮训练验证不稳定。从第 2 轮最好权重续训，将学习率改为 0.0001，训练至第 30 轮。其余损失、数据与输入大小保持上述设置。续训命令在前述训练命令上增加 `--resume runs/mass_roads/segroad-s-probe/best.pt --resume-learning-rate 0.0001 --reset-best-on-resume`，将 `--epochs` 改为 30，输出目录改为 `runs/mass_roads/segroad-s-probe-finetune`。

| 验证设置 | 最好 epoch | IoU | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定阈值 0.5 | 29 | 0.1971 | 0.3292 | 0.2335 | 0.5581 |
| 同一验证集选择阈值 0.6 | 29 | 0.2016 | 0.3355 | 0.2817 | 0.4147 |

权重在 `runs/mass_roads/segroad-s-probe-finetune/best.pt` 和 `last.pt`，日志在同目录的 `train.log`，阈值扫描在 `threshold_sweep_val.csv`，汇总在 `summary.md`，预测对照在 `visualizations/comparison_sheet.png`。对照图采用固定阈值 0.5，显示大量亮色地表误检与细路漏检。

这些指标来自 64 张训练子集和 14 张验证图，尚未使用官方独立测试集，不能当作最终泛化结果。路线可靠性研究还需要真实图端点对标签和图指标。下一步优先扩大训练数据并采用原图裁块，减少整幅缩放造成的细路信息损失，再做固定模型上的连接评分比较。

## 原图裁块续训

用 `code/prepare_road_tiles.py` 将每张 1500 x 1500 原图切成九个互不重叠的 500 x 500 块。数据仍为原来的 64/14 张来源图，得到 576/126 个训练/验证块。输入模型时缩放到 512 x 512。图块清单和源图坐标保存在 `data/mass_roads_tiles/manifest.json`。检查确认来源划分无交叉、所有裁块的前景像素数之和与源图一致。

从原最好 epoch 29 权重续训至 epoch 39，学习率 0.0001，其余损失及阈值保持原设置。输出目录为 `runs/mass_roads/segroad-s-tiles`。先在同一裁块验证集评估旧权重，固定阈值 0.5 时 IoU 0.2172、F1 0.3569，结果在 `before_threshold_sweep.csv`。它与之前整图缩放验证指标的差异同时包含评估分辨率变化，因此后续以这组裁块结果作为续训前对照。续训收益还包含额外优化步数，不能单凭此实验宣称裁块策略具有独立因果贡献。

本轮已训练至 epoch 39，最好权重出现在 epoch 37。

| 同一裁块验证集上的设置 | IoU | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| 续训前，阈值 0.5 | 0.2172 | 0.3569 | 0.2636 | 0.5528 |
| 裁块续训后，阈值 0.5 | 0.4318 | 0.6031 | 0.5180 | 0.7218 |
| 裁块续训后，验证选择阈值 0.7 | 0.4436 | 0.6146 | 0.6155 | 0.6138 |

最初运行在第 30 轮结束保存后，下一轮遇到 CUDA illegal instruction 错误。从 `last.pt` 恢复并设置 `CUDA_LAUNCH_BLOCKING=1` 后完成余下九轮，错误未复现。重启会重新设置随机种子，故此次恢复与完全连续训练的采样轨迹可能不同。完整日志分为 `train.log` 与 `resume.log`。

已保存 `best.pt`、`last.pt`、`summary.md` 和 `threshold_sweep_val.csv`。`visualizations_before`、`visualizations_after` 用同一随机种子 42、同样两个验证块和阈值 0.5 绘制前后对照。道路响应改善，但停车场误检、宽度偏差和遮挡区域断裂仍存在。阈值 0.7 是验证集上选择的值，尚未在独立测试集验证。
