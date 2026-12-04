# 第一篇道路提取论文的最快可验证路线

更新日期：2026-11-30。本文件用于第一次论文写作。研究假设和实验计划已经写出，所有待测结果必须等真实数据实验后填写。

2026-12-04 进展见[自主实验结果](../experiments/2026-12-04_autonomous_results.md)。已完成数据准备、分割训练与独立测试，以及真实骨架端点条件下的路线排序诊断。本文下列步骤保留为研究路线，概率校准和受控修复仍待执行。

## 论文定位

暂定题目：**面向遥感道路图的路线级可靠性评估与受控连接修复**

英文工作题目：**Route-Level Reliability Estimation for Controlled Road Graph Repair in Satellite Imagery**

核心问题：道路分割图中两个端点看起来都像道路，模型能否可靠判断它们之间的连接是否真实存在？能否据此修复断路，同时避免把交叉但不相连的道路错误接通？

选择一个窄问题作为第一篇的起点。先沿用现有 Seg-Road 分割模型，通过图分析和轻量校准研究连接判断。第一版只在 H1、H2 得到独立测试支持时继续做修复实验。创新主张应落在经校准的路线级可靠性和修复风险控制，不能声称图搜索、边概率或一般置信度引导是首次提出。

## 2025—2026 年必须参照的论文

| 论文 | 写作时重点学习 | 对本研究的约束 |
| --- | --- | --- |
| [SAM-Road++，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_Towards_Satellite_Image_Road_Graph_Extraction_A_Global-Scale_Dataset_and_CVPR_2025_paper.pdf) | 数据集、图预测、跨地区实验组织 | 已有边连接概率预测 |
| [DiffRoad，IEEE TGRS 2026](https://doi.org/10.1109/TGRS.2026.3687930) | 分割与拓扑指标如何共同报告 | APLS/TOPO 已是常见评估 |
| [FDMamba，GIScience & Remote Sensing 2026](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2691462) | 频域与空间域联合建模、图级对照 | 换主干并非最快切口 |
| [SCT-Net，IEEE JSTARS 2026](https://doi.org/10.1109/JSTARS.2026.3736435) | 三数据集评估、IoU/clDice、效率消融 | 单纯改进采样或 IoU 竞争很激烈 |
| [Occlusion-Aware Topology Refinement，Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/18/3173) | 置信度、遮挡、拓扑损失与域外实验 | 泛泛的置信度引导连接已经出现 |
| [Topology-Aware Graph Refinement，IJGI 2026](https://www.mdpi.com/2220-9964/15/5/208) | 分数和方向约束下的路径修复 | 路径搜索修复已有先例 |
| [Topology-Aware Post-Processing，IGARSS 2026](https://doi.org/10.1109/IGARSS60577.2026.11731093) | 简洁后处理方法与断点对照 | 只连断点不足以体现新意 |

方法源头仍需引用 [Seg-Road 2023](https://www.mdpi.com/2072-4292/15/6/1602)、[SAM-Road 2024](https://openaccess.thecvf.com/content/CVPR2024W/SG2RL/html/Hetang_Segment_Anything_Model_for_Road_Network_Graph_Extraction_CVPRW_2024_paper.html)、[clDice 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html) 和 [概率校准 2017](https://proceedings.mlr.press/v70/guo17a.html)。新近论文负责定位竞争，早期论文负责说明方法来源。

## 最短的实验顺序

1. 恢复数据、划分文件和 checkpoint。先核实真实分割图是否可重现。此工作区目前无 `data/` 和 `runs/`。
2. 保存每张图阈值化前的概率图。固定端点匹配容差、四或八邻接、骨架化方式和图构建程序。
3. 从预测图生成候选端点对，再根据真实图赋连通标签。训练、校准、测试按地区分开，候选生成规则在三部分保持一致。避免仅从真实图抽端点导致推理分布错位。
4. 对比端点最低分、直线路径均分、最大瓶颈路径分数。先报告连接平均精度、Brier 分数和可靠性图。若最大瓶颈分数没有稳定收益，及时改题。
5. 在上述得分有效后拟合轻量分类器并校准，再做候选缺口修复。与固定阈值、方向约束修复和现有图修复方法比较 APLS、TOPO-F1、假捷径数量、IoU 和耗时。
6. 至少做一套跨地区或跨数据集检验，并按遮挡、交叉口、窄路展示失败案例。

现有 `code/predict.py` 增加了可选的 `--probability-output` 参数。它保存模型输入网格上的二维 `.npy` 道路分数图，坐标与模型输入大小一致；二值掩码仍由 `--output` 保存。恢复权重后，可在原预测命令中追加：

```text
--probability-output runs/probe/sample_probabilities.npy
```

对已保存的分数图，用 `code/route_confidence.py` 的 `--probability-npy`、`--start-row`、`--start-column`、`--end-row`、`--end-column` 和 `--connectivity 4` 计算 `endpoint_score` 与 `route_score`。两个分数都是原始道路分数的函数。`route_score` 是端点保持连通的最高阈值，不能直接称为真实连接概率。主实验还需要批量生成端点对、赋真实图标签，以及独立校准和测试协议。

## 写作顺序

先完成实验协议与空表，再写方法和相关工作，真实结果出来后写结果与讨论，最后写摘要和结论。这样第一稿每句话都有可核对的依据。

论文正文可按以下章节展开：引言；相关工作；方法；实验设置；结果与消融；讨论与局限；结论。最重要的图是“像素预测—候选连接—路线可靠性—受控修复”的流程图。最重要的表是连接分类、图级评估、消融和跨地区泛化四张表。

## 投稿前的判断

若只得到合成图案例或小幅 IoU 改进，尚不足以支撑“拓扑可靠性”贡献。若独立测试证明连接概率校准更好、在固定假捷径率下找回更多真连接，并改善 APLS/TOPO-F1，则可形成一篇集中讨论道路图可靠性的实证方法论文。期刊和篇幅在结果及目标读者明确后再选。
