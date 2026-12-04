# 道路拓扑与置信度文献核查及研究方向

检索日期：2026-11-30。范围为卫星或航拍道路分割、道路图提取、拓扑损失、置信度及校准。检索入口为论文官网、CVF、arXiv、期刊原文和 SpaceNet 官方页面。检索词包括 `road graph extraction confidence calibration`、`road topology uncertainty path`、`road connectivity refinement`、`road segmentation topology loss` 和 `conformal road graph`。以下是与当前设想最直接相关的工作，不代表所有数据库的穷尽检索。

## 已有工作与边界

| 工作 | 已解决的问题 | 对当前设想的限制 |
| --- | --- | --- |
| [RoadTracer (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/html/Bastani_RoadTracer_Automatic_Extraction_CVPR_2018_paper.html) | 用模型引导搜索，直接建道路图 | 图搜索本身不是新方法 |
| [Joint Orientation and Segmentation (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/papers/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.pdf) | 联合方向和分割改善连接 | 加方向先验须与之比较 |
| [clDice (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html) | 针对管状网络的拓扑损失 | 只加骨架损失难构成充分创新 |
| [SAM-Road (CVPRW 2024)](https://openaccess.thecvf.com/content/CVPR2024W/SG2RL/html/Hetang_Segment_Anything_Model_for_Road_Network_Graph_Extraction_CVPRW_2024_paper.html) | 预测道路图节点之间的边存在概率 | 单纯预测边概率已有先例 |
| [SAM-Road++ (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Yin_Towards_Satellite_Image_Road_Graph_Extraction_A_Global-Scale_Dataset_and_CVPR_2025_paper.html) | 扩展线特征解决遮挡，提出大规模图数据集 | 需与强图模型及跨地域评估接轨 |
| [Graph-Based Connectivity Refinement (2026)](https://www.mdpi.com/2220-9964/15/5/208) | 用语义分数、方向约束和图搜索修复连接 | 分数引导路径修复已有工作 |
| [Occlusion-Aware Topology Refinement (2026)](https://www.mdpi.com/2072-4292/18/18/3173) | 用置信度调整遮挡特征采样及拓扑训练，另做阈值重校准 | “置信度引导拓扑修复”过于宽泛 |
| [SpaceNet APLS](https://www.spacenet.ai/spacenet-roads-dataset/) | 用图上最短路径评价道路网络 | 拓扑评估必须复用明确版本及参数 |
| [Guo 等 (ICML 2017)](https://proceedings.mlr.press/v70/guo17a.html) | 解释预测分数与真实正确率的校准差异 | 原始 sigmoid 分数不能直接解释为连通概率 |

检索结果表明，研究空位可能是“路线级可靠性如何校准，以及如何用校准后的可靠性决定何时修复或拒绝修复”。这是基于当前检索的判断，需要继续查核各方法正文和代码，不能声称此前无人研究。

## 拟解决的问题

给定影像及预测道路图，针对固定的端点对预测真实图中是否连通，并为修复决策提供可解释的风险。需要同时处理断路和假捷径，因为只补断路可能提高召回却破坏图的最短路径。

第一阶段不训练新主干，保留现有 Seg-Road 输出。对端点对提取三类证据：

1. 路线稳定性：随着阈值升高，两点还能连通到什么程度。最高连通阈值即路径最大瓶颈分数。
2. 图结构：路径长度、绕行比例、端点方向、附近候选路径数量及是否影响大量端点对。
3. 图像与局部连接：路径沿线道路分数和 PCS 分数，以及遮挡区域的图像特征。以上候选特征须逐项消融。

用有标注的训练区域拟合连接分类器，用独立校准区域校准输出概率，用独立测试区域报告结果。标签应来自同一端点匹配规则下的真实道路图。端点候选必须同时包含真连接、断裂缺口和近距离假连接。若端点只由真实图选择，推理时还需测试由预测图产生的端点，以避免训练和推理分布错位。道路交叉但不相连的立交桥尤其需要单独检查。

修复时，只考虑模型提出的候选缺口。在风险约束下选择候选连接，并重新计算全图的 APLS、TOPO-F1 和假捷径数。不能仅凭较低的道路分数就自动补路。

## 可证伪的假设与停止条件

假设 H1：路径最大瓶颈分数比端点分数能更好地区分真实连接和假连接。若在独立测试区的平均精度及校准误差没有改善，应放弃它作为核心贡献。

假设 H2：加入局部 PCS 与路径绕行特征后，在固定假连接率下能找回更多真实断路。若提升仅来自改变全局阈值，应回到阈值基线。

假设 H3：用校准概率约束修复，能在 APLS/TOPO-F1 提升时避免假捷径明显增加。若图级指标不升或跨地区失效，就不能主张方法有效。

## 最小实验矩阵

| 对照 | 作用 |
| --- | --- |
| 固定阈值 Seg-Road | 当前基线 |
| 验证集选阈值 | 排除简单阈值收益 |
| 端点分数、平均路径分数、最大瓶颈分数 | 检验路线证据本身 |
| 温度缩放或单调校准 | 检验概率校准收益 |
| 方向约束与分数引导修复 | 与相关后处理工作比较 |
| clDice 训练或强图模型 | 检验与已有拓扑方法的差距 |

报告像素 IoU/F1、连接平均精度、Brier 分数、可靠性图、APLS、TOPO-F1、假捷径数、推理时间。按道路类别、遮挡和地区分组，并给出失败案例。论文要明确端点匹配容差、邻接方式、骨架化、图构建、APLS/TOPO 参数及阈值选择规则。按地理区域分开训练、校准与测试，避免相邻切片泄漏。

## 当前进展与下一步

目前只有合成图上的路径稳定性验证。此工作区没有 `data/` 和 `runs/`，记录的 DeepGlobe 权重也不存在，因此尚未产生真实数据结果。下一步先取回数据与 checkpoint，保存阈值化前的概率图，建立可复现的端点对和图评估协议，再做 H1。H1 通过后才投入分类器和修复模块。审稿竞争力取决于独立测试、强基线、消融和跨区域结果，不应从概念本身推断发表概率。
