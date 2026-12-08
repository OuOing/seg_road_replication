# 2025–2026 定向检索与当前创新边界

2026-12-08 补充定向检索，重点为道路图、连接置信度、结构损害及概率解释。以下均有作者/出版方原始页面；这不是覆盖全部文献的系统综述，发表年份也不等于代码或权重已经可用。

| 工作 | 已核对的相关内容 | 对本项目的具体影响 |
|---|---|---|
| [LineGraph2Road，2026](https://research.google/pubs/linegraph2road-structural-graph-reasoning-on-line-graphs-for-road-network-extraction/) | 在线图上结构推理，显式建模立交 | 路径结构和立交头已有先例，不能按首创表述 |
| [Occlusion-Aware Topology Refinement，2026](https://www.mdpi.com/2072-4292/18/18/3173) | 基于置信度的遮挡上下文、节点重采样与域外阈值诊断 | 需区分阈值调整、候选对齐与预测概率的事件定义 |
| [Road Network Vectorization With Geometric Enforcement，2026](https://isprs-annals.copernicus.org/articles/XI-2-2026/429/2026/) | 基础模型加几何算法构造平面图 | 几何质量保证与原生非平面道路身份是不同假设 |
| [DOGE，2025 预印本](https://arxiv.org/abs/2511.19850) | 用 Bézier 图交替优化几何和拓扑 | 曲线表示和拓扑优化也不能笼统视为本项目新方向 |
| [Multi-hazard road-network criticality，2026-11-06](https://www.frontiersin.org/journals/remote-sensing/articles/10.3389/frsen.2026.1996538/full) | 明确阈值标签只是灾害易损性代理，采用空间分块与 conformal 诊断 | 借鉴代理概率和空间验证的写法；其任务是既有路网的灾害风险 |

道路指标错误敏感性仍需承认 [Citraro 等，ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123730698.pdf) 的先例。年份较早但问题直接相关，不能为了“文献新”删去奠基研究。[SAM-Road++，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_Towards_Satellite_Image_Road_Graph_Extraction_A_Global-Scale_Dataset_and_CVPR_2025_paper.pdf) 已处理训练/推理节点采样差异。

当前较明确的研究对象是：在节点身份和物理尺度明确的条件下，区分直接查询、指定路径支持和新增功能损害，检查分数究竟对应哪个事件。已有证据包括相同端点 34.60% 的标签差异、原生 18392 查询的概率/排序分离，以及固定加边下的控制覆盖敏感性。标准 BFS、Dijkstra、并查集和 logistic 本身不构成方法创新。

下一步三头部对照的意义在于隔离目标与候选来源；只有在相同节点生成器和预算下出现可重复增益，并经过角色外与功能损害评价，才有理由形成方法论文主张。若没有增益，应保留为评估研究的负结果，不堆叠模块或把重命名当创新。当前缺少独立地区确认和真实转向标注，不能给出发表概率数字或承诺投稿成功。
