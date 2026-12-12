# 参考文献与已有论文的写作对照

核对日期：2026-12-12。原正文11项参考保持编号，编辑更新另补第12项Seg-Road来源；本轮核对作者/出版方页面及仓库四篇PDF的首页信息。下面区分书目信息、方法定位和本研究实际复现，不将最近发表论文的表格成绩混入本实验。

## 当前参考的核对范围

| 编号 | 来源与已核对事实 | 写作中的作用 |
|---|---|---|
| 1 | [SAM-Road](https://arxiv.org/abs/2403.16051v3)，Congrui Hetang等，2024；页面注明CVPR2024相关Workshop接收 | 原图模型与连接预测来源；不是本研究新架构 |
| 2 | [SAM-Road++](https://arxiv.org/abs/2411.16733v1)，Pan Yin等；[CVPR2025页面](https://openaccess.thecvf.com/content/CVPR2025/html/Yin_Towards_Satellite_Image_Road_Graph_Extraction_A_Global-Scale_Dataset_and_CVPR_2025_paper.html) | 节点训练/推理错位和extended-line已有先例 |
| 3 | [Guo等](https://proceedings.mlr.press/v70/guo17a.html)，ICML2017，PMLR70:1321–1330 | 概率校准的基础，不因年代早删除 |
| 4 | [RoadGIE](https://arxiv.org/abs/2605.26862v1)，Chenxu Peng等，2026；作者提供CVPR2026补充材料 | 大规模道路分割/交互连通性背景，与保留原身份矢量事件区分 |
| 5 | [Conformal Risk Control](https://arxiv.org/abs/2208.02814v4)，Angelopoulos、Bates、Fisch、Lei、Schuster；2022首稿、2025修订 | 作为风险控制条件来源；当前未建立其部署假设 |
| 6 | [MaGRoad项目](https://github.com/xiaofei-guan/MaGRoad)，原稿保留固定revision765c8786… | WildRoad与指标实现来源；本项沿用既有固定源码证据，不声称新下载核验全部仓库 |
| 7 | [固定SAM-Road++加载器](https://github.com/earth-insights/samroadplus/blob/44c6e7bcdabf1abb0bcf84c75194dc9a48731bf2/dataset.py) | 原始编号角色与train+val加载行为；本项沿用既有固定源码审查 |
| 8 | [LineGraph2Road](https://arxiv.org/abs/2602.23290v3)，Wei、Jing、He、Suckale；2026-12-05修订 | 结构推理与立交处理已有先例，不将图上下文泛称为创新 |
| 9 | [Citraro、Kozinski、Fua](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123730698.pdf)，ECCV2020 | 道路图指标不一致与错误敏感性先例 |
| 10 | [Beyond Endpoints / MaGRoad](https://arxiv.org/abs/2512.10416v3)，Wenfei Guan等；2025首稿、2026-03-08修订 | 路径中心推理已有先例；正文已与仅作数据引用的项目条目区分 |
| 11 | [遮挡感知拓扑细化](https://www.mdpi.com/2072-4292/18/18/3173)，Lingxin Xu等，Remote Sensing18(18):3173，2026-09-15 | 置信度自适应采样/困难样本已存在，本文需落到事件与编辑后果 |
| 12 | [Seg-Road](https://www.mdpi.com/2072-4292/15/6/1602)，Jingjing Tao等，Remote Sensing15(6):1602，2023 | 本地像素/PCS管线的原方法来源；与路径事件区分，不声称全原基准或原权重复现 |

这不是穷尽性系统综述，也不对全部相关工作作复现声明。arXiv引用使用明确版本可固定本轮阅读内容；后续若改为正式出版版本，要核对该版本具体内容，而非仅改年份/刊名。

## 仓库四篇论文能借鉴什么

这些论文是否由本项目实际作者共同撰写，仍须实际团队确认；不从共同作者名字推断本项目作者资格。

| 仓库论文 | 已核对元数据 | 借鉴方式及与本稿边界 |
|---|---|---|
| Seg-Road | Jingjing Tao等，Remote Sensing2023，15(6):1602；[出版页](https://www.mdpi.com/2072-4292/15/6/1602) | 学习Transformer/CNN与像素连接结构的动机组织；PCS和全局路径/图编辑事件应明确分开。本稿的本地像素管线不冒称原论文全部发表成绩已重现 |
| SegRoadv2 | Zhengbo Yu等，International Journal of Digital Earth2025，18(1):2480267；[出版页](https://www.tandfonline.com/doi/full/10.1080/17538947.2025.2480267) | 学习总体架构、模块消融、不同数据集结果的叙事；本研究是受控事件诊断，不应照搬架构方法稿的贡献句式 |
| DiffRoad | Zhengbo Yu等，本地PDF首页为IEEE TGRS64，2026，文章号3001718，DOI10.1109/TGRS.2026.3687930 | 学习图级与像素级结果并列、效率和失败情况呈现。DOI落地页在本轮工具中未能访问，书目信息以已有本地PDF为证，不写成已在线确认 |
| FDMamba | Zhengbo Yu等，GIScience & Remote Sensing2026，63(1):2691462，2026-06-19上线；[出版页](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2691462) | 学习机制假设、消融和计算成本对应；不能仅因同属拓扑感知道路提取，就把其频域/状态空间建模等同于本稿的连接事件概率 |

只借鉴结构与核查方式，不复制正文、图或表。局部分数、发表年份或作者关系均不能替代统一数据/候选/事件/图指标下的实际比较。

## 当前稿件适合怎样继续写

引言先说明连接分数对应的事件可能不同；事件定义写出样本、标签、分母与米制单位；先报告完整冻结比较，再解释同K碎图、单边功能反例、覆盖限制和后加OOD诊断。最后讨论可推广性与尚未完成的人工核查。

最强的已有贡献是固定候选、原图和匹配总体下可重放的事件分离证据。标准BFS、Dijkstra、并查集、logistic或存储块增量交付均不作为算法创新。若未来写新修复方法，必须另行固定联合事件监督与未查看来源；不能将当前13图继续调参后重命名最终测试。

原Seg-Road实际来源引用已作为第12项补入正文，并明确本地像素管线的实现/训练边界。正式投稿仍须按目标刊统一格式，并由人类作者核对与团队既有工作的具体差异。编辑补充没有修改六表、模型、标签或科学分数。
