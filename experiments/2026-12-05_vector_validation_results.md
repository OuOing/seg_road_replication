# WildRoad 验证图准备结果

完整 Massachusetts 模型训练在另一进程继续运行，本步骤没有启动第二个 GPU 模型。按 [准备计划](2026-12-05_vector_validation_plan.md) 完成单个验证包下载，大小 624122533 字节、固定版本与作者 LFS SHA-256 均相符。未下载 WildRoad 测试划分。

安全提取和受限反序列化后，取得 33 对原始验证影像和坐标邻接图，共 24098 个节点、24115 条去重无向边。原始邻接表均对称，没有自环；转换后的全部节点与边已经逐图对照原始标注，保留原有几何和拓扑。

通过作者裁块代码及图像叠加确认原始坐标为行、列。33 图中 32 图所有节点位于图像内；`data158` 有一个节点 `[562.6558, -1.7515]`，越过左边约 1.75 像素。没有静默裁剪、删除或夹取这个点。后续若需裁块，必须另行明确边界几何与新增节点规则，避免改变真实图后又把它当作原始基准。

![原始验证影像及真实图叠加](results/2026-12-05/wildroad_validation/ground_truth_preview.jpg)

预览为固定排序第一幅验证图 `data154`，仅作缩小显示和坐标核查。来源为 WildRoad，Guan 等，数据卡标注 CC BY 4.0；[论文](https://arxiv.org/abs/2512.10416)、[作者数据仓库](https://huggingface.co/datasets/guanxiaofei/WildRoad)。图中叠加的是真实标注，没有模型预测。

完整本地影像、原始图和转换 JSON 保存在 `data/wildroad_validation/`。公开的小型清单、逐图统计和预览见 [检查记录](results/2026-12-05/wildroad_validation/inspection.json)。这只完成了数据准备，尚未生成本项目的模型图、官方 APLS、TOPO 或跨域泛化结论。

阅读作者标签生成代码还确认，它使用有局部停止条件与深度上限的 BFS 生成连接标签，不能简化成同一全局连通分量判断。后续借鉴方式见[标签区别笔记](../notes/12_reachability_edge_and_path_labels.md)。
