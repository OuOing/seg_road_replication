# 预处理核查与固定尺度匹配结果

## 作者实现核查

本次固定核查 MaGRoad commit `765c8786d756e0b63d5385e3ddcc44f05e1dfa5f`，不是仅凭 README 推测。

| 项目 | 核查结果 | 对本研究的影响 |
|---|---|---|
| 影像物理分辨率 | 作者论文表一给出 Massachusetts 1.0、WildRoad 0.3 米/像素 | 原生像素窗口的物理视野不同 |
| 作者 RGB 输入 | 数据加载器 OpenCV BGR 转 RGB，浮点值仍为 0—255；模型内部减均值再除标准差 | 不能将作者 SAM 归一化套在本项目 RGB/255 模型上 |
| 作者窗口 | 配置 PATCH_SIZE=1024，INFER_BATCH_SIZE=8 | 不能直接照搬到本机八 GB 显存并承诺可运行 |
| 作者训练划分 | WildRoad 加载器在 is_train 时合并 train_patches 与 val_patches | 不能假定发布权重在这 33 张验证源图之外训练 |
| 发布模型 | README 提供 WildRoad 的 Google Drive 入口 | 本次没有下载、加载或运行作者权重，实际权重训练清单尚未确认 |

依据：[论文表一](https://arxiv.org/html/2512.10416v3#S2.T1)、[RGB 读取与训练集合](https://github.com/xiaofei-guan/MaGRoad/blob/765c8786d756e0b63d5385e3ddcc44f05e1dfa5f/datasets/wildroad.py#L445)、[模型内归一化](https://github.com/xiaofei-guan/MaGRoad/blob/765c8786d756e0b63d5385e3ddcc44f05e1dfa5f/model.py#L617)、[窗口配置](https://github.com/xiaofei-guan/MaGRoad/blob/765c8786d756e0b63d5385e3ddcc44f05e1dfa5f/config/toponet_vitb_1024_wild_road.yaml)、[发布权重入口](https://github.com/xiaofei-guan/MaGRoad/blob/765c8786d756e0b63d5385e3ddcc44f05e1dfa5f/README.md#-model-zoo)。

发现训练代码合并验证数据，不等于已经证明每份发布权重的实际训练来源；这里采用保守研究规则，在核实清单前不将其输出当成独立风险校准样本。作者权重仍可用于开发期管线核查，但必须标明这种用途。本次未查看测试数据或其标签。

## 同一区域的物理视野匹配

按[固定计划](2026-12-07_scale_match_plan.md)，1667 个 WildRoad 原生像素约对应 500 米，缩放为 512 模型输入像素，实际每输入像素约 0.976758 米；本模型训练输入约为 0.9765625 米。保持三个既有 1024×1024 评价区域、原始中心线、四个原生像素容差与阈值 0.7 不变。只运行三个窗口，不训练，也不搜索倍率或阈值。

| 指标 | 原生窗口诊断 | 物理视野匹配后 |
|---|---:|---:|
| data154 标注中心线覆盖 | 0/896 | 0/896 |
| data155 标注中心线覆盖 | 193/193 | 193/193 |
| data156 标注中心线覆盖 | 0/2254 | 0/2254 |
| 合并中心线覆盖 | 193/3343，5.77% | 193/3343，5.77% |
| 预测骨架近标注比例 | 189/1014，18.64% | 95/189，50.26% |

后一比例上升伴随骨架数量明显减少，受到支持的骨架像素反而由 189 降到 95。不能只报道 50.26% 就声称道路检测改善；它也不是正式精确率。这一次匹配没有恢复缺失的中心线覆盖，尚不支持将失败简单归因于尺度，也没有解决连接置信度问题。

![同一区域，物理视野匹配后的冻结预测](results/2026-12-07/wildroad_scale_match/preview.jpg)

图像与标注来源 WildRoad / Guan 等，数据卡 CC BY 4.0。数值与区域坐标见[机器记录](results/2026-12-07/wildroad_scale_match/summary.json)。概率保留本地 `runs/wildroad_scale_match/`。这是看过前次验证结果后的后续探索，尺度、上下文与插值共同改变，不是独立确认实验、单因素因果消融、APLS/TOPO 或修复评价。

## 后续执行约束

不继续对三个已查看区域进行阈值/倍率搜索。不要直接用作者已可能见过的验证数据证明风险保证。下一步若建立 WildRoad 模型对照，应先确认发布权重来源与可运行环境；若来源不能确认，则其结果只作开发诊断。正式校准和最终确认需要模型与规则拟合之外的源图，不能从已合并的训练集合中补取。测试集继续保持未触碰。
