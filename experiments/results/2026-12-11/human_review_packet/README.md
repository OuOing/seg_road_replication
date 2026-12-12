# 人工复核材料：尚未有人完成标注

已准备7个既有极端见证、5个不同源文件的14张本地图，以及A/B两位复核者各两阶段的空白CSV。`human_reviews_completed=0`。病例来自有目的的反例选择，不用于估计总体错误率；不同源文件也不等于已证实地区独立。

原影像及裁剪只在本地 `runs/human_review_packet/`，不随Git上传。清单见 [manifest.json](manifest.json)，研究者对应表见 [researcher_key.json](researcher_key.json)。给复核者准备材料时，先不提供对应表、原论文中的损失数值和模型分数。

## 实际复核顺序

1. 两位实际复核者独立工作，填写自己的真实复核者标识。
2. **影像阶段**：只看`Rxx_image.jpg`，填写对应`reviewer_A_image.csv`或`reviewer_B_image.csv`。红线是候选路径，A/B是端点；不提供模型分数或计算损失。先记录此阶段结论并保留文件副本/SHA，再进入下一阶段。
3. **图结构阶段**：再看`Rxx_graphs.jpg`，绿色为原参考图，蓝色为原预测图，红色仍为候选。填写自己的`*_graph.csv`，不要覆盖第一阶段记录。
4. 记录分歧与无法判断的理由。后续裁决另建记录，不覆盖两位原始意见。

图结构阶段会显示GT，并不是对GT盲化；病例也不是随机样本。只能称“隐藏模型名和分数的分阶段复核”，不能称为完整双盲或独立地区实验。

## 字段与允许值

| 字段 | 含义 | 允许值 |
|---|---|---|
| image_sufficient | 影像是否足够支持当前连接判断 | yes / no / uncertain |
| candidate_geometry_support | 红线是否有可见道路几何支持 | yes / no / uncertain |
| candidate_topology_support | 影像能否支持A到B按该候选连接 | supported / unsupported / uncertain |
| gt_topology_plausible | 可见GT连接是否与影像相容 | yes / no / uncertain |
| baseline_error_visible | 原预测图是否有明显可见错误 | yes / no / uncertain |
| endpoint_identity_issue | 是否怀疑端点/道路身份匹配有问题 | yes / no / uncertain |
| evidence_notes | 具体依据、疑点及缺失证据 | 必填自由文本 |

俯视影像不能总是确定转向许可、跨层关系或实际通行。不能确定时填`uncertain`，不得把它算成正确或错误。若GT可疑，也不能直接把模型判为正确。表格保持空白是未复核，不是负标签。

上下文只显示候选两端约100米周边，不覆盖全部长距离路线；路由损害数值仍来自既有固定GT/匹配反事实。需要更大范围或其他独立资料时记录缺口。两阶段图均使用冻结坐标和同一候选，图中未显示人审预判。

本材料由脚本辅助准备，AI的图像检查不计入两位实际复核者。完成后才可报告人工结论、一致率或分歧数；不能把7个挑选反例的结果推广为总体错误比例。
