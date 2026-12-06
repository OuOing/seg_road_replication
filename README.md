# 道路提取复现与连接可靠性研究

本仓库记录 SegRoad 学习、模型复现和路线置信度探索。最新真实实验使用 Massachusetts 道路影像，扩充至 256 张分割训练源图，另取 64 张独立训练源图用于冻结特征连接头。验证 14 张、测试 49 张原图按源图分开。

截至 2026-12-04，扩充分割模型测试 IoU 为 0.5455、F1 为 0.7059。路线证据有一定连接排序收益，现有标量分类器尚未通过既定误连筛选条件。后续探索已经查看过测试结果，不能视为封闭最终测试。局部骨架路径指标不等同于官方 APLS/TOPO。

学习入口见 [学习目录](notes/README.md)，论文定位见 [连接可靠性研究进展](notes/10_connection_reliability_and_publication.md)，正文见 [研究草稿](manuscripts/road_graph_reliability_draft.md)。实验顺序及真实结果见 [初始训练报告](experiments/2026-12-04_autonomous_results.md)、[预测端点报告](experiments/2026-12-04_predicted_endpoint_results.md) 与 [扩充阶段报告](experiments/2026-12-04_expanded_study_results.md)。

九组冻结视觉连接头已完成，完整统计与修复筛选失败见 [2026-12-05 结果报告](experiments/2026-12-05_visual_connection_results.md)。路线特征提供排序增益，视觉相对标量的增益区间包含零，尚未获得安全修复证据。

后续已准备完整官方训练划分 1108 张源图和 9972 个训练裁块。因历史分割权重在本地缺失，本轮显式建立从头训练的全量基线，具体设置及调整见 [完整训练计划](experiments/2026-12-05_full_training_plan.md)。[运行摘要与学习曲线](experiments/results/2026-12-05/full_1108/run_summary.md)便于阅读，[机器快照](experiments/results/2026-12-05/full_1108/snapshot.json) 的 `training_complete` 字段区分数据准备完成和训练完成；它们是导出时的历史状态，不会随本地作业实时变化。

训练期间已准备 WildRoad 的 33 对原始验证影像和矢量道路图，检查结果见 [矢量验证数据报告](experiments/2026-12-05_vector_validation_results.md)。该步骤只完成标注准备，尚未形成跨域模型评价。

数据、权重和特征缓存位于本地 `data/`、`runs/`，不进入 Git。可核查的小型清单、参数、指标和源图编号保存在 [结果目录](experiments/results/2026-12-04/expanded_study)。完整分割训练仍需要准备数据和前阶段权重，单独克隆代码不会自动取得训练成果。

使用 Python 3.12 和 CUDA PyTorch 运行。已实际验证的包版本记录在结果目录的 `environment.json`，新机器需按自身 CUDA 和操作系统安装对应 PyTorch。主要研究依赖包括 numpy、pillow、scipy、scikit-image、scikit-learn、matplotlib、networkx、shapely 和 joblib。

```powershell
python -m unittest discover -s code -p "test_*.py"
python code/audit_research_data.py
python code/export_research_results.py
```

后两条需要已有实验数据与结果。训练和评估脚本的参数可通过 `--help` 查看，阶段编排脚本中的数据位置和预算已经固定，重跑前应先读对应实验计划。
