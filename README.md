# 道路提取复现与连接可靠性研究

最新完成[两管线13图共同控制补充诊断](experiments/2026-12-12_cross_pipeline_ood_results.md)：2,807共同GT控制、两侧各260条路径；平均路线误差均改善，同时新增错误可达22/227对。26独立分量核对、234距离数值复算和520个既有SAM路径标签核对通过。共同控制仅覆盖约10.4%，这是已查看资料上的后加分析。本轮无训练。英文稿新增5.10与[三地来源核查](experiments/2026-12-12_ood_provenance_audit_results.md)限制，最终11页阅读版/13页LaTeX版、六表两图12参考均检查。当前人审0/7，无后台GPU/下载作业。

以下保留同日各阶段记录；当前页数、状态以本段和[研究交接](experiments/2026-12-12_research_handoff.md)为准。

追加[恢复模型的独立目录重放](experiments/2026-12-12_isolated_prediction_results.md)：修复导出清单/rtree/相对路径依赖后，单幅完整影像8个输出数组与冻结参考一致；另在禁止旧NPZ读取时与公开表核对25,832分数，误差0。不是新机器或新数据成绩。正文已补实际Seg-Road引用和交付范围，仍为六表两图，科学分数不变；新版11页阅读版/12页LaTeX版均已检查。

最新交付：[模型增量恢复](experiments/2026-12-12_model_delivery_results.md)用本地3.45MB包逐字节恢复冻结A4/C0，全部模型状态一致；权重尚未公开分发。[LaTeX编译](experiments/2026-12-12_latex_compile_results.md)通过国内CTAN字体和本地缓存完成，新增[12页LaTeX版](output/pdf/event_semantics_latex.pdf)，六表两图、89个表格数值与原稿一致，已逐页检查。原11页ReportLab版和科学分数未变。实际获取/重放层级见[资产交付说明](manuscripts/model_and_data_delivery.md)，书目与已有论文对照见[引用核对](manuscripts/reference_and_writing_audit.md)。

本轮新增：[独立目录复算](experiments/2026-12-12_clean_replay_results.md)已完成。从固定Git对象导出的37文件、约9.72MB有限包重新解压后，两条公开CPU命令在阻止原仓库数据读取、torch导入和联网的检查下均通过；不依赖本机影像/GT/权重。复用已安装CPU依赖，总核查6.344秒。构建与使用见[复算交付说明](manuscripts/replay_artifact_guide.md)，科学分数与11页PDF未变。

2026-12-12最新：[13图冻结OOD确认](experiments/2026-12-12_ood_confirmation_results.md)已完成，替代传输使用系统现有代理，原ID/版本/模型不变。99,301候选上C四米AP/Brier为0.4358/0.1022，几何映射0.3666/0.1145；同K构图分量却由1,057增至6,355，八米AP仍由几何映射占优。全部预测先于标签冻结，不追加训练。英文稿已加入第六表，实际人审仍0/7，地理独立性未知；详见[剩余缺口](notes/18_submission_readiness.md)。

追加[OOD补桥功能诊断](experiments/2026-12-12_ood_bridge_results.md)：15,221候选中9,955可观测，108条路径支持候选仅15条与功能正收益相交；107条可观测路径正例中92条有至少一种检出损害。751组独立计数与逐候选结果一致，另有65条非空真实加边Dijkstra核查。它是评分结果查看后的补充分析，不当作新方法未见确认。英文稿现为11页、六表两图。

仅凭仓库公开分数表，可在CPU上复算全部13图指标和39组构图条件，无需影像、GT文件、权重或CUDA：

```powershell
python code/replay_public_ood.py
python code/replay_public_ood_bridges.py
```

此前[共同GT控制复算](experiments/2026-12-12_common_control_results.md)已完成14图，3381共同控制，两管线各加入247条路径，平均误差改善同时分别在6/12图检出额外损害。28组连通计数独立核验通过。旧网络失败记录保留，当前传输已恢复；不把这些结果解释为安全修复。

2026-12-12：[第二管线资产审查](experiments/2026-12-12_cross_pipeline_inventory_results.md)确认旧SegRoad的2636条路径和14图概率缓存可复用，但与SAM控制总体不同，公平比较仍需统一复算。[人工复核材料](experiments/results/2026-12-11/human_review_packet/README.md)已备好7例与四份空表，实际人工完成0例；原影像上下文仅保留本地。投稿前缺口见[投稿清单](notes/18_submission_readiness.md)，当前没有新增外部测试成绩。

最新[定义与指标诊断](experiments/2026-12-11_definition_and_metric_results.md)已纳入英文稿：364个旧有限可达恢复正例中90个没有截断距离收益；要求路径支持及正距离收益的交集为48/8。TOPO旧自比损失已定位为起始边反向采样的相位敏感性，原门槛与官方分数保留。英文稿更新为9页、四表两图；52组分数与63个表格数值复算一致。截止计时器新增写记录失败仍退出的保护，工作区隔离临时目录下完整184项测试通过。

最新[联合监督可行性](experiments/2026-12-11_joint_supervision_results.md)：已核对61来源469图块，随后在固定3个训练来源完成全图先导。178条候选中120条功能可观测，联合正例9条，未达到预写的≥10扩张门槛；15次实际Dijkstra独立核对通过。保留停止规则，不换样本调容差追求通过。该批是训练来源诊断，不是独立测试或新模型成果。

2026-12-11 已完成 [9 页英文研究初稿](output/pdf/event_semantics_draft.pdf)、[可编辑 LaTeX](manuscripts/event_semantics_draft.tex) 与 [首次论文路线](notes/17_first_paper_evidence_and_submission.md)。四表两图及全部 9 页已检查；[构建说明](manuscripts/README.md)明确 PDF 由 ReportLab 生成、LaTeX 编译尚未验证。当前贡献是事件语义与图编辑后果的受控实证研究，不宣称已实现安全修复或新骨干。官方 OOD 13 图只冻结了协议，下载失败，0 项新 OOD 结果；暂不反复下载或追加无目的训练。

已新增[外部冻结迁移与来源核对](experiments/2026-12-11_external_and_provenance_results.md)：三图1256查询上路径头部AP/Brier为0.6309/0.1543，保留第三图AP未改善和地理独立性限制。约239KB[轻量复算包](experiments/results/2026-12-11/lightweight_replay/manifest.json)可在有原GT时、不加载图像/权重，复算全部3546条单边功能结果。

```powershell
python code/replay_lightweight_functional.py --gt-root data/wildroad_train/graphs_json
```

脚本验证原GT与预测资产哈希，缺少GT会明确报错；轻量包不包括原影像或原GT。

最新[补桥功能反事实](experiments/2026-12-11_functional_counterfactual_results.md)：3546条候选逐条检查，功能模型的十四图OOF收益未在十一图得到支持。路径支持与“恢复通达且未检出损害”的交集仅49/8条。七个见证在完整GT与裁剪GT上参考距离一致，最近端点匹配也未解释大部分反例。下一步查原图已有错误如何经补桥传播，暂不扩大神经训练。

2026-12-11：[三种子25图复核已全部完成](experiments/2026-12-11_seed_replication_results.md)，原分数重放误差均为零。十四/十一图AP三种子均值0.5049/0.5451，但同K替换均使原图严重断裂。[角色外评价、构图反例与补桥覆盖](experiments/2026-12-11_roleout_and_repair_results.md)还确认：保留原邻接的14条补桥仍有损害；保持旧匹配增加边投影控制后，几何排序新增错达对由3增至81。路径代理改善不能解释为安全修复成功。最新[交接](experiments/2026-12-11_research_handoff.md)。

最新[三头部受控训练](experiments/2026-12-08_target_alignment_results.md)与[完整原生比较](experiments/2026-12-08_alignment_native_results.md)已完成。十四图 18392 个固定查询、旧分数逐项精确重放，新预测/路径头部四米代理 AP 0.4152→0.4964、Brier 0.2883→0.1576；同训练监督的廉价几何映射为 AP 0.4225、Brier 0.1743。同数量 5441 条边中，新头部四米代理正例由 2340 增至 2744，但宽松标签部分指标仍由几何映射占优。这是开发证据，图级效用、角色外确认与真实转向风险尚待检查。

早先[原生置信度诊断](experiments/2026-12-08_samroad_native_confidence_results.md)仅靠几何重映射未获得 AP 增益；[同端点审计](experiments/2026-12-08_samroad_gt_query_semantics_results.md)发现 34.60% 的直接邻居/走廊标签不同，不能混称原模型失准。[入门讲解](notes/15_confidence_events_and_labels.md)区分四种“连接正确”。

最新完成 [SAM-Road 域内训练](experiments/2026-12-08_samroad_domain_training_results.md)与[实际图配对评价](experiments/2026-12-08_samroad_domain_graph_results.md)：61/9 源图、冻结编码器四轮，选择中心线带 IoU 0.1309→0.3317；三个固定开发图 TOPO-F1 从 0.0394/0/0.0470 到 0.4642/0.1940/0.3854。长距离和指标方向仍有明显限制，不宣称安全修复成功。跨分量[组合检查](experiments/2026-12-08_repair_set_interaction_results.md)未发现假设的相互作用，负结果保留。152 项测试通过。

2026-12-08 继续完成两项：[全匹配距离与定位敏感性](experiments/2026-12-08_all_matched_distance_results.md)在相同 280 条加边下，将检出非零额外损害的源图由抽样 6 图扩大到全匹配 12 图；计入固定端点定位成本后为 9 图，仍不能当作整图风险保证。[SAM-Road 第二模型复现](experiments/2026-12-08_samroad_results.md)已校验作者权重并完成三幅 Global-Scale 全图推理与指标控制，当前迁移漏路严重，两图 APLS 自比未过门槛，未报告不完整均值。147 项测试通过。

最新[全匹配跨分量损害检查](experiments/2026-12-08_component_damage_results.md)已完成：相同十四图、相同加边下，128 点抽样发现的 24 对新增错误可达，在 7798 个已匹配真值节点总体中为 470 对。这是检查覆盖增加，不是模型改善。三图没有该错误类型的有效分母；仍需检查分量内捷径、未匹配输出和基线已有错误。136 项测试通过。

最新[控制点覆盖核查](experiments/2026-12-08_control_coverage_results.md)发现实际漏检：保持加边不变，将每图匹配控制点由 32 扩大到 128，非零损害源图由 1 增到 6，并检出两图新增跨标注分量可达。已独立核对共同距离与嵌套控制集，不能把旧的低损失当成整图安全。131 项测试通过。

2026-12-08 最新：[容差标签、源图筛选与功能损害诊断](experiments/2026-12-08_tolerance_and_functional_results.md)。已完成 14 图拟合、11 图校准和 33 图开发评价，10164 条路径全部 CPU 复算。校准筛选全部零接受、开发主方案仅接受一对，未达修复门槛；另完成固定图的功能损害反事实诊断，不将其称为安全修复成功。130 项测试通过。

本仓库记录 SegRoad 学习、模型复现和路线置信度探索。2026-12-06 已完成 Massachusetts 全量 1108 张训练源图的从头训练，得到 9972 个训练图块；验证 14 张、测试 49 张原图按源图分开。

全量基线在验证集选定阈值 0.7 后，测试 IoU 为 **0.5909**、F1 为 **0.7428**。完整记录见[全量训练结果](experiments/2026-12-06_full_training_results.md)。历史 256 张模型测试 IoU 为 0.5455、F1 为 0.7059，两次初始化与优化过程不同，不能作为纯数据量消融。现有连接分类器尚未获得安全修复证据；测试结果已用于研究开发，不能视为封闭最终测试。局部骨架路径指标不等同于官方 APLS/TOPO。

学习入口见 [学习目录](notes/README.md)，论文定位见 [连接可靠性研究进展](notes/10_connection_reliability_and_publication.md)，正文见 [研究草稿](manuscripts/road_graph_reliability_draft.md)。实验顺序及真实结果见 [初始训练报告](experiments/2026-12-04_autonomous_results.md)、[预测端点报告](experiments/2026-12-04_predicted_endpoint_results.md) 与 [扩充阶段报告](experiments/2026-12-04_expanded_study_results.md)。

九组冻结视觉连接头已完成，完整统计与修复筛选失败见 [2026-12-05 结果报告](experiments/2026-12-05_visual_connection_results.md)。路线特征提供排序增益，视觉相对标量的增益区间包含零，尚未获得安全修复证据。

全量训练按既定早停完成第一阶段 18 轮及低学习率阶段 9 轮，最终模型来自第二阶段的第 5 轮（检查点编号 epoch 17）。因历史分割权重在本地缺失，本轮显式从头训练，具体设置及调整见 [完整训练计划](experiments/2026-12-05_full_training_plan.md)。[运行摘要与学习曲线](experiments/results/2026-12-05/full_1108/run_summary.md)便于阅读，[机器快照](experiments/results/2026-12-05/full_1108/snapshot.json) 的 `training_complete` 为真；它们是导出时的历史状态。

最新[WildRoad 恢复子集训练与原生图研究](experiments/2026-12-07_domain_training_and_corridor_results.md)已完成：官方哈希匹配的原始训练归档在解压时截断，显式恢复 95 对完整配对，按 61/9/14/11 源图冻结角色。六轮域内微调后，选择集中心线带 IoU 在共同阈值 0.5 下从 0.0250 到 0.4335；这不是道路面 IoU。三张完整开发图的局部 TOPO-F1 改善，APLS 仍很低。

冻结模型在预留的十四张连接拟合源图上产生 2636 对候选，全部已缓存复算。加入路线特征后的源图留一 AP 为 0.4229，对照为 0.3970，增益区间包含零；四至八米容差使 367 个代理标签变化。后续先区分几何标注偏差与真实转向错误，十一张校准源图的候选暂未访问。入门解释见[域适配与标签容差](notes/14_domain_adaptation_and_label_tolerance.md)。

固定 2.1 米形态学补缝基线也已完成，三图 APLS 只有小幅改善，详见同一结果报告；尚未实现风险受控修复方法或最终独立确认。

训练期间已准备 WildRoad 的 33 对原始验证影像和矢量道路图，检查结果见 [矢量验证数据报告](experiments/2026-12-05_vector_validation_results.md)。该准备步骤本身不构成跨域模型评价。

2026-12-07 早先完成的[三个固定验证区域冻结迁移诊断](experiments/2026-12-07_wildroad_pilot_results.md)显示中心线覆盖不稳定，固定阈值下合并覆盖约 5.77%。这是当时初始化模型的小规模定位诊断，不能代表整个数据集或后续微调模型。该次未调阈值或训练，也未作风险校准。

后续[物理视野匹配与作者预处理核查](experiments/2026-12-07_preprocessing_and_scale_results.md)没有恢复这三个区域的中心线覆盖；同时发现作者训练加载器合并 train 与 val，使用发布权重前不能假定现有验证集独立。未据此开展倍率或阈值搜索。

最新[指定路径与图评价实验](experiments/2026-12-07_path_and_graph_results.md)保存并复算了 1153 对候选的 2306 条路径，说明真实可达不代表指定路径正确。作者版 APLS/TOPO 已通过合成控制并完成三个完整 WildRoad 验证影像的冻结迁移评价；预测图仍接近失效。Massachusetts 密集骨架图试运行未通过扩大门槛，保留超时与跳过结果，不报告不完整的全量均值。

[原生矢量交叉与捷径实验](experiments/2026-12-07_vector_shortcut_results.md)进一步发现：原本同分量的道路，在未共享节点的交叉处新增转向，也会缩短已有路线。已实现固定节点、嵌套加边的增量缩短损失原型，尚无实际模型修复或统计风险保证。新学习笔记见[几何、转向与路径损害](notes/13_geometry_turns_and_shortcut_loss.md)。

可复用的 [road-reliability-research 技能](skills/road-reliability-research/SKILL.md)已整理并安装到本机，覆盖数据角色、GSD、路径真值、图指标控制、结果复算和停止条件。它是研究工作流，不是论文方法贡献。最新交接见[本轮收口与下一步](experiments/2026-12-07_research_handoff.md)。

数据、权重和特征缓存位于本地 `data/`、`runs/`，不进入 Git。可核查的小型清单、参数、指标和源图编号保存在[全量结果目录](experiments/results/2026-12-05/full_1108)。历史续训依赖前阶段权重，全量新基线支持显式从头训练；单独克隆代码不会自动取得本地数据与权重。

使用 Python 3.12 和 CUDA PyTorch 运行。已实际验证的包版本记录在结果目录的 `environment.json`，新机器需按自身 CUDA 和操作系统安装对应 PyTorch。主要研究依赖包括 numpy、pillow、scipy、scikit-image、scikit-learn、matplotlib、networkx、shapely 和 joblib。

```powershell
python -m unittest discover -s code -p "test_*.py"
python code/audit_research_data.py
python code/export_research_results.py
```

后两条需要已有实验数据与结果。训练和评估脚本的参数可通过 `--help` 查看，阶段编排脚本中的数据位置和预算已经固定，重跑前应先读对应实验计划。
