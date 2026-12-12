# 论文草稿与构建

英文研究稿已形成完整的初稿结构：摘要、问题与相关工作、事件定义、受控协议、正负结果、限制、复现与结论。当前不是可直接投稿版本，作者、单位与目标刊会尚未填写。

新增[有限复算包指南](replay_artifact_guide.md)：固定旧3872282提交的37文件独立解包后，公开分数/效果两条CPU命令在原仓库读取、torch及网络防护下均通过。该包保留当时稿件；本轮当前正文另已补5.10两管线13图诊断及三地来源限制，不将旧包称为最新正文。

- [英文 PDF](../output/pdf/event_semantics_draft.pdf)：六表两图、12项参考，最终页数和逐页目视检查记录见 [visual_review.json](../output/pdf/visual_review.json)。
- [可编辑 LaTeX](event_semantics_draft.tex) 与 [结构化正文](event_semantics_article_source.json)：由同一构建脚本导出。
- [中文研究稿](road_graph_reliability_draft.md)：更完整的研究过程与证据边界。
- [首次写论文与下一步门槛](../notes/17_first_paper_evidence_and_submission.md)：推荐先读，区分当前实证贡献与未来方法创新。

主PDF由ReportLab直接排版，**不是由LaTeX文件编译所得**。[13页实际LaTeX编译版](../output/pdf/event_semantics_latex.pdf)已通过离线字体补全生成并检查，见[独立目视记录](../output/pdf/latex_visual_review.json)和[编译报告](../experiments/2026-12-12_latex_compile_results.md)。最新版共12项参考，补上Seg-Road实际来源、模型交付和两管线13图补充诊断；六表89数值保持不变，新增234距离数值单独核验。11页阅读版仅收紧参考间距避免孤立末条。两种排版引擎和页数分别保留，不把通用article排版当作目标刊模板验证。

模型与完整资产依赖见[交付说明](model_and_data_delivery.md)；仓库四篇已有论文的书目/写作对照见[来源核查](reference_and_writing_audit.md)。

## 修改与重建

正文与表格的生成入口是 `code/build_english_manuscript.py`；直接修改生成的 JSON 或 TeX，下一次构建会被覆盖。表格从已冻结结果读取，部分叙述中的统计数值为人工核对后写入，不应据此宣称全部正文数值自动验证。

```powershell
python code/build_english_manuscript.py
pdftoppm -r 110 -png output/pdf/event_semantics_draft.pdf tmp/pdfs/english-review/page
```

需要 `reportlab`、`pypdf`、`Pillow` 与 Poppler。本次使用应用附带的 Python PDF 环境，与训练环境分开。图 2 的生成入口是 `code/plot_manuscript_witnesses.py`，重建该图需要本地原 GT 与预测缓存；已生成图片随仓库提交，重建 PDF 本身不需要影像、权重或 GPU。

正文重建后必须重新检查所有页面，并重新记录 PDF SHA256；旧的 `visual_review.json` 只有在哈希一致时才适用。不要在生成脚本中自动写入“人工检查通过”。

冻结分数与六张表的独立复算：

```powershell
python code/audit_manuscript_evidence.py
```

当前[证据审查](../experiments/results/2026-12-11/manuscript_evidence/audit.json)覆盖六张表及完整13图OOD分数，164组AP/Brier与89个表格数值误差零；同时核对观测/未知角色、旧有限恢复联合正例49/8、有正距离收益的48/8及共同控制表。共同控制距离与28组独立连通计数另有实际复算，不能把表格转写核对称作独立重算全部距离。该检查不覆盖正文中的每一句数字叙述，不能代替科学审稿。

## 正文范围

初稿主线为“分数所指事件、原图状态与匹配覆盖如何影响连接可靠性的判断”，不是新骨干或已成功的安全修复算法。保留F3角色外失败、直接替换碎图、来源独立性不足及历史网络失败。新增13图官方OOD子集已按预测先于标签顺序完整确认：四米评分收益、同K断裂及八米AP逆转同时保留。它不是完整官方benchmark，地理/预训练独立性未知；这些图今后也不能再作新方法的未见测试。

公开CPU复算：`python code/replay_public_ood.py`。仅读取公开summary及压缩分数表，验证13图指标、0.5决策和39组构图条件，不读取本地影像/GT/权重。保存的代理标签有效性仍需另行核查。

11页最新版第5.9节加入[评分查看后的OOD补桥诊断](../experiments/2026-12-12_ood_bridge_results.md)：15,221候选、751个分量对，65条非空真实加边Dijkstra另行核查。公开保存效果重放入口`python code/replay_public_ood_bridges.py`，无需原GT/影像/权重；不能将保存效果转写核对称为独立重算GT。

本版已合入[训练监督先导](../experiments/2026-12-11_joint_supervision_results.md)与[定义/指标机制诊断](../experiments/2026-12-11_definition_and_metric_results.md)。旧模型标签与AP/Brier保留，明确区分有限恢复、正距离改善及不同预测图不可直接使用的TOPO同图oracle控制。最新完整测试在工作区隔离临时目录中通过184项，环境与首次失败记录见[验证记录](../experiments/results/2026-12-11/validation/full_suite.json)。
