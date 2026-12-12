# 公开复算与独立导出使用说明

版本提示：本指南所述ZIP仍固定旧3872282快照。当前仓库正文已补5.10两管线13图诊断及三地来源限制，阅读版11页、LaTeX版13页、12参考；不把旧包称为当前正文完整导出。后加诊断包含原GT/模型依赖，不能用本有限分数包重新生成。

当前科学稿件为11页、六表两图。科学资产固定提交为`3872282f46c9b32653cc015ac05ce322e68913f5`；构建和验证工具是随后增加的交付辅助代码。本次完成的是公开分数/保存效果的独立目录复算，范围包括99,301条OOD候选、39组构图条件、15,221条桥候选及其分数来源。

## 直接从仓库运行

在Python 3.12环境中，安装已实测的CPU依赖，然后运行：

```shell
python -m pip install -r requirements-replay.txt
python code/replay_public_ood.py
python code/replay_public_ood_bridges.py
```

应分别输出`all_passed: true`，数量为`queries: 99301`和`candidates: 15221`。第一条复算AP/Brier/ECE、0.5决策和39组构图条件；第二条复算保存的功能事件/后果计数、AP及其对应原分数，并检查既有非空Dijkstra记录。两者均不重新生成GT标签、模型预测或GT距离。

实测依赖为numpy2.5.5、scipy1.18.1、scikit-learn1.9.1、joblib1.6.0、threadpoolctl3.8.0，Python3.12.5、Windows。没有实测新安装、其他系统或其他包版本，不把此记录称为跨平台验证。

## 生成可拷贝的有限复算包

从包含构建脚本的仓库版本运行：

```shell
python code/build_reviewer_pack.py --commit 3872282f46c9b32653cc015ac05ce322e68913f5
```

生成`runs/reviewer_pack_3872282f.zip`、同名导出目录和`.build.json`。输出已存在时明确停止，防止覆盖历史包。输入取自明确白名单内的Git blob；导出不依赖工作区换行转换。37个文件逐个有SHA256，来自Git的文件另有blob SHA1。包内包含11页PDF、可编辑TeX、两张配图、固定协议、公开结果和所需脚本，没有原影像/GT文件/权重/.git/.venv。清单本身不做循环自哈希；完整ZIP的SHA在构建记录中。

ZIP保留本地，不在Git中重复加入已公开的大分数表。此版本实测ZIP9,715,036字节，SHA256为`2dc8434f45d8e406e22155c7862cf0c4c22f7fb61a7730a90d52191be0d8adc1`。生成的校验器/说明及依赖观察来自构建环境，因此不同辅助文件或环境会得到不同ZIP哈希；科学输入的Git身份保持明确。

将ZIP解压到其他目录后，按包内`REPLAY_README.md`执行。依赖安装完成后，校验和两条复算命令无需Git、网络、CUDA或原始资产。包内单个历史README可能链接完整仓库中的其他文件；本说明及根部REPLAY_README中的命令是有限包支持的入口。

## 实际隔离目录核查

```shell
python code/validate_reviewer_pack.py --archive runs/reviewer_pack_3872282f.zip --out runs/reviewer_local_validation.json
```

工具重新解开ZIP，检查清单与全部文件，再以Python `-I`启动新进程，只加入包内code路径。Python审计钩子拒绝原仓库代码/数据/缓存读取（已安装第三方site-packages例外）、torch导入和网络连接事件，并实测保护探针。两条复算分别限35秒，总检查限120秒。

本次37文件完整性和两条命令均通过，总耗时6.344秒。使用的是本机已安装CPU依赖；这是查意外本地依赖的程序检查，**不是OS安全沙箱、新安装环境、真实第三方复现或GT有效性审查**。机器记录在`experiments/results/2026-12-12/clean_replay/validation.json`。

## 仍需补齐的交付

重训、原始数据/权重获取、实际Dijkstra重算需要另一套完整资产与合法获取说明；有限包不代替这些工作。实际人审仍0/7，地理/预训练独立性未知，作者/许可及目标模板尚待完成。固定3872282包保持其原11页快照；后续新增12页通用LaTeX编译版与本地模型增量恢复见当前仓库，未改写旧ZIP。包不是匿名或投稿就绪材料，不自动授予第三方数据/权重的再分发许可。
