# 模型、数据与完整复现的实际交付状态

## 四种不同的操作

| 操作 | 所需输入 | 当前实证状态 |
|---|---|---|
| 公开分数/保存效果复算 | Git中的压缩表与JSON、CPU依赖 | 两条公开命令及独立解包检查已通过 |
| 恢复冻结A4与C0模型文件 | 固定发布初始化检查点、本地增量包、Python标准库 | 完整文件SHA及CPU全部张量一致性已验证；增量包尚未公开上传 |
| 用原GT重算功能效果 | 公开轻量图资产、另行取得的原GT JSON | 旧25图3546条效果曾实际重放；新机器需取得原GT |
| 完整重新训练与推理 | 原始影像/GT、作者源码、GPU训练依赖、固定来源/配置 | 本地历史训练已完成；未在新机器重新训练，也不承诺跨版本逐字节相同 |

这些层级不能互相替代。源图角色分离不证明地理独立，公开分数表也不等于公开了全部原始资产。

## 冻结模型的精确恢复

初始化：作者SAM-Road City-scale ViT-B 512，固定模型revision `b9adfc81f144077ec025d6b7e62fe7a5d004f789`，文件`cityscale_vitb_512_e10.ckpt`。原发布位置：

`https://huggingface.co/congrui/sam_road/resolve/b9adfc81f144077ec025d6b7e62fe7a5d004f789/cityscale_vitb_512_e10.ckpt`

原本地获取使用同revision的hf-mirror通道。初始化文件1,054,078,423字节，SHA256：`f1369a067d3cf3126324457fb80e499a74ea126dc23df94eef502e7c1fe51445`。本轮复用该已验证文件，没有重复下载，也没有重新验证在线通道可用性。

已在本地生成`runs/model_delivery/a4_c0_delta.zip`，3,445,244字节，SHA256：`09deb292c1b5e0f50871bca840570cc66e0c71c53fbb12aa15111c51cd8361f3`。相同存储块通过SHA256确认后复用初始化文件原字节，修改块、ZIP头尾与C头部可逆保存；不修改dtype或做量化。仅有CRC/长度相同不能复用，已有对应负例测试。

取得这两个文件后，可在新目录恢复（不会覆盖现有输出）：

```shell
python code/checkpoint_delta.py restore --base runs/samroad_assets/cityscale_vitb_512_e10.ckpt --package runs/model_delivery/a4_c0_delta.zip --package-sha256 09deb292c1b5e0f50871bca840570cc66e0c71c53fbb12aa15111c51cd8361f3 --out runs/model_delivery_restored
```

恢复操作本身仅用Python标准库。应得到：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| best.pt（A4） | 351340404 | 4967d7b7a05463f0bbe4273af2c3403258c882aa31be21d9ff78385dfc6f61b9 |
| native_path_best.pt（C0） | 1478549 | be9c168064aa984dc793e0831a123975c2cacefc8fa2250a5f03cea7161b8500 |

包复用了349,115,394字节初始化存储块。实际生成/恢复及CPU核查合计5.453秒；229个A4状态张量、87,816,547元素逐项一致，42个C状态张量一致且A4状态有限。初始化到A4只有52个状态张量改变，前缀仅map_decoder/topo_net，符合冻结编码器训练。全状态指纹在验证记录中。

这是文件级完全一致恢复，原评价代码的检查点SHA仍能匹配，不需要降低检查条件。它不是重新训练、新推理成绩或架构创新。增量包只在本地，作者/派生模型分发权与正式发布位置仍待确认；没有创建公开模型下载承诺。

## 作者源码与依赖

SAM-Road源码固定提交`04b67c503f120ecff2b2dc5a2041ea6d300e306a`，SAM子模块固定提交`6fdee8f2727f4506cfbbe553e23b895e27956588`。16个使用文件已再次逐个核验SHA256与Git blob SHA1；清单在`experiments/results/2026-12-12/asset_delivery/inventory.json`。源码位置为`https://github.com/htcr/sam_road`，获取时必须保留子模块及对应版本。

本地看到SAM-Road代码MIT、SAM代码Apache-2.0许可证；这仅记录代码许可证，不能替代原影像、标注、发布检查点和派生权重的分发权核查。本项目没有自动选择顶层LICENSE。

历史训练环境使用Python3.12.5、PyTorch2.11.0+cu128；图监督还涉及igraph、rtree、OpenCV、shapely等。实际额外wheel版本/哈希在`experiments/results/2026-12-08/samroad_domain_decoder/dependencies.json`，只做公开CPU分数复算时使用根部requirements-replay.txt即可，无需安装完整训练依赖。当前未验证其他系统或CUDA版本。

## 原始训练数据与来源角色

WildRoad原始训练归档固定revision `0aec5ce421b833e62e0df0079e297e31cc757d8e`，URL为`https://huggingface.co/datasets/guanxiaofei/WildRoad/resolve/0aec5ce421b833e62e0df0079e297e31cc757d8e/train.tar.gz`。大小2,120,406,123字节，SHA256 `1924960242e72640b6e27f796c73a872b22e1b36f228423a36641bbc1718c433`。

发布哈希匹配的文件仍会在解压时截断。本研究显式恢复95个完整影像/图配对，角色固定61/9/14/11；不是完整训练集。取得同一归档后，历史准备入口为：

```shell
python code/prepare_wildroad_training.py --allow-incomplete-archive
```

该选项只允许按既定恢复协议使用EOF前完整配对，不表示忽略哈希或用不完整成员。原准备输出、每源原影像/图哈希和角色已保留；新交付清单复用这些历史哈希，没有再次读取95张大影像作重新验证。

完整训练顺序为准备数据 → `finetune_samroad_domain.py` → `train_target_alignment_pilot.py` → `fit_matched_calibration_baselines.py` → 按另行固定协议推理/评价。每个入口有预算、输入缓存与输出保护，不能将这一顺序等同于“运行三条命令即可从空机器重现”。需要先提供原数据、固定作者代码、扩展依赖和缓存构建步骤。训练后输出不保证跨版本随机优化得到同一文件SHA。

## OOD获取与历史评价保护

Global-Scale镜像固定revision `b5636d6b44968ac811827713e56ce5ca0aafdb43`。13个ID、每个影像/GT的路径、大小和发布哈希在`experiments/results/2026-12-11/ood_holdout/protocol.json`，交付清单也保留这些字段。该13图已经查看，今后不能视为新方法的未见测试。

原论文明确130图OOD整体来自香港、深圳、卢塞恩；当前没有所选13图的逐图城市/范围映射，也未排除与WildRoad和基础预训练的重叠。空缺字段清单在`experiments/results/2026-12-12/ood_provenance/tile_provenance.csv`；空字段是待核实，不是没有重叠的证据。[核查报告](../experiments/2026-12-12_ood_provenance_audit_results.md)限定已访问资料和失败通道。

历史`acquire_ood_curl.py`和`run_ood_holdout.py`会因已有冻结清单/summary而拒绝覆盖；直接克隆仓库后，保护文件存在也可能阻止重新获取。不要删除已提交证据来强行重跑。新增单图独立工作区入口已验证；完整13图/训练的新机器流程仍未完成。

## 单图独立工作区重放

本地已完成两种独立目录验证，均使用恢复模型、原固定region0影像以及相同已装CPU/CUDA依赖。工作进程拒绝原仓库读取和网络；不向它提供旧预测或GT。严格模式的8个输出数组逐值一致；公开模式在父进程也拒绝读取旧NPZ后，25,832分数与公开表一致。

输入前提是：恢复的模型位于runs/model_delivery/restored，region0影像位于data/global_scale_ood_holdout，固定作者源码位于runs/vendor/sam_road，rtree1.4.1安装于.venv/metric-tools。影像固定发布路径为`out_of_domain/1/region_0_sat.png`，完整URL由前述镜像revision拼接。该入口验证输入SHA，并复制到新目录，保留源码清单与相对路径；不是自动取得这些未打包资产的工具。

```shell
python code/reproduce_frozen_prediction.py --complete-inference-layout --public-scores-only
```

该模式为默认配置，不需要未公开旧NPZ；输出仍不包含新生成的GT标签。若需要严格数组核对且已有旧NPZ，使用`--strict-arrays`。两种模式各自拒绝覆盖已有目录，缺输入在准备/推理前明确报错。目录约392.7MB；完整验证分别48.453/46.750秒，模型工作进程26.110/24.625秒。前两次导出缺清单/rtree的失败保留，不是模型性能失败。

如果只需将已有新预测与公开表比较，可使用`compare_prediction_to_public_scores.py --baseline 新baseline.npz --alternate 新alternate.npz`。严格的完全相同条件没有放宽；未验证其他硬件、依赖版本或新机器的逐值一致性，不能静默降低门槛后宣称精确复现。

## 原GT功能重放

取得原GT JSON后，旧轻量资产可以不加载影像或模型重放：

```shell
python code/replay_lightweight_functional.py --gt-root data/wildroad_train/graphs_json
```

该入口要求原GT哈希一致；缺失会明确失败。对于新13图，公开`replay_public_ood_bridges.py`重放的是保存效果及其来源，不重新求GT距离。本地65条非空Dijkstra验证与其记录应分开表述。

实际人审仍0/7，地理/预训练独立性未知。模型恢复通过不会解除这些科学缺口，也不代替作者与许可确认。
