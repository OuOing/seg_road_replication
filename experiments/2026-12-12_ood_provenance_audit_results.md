# OOD来源核查：集合地区已知，逐图与全链路曝光仍未知

按[预写方案](2026-12-12_ood_provenance_audit_plan.md)，查原论文、固定代码、数据卡及SAM来源。不读取新标签、不下载新影像/模型、不训练、不改变13图选择或任何科学分数。

## 可以补充的来源事实

[Global-Scale原论文第3节](https://arxiv.org/html/2411.16733v1#S3)和[CVPR正式版第3节](https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_Towards_Satellite_Image_Road_Graph_Extraction_A_Global-Scale_Dataset_and_CVPR_2025_paper.pdf)均说明：130幅OOD图另外采自香港、深圳和卢塞恩，并在作者的Global-Scale训练划分之外。其数据采集结合影像与OSM道路，整体流程含人工筛查。这是发布方对集合的描述，不是本项目逐图重核。当前[非官方镜像数据卡](https://huggingface.co/datasets/gaetanbahl/Global-Scale-Road-Dataset)也列出三地；镜像不是原作者，且本轮未取得固定revision的数据卡字节，因此它只作为旁证。

原论文同时把City-Scale概述为20个美国城市。本项目初始化文件确为固定CityScale checkpoint；可陈述发布方所述地区不同，但没有逐图/全训练来源清单，不能把这个粗层面区分升级为本项目完整训练链路的无重叠证明。

[MaGRoad v3第3.2节](https://arxiv.org/html/2512.10416v3#S3.SS2)说明WildRoad由Google Earth Pro影像与交互式提议/人工修正构建，涵盖六大洲；第9节说明裁片与多样性选择。核查范围内没有本项目95个原始文件到经纬度/城市的对应表。不同数据集名、不同官方角色及pHash无命中仍不足以排除跨集地理重叠。

[固定SAM代码说明](https://github.com/facebookresearch/segment-anything/blob/6fdee8f2727f4506cfbbe553e23b895e27956588/README.md)把模型训练来源指向SA-1B，并列出ViT-B权重；[Meta数据页](https://ai.meta.com/datasets/segment-anything/)描述其大规模授权照片与自动掩码。核查没有执行SA-1B图像级匹配，也没有取得能把这13图与训练照片关联或排除的清单。因此基础预训练曝光仍未知；不是已有泄漏的证据。

## 具体查过什么、仍缺什么

| 证据层 | 已核对 | 结论边界 |
|---|---|---|
| Global-Scale整体OOD角色 | 原论文、正式版、固定README与dataset.py | 明确三地集合；不证明所选13图覆盖全部三地 |
| SAM-Road++固定Git树 | revision44c6e7b…，完整返回30条、未截断 | 没有显式地理映射候选文件；代码树不能代表未访问的百度原始包 |
| MaGRoad固定Git树 | revision765c8786…，完整返回168条、未截断 | 未见显式坐标/地区元数据文件；不能断言所有外部原始资料都没有 |
| 本项目13图 | 沿用原协议ID/路径/SHA；逐图城市和坐标保留为空 | 文件身份已固定，地理映射尚未证实 |
| WildRoad95源文件 | 既有角色清单；本轮论文与公开卡提供总体来源 | 需要原文件到城市/范围及采集时间的映射，不能用全球范围描述补齐 |
| 基础SAM | 固定源码README与官方数据页 | 没有做SA-1B逐图重叠检验，不声明零曝光 |

保存8份GitHub返回文本于本地忽略目录，记录每份SHA；网页阅读保留具体URL和章节。原始文本本地约109kB，不把整篇论文或数据卡复制入Git。两棵Git树只用于限定已查范围，不运行新模型。

## 通道故障与停止依据

本轮原生curl三条有界请求合计1.078秒：固定镜像卡因既有本机代理不可连接失败；CVPR论文/补充因本机DNS解析失败。网页工具能读原论文HTML及正式版正文、当前镜像卡，但固定镜像卡/树和补充PDF未取得。全部故障保留，不反复重试相同通道，不把网页阅读说成本地PDF校验。已有论文PDF交付不受影响。

地理独立的下一步需要明确的`region_ID → city, bbox, CRS, capture_time`以及WildRoad/CityScale训练图来源。取得后应检查足迹交叠、邻近缓冲和采集重复，再决定地区分组；目前不补造城市标签、不计算城市bootstrap、不称13个独立地区。SA-1B来源另核查，不能由CityScale地域不同自动排除基础预训练曝光。

若逐图元数据无法合法取得，当前实证稿仍可如实报告发布方OOD角色和三地集合，保持与WildRoad/基础模型的地理独立未知。外推表述应限于固定13图，不写成全球代表性证明。

来源检索阶段没有改科学分数；随后两管线13图补充诊断完成，正文5.10与三地限制一并更新，最终11页阅读版/13页LaTeX版检查通过。详见cross_pipeline_ood_results.md。实际人审仍0/7，无本任务GPU/下载后台进程。
