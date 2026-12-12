# LaTeX编译尝试与实际阻塞

使用已安装Tectonic0.17.0+20260731，缓存和输出均限定本仓库runs，原ReportLab生成的11页PDF未改动。TeX源SHA256为`c5036dcc64820222794a7d6f752e63870301a8cfed9336ec4e9213cd77c5c118`。

| 尝试 | 实际用时 | 缓存总字节 | 结果 |
|---|---:|---:|---|
| 初始编译 | 180.266秒 | 12990424 | 触及进程硬截止，仍在下载格式初始化所需的多语言断词资源 |
| 单次热缓存续用 | 152.672秒 | 43321150 | 进入PDF字体阶段，但系统既有代理拒绝连接，lm-ec.enc未取得，xdvipdfmx退出 |

两次均低于150MB缓存上限。上述两次没有生成可交付LaTeX PDF，不把格式处理已推进解释为排版成功。失败记录分别位于latex_compile和latex_compile_warm目录；缓存保留以免重复下载，没有进行第三次相同通道获取。

原源文件、科学表格与11页ReportLab PDF未更改。代理通道或缺失字体可获取条件变化后，可按新记录继续；正式目标刊模板、作者信息和最终排版仍待完成。

## 不同字体通道已完成编译

按照tex_font_route_plan独立协议，国内CTAN镜像直连可用：Latin Modern包18,709,543字节（6.615秒）、AMSfonts包5,834,307字节（2.364秒）。两包合计24,543,850字节，低于补充35MB上限，SHA均保留。字体许可GUST-FONT-LICENSE.TXT/OFL.txt保留本地，未将字体包提交Git。

仅用LM字体的第一次离线检查在3.265秒明确定位cmr10.pfb缺失；加入AMS/Computer Modern字体后，完全离线编译2.953秒成功。源副本唯一修改为扩展两张原图的查找路径，未改正文、科学表或引用内容。原始与派生TeX哈希、资源大小/哈希及完整状态分别在latex_offline_fonts和latex_offline_fonts_ams保留。

新增output/pdf/event_semantics_latex.pdf，共12页、六表两图、11项参考；Poppler95dpi全部12页逐页检查，未发现文字裁切、重叠、缺失可见字形、孤立标题或不可读图表。编译PDF内六表89个数值逐行匹配冻结JSON，关键分母与数值均存在，无[?]引用、替代字符或overfull hbox。参考URL造成的underfull hbox及未用字体映射警告保留，不掩盖。内容核对是转写/排版检查，不是新的科学评价或实际人审。

最终PDF SHA256：`b9d2afd864af47a6bee0c14eab3d6bb2c2e53b4bef6e5fe50cd6ece773ea2d33`。原11页ReportLab稿及其科学分数不变。通用article的编译成功不等于目标期刊模板和作者信息已经完成。
