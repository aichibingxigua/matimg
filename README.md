# matimg — 材料显微图像批量分析

面向材料表征的一套命令行工具链：颗粒/晶粒尺寸分布、相含量与孔隙率、缺陷裂纹定量、图像增强与超分、批量标注出图、XRD/EDS 谱图寻峰。基于 `scikit-image` 与 `OpenCV` 等开源库，纯 CPU 可跑，Windows / Linux / macOS 通用。

适用于 SEM、金相显微镜、BSE 图像和 EBSD 结果图的快速定量，也支持 16-bit TIFF。

## 直接下载（Windows，不用装 Python）

到 [Releases](https://github.com/aichibingxigua/matimg/releases) 下载 `MatImg-win64.zip`，解压后双击 `材料图像分析.exe`：

1. 选图片文件夹（或单张图）
2. 选分析类型（尺寸 / 相含量 / 缺陷 / 增强 / 标注 / 寻峰 / 汇总 / **晶粒置信度 / IPF 晶粒 / KAM 定量**）
3. 填比例尺（标尺 200 px 对应 50 µm 就填 0.25；EBSD 图填每像素的 µm）
4. 点「开始分析」，完成后点「打开输出目录」；带置信度的模式另有「打开复核拼图」按钮

详细操作和排错见压缩包内的 `使用说明.txt`。首次启动需 5~10 秒（解包依赖），属正常现象。

## 图形界面 vs 命令行

两种用法共用同一套算法和参数，结果完全一致：

- **图形界面**（`matimg_gui.py`，或打包后的 exe）：适合不想敲命令、只要结果的场景，可直接给组内同学使用；除 7 个通用子命令外，还内置了「晶粒置信度（灰度/BC 图）」「晶粒置信度（IPF 彩图）」「KAM 定量」三种模式，支持整目录批量、共享参数、一键打开复核拼图
- **命令行**（`matimg_analyze.py` / `grain_confidence.py` / `ipf_grain.py` / `kam_analyze.py`）：适合批量脚本、循环调用、服务器或自动化流程

## 功能

| 子命令 | 用途 | 主要输出 |
| --- | --- | --- |
| `size` | 颗粒/晶粒/第二相：数量、面积分数、等效直径、长/短轴、圆度、凸度、D10/D50/D90、ASTM E112 平均截距 | 逐颗粒明细 + 逐图统计（Excel/CSV）、标注图、分布图 |
| `phase` | 相含量 / 孔隙率：多阈值分类，给出各相面积百分比 | 相含量表、伪彩相分布图 |
| `defect` | 孔隙、孔洞、裂纹：缺陷面积分数、数量、骨架总长 | 缺陷统计表、缺陷标记图 |
| `enhance` | CLAHE + 非局部均值去噪 + 锐化，可选 2×/3×/4× 超分（EDSR，OpenCV dnn_superres） | 增强后图像 |
| `annotate` | 批量加比例尺、文件名、目标轮廓，直接出论文用图 | 标注图 |
| `xrd` | 两列谱图数据寻峰：峰位、峰高、半高宽、d 值 | 寻峰表、谱图 |
| `report` | 把目录下所有 CSV 汇总进一个 Excel | 汇总表 |
| `grain_confidence.py` | 晶粒分割带**置信度**：多组参数投票，自动挑出可疑晶粒交人工复核 | 带置信度的晶粒表、三色标注图、`复核拼图.png`、`review/` 复核队列 |
| `ipf_grain.py` | EBSD **IPF 取向成像彩图**按晶界线分割晶粒 + 置信度；可给 ASTM 晶粒度 | 晶粒清单、统计表（含「人工复核」sheet）、编号标注图、复核拼图、`review/` |
| `kam_analyze.py` | EBSD **KAM 伪彩图**图像层定量：色相→0–1 相对指数、分区面积分数、高 KAM 连通区、晶界细线骨架长度 | KAM 统计表、分布图、分档标注图、高区清单 |

## 安装

```bash
conda create -n matimg python=3.11 -y
conda activate matimg
pip install numpy scipy scikit-image opencv-python pandas matplotlib openpyxl tifffile
```

超分只依赖 OpenCV 的 `dnn_superres`，首次使用会自动下载 9 MB 的 EDSR 模型（[Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow)，Apache-2.0）。

## 使用

```bash
# 尺寸与分布统计（--scale = 每像素对应的微米数，标尺 50µm 占 200px 就填 0.25）
python matimg_analyze.py size -i ./images -o ./out --scale 0.25 --method otsu --polarity dark --split

# 相含量 / 孔隙率，分成 3 类
python matimg_analyze.py phase -i ./images -o ./out --classes 3

# 缺陷 / 裂纹
python matimg_analyze.py defect -i ./images -o ./out --method manual --manual 0.2

# 增强 + 2 倍超分
python matimg_analyze.py enhance -i ./images -o ./out --clahe 2.0 --denoise 5 --superres 2

# 批量标注出图
python matimg_analyze.py annotate -i ./images -o ./out --scale 0.25 --contour

# 谱图寻峰
python matimg_analyze.py xrd -i ./spectra -o ./out

# 晶粒分割 + 置信度（BC 图 / 灰度金相图，不是 IPF、KAM 彩图）
python grain_confidence.py --img BC.tif --um-per-px 2.667 --min-dist 30 --min-area-um2 3000 --out out_conf

# EBSD IPF 取向成像彩图：按晶界分割晶粒 + 置信度（--um-per-px 由 Step 与 Grid 反算）
python ipf_grain.py --img ipf1.jpg --um-per-px 2.5 --out out_ipf

# EBSD KAM 伪彩图：图像层定量（伪彩图无取向数值，不能换算成度数）
python kam_analyze.py --img kam.jpg --um-per-px 2.5 --out out_kam
```

通用参数：`-i` 输入文件或目录（递归）、`-o` 输出目录、`--scale` 每像素长度、`--unit um|nm|px`、`--method otsu|triangle|multi|adaptive|manual`、`--polarity dark|bright`、`--min-size` 最小目标像素数。

## 置信度：只复核可疑晶粒

阈值分割总有个绕不过去的矛盾：参数调紧，粘连的晶粒合在一起；调松，大的裂成几块。与其猜哪组参数对，不如**让多组参数同时投票**：

```
同一张图 → 5 组阈值偏移（Otsu ±6 灰度）各分割一次
         → 用 IoU≥0.5 把各次的晶粒按位置对齐
         → 某个晶粒被几次判出来 ÷ 总次数 = 置信度
```

- **置信度 ≥ 0.8（默认）→ 高置信**：换参数也稳定存在，直接进结果
- **0.4 ≤ 置信度 < 0.8 → 待复核**：忽隐忽现，多半是粘连、过分割或低衬度，裁图丢进 `review/`
- **置信度 < 0.4 → 低置信**：建议剔除

这样人只需要看十几张裁剪图，而不是整幅图逐个核对。实测在合成晶粒图上，高置信晶粒的中位直径 334 µm、全部晶粒 257 µm，说明被剔掉的多是碎片，统计反而更稳。

关键参数：

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--thr-offsets` | 相对 Otsu 的灰度偏移组，投票的“参数扰动” | -6 -3 0 3 6 |
| `--seed-ratios` | 种子点最小间距的倍率组 | 1.0 |
| `--iou-thr` | 两次结果判为“同一晶粒”的 IoU 门槛 | 0.5 |
| `--conf-high` / `--conf-low` | 高置信 / 低置信分界 | 0.8 / 0.4 |

**置信度到底意味着什么**：它衡量的是“参数稳健性”，**不等于物理上正确**。它不解决“这到底是不是一个晶粒”的问题，只把人工复核的时间压缩到最可疑的那一小部分。想让置信度更接近真实概率，可以换用带概率输出的分类器（如 `sklearn` 的 `predict_proba`）替代投票。

## 复核怎么交给人：拼图 + 单独一张表

低置信项不是丢给人一堆碎图，而是整理成「一眼能看、一眼能填」的两件东西：

- **复核拼图 `*_复核拼图.png`**：所有待复核/低置信对象逐个裁出，一行 4 张拼成一张图，每张上方标 `编号 · 置信度 · 直径`。裁剪时边距取 0.6 倍目标尺寸（至少 30 px）保留上下文，并用红框描出候选轮廓，避免裁成一条缝看不清。
- **人工复核表**：Excel 里单独一个「人工复核」sheet（同时另存 `review/复核清单.csv`），列出编号、置信度、等级、直径、面积、质心、裁剪图文件名，末尾留空两列 `人工判断(填:真晶粒/碎块)`、`备注` 由人填写。

这样复核是「看一张拼图 → 在表里勾几下」，不用在整幅图上逐个找。实测在 IPF 图上，29 个候选里 8 个低置信全是贴在晶界线上的细长残片（晶界切角留下的），拼图里红框图一望即知是碎块而非晶粒。

## 参数调不好怎么办

先看 `out/size/figs/*_mask.png`，白色就是被判为目标的区域：

- 目标过多或连成一片 → 提高 `--min-size`，加 `--split`，或改 `--method triangle`
- 只识别出一半 → 改 `--polarity bright`
- 亮度不均（SEM 边缘发暗）→ `--method adaptive --block 61 --C 2`
- 需要精确控制 → `--method manual --manual 0.42`，边调边看 mask

## 输出结构

```
out/
  size/     尺寸统计.xlsx（逐颗粒明细 + 逐图统计）、逐颗粒明细.csv、figs/（标注图、分布图、mask）
  phase/    相含量统计.xlsx、*_相分布.png
  defect/   缺陷统计.xlsx、*_缺陷标记.png
  enhance/  *_增强2x.png
  annotate/ *_标注.png
  xrd/      谱图寻峰.xlsx、*_寻峰.png
```

`grain_confidence.py` 的输出单独一个目录：

```
out_conf/
  grain_conf.csv                 晶粒清单（含置信度、等级）
  grain_conf_统计.xlsx            汇总 / 全部 / 高置信 / 待复核 / 人工复核
  grain_conf_overlay.png         绿=高置信、黄=待复核、红=低置信
  grain_conf_尺寸与置信度.png      全量与高置信的尺寸分布对比
  grain_conf_复核拼图.png         待复核对象裁剪拼图（一行 4 张，带编号与置信度）
  review/                        每个待复核对象的裁剪图 + 复核清单.csv（留空人工判断列）
```

`ipf_grain.py` / `kam_analyze.py` 的输出：

```
out_ipf/
  ipf晶粒清单.csv                 逐个晶粒（含置信度、等级、长短轴比、贴边标记）
  ipf晶粒统计.xlsx                汇总 / 晶粒清单 / 高置信 / 人工复核
  ipf晶粒标注.png                 绿=高置信、黄=待复核、红=低置信，标「编号·直径µm」
  ipf晶粒尺寸分布.png              直方图 + 累积曲线（D50）
  ipf_复核拼图.png                低置信对象裁剪拼图
  review/                         裁剪图 + 复核清单.csv
out_kam/
  kam_统计.xlsx                   汇总 / 高KAM区域
  kam_分布.png                    相对指数直方图
  kam_分档标注.png                低/中/高 KAM 三色分档图
  kam_高区清单.csv                 高 KAM 连通区清单（面积、等效直径、质心）
```

所有长度已按 `--scale` 换算为 µm（或 nm）。

## 局限

- 阈值分割假定目标与基体存在灰度差；亮暗不均的晶粒建议先增强，或改用机器学习分割（如 Fiji 的 Trainable Weka Segmentation）。
- 超分只提升边缘锐度，不产生真实分辨率，不能当作"更高倍率"的证据。
- EBSD 取向统计（IPF、KAM、织构）需要原始取向数据文件（.ctf/.ang/.h5oina）才能给出真实取向差度数。`ipf_grain.py` / `kam_analyze.py` 只处理**导出的结果图**，给的是图像层指标（晶粒尺寸、KAM 相对指数），不能替代从原始数据算真值。

## 相关开源项目

- [scikit-image](https://github.com/scikit-image/scikit-image) — BSD-3
- [OpenCV](https://github.com/opencv/opencv) — Apache-2.0
- [Fiji/ImageJ](https://github.com/fiji/fiji) — GPL-3.0（交互核对、Weka 分割）
- [orix](https://github.com/pyxem/orix) / [kikuchipy](https://github.com/pyxem/kikuchipy) — EBSD 取向分析

## License

MIT
