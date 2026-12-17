# matimg — 材料显微图像批量分析

面向材料表征的一套命令行工具链：颗粒/晶粒尺寸分布、相含量与孔隙率、缺陷裂纹定量、图像增强与超分、批量标注出图、XRD/EDS 谱图寻峰。基于 `scikit-image` 与 `OpenCV` 等开源库，纯 CPU 可跑，Windows / Linux / macOS 通用。

适用于 SEM、金相显微镜、BSE 图像和 EBSD 结果图的快速定量，也支持 16-bit TIFF。

## 直接下载（Windows，不用装 Python）

到 [Releases](https://github.com/aichibingxigua/matimg/releases) 下载 `MatImg-win64.zip`，解压后双击 `材料图像分析.exe`：

1. 选图片文件夹（或单张图）
2. 选分析类型（尺寸 / 相含量 / 缺陷 / 增强 / 标注 / 寻峰）
3. 填比例尺（标尺 200 px 对应 50 µm 就填 0.25）
4. 点「开始分析」，完成后点「打开输出目录」

详细操作和排错见压缩包内的 `使用说明.txt`。首次启动需 5~10 秒（解包依赖），属正常现象。

## 图形界面 vs 命令行

两种用法共用同一套算法和参数，结果完全一致：

- **图形界面**（`matimg_gui.py`，或打包后的 exe）：适合不想敲命令、只要结果的场景，可直接给组内同学使用
- **命令行**（`matimg_analyze.py`）：适合批量脚本、循环调用、服务器或自动化流程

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
```

通用参数：`-i` 输入文件或目录（递归）、`-o` 输出目录、`--scale` 每像素长度、`--unit um|nm|px`、`--method otsu|triangle|multi|adaptive|manual`、`--polarity dark|bright`、`--min-size` 最小目标像素数。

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

所有长度已按 `--scale` 换算为 µm（或 nm）。

## 局限

- 阈值分割假定目标与基体存在灰度差；亮暗不均的晶粒建议先增强，或改用机器学习分割（如 Fiji 的 Trainable Weka Segmentation）。
- 超分只提升边缘锐度，不产生真实分辨率，不能当作"更高倍率"的证据。
- EBSD 取向统计（IPF、KAM、织构）需要原始取向数据文件（.ctf/.ang/.h5oina），本工具只处理结果图的图像层指标。

## 相关开源项目

- [scikit-image](https://github.com/scikit-image/scikit-image) — BSD-3
- [OpenCV](https://github.com/opencv/opencv) — Apache-2.0
- [Fiji/ImageJ](https://github.com/fiji/fiji) — GPL-3.0（交互核对、Weka 分割）
- [orix](https://github.com/pyxem/orix) / [kikuchipy](https://github.com/pyxem/kikuchipy) — EBSD 取向分析

## License

MIT
