#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
matimg_analyze.py —— 材料显微图像 / 谱图批量分析工具

依赖开源项目（均为 GitHub 上的成熟仓库）：
  scikit-image (BSD-3)  分割、形态学、regionprops 定量
  OpenCV       (Apache-2) 阈值、CLAHE、去噪、超分(dnn_superres)
  SciPy/NumPy/Pandas/Matplotlib/openpyxl 数值、表格、绘图、导出
  tifffile     (BSD-3)  16bit TIFF 读取

子命令：
  size      颗粒/晶粒/第二相 尺寸与分布统计（含 ASTM E112 线性截距）
  phase     相含量 / 孔隙率 定量（多阈值分类 + 伪彩图）
  defect    孔隙、孔洞、裂纹 定量（面积分数 + 骨架长度）
  enhance   批量增强（CLAHE + 去噪 + 锐化 + 可选 2x/4x 超分）
  annotate  批量加比例尺、编号、轮廓叠加，输出可直接用于论文的图
  xrd       谱图（XRD/EDS）两列数据寻峰、半高宽、晶面间距
  report    把已有 CSV 汇总成一张 Excel

通用参数： -i 输入(文件或目录)  -o 输出目录  --scale 每像素长度  --unit um|nm|px
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import tifffile
from scipy import signal as sp_signal
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation
from skimage.feature import peak_local_max

warnings = __import__("warnings")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def _open(m, r):
    return morphology.opening(m, morphology.disk(r))


def _close(m, r):
    return morphology.closing(m, morphology.disk(r))


def _remove_small(m, size):
    try:
        return morphology.remove_small_objects(m, max_size=int(size))
    except TypeError:
        return morphology.remove_small_objects(m, min_size=int(size))


def _remove_holes(m, size):
    try:
        return morphology.remove_small_holes(m, max_size=int(size))
    except TypeError:
        return morphology.remove_small_holes(m, area_threshold=int(size))

try:  # 兼容不同 skimage 版本的属性名
    from skimage.measure import regionprops
except ImportError:  # pragma: no cover
    regionprops = None

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".tif.gz"}

# ---------------------------------------------------------------- 字体
def _setup_font():
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in have:
            plt.rcParams["font.sans-serif"] = [c]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["savefig.bbox"] = "tight"


_setup_font()


# ---------------------------------------------------------------- IO
def list_images(src: Path):
    if src.is_file():
        return [src]
    files = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in IMG_EXT and p.is_file()]
    return files


def imread_gray(path: Path) -> np.ndarray:
    """读入任意位深图像 -> float32 [0,1]。兼容中文路径、16bit TIFF。"""
    ext = path.suffix.lower()
    if ext in {".tif", ".tiff"}:
        arr = tifffile.imread(str(path))
    else:
        buf = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise IOError(f"无法读取：{path}")
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2GRAY)
    arr = arr.astype(np.float32)
    if arr.max() <= 1.0:
        return np.clip(arr, 0, 1)
    if arr.max() <= 255.0:
        return arr / 255.0
    # 16bit：用 0.5%~99.5% 拉伸，避免个别饱和像素压扁对比度
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = arr.max() if arr.max() > lo else lo + 1
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def imread_rgb(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if rgb is None:  # tif
        arr = tifffile.imread(str(path))
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        else:
            rgb = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR) if arr.dtype != np.uint8 else arr[..., :3]
            if rgb.max() > 255:
                rgb = (rgb / rgb.max() * 255).astype(np.uint8)
    return rgb


def imwrite_u8(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    img8 = np.clip(img * 255 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(path.suffix if path.suffix else ".png", img8)
    if not ok:
        raise IOError(f"写出失败：{path}")
    buf.tofile(str(path))


# ---------------------------------------------------------------- 分割
def segment(g: np.ndarray, method="otsu", polarity="dark", classes=3,
            block=51, C=2.0, manual=0.5, use_clahe=True) -> np.ndarray:
    """返回目标相 mask（True = 目标/颗粒/孔洞）。"""
    src = exposure.equalize_adapthist(g, clip_limit=0.01) if use_clahe else g
    m = method.lower()
    if m == "otsu":
        t = filters.threshold_otsu(g)
        mask = g <= t if polarity == "dark" else g > t
    elif m == "triangle":
        t = filters.threshold_triangle(g)
        mask = g <= t if polarity == "dark" else g > t
    elif m in {"multi", "multiotsu"}:
        k = max(3, int(classes))
        ts = filters.threshold_multiotsu(g, classes=k)
        idx = 0 if polarity == "dark" else k - 2
        mask = g <= ts[idx] if polarity == "dark" else g > ts[idx]
    elif m == "adaptive":
        g8 = (g * 255).astype(np.uint8)
        bs = block if block % 2 == 1 else block + 1
        fl = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY,
                                   bs, C)
        mask = fl > 0
    elif m == "manual":
        mask = g < manual if polarity == "dark" else g > manual
    else:
        raise ValueError(f"未知分割方法：{method}")
    return mask.astype(bool)


def clean_mask(mask: np.ndarray, min_size=64, open_r=1, close_r=2, fill=True) -> np.ndarray:
    m = mask
    if open_r and open_r > 0:
        m = _open(m, open_r)
    if close_r and close_r > 0:
        m = _close(m, close_r)
    if fill:
        m = _remove_holes(m, max(min_size * 4, 256))
    m = _remove_small(m, max(int(min_size), 1))
    return m


def split_touching(mask: np.ndarray, min_distance=7, sigma=2.0) -> np.ndarray:
    """距离变换 + 局部极大值 + 分水岭，拆开粘连颗粒/晶粒。"""
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(mask).astype(np.float32), (0, 0), sigma)
    coords = peak_local_max(dist, min_distance=min_distance,
                            labels=mask, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i
    labels = segmentation.watershed(-dist, markers, mask=mask)
    return labels


# ---------------------------------------------------------------- 测量
def region_table(labels: np.ndarray, um_per_px: float) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(measure.regionprops(labels), start=1):
        area = float(getattr(r, "area", 0))
        if area <= 0:
            continue
        eq = float(getattr(r, "equivalent_diameter_area", getattr(r, "equivalent_diameter", 0)))
        major = float(getattr(r, "axis_major_length", getattr(r, "major_axis_length", 0)))
        minor = float(getattr(r, "axis_minor_length", getattr(r, "minor_axis_length", 0)))
        per = float(getattr(r, "perimeter", 0))
        circ = (4 * math.pi * area / (per ** 2)) if per > 0 else np.nan
        cy, cx = r.centroid
        rows.append({
            "编号": i,
            "面积_um2": area * um_per_px ** 2,
            "等效直径_um": eq * um_per_px,
            "长轴_um": major * um_per_px,
            "短轴_um": minor * um_per_px,
            "长短轴比": (major / minor) if minor > 0 else np.nan,
            "圆度": circ,
            "凸度": float(getattr(r, "solidity", np.nan)),
            "取向_deg": float(np.degrees(getattr(r, "orientation", 0.0))),
            "质心x_px": float(cx),
            "质心y_px": float(cy),
        })
    return pd.DataFrame(rows)


def intercept_lengths(mask: np.ndarray, step=3, min_run=3):
    """水平扫描线的截距长度（像素），用于 ASTM E112 线性截距法。"""
    lens = []
    h, w = mask.shape
    for y in range(0, h, max(int(step), 1)):
        row = mask[y]
        # 找连续 True 段
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= min_run:
                lens.append(e - s)
    return np.array(lens, dtype=float)


def describe(values, um_per_px=1.0, unit="um"):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    return {
        "数量": int(v.size),
        f"平均_{unit}": float(v.mean()),
        f"中位_{unit}": float(np.median(v)),
        f"标准差_{unit}": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        f"D10_{unit}": float(np.percentile(v, 10)),
        f"D50_{unit}": float(np.percentile(v, 50)),
        f"D90_{unit}": float(np.percentile(v, 90)),
        f"最大_{unit}": float(v.max()),
        f"最小_{unit}": float(v.min()),
    }


# ---------------------------------------------------------------- 绘图
def draw_scale_bar(img_bgr: np.ndarray, um_per_px: float, unit_label="µm",
                   color=(255, 255, 255)) -> np.ndarray:
    """在右下角画长度取整的比例尺。"""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    if um_per_px <= 0:
        return out
    width_um = w * um_per_px
    target = width_um * 0.2
    raw = target / 10 ** math.floor(math.log10(target)) if target > 0 else 1
    nice = min([1, 2, 5, 10], key=lambda k: abs(k - raw))
    bar_um = nice * 10 ** math.floor(math.log10(target))
    bar_px = int(round(bar_um / um_per_px))
    bar_px = max(bar_px, 10)
    margin = int(max(12, w * 0.03))
    thick = max(2, int(round(h * 0.008)))
    x1, x2 = w - margin - bar_px, w - margin
    y = h - margin
    cv2.rectangle(out, (x1, y - thick), (x2, y), color, -1)
    cv2.rectangle(out, (x1 - 1, y - thick - 1), (x2 + 1, y + 1), (0, 0, 0), 1)
    label = f"{bar_um:g} {unit_label}"
    fs = max(0.45, min(1.1, w / 1400))
    cv2.putText(out, label, (x1, y - thick - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0),
                max(2, thick), cv2.LINE_AA)
    cv2.putText(out, label, (x1, y - thick - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, color,
                max(1, thick - 1), cv2.LINE_AA)
    return out


def overlay_labels(rgb: np.ndarray, labels: np.ndarray, draw_index=True, max_index=300) -> np.ndarray:
    out = rgb.copy()
    rng = np.random.default_rng(7)
    n = int(labels.max())
    colors = rng.integers(60, 255, size=(n + 1, 3))
    colors[0] = 0
    # 只画边界，视野更干净
    edges = segmentation.find_boundaries(labels, mode="inner")
    out[edges] = colors[labels[edges]].astype(np.uint8)
    if draw_index and n <= max_index:
        for i, r in enumerate(measure.regionprops(labels), start=1):
            cy, cx = r.centroid
            cv2.putText(out, str(i), (int(cx) - 4, int(cy) + 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def save_distribution_figure(values, out_png: Path, title="尺寸分布", xlabel="等效直径 (µm)"):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].hist(v, bins=min(30, max(8, int(np.sqrt(v.size) * 1.5))), color="#4C78A8", edgecolor="white")
    ax[0].set_xlabel(xlabel)
    ax[0].set_ylabel("频数")
    ax[0].set_title(f"{title}（n={v.size}）")
    xs = np.sort(v)
    ax[1].plot(xs, np.arange(1, xs.size + 1) / xs.size * 100, color="#E45756", lw=1.6)
    ax[1].set_xlabel(xlabel)
    ax[1].set_ylabel("累积占比 (%)")
    ax[1].set_title("累积分布")
    ax[1].grid(alpha=0.3)
    for q, c in [(50, "k"), (90, "gray")]:
        val = np.percentile(xs, q)
        ax[1].axvline(val, ls="--", lw=0.8, color=c)
        ax[1].text(val, 5, f"D{q}={val:.3g}", rotation=90, fontsize=8, va="bottom", ha="right")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def write_excel(sheets: dict, out_xlsx: Path):
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        for name, df in sheets.items():
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                continue
            df.to_excel(w, sheet_name=str(name)[:31], index=False)


# ---------------------------------------------------------------- 子命令
def cmd_size(args):
    out = Path(args.out)
    files = list_images(Path(args.input))
    if not files:
        print("[!] 没有找到图片：", args.input)
        return
    um_per_px = args.scale * (0.001 if args.unit == "nm" else 1.0)
    detail, summary, all_d = [], [], []
    for f in files:
        g = imread_gray(f)
        mask = segment(g, args.method, args.polarity, args.classes, args.block, args.C,
                       args.manual, not args.no_clahe)
        mask = clean_mask(mask, args.min_size, args.open, args.close, fill=not args.no_fill)
        if args.split:
            lab = split_touching(mask, args.min_distance)
        else:
            lab, _ = measure.label(mask, return_num=True, connectivity=2)
        df = region_table(lab, um_per_px)
        if df.empty:
            print(f"[-] {f.name}：未分割出目标，跳过")
            continue
        df.insert(0, "文件", f.name)
        detail.append(df)
        all_d += df["等效直径_um"].tolist()
        seg_area = float(mask.sum())
        st = describe(df["等效直径_um"], 1.0, "um")
        st["文件"] = f.name
        st["面积分数_%"] = seg_area / mask.size * 100
        # ASTM E112 线性截距
        L = intercept_lengths(mask, step=args.step)
        if L.size:
            st["平均截距_um"] = float(L.mean() * um_per_px)
            st["截距标准差_um"] = float(L.std(ddof=1) * um_per_px) if L.size > 1 else 0.0
            st["截距数"] = int(L.size)
        summary.append(st)

        stem = f.stem
        rgb = imread_rgb(f)
        ov = overlay_labels(rgb, lab, draw_index=not args.no_index)
        ov = draw_scale_bar(ov, um_per_px)
        imwrite_u8(out / "size" / "figs" / f"{stem}_标注.png", ov)
        imwrite_u8(out / "size" / "figs" / f"{stem}_mask.png", mask.astype(np.uint8) * 255)
        save_distribution_figure(df["等效直径_um"], out / "size" / "figs" / f"{stem}_分布.png",
                                 title=f"{stem} 等效直径", xlabel=f"等效直径 ({args.unit})" if args.unit != "um" else "等效直径 (µm)")
        print(f"[+] {f.name}: 目标 {len(df)} 个, 面积分数 {st['面积分数_%']:.2f}%")

    if not detail:
        return
    d = pd.concat(detail, ignore_index=True)
    s = pd.DataFrame(summary)
    s = s[["文件"] + [c for c in s.columns if c != "文件"]]
    (out / "size").mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "size" / "逐颗粒明细.csv", index=False, encoding="utf-8-sig")
    write_excel({"逐颗粒明细": d, "逐图统计": s}, out / "size" / "尺寸统计.xlsx")
    save_distribution_figure(all_d, out / "size" / "figs" / "全部样本_分布.png",
                             title="全部图像合并", xlabel="等效直径 (µm)")
    meta = {"input": str(args.input), "unit": args.unit, "scale": args.scale,
            "um_per_px": um_per_px, "method": args.method, "polarity": args.polarity,
            "n_images": len(files), "n_objects": int(len(d))}
    (out / "size" / "参数.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[✓] 结果：{out / 'size' / '尺寸统计.xlsx'}")


def cmd_phase(args):
    out = Path(args.out)
    files = list_images(Path(args.input))
    if not files:
        print("[!] 没有找到图片：", args.input)
        return
    rows = []
    for f in files:
        g = imread_gray(f)
        k = max(2, int(args.classes))
        ts = filters.threshold_multiotsu(g, classes=k)
        q = np.digitize(g, ts)  # 0..k-1 由暗到亮
        frac = [(q == i).mean() * 100 for i in range(k)]
        row = {"文件": f.name}
        names = ["暗相_%", "中间相_%", "亮相_%", "第四相_%", "第五相_%"]
        for i, v in enumerate(frac):
            row[names[i] if i < len(names) else f"相{i}_%"] = round(v, 3)
        row["阈值"] = ", ".join(f"{t:.4f}" for t in ts)
        # 孔隙率：取最暗一类中低于 args.pore_value 的部分（默认按最暗类整体算）
        row["最暗相孔隙率_%"] = round(frac[0], 3)
        rows.append(row)
        # 伪彩
        cmap = plt.get_cmap("viridis", k)
        qc = (cmap(q)[..., :3] * 255).astype(np.uint8)
        imwrite_u8(out / "phase" / f"{f.stem}_相分布.png", qc)
    df = pd.DataFrame(rows)
    write_excel({"相含量": df}, out / "phase" / "相含量统计.xlsx")
    df.to_csv(out / "phase" / "相含量统计.csv", index=False, encoding="utf-8-sig")
    print(f"[✓] 结果：{out / 'phase' / '相含量统计.xlsx'}")


def cmd_defect(args):
    out = Path(args.out)
    files = list_images(Path(args.input))
    if not files:
        print("[!] 没有找到图片：", args.input)
        return
    rows = []
    for f in files:
        g = imread_gray(f)
        mask = segment(g, args.method, args.polarity, 3, args.block, args.C, args.manual, True)
        mask = clean_mask(mask, args.min_size, 1, 1, fill=False)
        lab, n = measure.label(mask, return_num=True, connectivity=2)
        skel = morphology.skeletonize(mask)
        ell = 0.0
        for r in measure.regionprops(lab):
            ell += (getattr(r, "axis_major_length", 0) - getattr(r, "axis_minor_length", 0))
        rows.append({
            "文件": f.name,
            "缺陷面积分数_%": round(mask.mean() * 100, 4),
            "缺陷数量": int(n),
            "骨架总长_px": int(skel.sum()),
            "骨架总长_um": round(skel.sum() * args.scale * (0.001 if args.unit == "nm" else 1), 3),
            "平均拉长量": round(ell, 2),
        })
        vis = imread_rgb(f)
        vis[mask] = (0.5 * vis[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        imwrite_u8(out / "defect" / f"{f.stem}_缺陷标记.png", vis)
        print(f"[+] {f.name}: 缺陷面积分数 {rows[-1]['缺陷面积分数_%']}%")
    df = pd.DataFrame(rows)
    write_excel({"缺陷统计": df}, out / "defect" / "缺陷统计.xlsx")
    print(f"[✓] 结果：{out / 'defect' / '缺陷统计.xlsx'}")


def _download(url: str, dst: Path, timeout=25):
    """带超时的下载，避免无网络时长时间挂起。"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except Exception:
        if dst.exists():
            dst.unlink(missing_ok=True)
        raise


def _superres(img: np.ndarray, factor: int, model_dir: Path) -> np.ndarray:
    """OpenCV dnn_superres + EDSR 模型（GitHub Saafke/EDSR_Tensorflow）。"""
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError("当前 OpenCV 未包含 dnn_superres 模块")
    model_dir.mkdir(parents=True, exist_ok=True)
    name = f"EDSR_x{factor}.pb"
    path = model_dir / name
    if not path.exists():
        url = f"https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/{name}"
        print(f"[i] 下载超分模型 {name} ...")
        _download(url, path)
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(path))
    sr.setModel("edsr", factor)
    return sr.upsample(img)


def cmd_enhance(args):
    out = Path(args.out)
    files = list_images(Path(args.input))
    for f in files:
        rgb = imread_rgb(f)
        lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = cv2.createCLAHE(clipLimit=args.clahe, tileGridSize=(8, 8)).apply(l)
        rgb2 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
        if args.denoise > 0:
            rgb2 = cv2.fastNlMeansDenoisingColored(rgb2, None, args.denoise, args.denoise, 7, 21)
        if args.sharpen > 0:
            blur = cv2.GaussianBlur(rgb2, (0, 0), 1.2)
            rgb2 = cv2.addWeighted(rgb2, 1 + args.sharpen, blur, -args.sharpen, 0)
        if args.superres in (2, 3, 4):
            try:
                rgb2 = _superres(rgb2, args.superres, out / "enhance" / "models")
            except Exception as e:  # 无网络时退化为 Lanczos
                print(f"[!] 超分模型不可用（{e}），改用 Lanczos 插值")
                rgb2 = cv2.resize(rgb2, None, fx=args.superres, fy=args.superres,
                                  interpolation=cv2.INTER_LANCZOS4)
        suffix = f"_增强{args.superres}x" if args.superres else "_增强"
        imwrite_u8(out / "enhance" / f"{f.stem}{suffix}.png", rgb2)
        print(f"[+] {f.name} -> {suffix}")
    print(f"[✓] 输出目录：{out / 'enhance'}")


def cmd_annotate(args):
    out = Path(args.out)
    files = list_images(Path(args.input))
    um_per_px = args.scale * (0.001 if args.unit == "nm" else 1.0)
    for f in files:
        rgb = imread_rgb(f)
        img = draw_scale_bar(rgb, um_per_px)
        if args.contour:
            g = imread_gray(f)
            mask = clean_mask(segment(g, args.method, args.polarity, 3),
                              args.min_size, 1, 2, fill=False)
            edges = segmentation.find_boundaries(mask, mode="outer")
            img[edges] = (0, 0, 255)
        if args.index:
            cv2.putText(img, f.stem[:40], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, f.stem[:40], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        imwrite_u8(out / "annotate" / f"{f.stem}_标注.png", img)
        print(f"[+] {f.name}")
    print(f"[✓] 输出目录：{out / 'annotate'}")


def cmd_xrd(args):
    out = Path(args.out)
    src = Path(args.input)
    spec_ext = {".csv", ".txt", ".xy", ".dat", ".asc", ".tsv"}
    if src.is_dir():
        files = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in spec_ext and p.is_file()]
    elif src.is_file():
        files = [src]
    else:
        files = []
    if not files:
        print("[!] 谱图子命令需要两列数据文件（.csv/.txt/.xy/.dat），当前未找到")
        return
    rows = []
    (out / "xrd").mkdir(parents=True, exist_ok=True)
    for f in files:
        try:
            df = pd.read_csv(f, sep=None, engine="python", header=None, comment="#")
        except Exception:
            df = pd.read_csv(f, sep=r"\s+", header=None, comment="#")
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.shape[1] < 2:
            print(f"[-] {f.name}: 列数不足，跳过")
            continue
        x = df.iloc[:, 0].to_numpy(float)
        y = df.iloc[:, 1].to_numpy(float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        is_2theta = (0 <= x.min()) and (x.max() <= 180)
        if is_2theta:
            dy = np.gradient(y, x)
            peaks, props = sp_signal.find_peaks(-dy, prominence=np.ptp(y) * 0.02)  # 上升沿起点
            cand, _ = sp_signal.find_peaks(y, prominence=np.ptp(y) * 0.03, distance=max(3, len(y) // 200))
            peaks = cand
        else:
            peaks, props = sp_signal.find_peaks(y, prominence=np.ptp(y) * 0.03,
                                                distance=max(3, len(y) // 200))
        for p in peaks:
            h = y[p]
            half = h / 2.0
            left = p
            while left > 0 and y[left] > half:
                left -= 1
            right = p
            while right < len(y) - 1 and y[right] > half:
                right += 1
            fwhm = x[right] - x[left]
            row = {"文件": f.name, "峰位": round(float(x[p]), 4), "峰高": round(float(y[p]), 4),
                   "半高宽": round(float(fwhm), 4)}
            if is_2theta and x[p] > 0:
                row["d值_Å"] = round(1.5406 / (2 * math.sin(math.radians(x[p] / 2))), 4)
            rows.append(row)
        # 出图
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(x, y, lw=0.9, color="#333")
        ax.plot(x[peaks], y[peaks], "v", ms=4, color="#E45756")
        ax.set_xlabel("2θ (°)" if is_2theta else "position")
        ax.set_ylabel("Intensity")
        ax.set_title(f.stem)
        fig.tight_layout()
        fig.savefig(out / "xrd" / f"{f.stem}_寻峰.png")
        plt.close(fig)
        print(f"[+] {f.name}: {len(peaks)} 个峰")
    if rows:
        df = pd.DataFrame(rows)
        write_excel({"寻峰结果": df}, out / "xrd" / "谱图寻峰.xlsx")
        print(f"[✓] 结果：{out / 'xrd' / '谱图寻峰.xlsx'}")


def cmd_report(args):
    out = Path(args.out)
    files = list(Path(args.input).rglob("*.csv"))
    sheets = {}
    for i, f in enumerate(files):
        try:
            sheets[f.stem[:25]] = pd.read_csv(f)
        except Exception:
            continue
    if not sheets:
        print("[!] 没找到可汇总的 CSV")
        return
    write_excel(sheets, out / "汇总.xlsx")
    print(f"[✓] 汇总：{out / '汇总.xlsx'}")


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(description="材料显微图像批量分析（scikit-image / OpenCV 开源栈）")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-i", "--input", required=True, help="图片文件或目录")
        sp.add_argument("-o", "--out", default="输出", help="输出目录")
        sp.add_argument("--scale", type=float, default=1.0, help="每像素对应的长度")
        sp.add_argument("--unit", default="um", choices=["um", "nm", "px"], help="长度单位")
        sp.add_argument("--method", default="otsu",
                        choices=["otsu", "triangle", "multi", "adaptive", "manual"])
        sp.add_argument("--polarity", default="dark", choices=["dark", "bright"],
                        help="目标相比基体暗(dark)还是亮(bright)")
        sp.add_argument("--classes", type=int, default=3)
        sp.add_argument("--block", type=int, default=51, help="自适应阈值窗口")
        sp.add_argument("--C", type=float, default=2.0)
        sp.add_argument("--manual", type=float, default=0.5, help="manual 方法的阈值 0~1")
        sp.add_argument("--min-size", type=int, default=64, help="最小目标像素数")
        sp.add_argument("--open", type=int, default=1, dest="open")
        sp.add_argument("--close", type=int, default=2)
        sp.add_argument("--no-fill", action="store_true")
        sp.add_argument("--no-clahe", action="store_true")

    s = sub.add_parser("size", help="尺寸与分布统计")
    common(s)
    s.add_argument("--split", action="store_true", help="分水岭拆开粘连目标")
    s.add_argument("--min-distance", type=int, default=7)
    s.add_argument("--step", type=int, default=3, help="截距法扫描行间隔")
    s.add_argument("--no-index", action="store_true")
    s.set_defaults(func=cmd_size)

    ph = sub.add_parser("phase", help="相含量/孔隙率")
    common(ph)
    ph.set_defaults(func=cmd_phase)

    d = sub.add_parser("defect", help="缺陷/裂纹定量")
    common(d)
    d.set_defaults(func=cmd_defect)

    e = sub.add_parser("enhance", help="增强/超分")
    common(e)
    e.add_argument("--clahe", type=float, default=2.0)
    e.add_argument("--denoise", type=float, default=5.0)
    e.add_argument("--sharpen", type=float, default=0.6)
    e.add_argument("--superres", type=int, default=0, choices=[0, 2, 3, 4])
    e.set_defaults(func=cmd_enhance)

    a = sub.add_parser("annotate", help="批量标注出图")
    common(a)
    a.add_argument("--contour", action="store_true", help="叠加目标轮廓")
    a.add_argument("--index", action="store_true", help="叠加文件名")
    a.set_defaults(func=cmd_annotate)

    x = sub.add_parser("xrd", help="谱图寻峰")
    common(x)
    x.set_defaults(func=cmd_xrd)

    r = sub.add_parser("report", help="汇总 CSV 到 Excel")
    r.add_argument("-i", "--input", required=True)
    r.add_argument("-o", "--out", default="输出")
    r.set_defaults(func=cmd_report)
    return p


def main():
    args = build_parser().parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()


