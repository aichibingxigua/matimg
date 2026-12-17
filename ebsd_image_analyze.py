#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ebsd_image_analyze.py —— 从 EBSD 结果图（IPF / BC / KAM 截图）做快速统计

定位：图像级快速估算。真正的取向/晶界/织构定量请用原始 .cpr/.crc 数据
（kikuchipy + orix，见 analyze_cpr.py）。

用法：
  python ebsd_image_analyze.py --ipf "1x.jpg" --bc "1-Map.jpg" --kam "kam.jpg" \
      --step 5 --out 输出\\tb6
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation, filters, color

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
plt.rcParams["axes.unicode_minus"] = False
for _f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    if _f in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    buf.tofile(str(path))


def crop_scalebar(rgb):
    """去掉底部白色比例尺条 / 边框。"""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    # 从下往上找"整行几乎全白"的起始行
    rows_white = (gray > 245).mean(axis=1)
    cut = h
    for y in range(h - 1, max(h // 2, 0), -1):
        if rows_white[y] > 0.35:
            cut = y
        elif cut - y > 40:
            break
    # 左右/上边也收一点
    cols_white = (gray > 245).mean(axis=0)
    x0 = 0
    while x0 < w // 4 and cols_white[x0] > 0.5:
        x0 += 1
    x1 = w
    while x1 > 3 * w // 4 and cols_white[x1 - 1] > 0.5:
        x1 -= 1
    y0 = 0
    while y0 < h // 4 and rows_white[y0] > 0.5:
        y0 += 1
    return rgb[y0:cut, x0:x1], (x0, y0, x1, cut)


def segment_grains(rgb, min_area_px=800, k=45, sigma=4.0, edge_pct=97.0):
    """IPF 配色图 -> 晶粒标签。

    思路：晶粒内取向渐变平缓、晶粒之间颜色突变。用 LAB 颜色梯度的强边缘把图切开，
    再做连通域，避免把同一晶粒内部的渐变色误切成多块（比起全局 k-means 稳得多）。
    """
    sm = cv2.GaussianBlur(rgb, (0, 0), 2.0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    grad = np.zeros(sm.shape[:2], np.float32)
    for c in range(3):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        grad = np.maximum(grad, cv2.magnitude(gx, gy))
    grad = cv2.GaussianBlur(grad, (0, 0), 1.2)
    thr = np.percentile(grad, edge_pct)
    edge = grad > thr
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8), 1) > 0
    region = ~edge
    lab_img, n = ndi.label(region)
    # 去掉碎块并压缩编号（相邻块保持不同标签，不能二次 label）
    sizes = np.bincount(lab_img.ravel())
    keep = [u for u in range(1, sizes.size) if sizes[u] >= min_area_px]
    lut = np.zeros(sizes.size, dtype=np.int32)
    for i, u in enumerate(keep, start=1):
        lut[u] = i
    return lut[lab_img]


def grain_table(lab, step_um):
    px_area = step_um ** 2
    rows = []
    h, w = lab.shape
    for i, r in enumerate(measure.regionprops(lab), start=1):
        a_px = r.area
        d_eq = 2 * np.sqrt(a_px / np.pi) * step_um
        major = r.axis_major_length * step_um
        minor = r.axis_minor_length * step_um
        # 是否贴边（等效直径可能被低估）
        edge = r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] >= h - 1 or r.bbox[3] >= w - 1
        rows.append({
            "晶粒编号": i,
            "面积_um2": a_px * px_area,
            "等效直径_um": d_eq,
            "长轴_um": major,
            "短轴_um": minor,
            "长短轴比": major / minor if minor > 0 else np.nan,
            "贴边": bool(edge),
        })
    return pd.DataFrame(rows)


def astm_grain_number(n_per_mm2):
    """ASTM E112：N_A[mm^-2] = 15.5 * 2^(G-1)  =>  G = 1 + 3.32193*lg(N_A/15.5)"""
    if n_per_mm2 <= 0:
        return np.nan
    return 1 + 3.32193 * np.log10(n_per_mm2 / 15.5)


def bc_analysis(rgb, step_um):
    """BC/带衬度图：未索引块（白亮）、低带衬度区（晶界/变形）占比。"""
    g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    t_hi = np.percentile(g, 99.0)
    bright = g > max(t_hi, 200)
    bright = morphology.remove_small_objects(bright, 40) if hasattr(morphology, "remove_small_objects") else bright
    lo = filters.threshold_otsu(g)
    dark = g < lo
    edges = segmentation.find_boundaries(cv2.GaussianBlur(g, (0, 0), 1.0) < lo, mode="inner")
    boundary_len_um = edges.sum() * step_um
    area_mm2 = g.size * step_um ** 2 / 1e6
    return {
        "BC视野面积_mm2": round(area_mm2, 4),
        "白亮块面积分数_%": round(bright.mean() * 100, 3),
        "白亮块数量": int(measure.label(bright).max() if bright.any() else 0),
        "低衬度区面积分数_%": round(dark.mean() * 100, 3),
        "界面_低衬度线密度_um_per_mm2": round(boundary_len_um / area_mm2, 1),
    }, bright


def kam_analysis(rgb):
    """KAM 彩虹图：按色相分低/中/高三档占比（蓝低、绿中、黄红高）。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    hch = hsv[..., 0].astype(np.int16) * 2  # 0-360
    sat = hsv[..., 1]
    valid = sat > 40
    total = max(valid.sum(), 1)
    masks = {
        "低(蓝/青 180-260°)": (hch >= 180) & (hch < 260) & valid,
        "中(绿/黄 60-180°)": (hch >= 60) & (hch < 180) & valid,
        "高(橙/红 0-60°或>300°)": (((hch >= 0) & (hch < 60)) | (hch >= 300)) & valid,
    }
    out = {k: round(float(m.sum()) / total * 100, 2) for k, m in masks.items()}
    out["彩色像素占比_%"] = round(total / hch.size * 100, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipf"); ap.add_argument("--bc"); ap.add_argument("--kam")
    ap.add_argument("--step", type=float, default=5.0, help="EBSD 步长 µm")
    ap.add_argument("--grid", default="", help="数据网格 xCells x yCells，如 407x278，用于按图幅换算 µm/px")
    ap.add_argument("--min-d", dest="min_d", type=float, default=40.0, help="滤除小于该等效直径(µm)的碎块")
    ap.add_argument("--edge-pct", dest="edge_pct", type=float, default=82.0, help="颜色梯度分位数，越小切得越碎")
    ap.add_argument("--out", default="输出")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sheets = {}
    info = {"步长_um": a.step}

    if a.ipf and Path(a.ipf).exists():
        rgb = crop_scalebar(imread(a.ipf))[0]
        upp = a.step
        if a.grid:
            xc = int(a.grid.lower().split("x")[0])
            upp = a.step * xc / rgb.shape[1]
        info["每像素_um"] = round(upp, 3)
        min_px = max(int((a.min_d ** 2 * 0.785) / upp ** 2), 30)
        lab = segment_grains(rgb, min_area_px=min_px, edge_pct=a.edge_pct)
        df = grain_table(lab, upp)
        core = df  # 用全部晶粒统计，贴边晶粒单独标记
        d = core["等效直径_um"]
        h, w = lab.shape
        area_mm2 = h * w * upp ** 2 / 1e6
        n_mm2 = len(core) / area_mm2
        info.update({
            "视场尺寸_um": f"{w * upp:.0f} x {h * upp:.0f}",
            "视野面积_mm2": round(area_mm2, 3),
            "晶粒数": int(len(df)),
            "非贴边晶粒数": int((~df["贴边"]).sum()),
            "非贴边平均等效直径_um": round(float(df.loc[~df["贴边"], "等效直径_um"].mean()), 2) if (~df["贴边"]).any() else None,
            "平均等效直径_um": round(float(d.mean()), 2),
            "中位_um": round(float(d.median()), 2),
            "D10_um": round(float(np.percentile(d, 10)), 2),
            "D90_um": round(float(np.percentile(d, 90)), 2),
            "晶粒数密度_个每mm2": round(n_mm2, 1),
            "ASTM晶粒度G": round(float(astm_grain_number(n_mm2)), 2),
            "晶粒面积占比_%": round(float((lab > 0).mean() * 100), 2),
        })
        sheets["晶粒清单"] = df
        # 标注图
        vis = rgb.copy()
        edges = segmentation.find_boundaries(lab, mode="inner")
        vis[edges] = (0, 0, 0)
        for i, r in enumerate(measure.regionprops(lab), start=1):
            cy, cx = r.centroid
            if r.area > 1500:
                cv2.putText(vis, str(i), (int(cx) - 8, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(vis, str(i), (int(cx) - 8, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
        imwrite(out / "晶粒标注.png", vis)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].hist(d, bins=min(15, max(5, len(d) // 2)), color="#4C78A8", edgecolor="white")
        ax[0].set_xlabel("等效圆直径 (µm)"); ax[0].set_ylabel("晶粒数")
        ax[0].set_title(f"晶粒尺寸分布 (n={len(core)})")
        ax[1].plot(np.sort(d), np.arange(1, len(d) + 1) / len(d) * 100, color="#E45756")
        ax[1].set_xlabel("等效圆直径 (µm)"); ax[1].set_ylabel("累积 (%)")
        ax[1].axvline(np.median(d), ls="--", lw=0.8, color="k")
        ax[1].text(np.median(d), 5, f"D50={np.median(d):.1f}", rotation=90, va="bottom", ha="right", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "晶粒尺寸分布.png"); plt.close(fig)

    if a.bc and Path(a.bc).exists():
        rgb = crop_scalebar(imread(a.bc))[0]
        st, bright = bc_analysis(rgb, upp if "upp" in dir() else a.step)
        info.update(st)
        vis = rgb.copy(); vis[bright] = (0, 0, 255)
        imwrite(out / "BC_未索引标记.png", vis)

    if a.kam and Path(a.kam).exists():
        rgb = crop_scalebar(imread(a.kam))[0]
        km = kam_analysis(rgb)
        info.update({f"KAM_{k}": v for k, v in km.items()})

    df = pd.DataFrame(sorted(info.items()), columns=["项目", "数值"])
    sheets["汇总"] = df
    with pd.ExcelWriter(out / "EBSD图像级统计.xlsx", engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)
    print(df.to_string(index=False))
    print(f"\n[✓] {out / 'EBSD图像级统计.xlsx'}")


if __name__ == "__main__":
    main()






