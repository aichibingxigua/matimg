#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kam_analyze.py —— KAM（核平均取向差）结果图的图像层定量

输入：EBSD 软件直接导出的 KAM 伪彩图（如 OIM/Aztec 的 KAM map，彩虹色标：蓝→青→绿→黄→红 表示 KAM 由低到高）。
输出：KAM 相对指数分布、分档面积分数、高 KAM 连通区域统计、晶界暗线长度密度、分布图与分档标注图。

重要前提：伪彩图只有颜色，没有数值。这里把色相单调映射成 0–1 的相对指数，
只能做“同一张图内部的高低比较”，不能换算成度（°），也不能跨图比较。
真要绝对 KAM 值，必须用原始取向数据（.ctf / .ang / .h5oina）。

用法：
  python kam_analyze.py --img kam.jpg --um-per-px 2.5 --out out_kam
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import ndimage as ndi
from skimage import measure, morphology
from skimage.morphology import skeletonize

plt.rcParams["axes.unicode_minus"] = False
for _f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    if _f in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
warnings.filterwarnings("ignore", category=FutureWarning)

# 彩虹色标上的色相分界（OpenCV 的 H 是 0–179）
HUE_BLUE = 100.0    # 蓝 / 青 分界
HUE_GREEN = 60.0    # 青绿 / 黄 分界
HUE_YELLOW = 40.0   # 黄 / 橙红 分界


def imread(p) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix or ".png", img)[1].tofile(str(p))


def crop_bottom_bar(rgb: np.ndarray, white=235.0, frac=0.25) -> np.ndarray:
    """裁掉底部白色信息条（比例尺、Step、Grid 等参数行）。"""
    g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    h = g.shape[0]
    rows_white = (g > white).mean(axis=1)
    cut = h
    for y in range(h - 1, int(h * 0.6), -1):
        if rows_white[y] > frac:
            cut = y
        elif cut - y > 6:
            break
    return rgb[:cut]


def kam_field(rgb: np.ndarray):
    """返回 (相对 KAM 指数 0–1, 有效掩膜, 暗线掩膜)。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    h_, s_, v_ = [hsv[..., i].astype(np.float32) for i in range(3)]
    valid = (s_ > 60) & (v_ > 40) & (v_ < 250)
    valid = morphology.remove_small_objects(valid, 64)
    valid = morphology.remove_small_holes(valid, 64)

    # 蓝(120)→青(90)→绿(60)→黄(30)→红(0)，色相越小 KAM 越高
    kam = np.clip((120.0 - h_) / 120.0, 0.0, 1.0)
    # 色相 > 120 的紫红段少见，按高值处理
    kam = np.where(h_ > 120, 1.0, kam)
    # 中值滤波压掉 JPEG 振噪，否则高 KAM 斑点会被噪声放大
    kf = cv2.medianBlur((kam * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    dark = (v_ < 85) & valid            # 晶界处的深色线
    return kf, valid, dark


def tier_map(kf: np.ndarray, valid: np.ndarray, hue: np.ndarray) -> np.ndarray:
    """按色相一段分三档，返回 uint8 标签图：1 低 / 2 中 / 3 高。"""
    t = np.zeros(kf.shape, dtype=np.uint8)
    t[valid] = 2
    t[valid & (hue > HUE_BLUE)] = 1
    t[valid & (hue < HUE_GREEN)] = 3
    return t


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="KAM 伪彩图的图像层定量")
    ap.add_argument("--img", required=True)
    ap.add_argument("--um-per-px", dest="upp", type=float, default=2.5,
                    help="每像素微米数；KAM 图常标注 Step 与 Grid，可用 视野宽/图宽 反算")
    ap.add_argument("--min-area-um2", dest="min_area", type=float, default=50.0,
                    help="高 KAM 连通区域的最小面积(um2)，小于此按斑点噪声忽略")
    ap.add_argument("--out", default="out_kam")
    return ap


def run(a) -> dict:
    """执行一次分析，返回汇总 dict（供 GUI 取关键数字）。"""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rgb = crop_bottom_bar(imread(a.img))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.float32)

    kf, valid, dark = kam_field(rgb)
    tmap = tier_map(kf, valid, hue)

    h, w = gray.shape
    area_mm2 = h * w * a.upp ** 2 / 1e6
    px_um2 = a.upp ** 2

    vals = kf[valid]
    p = {q: float(np.percentile(vals, q)) for q in (10, 50, 90, 99)}

    # ---- 分档面积分数（占有效区域）
    def frac(mask):
        return 100.0 * float((mask & valid).sum()) / float(valid.sum())

    tier_low = valid & (hue > HUE_BLUE)
    tier_mid = valid & (hue >= HUE_GREEN) & (hue <= HUE_BLUE)
    tier_high = valid & (hue < HUE_GREEN)
    hot = valid & (hue < HUE_YELLOW)

    # ---- 高 KAM（黄橙红）连通区域
    lab = measure.label(tier_high, connectivity=2)
    rows = []
    min_px = max(int(a.min_area / px_um2), 20)
    for r in measure.regionprops(lab):
        if r.area < min_px:
            continue
        rows.append({
            "编号": int(r.label),
            "面积_um2": round(r.area * px_um2, 1),
            "等效直径_um": round(2 * np.sqrt(r.area / np.pi) * a.upp, 1),
            "长轴_um": round(r.axis_major_length * a.upp, 1),
            "长短轴比": round(r.axis_major_length / max(r.axis_minor_length, 1e-6), 2),
            "质心x_px": round(r.centroid[1], 1),
            "质心y_px": round(r.centroid[0], 1),
        })
    hdf = pd.DataFrame(rows)

    # ---- 晶界暗线：只保留“细线”部分，排除深蓝色的大块低 KAM 区域
    thick = ndi.distance_transform_edt(dark)          # 到最近非暗像素的距离
    lines = dark & (thick <= 2.5)                     # 半宽 ≤2.5 px 才算线
    lines = morphology.remove_small_objects(lines, 20)
    sk = skeletonize(lines)
    line_len_um = float(sk.sum()) * a.upp
    line_density = line_len_um / 1000.0 / area_mm2 if area_mm2 > 0 else float("nan")

    info = [
        ("图像尺寸_px", f"{w} x {h}"),
        ("每像素_um", round(a.upp, 3)),
        ("视野面积_mm2", round(area_mm2, 4)),
        ("有效像素占比_%", round(100 * float(valid.mean()), 1)),
        ("KAM相对指数_p10", round(p[10], 3)),
        ("KAM相对指数_p50", round(p[50], 3)),
        ("KAM相对指数_p90", round(p[90], 3)),
        ("KAM相对指数_p99", round(p[99], 3)),
        ("低区(蓝)_%", round(frac(tier_low), 2)),
        ("中区(青绿)_%", round(frac(tier_mid), 2)),
        ("高区(绿以下)_%", round(frac(tier_high), 2)),
        ("很高区(黄橙红)_%", round(frac(hot), 3)),
        ("高KAM连通区_个数", int(len(hdf))),
        ("高KAM连通区_中位等效直径_um",
         round(float(hdf["等效直径_um"].median()), 1) if len(hdf) else None),
        ("晶界暗线_像素占比_%", round(100 * float(lines.mean()), 2)),
        ("晶界暗线_总长_um", round(line_len_um, 1)),
        ("晶界暗线密度_mm_per_mm2", round(line_density, 1)),
    ]
    sdf = pd.DataFrame(info, columns=["项目", "数值"])
    if len(hdf):
        hdf.to_csv(out / "kam_高区清单.csv", index=False, encoding="utf-8-sig")

    # ---- 图 1：分布
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
    ax[0].hist(vals, bins=50, color="#4C78A8", edgecolor="white")
    ax[0].axvline(p[50], ls="--", lw=0.9, color="k")
    ax[0].text(p[50], ax[0].get_ylim()[1] * 0.75, f"p50={p[50]:.2f}", fontsize=8,
               rotation=90, va="top", ha="right")
    ax[0].set_xlabel("KAM 相对指数（色相映射，0–1）"); ax[0].set_ylabel("像素数")
    ax[0].set_title("KAM 分布（单图内部相对比较）")
    xs = np.sort(vals)
    ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs) * 100, color="#E45756")
    ax[1].set_xlabel("KAM 相对指数"); ax[1].set_ylabel("累积 (%)")
    ax[1].set_title("累积分布")
    ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "kam_分布.png"); plt.close(fig)

    # ---- 图 2：分档标注 + 高区圈选
    vis = rgb.copy()
    colors = {1: (200, 160, 0), 2: (0, 180, 0), 3: (0, 0, 220)}   # BGR: 低=青, 中=绿, 高=红
    overlay = vis.copy()
    for k, col in colors.items():
        overlay[tmap == k] = col
    vis = cv2.addWeighted(overlay, 0.55, vis, 0.45, 0)
    for r in measure.regionprops(lab):
        if r.area < min_px:
            continue
        y0, x0, y1, x1 = r.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255), 1)
    imwrite(out / "kam_分档标注.png", vis)

    with pd.ExcelWriter(out / "kam_统计.xlsx", engine="openpyxl") as wf:
        sdf.to_excel(wf, sheet_name="汇总", index=False)
        if len(hdf):
            hdf.to_excel(wf, sheet_name="高KAM区域", index=False)

    print(sdf.to_string(index=False))
    print(f"\n[✓] {out / 'kam_统计.xlsx'}")
    return {row[0]: row[1] for row in info}


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
