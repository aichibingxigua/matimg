#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ipf_grain.py —— IPF（取向成像）彩色图按“晶界线”分割晶粒，并给每个晶粒打置信度

适用：EBSD 软件导出的 IPF 图（每个晶粒内部颜色近似均匀、晶界为细黑线）。
不适用：KAM/BC 这类灰度或连续渐变的图（那些用 kam_analyze.py / bc_grain_ws.py）。

做法：
  1. 按亮度找出细黑线（晶界），用距离变换剔掉“大块深色区域”，只留线
  2. 线以外区域做连通标记 → 一个连通域就是一个晶粒
  3. 换 4 组晶界阈值各跑一次，用 IoU 对齐，统计每个晶粒“被几次判出来”= 置信度
  4. 待复核/低置信晶粒裁图进 review/，人只看这一小部分

输出：晶粒清单 csv、统计 xlsx、编号标注图（绿/黄/红=置信度）、review/ 复核队列

用法：
  python ipf_grain.py --img ipf1.jpg --um-per-px 2.5 --out out_ipf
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
from skimage import measure, morphology, segmentation

plt.rcParams["axes.unicode_minus"] = False
for _f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    if _f in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
warnings.filterwarnings("ignore", category=FutureWarning)


def imread(p) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix or ".png", img)[1].tofile(str(p))


def crop_bottom_bar(rgb: np.ndarray, white=235.0, frac=0.25) -> np.ndarray:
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


def astm_g(na_mm2: float) -> float:
    if na_mm2 <= 0:
        return float("nan")
    return 1 + 3.32193 * np.log10(na_mm2 / 15.5)


def boundary_lines(rgb: np.ndarray, k: float, max_half_width: float = 3.0,
                   sigma: float = 15.0) -> np.ndarray:
    """细晶界掩膜：亮度比局部背景低 k 以上（自适应阈值），且局部半宽 ≤ max_half_width 像素。

    自适应而非全局固定阈值，是因为 IPF 图上晶界黑线的绝对亮度随底色变化
    （黄绿色晶粒里的晶界比深蓝晶粒里的更暗），固定阈值会把深色晶粒整块当成晶界。
    """
    v = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(v, (0, 0), sigma)
    dark = v < (bg - k)
    half = ndi.distance_transform_edt(dark)
    lines = dark & (half <= max_half_width)
    lines = morphology.remove_small_objects(lines, 30)
    # JPEG 让晶界断续，闭运算补口，否则相邻晶粒会串成一个
    return morphology.binary_closing(lines, morphology.disk(2))


def grains_from_lines(lines: np.ndarray, min_area_px: int, edge_band: int = 2) -> np.ndarray:
    body = ~lines
    body[:edge_band, :] = False
    body[-edge_band:, :] = False
    body[:, :edge_band] = False
    body[:, -edge_band:] = False
    labels, n = ndi.label(body, structure=np.ones((3, 3), dtype=int))
    keep = np.zeros(n + 1, dtype=bool)
    for r in measure.regionprops(labels):
        keep[r.label] = r.area >= min_area_px
    keep[0] = False
    lab = np.where(keep[labels], labels, 0).astype(np.int32)
    ids = np.unique(lab)
    ids = ids[ids > 0]
    remap = np.zeros(int(ids.max()) + 1, dtype=np.int32)
    for i, old in enumerate(ids, start=1):
        remap[old] = i
    return remap[lab]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = int(a.max()), int(b.max())
    if na == 0 or nb == 0:
        return np.zeros((na + 1, nb + 1), dtype=np.float32)
    idx = a.ravel().astype(np.int64) * (nb + 1) + b.ravel().astype(np.int64)
    inter = np.bincount(idx, minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    aa = np.bincount(a.ravel(), minlength=na + 1)
    bb = np.bincount(b.ravel(), minlength=nb + 1)
    union = aa[:, None] + bb[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou.astype(np.float32)


COLORS = {"高置信": (0, 170, 0), "待复核": (0, 200, 255), "低置信": (0, 0, 220)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IPF 图按晶界线分割晶粒 + 置信度")
    ap.add_argument("--img", required=True)
    ap.add_argument("--um-per-px", dest="upp", type=float, default=2.5)
    ap.add_argument("--min-area-um2", dest="min_area", type=float, default=200.0)
    ap.add_argument("--k-thrs", dest="k_thrs", type=float, nargs="+", default=[22, 27, 32, 37],
                    help="自适应晶界对比度阈值组（投票）")
    ap.add_argument("--iou-thr", dest="iou_thr", type=float, default=0.5)
    ap.add_argument("--conf-high", dest="conf_high", type=float, default=0.8)
    ap.add_argument("--conf-low", dest="conf_low", type=float, default=0.4)
    ap.add_argument("--out", default="out_ipf")
    return ap


def run(a) -> dict:
    """执行一次分析，返回汇总 dict（供 GUI 取关键数字）。"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rgb = crop_bottom_bar(imread(a.img))
    h, w = rgb.shape[:2]
    min_px = max(int(a.min_area / a.upp ** 2), 20)

    runs = []
    for k in a.k_thrs:
        lab = grains_from_lines(boundary_lines(rgb, k), min_px)
        runs.append({"k": k, "n": int(lab.max()), "labels": lab})
        print(f"[run] k={k:>5} → {int(lab.max()):>3} 个晶粒")

    # 基准跑用“中位晶粒数”那组，而不是最多那组：最多那组通常已经过分割
    counts = sorted(r["n"] for r in runs)
    mid = counts[len(counts) // 2]
    base = min(runs, key=lambda r: abs(r["n"] - mid))
    others = [r["labels"] for r in runs if r is not base]
    hits = np.zeros(int(base["labels"].max()) + 1, dtype=np.int32)
    for lab in others:
        m = iou_matrix(base["labels"], lab)[1:, 1:]
        if m.size:
            hits[1:] += (m.max(axis=1) >= a.iou_thr)
    conf = hits / max(len(others), 1)

    labels = base["labels"]
    rows = []
    for r in measure.regionprops(labels):
        # 贴边判据要留出 edge_band 的隔离带宽度，否则永远判不出贴边晶粒
        edge = (r.bbox[0] <= 3 or r.bbox[1] <= 3 or r.bbox[2] >= h - 3 or r.bbox[3] >= w - 3)
        c = float(conf[r.label])
        grade = "高置信" if c >= a.conf_high else ("待复核" if c >= a.conf_low else "低置信")
        rows.append({
            "编号": int(r.label),
            "面积_um2": round(r.area * a.upp ** 2, 1),
            "等效直径_um": round(2 * np.sqrt(r.area / np.pi) * a.upp, 1),
            "长轴_um": round(r.axis_major_length * a.upp, 1),
            "短轴_um": round(r.axis_minor_length * a.upp, 1),
            "长短轴比": round(r.axis_major_length / max(r.axis_minor_length, 1e-6), 2),
            "圆度": round(float(r.solidity), 3),
            "置信度": round(c, 3),
            "等级": grade,
            "贴边": bool(edge),
            "质心x_px": round(r.centroid[1], 1),
            "质心y_px": round(r.centroid[0], 1),
            "bbox": tuple(int(x) for x in r.bbox),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print("[!] 没分出晶粒，调 --v-thrs 或减小 --min-area-um2")
        return

    hi = df[df["等级"] == "高置信"]
    rv = df[df["等级"] == "待复核"]
    lo = df[df["等级"] == "低置信"]
    area_mm2 = h * w * a.upp ** 2 / 1e6
    d_all = df["等效直径_um"].astype(float)
    d_core = df.loc[~df["贴边"], "等效直径_um"].astype(float)
    d_core_hi = df.loc[(~df["贴边"]) & (df["等级"] == "高置信"), "等效直径_um"].astype(float)
    d_rms = float(np.sqrt((d_all ** 2).mean()))          # 面积加权平均直径
    frag = int((d_all < 50).sum())
    na = len(df) / area_mm2
    lines_frac = 100 * float(boundary_lines(rgb, float(np.median(a.k_thrs))).mean())

    info = [
        ("图像尺寸_px", f"{w} x {h}"),
        ("每像素_um", round(a.upp, 3)),
        ("视野面积_mm2", round(area_mm2, 3)),
        ("晶粒数", int(len(df))),
        ("非贴边晶粒数", int(len(df) - df["贴边"].sum())),
        ("平均等效直径_um", round(float(d_all.mean()), 1)),
        ("面积加权平均直径_um", round(d_rms, 1)),
        ("中位_um", round(float(d_all.median()), 1)),
        ("小于50um碎块数", frag),
        ("非贴边_中位_um", round(float(d_core.median()), 1) if len(d_core) else None),
        ("非贴边高置信_中位_um", round(float(d_core_hi.median()), 1) if len(d_core_hi) else None),
        ("非贴边高置信_个数", int(len(d_core_hi))),
        ("平均长短轴比", round(float(df["长短轴比"].mean()), 2)),
        ("面积占比_%", round(100 * float((labels > 0).mean()), 1)),
        ("晶界像素占比_%", round(lines_frac, 2)),
        ("晶粒数密度_个每mm2", round(na, 1)),
        ("ASTM晶粒度G", round(astm_g(na), 2)),
        ("高置信晶粒数", int(len(hi))),
        ("待复核晶粒数", int(len(rv))),
        ("低置信晶粒数", int(len(lo))),
        ("高置信_中位_um", round(float(hi["等效直径_um"].median()), 1) if len(hi) else None),
    ]
    sdf = pd.DataFrame(info, columns=["项目", "数值"])

    df.drop(columns=["bbox"]).to_csv(out / "ipf晶粒清单.csv", index=False, encoding="utf-8-sig")

    # ── 人工复核队列：逐个裁图 + 拼成一张复核图 + 单独成表 ──
    rdir = out / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    for old in rdir.glob("复核_*_置信*.png"):   # 清掉上一轮残留，避免编号/置信度变了留下旧图
        old.unlink()
    rv_rows = df[df["等级"] != "高置信"].copy()
    crops = []
    for _, row in rv_rows.iterrows():
        y0, x0, y1, x1 = row["bbox"]
        gid = int(row["编号"])
        # 留足上下文：边距取 0.6 倍晶粒尺寸，至少 30 px，否则小碎块裁出来只有一条缝看不清
        m = max(int(0.6 * max(y1 - y0, x1 - x0)), 30)
        w_y0, w_x0 = max(y0 - m, 0), max(x0 - m, 0)
        w_y1, w_x1 = min(y1 + m, h), min(x1 + m, w)
        crop = rgb[w_y0:w_y1, w_x0:w_x1].copy()
        # 把候选晶粒的轮廓描出来，人要一眼看到“说的是哪一块”
        mask = (labels[w_y0:w_y1, w_x0:w_x1] == gid).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, COLORS["低置信"], 2)
        fn = f'复核_{gid:03d}_置信{float(row["置信度"]):.2f}.png'
        imwrite(rdir / fn, crop)
        crops.append((row, crop, fn))

    if crops:
        # 复核拼图：一行 4 张，每张上方写 编号·置信度·直径
        ncol = 4
        nrow = int(np.ceil(len(crops) / ncol))
        cell = 320
        sheet = np.full((nrow * cell, ncol * (cell + 10), 3), 255, dtype=np.uint8)
        for i, (row, crop, _fn) in enumerate(crops):
            r_, c_ = divmod(i, ncol)
            hh, ww = crop.shape[:2]
            s = min((cell - 34) / max(hh, 1), (cell - 14) / max(ww, 1))
            small = cv2.resize(crop, (max(int(ww * s), 1), max(int(hh * s), 1)),
                               interpolation=cv2.INTER_AREA)
            oy = r_ * cell + 26
            ox = c_ * (cell + 10) + (cell - small.shape[1]) // 2
            sheet[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
            cap = f'{int(row["编号"])}  {row["置信度"]:g}  {row["等效直径_um"]:.0f}um'
            cv2.putText(sheet, cap, (c_ * (cell + 10) + 6, r_ * cell + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
        imwrite(out / "ipf_复核拼图.png", sheet)

        # 人工复核单列一张表，留空两列给人填
        rv_tbl = pd.DataFrame({
            "编号": rv_rows["编号"].astype(int),
            "置信度": rv_rows["置信度"],
            "等级": rv_rows["等级"],
            "等效直径_um": rv_rows["等效直径_um"],
            "面积_um2": rv_rows["面积_um2"],
            "质心x_px": rv_rows["质心x_px"],
            "质心y_px": rv_rows["质心y_px"],
            "贴边": rv_rows["贴边"],
            "裁剪图文件": [f for _r, _c, f in crops],
            "人工判断(填:真晶粒/碎块)": "",
            "备注": "",
        })
        rv_tbl.to_csv(rdir / "复核清单.csv", index=False, encoding="utf-8-sig")

    # 标注图
    vis = rgb.copy()
    edges = segmentation.find_boundaries(labels, mode="inner")
    band = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for g, col in COLORS.items():
        ids = list(df.loc[df["等级"] == g, "编号"])
        if ids:
            band[np.isin(labels, ids)] = col
    edges &= band.any(axis=2)
    vis[edges] = band[edges]
    for _, row in df.iterrows():
        cy, cx = int(row["质心y_px"]), int(row["质心x_px"])
        txt = f'{int(row["编号"])}·{row["等效直径_um"]:.0f}µm'
        cv2.putText(vis, txt, (cx - 18, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (cx - 18, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLORS.get(row["等级"], (0, 0, 0)), 1, cv2.LINE_AA)
    imwrite(out / "ipf晶粒标注.png", vis)

    # 分布图
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
    ax[0].hist(d_all, bins=max(5, min(15, len(d_all) // 2)), color="#4C78A8", edgecolor="white")
    ax[0].set_xlabel("等效圆直径 (µm)")
    ax[0].set_ylabel("晶粒数")
    ax[0].set_title(f"晶粒尺寸分布 (n={len(d_all)})")
    xs = np.sort(d_all.values)
    ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs) * 100, color="#E45756")
    ax[1].axvline(float(d_all.median()), ls="--", lw=0.9, color="k")
    ax[1].set_xlabel("等效圆直径 (µm)")
    ax[1].set_ylabel("累积 (%)")
    ax[1].set_title(f"D50 = {d_all.median():.0f} µm")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ipf晶粒尺寸分布.png")
    plt.close(fig)

    with pd.ExcelWriter(out / "ipf晶粒统计.xlsx", engine="openpyxl") as wf:
        sdf.to_excel(wf, sheet_name="汇总", index=False)
        df.drop(columns=["bbox"]).to_excel(wf, sheet_name="晶粒清单", index=False)
        hi.drop(columns=["bbox"]).to_excel(wf, sheet_name="高置信", index=False)
        if crops:
            rv_tbl.to_excel(wf, sheet_name="人工复核", index=False)

    print("\n" + sdf.to_string(index=False))
    print(f"\n[✓] {out / 'ipf晶粒统计.xlsx'}")
    return {row[0]: row[1] for row in info}


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
