#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
grain_confidence.py —— 晶粒分割“带置信度”版：多组参数投票 + 低置信人工复核队列

适用：BC（带衬度）图、灰度金相图里晶粒内部亮、晶界暗线的场合。不适用于 IPF/KAM 彩色图。

核心思路（AI 只给候选 + 置信度，人只复核低置信项）：
  同一张图，用 N 组参数（阈值相对 Otsu 的偏移 × 种子点最小间距）各分割一次，
  用 IoU 把各次结果里的晶粒按位置对齐，统计某个晶粒“被几次判出来”的比例，即为置信度。
  置信度高 = 换参数也稳定存在；置信度低 = 忽隐忽现，多半是噪声、粘连或过分割，交给人看。

置信度的含义要说清：它只反映“参数稳健性”，不等于物理上正确。
它的用途是把人工复核的时间集中到真正可疑的那一小部分晶粒上。

输出：
  grain_conf.csv        晶粒清单（含置信度、等级）
  grain_conf_统计.xlsx   全部 / 高置信 / 待复核 三张表 + 汇总
  grain_conf_overlay.png 绿=高置信、黄=待复核、红=低置信（建议剔除）
  review/               待复核与低置信晶粒的裁剪图 + review/复核清单.csv

用法：
  python grain_confidence.py --img BC.tif --um-per-px 2.667 --out out_conf
  python grain_confidence.py --img BC.tif --um-per-px 2.667 --conf-high 0.9 --conf-low 0.5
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
from skimage import measure, morphology, segmentation, filters
from skimage.feature import peak_local_max

plt.rcParams["axes.unicode_minus"] = False
for _f in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    if _f in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

# skimage 0.26 对部分旧参数名有 FutureWarning，命令行里太吵，这里屏蔽
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------- 读图/预处理
def imread(p) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img: np.ndarray):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix or ".png", img)[1].tofile(str(p))


def crop_bottom_bar(rgb: np.ndarray, white=235.0, frac=0.25) -> np.ndarray:
    """裁掉底部白色信息条（比例尺/参数行）。对纯灰度显微图一般不触发。"""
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


# ---------------------------------------------------------------- 单次分割
def segment_once(gray: np.ndarray, thr_offset: float, min_dist: int,
                 min_area_px: int) -> tuple[np.ndarray, float]:
    """一组参数分割一次，返回 (labels, 阈值)。thr_offset 是对 Otsu 阈值的灰度偏移。"""
    sm = cv2.medianBlur(gray, 5)
    thr = float(filters.threshold_otsu(sm)) + float(thr_offset)
    mask = sm > thr
    mask = morphology.remove_small_objects(mask, max(int(min_area_px), 50))
    mask = morphology.binary_closing(mask, morphology.disk(3))
    mask = ndi.binary_fill_holes(mask)

    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=max(int(min_dist), 2),
                            labels=mask, exclude_border=False)
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i

    # 在整幅图上按亮度做分水岭扩展，让晶界落在暗线中心（避免 mask 内缩导致面积偏小）
    gs = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    labels = segmentation.watershed(-gs, markers)

    # 去掉小于最小面积的碎片并重新编号
    keep = np.zeros(labels.max() + 1, dtype=bool)
    for r in measure.regionprops(labels):
        keep[r.label] = r.area >= min_area_px
    keep[0] = False
    labels = np.where(keep[labels], labels, 0).astype(np.int32)
    # 重新连续编号，保证与 regionprops 一一对应
    uniq = np.unique(labels)
    uniq = uniq[uniq > 0]
    remap = np.zeros(labels.max() + 1, dtype=np.int32)
    for new_id, old in enumerate(uniq, start=1):
        remap[old] = new_id
    labels = remap[labels]
    return labels, thr


# ---------------------------------------------------------------- IoU 对齐
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """返回 (na+1)×(nb+1) 的 IoU 矩阵，第 0 行/列为背景，忽略。"""
    na, nb = int(a.max()), int(b.max())
    if na == 0 or nb == 0:
        return np.zeros((na + 1, nb + 1), dtype=np.float32)
    idx = a.ravel().astype(np.int64) * (nb + 1) + b.ravel().astype(np.int64)
    inter = np.bincount(idx, minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    area_a = np.bincount(a.ravel(), minlength=na + 1)
    area_b = np.bincount(b.ravel(), minlength=nb + 1)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou.astype(np.float32)


def vote_confidence(base: np.ndarray, others: list[np.ndarray], iou_thr: float) -> np.ndarray:
    """对 base 的每个晶粒，统计在 others 中有多少次存在 IoU≥阈值的对应区域。"""
    n = len(others)
    hits = np.zeros(int(base.max()) + 1, dtype=np.int32)
    for lab in others:
        m = iou_matrix(base, lab)[1:, 1:]
        if m.size == 0:
            continue
        best = m.max(axis=1)
        hits[1:] += (best >= iou_thr)
    return hits / max(n, 1)


# ---------------------------------------------------------------- 出表
def region_table(labels: np.ndarray, upp: float, min_area_um2: float,
                 conf: np.ndarray | None = None,
                 conf_high=0.8, conf_low=0.4) -> pd.DataFrame:
    h, w = labels.shape
    rows = []
    for r in measure.regionprops(labels):
        if r.area * upp ** 2 < min_area_um2:
            continue
        d_eq = 2 * np.sqrt(r.area / np.pi) * upp
        edge = (r.bbox[0] == 0 or r.bbox[1] == 0 or
                r.bbox[2] >= h - 1 or r.bbox[3] >= w - 1)
        c = float(conf[r.label]) if conf is not None else float("nan")
        if conf is not None:
            grade = "高置信" if c >= conf_high else ("待复核" if c >= conf_low else "低置信")
        else:
            grade = ""
        rows.append({
            "编号": int(r.label),
            "面积_um2": round(r.area * upp ** 2, 1),
            "等效直径_um": round(d_eq, 2),
            "长轴_um": round(r.axis_major_length * upp, 1),
            "短轴_um": round(r.axis_minor_length * upp, 1),
            "长短轴比": round(r.axis_major_length / max(r.axis_minor_length, 1e-6), 2),
            "圆度": round(float(r.solidity), 3),
            "置信度": round(c, 3) if conf is not None else "",
            "等级": grade,
            "贴边": bool(edge),
            "质心x_px": round(r.centroid[1], 1),
            "质心y_px": round(r.centroid[0], 1),
            "bbox": r.bbox,
        })
    return pd.DataFrame(rows)


COLORS = {  # BGR
    "高置信": (0, 170, 0),
    "待复核": (0, 200, 255),
    "低置信": (0, 0, 220),
}


def draw_overlay(rgb: np.ndarray, labels: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    vis = rgb.copy()
    grade_of = dict(zip(df["编号"], df["等级"]))
    bands = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for g, col in COLORS.items():
        ids = [i for i, v in grade_of.items() if v == g]
        if ids:
            bands[np.isin(labels, ids)] = col
    edges = segmentation.find_boundaries(labels, mode="inner")
    # 只在有等级的区域描边，避免未入表的碎片干扰
    edges &= bands.any(axis=2)
    vis[edges] = bands[edges]
    for _, row in df.iterrows():
        cy, cx = int(row["质心y_px"]), int(row["质心x_px"])
        txt = f'{row["编号"]}·{float(row["置信度"]):.2f}'
        cv2.putText(vis, txt, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, COLORS.get(row["等级"], (0, 0, 0)), 1, cv2.LINE_AA)
    return vis


def build_review_sheet(crops, out_png: Path, ncol: int = 4, cell: int = 320):
    """把复核裁剪图拼成一张图（一行 ncol 张），每张上方写 编号·置信度·直径。"""
    if not crops:
        return None
    nrow = int(np.ceil(len(crops) / ncol))
    sheet = np.full((nrow * cell, ncol * (cell + 10), 3), 255, dtype=np.uint8)
    for i, (row, crop, _fn) in enumerate(crops):
        r_, c_ = divmod(i, ncol)
        hh, ww = crop.shape[:2]
        s = min((cell - 34) / max(hh, 1), (cell - 14) / max(ww, 1))
        small = cv2.resize(crop, (max(int(ww * s), 1), max(int(hh * s), 1)),
                           interpolation=cv2.INTER_AREA)
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        oy = r_ * cell + 26
        ox = c_ * (cell + 10) + (cell - small.shape[1]) // 2
        sheet[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
        cap = f'{int(row["编号"])}  {float(row["置信度"]):g}  {float(row["等效直径_um"]):.0f}um'
        cv2.putText(sheet, cap, (c_ * (cell + 10) + 6, r_ * cell + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
    imwrite(out_png, sheet)
    return out_png


def export_review(rgb: np.ndarray, df: pd.DataFrame, labels: np.ndarray, out_dir: Path):
    """把待复核/低置信晶粒裁出来 → 人工复核队列 + 复核拼图 + 复核表。

    裁剪图留足上下文（边距 0.6 倍晶粒尺寸、至少 30 px）并描出候选轮廓，
    这样人一眼能看出“说的是哪一块”，而不是拿到一条缝。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("复核_*_置信*.png"):   # 清掉上一轮残留
        old.unlink()
    h, w = rgb.shape[:2]
    crops = []
    for _, row in df.iterrows():
        if row["等级"] == "高置信":
            continue
        y0, x0, y1, x1 = row["bbox"]
        gid = int(row["编号"])
        m = max(int(0.6 * max(y1 - y0, x1 - x0)), 30)
        ys, xs = max(y0 - m, 0), max(x0 - m, 0)
        ye, xe = min(y1 + m, h), min(x1 + m, w)
        crop = rgb[ys:ye, xs:xe].copy()
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        mask = (labels[ys:ye, xs:xe] == gid).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, COLORS["低置信"], 2)
        name = f'复核_{gid:03d}_置信{float(row["置信度"]):.2f}.png'
        imwrite(out_dir / name, crop)
        crops.append((row, crop, name))

    tbl = None
    if crops:
        build_review_sheet(crops, out_dir.parent / "grain_conf_复核拼图.png")
        tbl = pd.DataFrame({
            "编号": [int(r["编号"]) for r, _c, _f in crops],
            "置信度": [float(r["置信度"]) for r, _c, _f in crops],
            "等级": [r["等级"] for r, _c, _f in crops],
            "等效直径_um": [r["等效直径_um"] for r, _c, _f in crops],
            "质心x_px": [r["质心x_px"] for r, _c, _f in crops],
            "质心y_px": [r["质心y_px"] for r, _c, _f in crops],
            "裁剪图文件": [f for _r, _c, f in crops],
            "人工判断(填:真晶粒/碎块)": "",
            "备注": "",
        })
        tbl.to_csv(out_dir / "复核清单.csv", index=False, encoding="utf-8-sig")
    return len(crops), tbl


def plot_distributions(df: pd.DataFrame, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    d_all = df["等效直径_um"].astype(float)
    d_hi = df.loc[df["等级"] == "高置信", "等效直径_um"].astype(float)
    ax = axes[0]
    bins = max(5, min(15, len(d_all) // 2))
    ax.hist(d_all, bins=bins, color="#9AA5B1", edgecolor="white", label=f"全部 n={len(d_all)}")
    if len(d_hi):
        ax.hist(d_hi, bins=bins, color="#4C78A8", edgecolor="white", alpha=0.85,
                label=f"高置信 n={len(d_hi)}")
    ax.set_xlabel("等效圆直径 (µm)"); ax.set_ylabel("晶粒数")
    ax.set_title("尺寸分布：全部 vs 高置信")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    ax.hist(df["置信度"].astype(float), bins=np.linspace(0, 1, 11),
            color="#59A14F", edgecolor="white")
    ax.set_xlabel("置信度（多组参数投票比例）"); ax.set_ylabel("晶粒数")
    ax.set_title("置信度分布")
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)


# ---------------------------------------------------------------- 主流程
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="晶粒分割置信度版：多参数投票 + 低置信复核队列")
    ap.add_argument("--img", required=True, help="BC 图或灰度金相图（不支持 IPF/KAM 彩图）")
    ap.add_argument("--um-per-px", dest="upp", type=float, required=True)
    ap.add_argument("--min-dist", dest="min_dist", type=int, default=30,
                    help="种子点最小间距(px)，约等于最小晶粒半径")
    ap.add_argument("--min-area-um2", dest="min_area", type=float, default=3000.0)
    ap.add_argument("--thr-offsets", type=float, nargs="+",
                    default=[-6, -3, 0, 3, 6],
                    help="相对 Otsu 阈值的灰度偏移组（投票的“参数扰动”）")
    ap.add_argument("--seed-ratios", type=float, nargs="+", default=[1.0],
                    help="种子最小间距的倍率组，如 1.0 1.2 让间距也参与投票")
    ap.add_argument("--iou-thr", dest="iou_thr", type=float, default=0.5,
                    help="两次结果视为“同一晶粒”的 IoU 门槛")
    ap.add_argument("--conf-high", dest="conf_high", type=float, default=0.8)
    ap.add_argument("--conf-low", dest="conf_low", type=float, default=0.4)
    ap.add_argument("--out", default="out_conf")
    return ap


def run(a) -> dict:
    """执行一次分析，返回汇总 dict（供 GUI 取关键数字）。"""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rgb = crop_bottom_bar(imread(a.img))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    min_px = max(int(a.min_area / a.upp ** 2), 50)

    runs = []
    for ratio in a.seed_ratios:
        md = max(int(round(a.min_dist * ratio)), 2)
        for off in a.thr_offsets:
            labels, thr = segment_once(gray, off, md, min_px)
            runs.append({"off": off, "min_dist": md, "thr": round(thr, 1),
                         "n": int(labels.max()), "labels": labels})
            print(f"[run] min_dist={md:>3} thr={thr:6.1f} → {int(labels.max()):>3} 个晶粒")

    # 选“基准”：优先用偏移 0 的那组，且取晶粒数最多的作为基准更稳
    cand = [r for r in runs if abs(r["off"]) < 1e-9] or runs
    base = max(cand, key=lambda r: r["n"])
    others = [r["labels"] for r in runs if r is not base]

    conf = vote_confidence(base["labels"], others, a.iou_thr)
    df = region_table(base["labels"], a.upp, a.min_area, conf, a.conf_high, a.conf_low)
    if df.empty:
        print("[!] 未分割出晶粒，试试减小 --min-dist 或 --min-area-um2")
        return

    df_out = df.drop(columns=["bbox"])
    df_out.to_csv(out / "grain_conf.csv", index=False, encoding="utf-8-sig")

    hi = df[df["等级"] == "高置信"]
    rv = df[df["等级"] == "待复核"]
    lo = df[df["等级"] == "低置信"]
    area_mm2 = gray.shape[0] * gray.shape[1] * a.upp ** 2 / 1e6
    na = len(df) / area_mm2
    d_all = df["等效直径_um"].astype(float)
    d_hi = hi["等效直径_um"].astype(float) if len(hi) else d_all.iloc[:0]

    info = [
        ("每像素_um", round(a.upp, 3)),
        ("参数组数", len(runs)),
        ("基准组", f'min_dist={base["min_dist"]}, thr={base["thr"]}'),
        ("视野面积_mm2", round(area_mm2, 3)),
        ("候选晶粒数", int(len(df))),
        ("高置信数", int(len(hi))),
        ("待复核数", int(len(rv))),
        ("低置信数", int(len(lo))),
        ("高置信占比_%", round(100 * len(hi) / len(df), 1)),
        ("全部_中位_um", round(float(d_all.median()), 2)),
        ("高置信_中位_um", round(float(d_hi.median()), 2) if len(d_hi) else None),
        ("全部_平均_um", round(float(d_all.mean()), 2)),
        ("高置信_平均_um", round(float(d_hi.mean()), 2) if len(d_hi) else None),
        ("晶粒数密度_个每mm2", round(na, 1)),
        ("ASTM晶粒度G", round(astm_g(na), 2)),
    ]
    sdf = pd.DataFrame(info, columns=["项目", "数值"])

    n_review, rv_tbl = export_review(rgb, df, base["labels"], out / "review")

    imwrite(out / "grain_conf_overlay.png", draw_overlay(rgb, base["labels"], df))
    plot_distributions(df, out / "grain_conf_尺寸与置信度.png")

    with pd.ExcelWriter(out / "grain_conf_统计.xlsx", engine="openpyxl") as w:
        sdf.to_excel(w, sheet_name="汇总", index=False)
        df_out.to_excel(w, sheet_name="全部", index=False)
        hi.drop(columns=["bbox"]).to_excel(w, sheet_name="高置信", index=False)
        df[df["等级"] != "高置信"].drop(columns=["bbox"]).to_excel(w, sheet_name="待复核", index=False)
        if rv_tbl is not None:
            rv_tbl.to_excel(w, sheet_name="人工复核", index=False)

    print("\n" + sdf.to_string(index=False))
    print(f"\n[✓] 待复核 {len(rv)} + 低置信 {len(lo)} = {n_review} 张裁剪图 → {out / 'review'}")
    print(f"[✓] {out / 'grain_conf_统计.xlsx'}")
    return {row[0]: row[1] for row in info}


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
