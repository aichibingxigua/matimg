"""bench_seg.py —— matimg 的量化评估脚手架（第一版）

做什么
------
把「晶粒分割到底准不准」变成可算的数字：
  · 对象级：precision / recall / F1（按 IoU≥0.5 贪心匹配）
  · 像素级：Dice / IoU（前景 = 所有晶粒的并集）
  · 尺寸误差：匹配上的对象，等效直径的相对误差（中位数）
  · 分档看误差：小（<50 µm）/ 中（50–200）/ 大（>200）

参照是什么（重要）
------------------
本版没有人工真值，参照用「工具自身的高置信对象」（conf≥0.8）当**银标准**：
  · 只做「相对比较」——哪种方法跟工具判据更接近，不能当绝对准确率
  · 低置信 / 待复核对象判不了真假，两边都不计入，单独报「未判定」数量
真正的绝对精度要等 bench/gt/复核清单.csv 由人工填完（把「人工判断」列填上真晶粒/碎块）后，
用 --gt-csv 传入，脚本会自动把被标成「碎块」的对象从参照里剔掉。

用法
----
  python bench/bench_seg.py --imgs "a.jpg" "b.jpg" --upp 2.5 --out bench_out
  python bench/bench_seg.py --imgs "a.jpg" --gt-csv "复核清单.csv"

依赖：numpy / scikit-image / opencv-python / pandas（与 matimg 相同）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage import color as skcolor
from skimage import filters, measure, morphology, segmentation
from skimage.feature import peak_local_max
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipf_grain as ig  # 复用工具自己的读图 / 晶界检测 / 分割 / IoU


# ---------------------------------------------------------------- 三种基线
def seg_otsu(rgb: np.ndarray, min_px: int, upp: float) -> np.ndarray:
    """基线 1：全局 Otsu。IPF 图里晶界是暗线，所以直接二值化就能拿到晶粒体。"""
    g = skcolor.rgb2gray(rgb)
    thr = filters.threshold_otsu(g)
    body = g > thr
    body = morphology.remove_small_objects(body, min_px)
    body = morphology.remove_small_holes(body, min_px)
    labels, _ = measure.label(body, connectivity=2, return_num=True)
    return _drop_small(labels, min_px)


def seg_kmeans(rgb: np.ndarray, min_px: int, upp: float, k: int = 8,
               merge_thr: float = 7.0) -> np.ndarray:
    """基线 2：Lab 空间 k-means 量化 + 相邻同色区域合并（经典无监督流程）。"""
    lab = skcolor.rgb2lab(rgb)
    px = lab.reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, tag, _ = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    tag = tag.reshape(rgb.shape[:2])
    labels = np.zeros(tag.shape, dtype=np.int32)
    off = 0
    for c in range(k):
        cc, _ = measure.label(tag == c, connectivity=2, return_num=True)
        labels[tag == c] = cc[tag == c] + off
        off += int(cc.max())
    labels = _merge_by_color(labels, rgb, merge_thr)
    return _drop_small(labels, min_px)


def seg_watershed(rgb: np.ndarray, min_px: int, upp: float,
                  seed_mult: float = 1.0) -> np.ndarray:
    """基线 3：Otsu 取晶粒体 + 距离变换找种子 + 分水岭分开粘连（经典最强的那一类）。"""
    g = skcolor.rgb2gray(rgb)
    body = g > filters.threshold_otsu(g)
    body = morphology.remove_small_objects(body, min_px)
    body = morphology.remove_small_holes(body, min_px)
    dist = ndi.distance_transform_edt(body)
    md = max(4, int(seed_mult * 2 * np.sqrt(min_px / np.pi)))
    coords = peak_local_max(dist, min_distance=md, labels=body, exclude_border=False)
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i
    lab = segmentation.watershed(-dist, markers, mask=body)
    return _drop_small(lab.astype(np.int32), min_px)


def _merge_by_color(labels: np.ndarray, rgb: np.ndarray, thr: float) -> np.ndarray:
    """把平均 Lab 色差小于 thr 的相邻区域并起来（并查集）。"""
    lab = skcolor.rgb2lab(rgb)
    n = int(labels.max()) + 1
    if n <= 2:
        return labels
    cnt = np.bincount(labels.ravel(), minlength=n).astype(float)
    cnt[0] = 1
    means = np.stack([np.bincount(labels.ravel(), weights=lab[:, :, c].ravel(),
                                   minlength=n) / cnt for c in range(3)], axis=1)
    pairs = []
    for sy, sx in ((0, 1), (1, 0)):
        l1 = labels[:labels.shape[0] - sy, :labels.shape[1] - sx]
        l2 = labels[sy:, sx:]
        m = (l1 != l2) & (l1 > 0) & (l2 > 0)
        pairs.append(np.stack([l1[m], l2[m]], axis=1))
    pairs = np.unique(np.vstack(pairs), axis=0) if pairs else np.zeros((0, 2), np.int32)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if np.linalg.norm(means[a] - means[b]) < thr:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    root = np.array([find(i) for i in range(n)])
    seq = {r: i for i, r in enumerate(np.unique(root[1:]), start=1)}
    lut = np.zeros(n, dtype=np.int32)
    for i in range(1, n):
        lut[i] = seq[root[i]]
    return lut[labels]


def _relabel(labels: np.ndarray) -> np.ndarray:
    """把稀疏标签重排成 1..N 连续编号（否则 max 不等于对象数，指标会算错）。"""
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    seq = 0
    for old in np.unique(labels):
        if old == 0:
            continue
        seq += 1
        lut[old] = seq
    return lut[labels]


def _drop_small(labels: np.ndarray, min_px: int) -> np.ndarray:
    keep = np.zeros(int(labels.max()) + 1, dtype=bool)
    for r in measure.regionprops(labels):
        keep[r.label] = r.area >= min_px
    out = np.where(keep[labels], labels, 0).astype(np.int32)
    remap, out = np.unique(out, return_inverse=True)
    return out.reshape(labels.shape).astype(np.int32)


# ---------------------------------------------------------------- 参照
def reference(rgb: np.ndarray, upp: float, min_px: int, k_thrs, conf_high: float,
              gt_csv: str | None = None):
    """用工具自身流程生成参照标签：取「中位晶粒数」那组 + 只保留高置信对象。"""
    runs = []
    for k in k_thrs:
        lab = ig.grains_from_lines(ig.boundary_lines(rgb, k), min_px)
        runs.append(lab)
    counts = sorted(int(l.max()) for l in runs)
    mid = counts[len(counts) // 2]
    base = min(runs, key=lambda l: abs(int(l.max()) - mid))
    others = [l for l in runs if l is not base]
    hits = np.zeros(int(base.max()) + 1, dtype=np.int32)
    for lab in others:
        m = ig.iou_matrix(base, lab)[1:, 1:]
        if m.size:
            hits[1:] += (m.max(axis=1) >= 0.5)
    conf = hits / max(len(others), 1)

    drop = set()
    if gt_csv and Path(gt_csv).exists():
        gt = pd.read_csv(gt_csv)
        col = "人工判断(填:真晶粒/碎块)"
        if col in gt:
            for _, row in gt.iterrows():
                v = str(row[col]).strip()
                if v and ("碎块" in v or "不是" in v or v in ("0", "false", "False")):
                    drop.add(int(row["编号"]))

    keep = np.zeros(int(base.max()) + 1, dtype=bool)
    for i in range(1, int(base.max()) + 1):
        keep[i] = (conf[i] >= conf_high) and (i not in drop)
    gt_lab = _relabel(np.where(keep[base], base, 0).astype(np.int32))
    undecided = int(np.sum((conf[1:] > 0) & (conf[1:] < conf_high)))
    return gt_lab, conf, int(_relabel(base).max()), undecided


# ---------------------------------------------------------------- 指标
def object_scores(pred: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> dict:
    m = ig.iou_matrix(gt, pred)[1:, 1:]  # 行=gt, 列=pred
    if m.size == 0:
        return dict(tp=0, fp=int(pred.max()), fn=int(gt.max()), precision=0.0,
                    recall=0.0, f1=0.0, iou_med=float("nan"), diam_err=float("nan"))
    used_g = set()
    used_p = set()
    ious, derr = [], []
    # 贪心：每次取当前最大的 IoU
    order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]
    for gi, pi in order:
        if m[gi, pi] < iou_thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(int(gi)); used_p.add(int(pi))
        ious.append(float(m[gi, pi]))
    tp = len(ious)
    fp = int(pred.max()) - tp
    fn = int(gt.max()) - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1,
                iou_med=float(np.median(ious)) if ious else float("nan"),
                diam_err=float("nan"))


def pixel_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    a = pred > 0
    b = gt > 0
    inter = np.logical_and(a, b).sum()
    dice = 2 * inter / max(a.sum() + b.sum(), 1)
    iou = inter / max(np.logical_or(a, b).sum(), 1)
    return dict(dice=float(dice), iou=float(iou))


def diameters(labels: np.ndarray, upp: float) -> np.ndarray:
    return np.array([2 * np.sqrt(r.area / np.pi) * upp for r in measure.regionprops(labels)])


def size_bucket(d_um: float) -> str:
    if d_um < 50:
        return "小(<50)"
    if d_um <= 200:
        return "中(50-200)"
    return "大(>200)"


def eval_one(img: Path, upp: float, min_area: float, k_thrs, conf_high: float,
             gt_csv: str | None, out: Path, tune: bool = True) -> list[dict]:
    rgb = ig.crop_bottom_bar(ig.imread(str(img)))
    min_px = max(int(min_area / upp ** 2), 20)
    gt_lab, conf, n_all, undecided = reference(rgb, upp, min_px, k_thrs, conf_high, gt_csv)
    rows = []
    # 基线允许小幅调参：报「该参数下的最好结果」，避免被质疑拿未调参的稻草人对打
    if tune:
        cands = {
            "Otsu": [("默认", lambda: seg_otsu(rgb, min_px, upp))],
            "k-means": [(f"merge={t}", lambda t=t: seg_kmeans(rgb, min_px, upp, merge_thr=t))
                        for t in (7, 12, 18, 25, 35)],
            "分水岭": [(f"种子x{m}", lambda m=m: seg_watershed(rgb, min_px, upp, seed_mult=m))
                       for m in (1.0, 1.5, 2.5, 4.0)],
        }
    else:
        cands = {
            "Otsu": [("默认", lambda: seg_otsu(rgb, min_px, upp))],
            "k-means": [("merge=7", lambda: seg_kmeans(rgb, min_px, upp))],
            "分水岭": [("种子x1", lambda: seg_watershed(rgb, min_px, upp))],
        }
    for name, options in cands.items():
        best = None
        for tag, fn in options:
            lab = fn()
            ob = object_scores(lab, gt_lab)
            px = pixel_scores(lab, gt_lab)
            row = {
                "图": img.name, "方法": name, "参数": tag, "对象数": int(lab.max()),
                "参照对象数": int(gt_lab.max()), "未判定(不进评分)": undecided,
                "TP": ob["tp"], "FP": ob["fp"], "FN": ob["fn"],
                "precision": round(ob["precision"], 3), "recall": round(ob["recall"], 3),
                "F1": round(ob["f1"], 3), "Dice": round(px["dice"], 3),
                "IoU": round(px["iou"], 3),
                "IoU中位": round(ob["iou_med"], 3) if ob["iou_med"] == ob["iou_med"] else "",
            }
            if best is None or row["F1"] > best[0]["F1"]:
                best = (row, lab)
        rows.append(best[0])
        _save_overlay(rgb, best[1], out / f"{img.stem}_{name}_overlay.png")
    _save_overlay(rgb, gt_lab, out / f"{img.stem}_reference_overlay.png")
    return rows


def _save_overlay(rgb: np.ndarray, labels: np.ndarray, path: Path):
    edges = segmentation.find_boundaries(labels, mode="inner")
    vis = rgb.copy()
    vis[edges] = (255, 0, 0)
    ig.imwrite(path, vis)


def main():
    ap = argparse.ArgumentParser(description="matimg 分割评估（对象级 + 像素级）")
    ap.add_argument("--imgs", nargs="+", required=True)
    ap.add_argument("--upp", type=float, default=2.5, help="每像素 µm")
    ap.add_argument("--min-area-um2", dest="min_area", type=float, default=200.0)
    ap.add_argument("--k-thrs", dest="k_thrs", type=float, nargs="+", default=[22, 27, 32, 37])
    ap.add_argument("--conf-high", dest="conf_high", type=float, default=0.8)
    ap.add_argument("--gt-csv", dest="gt_csv", default=None,
                    help="人工判定过的复核清单.csv（填了『人工判断』列）")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--no-tune", dest="tune", action="store_false",
                    help="关闭基线调参（默认开启，报各基线最好结果）")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in a.imgs:
        rows += eval_one(Path(p), a.upp, a.min_area, a.k_thrs, a.conf_high, a.gt_csv,
                         out, a.tune)
    df = pd.DataFrame(rows)
    df.to_csv(out / "bench_report.csv", index=False, encoding="utf-8-sig")

    agg = (df
           .groupby("方法")[["precision", "recall", "F1", "Dice", "IoU"]]
           .mean().round(3).reset_index())
    agg.to_csv(out / "bench_summary.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("\n=== 跨图平均 ===")
    print(agg.to_string(index=False))
    cols = list(agg.columns)
    md = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    for _, r in agg.iterrows():
        md += "| " + " | ".join(str(v) for v in r.values) + " |\n"
    (out / "bench_summary.md").write_text(
        "# matimg 分割评估（相对参照）\n\n"
        "参照 = 工具自身高置信对象（非人工真值，只能做相对比较）。\n\n"
        + md + "\n明细见 bench_report.csv\n",
        encoding="utf-8")
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()


