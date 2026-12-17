#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成一批"模拟 SRTP 显微图"用于跑通流程（无真实数据时的自检 / 演示数据集）。

生成：
  demo_01_晶粒.png        等轴晶组织，用于尺寸统计
  demo_02_第二相.png      深色第二相 + 少量孔洞，用于相含量
  demo_03_裂纹.png        含一条裂纹，用于缺陷定量
  demo_04_低分辨.png      256px 模糊图，用于增强/超分
  demo_xrd.csv            模拟 XRD 谱
"""
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import Voronoi

rng = np.random.default_rng(20261215)


def imwrite_cn(path: Path, img_u8):
    """兼容中文路径的 PNG 写出（cv2.imwrite 不支持非 ASCII 路径）。"""
    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        raise IOError(f"编码失败：{path}")
    buf.tofile(str(path))


def voronoi_grains(h=900, w=1200, n=70, seed=1):
    r = np.random.default_rng(seed)
    pts = np.column_stack([r.uniform(0, w, n), r.uniform(0, h, n)])
    pts = np.vstack([pts, [[-200, -200], [w + 200, -200], [-200, h + 200], [w + 200, h + 200]]])
    vor = Voronoi(pts)
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for region_idx, region in enumerate(vor.regions):
        if not region or -1 in region:
            continue
        poly = np.array([vor.vertices[i] for i in region])
        if len(poly) < 3:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
        if mask.sum() == 0:
            continue
        value = r.uniform(0.45, 0.85)
        img[mask > 0] = value
    # 晶界暗线
    edges = cv2.morphologyEx((img > 0).astype(np.uint8), cv2.MORPH_GRADIENT,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    img[edges > 0] = 0.15
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return img


def add_micrograph_noise(img, amp=0.05):
    n = rng.normal(0, amp, img.shape).astype(np.float32)
    grad = np.linspace(-0.06, 0.06, img.shape[1], dtype=np.float32)[None, :]
    out = np.clip(img + n + grad, 0, 1)
    return out


def main(outdir="演示数据"):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) 等轴晶
    g1 = voronoi_grains(seed=3)
    img1 = add_micrograph_noise(g1, 0.04)
    imwrite_cn(out / "demo_01_晶粒.png", (img1 * 255).astype(np.uint8))

    # 2) 基体 + 深色第二相 + 孔洞
    g2 = voronoi_grains(seed=8) * 0.6 + 0.4
    for _ in range(260):
        cy, cx = rng.integers(0, g2.shape[0]), rng.integers(0, g2.shape[1])
        rr = int(rng.integers(3, 11))
        cv2.circle(g2, (int(cx), int(cy)), rr, float(rng.uniform(0.05, 0.2)), -1)
    for _ in range(35):
        cy, cx = rng.integers(0, g2.shape[0]), rng.integers(0, g2.shape[1])
        cv2.circle(g2, (int(cx), int(cy)), int(rng.integers(4, 14)), 0.02, -1)
    img2 = add_micrograph_noise(g2, 0.035)
    imwrite_cn(out / "demo_02_第二相.png", (img2 * 255).astype(np.uint8))

    # 3) 裂纹
    g3 = voronoi_grains(seed=12) * 0.5 + 0.5
    pts = np.array([[80, 150], [300, 200], [500, 320], [700, 300], [900, 420],
                    [1050, 380], [1180, 470]], np.int32)
    cv2.polylines(g3, [pts], False, 0.03, 4)
    img3 = add_micrograph_noise(g3, 0.04)
    imwrite_cn(out / "demo_03_裂纹.png", (img3 * 255).astype(np.uint8))

    # 4) 低分辨率
    small = cv2.resize(img1, (320, 240), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.4)
    imwrite_cn(out / "demo_04_低分辨.png", (small * 255).astype(np.uint8))

    # 5) 模拟 XRD
    two_theta = np.linspace(20, 100, 4000)
    peaks = [(38.5, 1.0), (44.7, 0.55), (65.0, 0.35), (78.2, 0.25), (82.3, 0.18)]
    y = 40 + rng.normal(0, 1.2, two_theta.size)
    for c, a in peaks:
        y = y + 900 * a * np.exp(-((two_theta - c) ** 2) / (2 * 0.09 ** 2))
    np.savetxt(out / "demo_xrd.csv", np.column_stack([two_theta, y]),
               delimiter=",", header="2theta,intensity", comments="")
    print(f"[✓] 演示数据已生成：{out.resolve()}")


if __name__ == "__main__":
    main()
