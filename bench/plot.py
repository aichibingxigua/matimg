"""plot.py —— 把 bench_report.csv 画成答辩用的对比图（F1 / Dice），用 PIL 画，不依赖 matplotlib。

用法：python bench/plot.py bench_out
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]


def _font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_chart(df, metric, title, path, W=1300, H=500):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_t, f_a, f_l = _font(24), _font(15), _font(17)
    imgs = df["图"].unique().tolist()
    methods = df["方法"].unique().tolist()
    colors = [(110, 160, 220), (240, 160, 70), (120, 200, 130), (200, 120, 190)]

    L, R, T, B = 90, W - 40, 70, H - 90
    d.text((L, 18), title, font=f_t, fill=(30, 30, 30))
    # y 轴网格 0~1
    for k in range(6):
        y = B - (B - T) * k / 5
        d.line([(L, y), (R, y)], fill=(225, 225, 225))
        d.text((L - 42, y - 10), f"{k / 5:.1f}", font=f_a, fill=(90, 90, 90))

    gw = (R - L) / len(imgs)
    bw = gw * 0.78 / len(methods)
    for gi, g in enumerate(imgs):
        x0 = L + gi * gw + gw * 0.11
        for mi, m in enumerate(methods):
            v = float(df[(df["图"] == g) & (df["方法"] == m)][metric].iloc[0])
            x = x0 + mi * bw
            top = B - (B - T) * v
            d.rectangle([x, top, x + bw * 0.88, B], fill=colors[mi % len(colors)])
            d.text((x + bw * 0.05, top - 20), f"{v:.2f}", font=f_a, fill=(40, 40, 40))
        d.text((x0, B + 8), g, font=f_a, fill=(40, 40, 40))
    d.line([(L, B), (R, B)], fill=(80, 80, 80))
    d.text((14, T - 34), metric, font=f_l, fill=(40, 40, 40))
    # 图例
    lx = L + 10
    for mi, m in enumerate(methods):
        d.rectangle([lx, H - 46, lx + 16, H - 32], fill=colors[mi % len(colors)])
        d.text((lx + 22, H - 50), m, font=f_a, fill=(40, 40, 40))
        lx += 34 + int(len(m) * 10)
    img.save(path)
    print(f"[saved] {path}")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "bench_out")
    df = pd.read_csv(out / "bench_report.csv", encoding="utf-8-sig")
    draw_chart(df, "F1", "对象级 F1（越高越好，参照=工具高置信对象）", out / "评估_F1对比.png")
    draw_chart(df, "Dice", "像素级 Dice（前景面积重合度）", out / "评估_Dice对比.png")


if __name__ == "__main__":
    main()
