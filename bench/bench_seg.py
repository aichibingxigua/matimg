ries(labels, mode="inner")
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
                    help="人工判定过的复核清单.csv（填了人工判断列）")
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
    print("\n[done] {0}".format(out))


if __name__ == "__main__":
    main()
