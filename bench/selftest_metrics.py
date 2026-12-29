"""selftest_metrics.py —— 指标函数自检：同一张标签图对自己应当 P=R=F1=Dice=1。

用法：python bench/selftest_metrics.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_seg as b

l = np.zeros((50, 50), np.int32)
l[5:20, 5:20] = 1
l[25:45, 25:45] = 2

assert b.object_scores(l, l)["f1"] == 1.0, "同图自比 F1 应为 1"
assert b.pixel_scores(l, l)["dice"] == 1.0, "同图自比 Dice 应为 1"
half = b.object_scores(np.where(l == 1, 1, 0).astype(np.int32), l)
assert (half["tp"], half["fn"], half["fp"]) == (1, 1, 0), "只给一个对象时应 TP=1 FN=1 FP=0"
assert list(np.unique(b._relabel(l))) == [0, 1, 2], "重编号应为 0..N 连续"
print("[ok] 指标函数自检通过")
