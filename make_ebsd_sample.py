"""make_ebsd_sample.py —— 造两份合成 EBSD 取向数据，用来验证 ebsd_ang.py 的解析与重建。

  hex_sample.ctf / hex_sample.ang   α-Ti 六方（sym 62），6 个晶粒，晶内噪声 1.2°
  cubic_twin.ang                    立方（sym 43），5 个晶粒，其中一个内含 60°<111> 孪晶带

真值：晶粒数、噪声水平都已知，所以能直接判断重建对不对。
"""
from pathlib import Path

import numpy as np

from ebsd_ang import R_to_euler, euler_to_R

NC, NR, STEP = 120, 90, 0.5


def add_noise(eul, sig=1.2, rng=None):
    return eul + rng.normal(0, sig, size=eul.shape)


def grain_map(seeds):
    """按最近种子做 Voronoi 分块。"""
    y, x = np.mgrid[0:NR, 0:NC]
    d = [(y - sy) ** 2 + (x - sx) ** 2 for sy, sx in seeds]
    return np.argmin(np.stack(d), axis=0)


def rot_axis(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def write_ctf(path, eul, phase, sym, phase_name):
    lines = ["Channel Text File", "Prj\tmatimg_test", "Author\tdoubao",
             "Job\tgrain reconstruction test", "Comment\t", "Phases\t1",
             f"{phase_name}\t1\t{sym}\t1\t1\t1\t1\t1\t1",
             "# X Cells\t%d" % NC, "# Y Cells\t%d" % NR,
             "# X Step\t%g" % STEP, "# Y Step\t%g" % STEP,
             "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS"]
    for i in range(len(eul)):
        lines.append(f"{phase[i]}\t{i // NC}\t{i % NC}\t11\t0\t"
                     f"{eul[i, 0]:.4f}\t{eul[i, 1]:.4f}\t{eul[i, 2]:.4f}\t0.3\t300\t0")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"[ctf] {path}  {len(eul)} 点")


def write_ang(path, eul, phase, sym, phase_name):
    lines = ["# TEM_PIXperUM           %g" % STEP,
             "# x_axis                0.000000", "# y_axis                0.000000",
             "# z_axis                0.000000",
             "# GRID    Sqr   %d %d" % (NC, NR),
             "# Phase 1",
             "# MaterialName      %s" % phase_name,
             f"# Symmetry          {sym}", "#",
             "#     phi1       Phi     phi2     x      y      IQ      CI    Phase    SEM    Fit"]
    for i in range(len(eul)):
        lines.append(f"{eul[i, 0]:9.4f} {eul[i, 1]:9.4f} {eul[i, 2]:9.4f} "
                     f"{i // NC:4d} {i % NC:4d} {300:6d} {0.8:6.3f} {int(phase[i]):3d} {0:6.3f} {0.2:6.3f}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"[ang] {path}  {len(eul)} 点")


def pick_orientations(n, sym, min_deg=30.0, rng=None, tries=4000):
    """随机挑 n 个取向，保证两两取向差（已按点群归约）都 > min_deg。

    合成真值必须先做这一步：hex 点群会把 φ1 相差 60° 的取向判成同一个，
    随手写的"不同"取向可能其实是同一颗晶粒（第一版就栽在这里）。
    """
    from ebsd_ang import mis_angle, symmetry_ops
    rng = rng or np.random.default_rng(0)
    ops = symmetry_ops(sym)
    picked = []
    for _ in range(tries):
        if len(picked) >= n:
            break
        cand = np.array([[rng.uniform(0, 360), rng.uniform(5, 80), rng.uniform(0, 360)]])
        if not picked:
            picked.append(cand)
            continue
        ang = mis_angle(euler_to_R(np.vstack(picked)), euler_to_R(cand), ops)
        if ang.min() > min_deg:
            picked.append(cand)
    if len(picked) < n:
        raise RuntimeError(f"只找到 {len(picked)} 个互差 >{min_deg}° 的取向")
    return np.vstack(picked)


def build_hex():
    """3×3 共 9 颗晶粒；正中间那颗完全落在视野内，用来验证「非贴边」统计能正常出数。"""
    rng = np.random.default_rng(0)
    seeds = [(r, c) for r in (12, 45, 78) for c in (15, 60, 105)]
    base = pick_orientations(len(seeds), 62, 30.0, rng)
    print(f"hex 基取向两两取向差下限：{min_orientation_spread(base, 62):.1f}°")
    gm = grain_map(seeds)
    eul = np.zeros((NR * NC, 3))
    for g in range(len(seeds)):
        idx = (gm.ravel() == g)
        eul[idx] = base[g]
    return add_noise(eul, 1.2, rng)


def min_orientation_spread(base, sym):
    from ebsd_ang import mis_angle, symmetry_ops
    R = euler_to_R(base)
    ops = symmetry_ops(sym)
    m = 1e9
    for i in range(len(base)):
        for j in range(i + 1, len(base)):
            m = min(m, mis_angle(R[i:i + 1], R[j:j + 1], ops)[0])
    return float(m)


def build_cubic_twin():
    """立方相，5 个晶粒，其中 0 号晶粒内有一小团 60°<111> 孪晶带。"""
    rng = np.random.default_rng(1)
    seeds = [(20, 25), (20, 95), (60, 60), (75, 20), (75, 105)]
    base = pick_orientations(5, 43, 30.0, rng)
    gm = grain_map(seeds)
    eul = np.zeros((NR * NC, 3))
    for g in range(len(seeds)):
        idx = (gm.ravel() == g)
        eul[idx] = base[g]
    # 0 号晶粒内做一条孪晶带（60° about <111>）
    y, x = np.mgrid[0:NR, 0:NC]
    band = (gm == 0) & ((x - 25) ** 2 + (y - 20) ** 2 < 12 ** 2)
    R0 = euler_to_R(base[0:1])[0]
    # 孪晶转轴 <111> 是**晶体坐标系**下的方向，所以右乘（R0 · Rot），不是左乘
    Rt = R0 @ rot_axis([1, 1, 1], 60)
    eul[band.ravel()] = R_to_euler(Rt)
    print(f"cubic 孪晶带像素：{int(band.sum())}")
    return add_noise(eul, 1.0, rng)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "ebsd_testdata"
    out.mkdir(exist_ok=True)
    hex_eul = build_hex()
    write_ctf(out / "hex_sample.ctf", hex_eul, np.ones(NR * NC), 62, "Ti-Hex")
    write_ang(out / "hex_sample.ang", hex_eul, np.ones(NR * NC), 62, "Titanium-alpha")
    cub = build_cubic_twin()
    write_ang(out / "cubic_twin.ang", cub, np.ones(NR * NC), 43, "Fe-BCC")
    print("真值：hex 9 颗晶粒（中间 1 颗全在视野内）、晶内噪声 1.2°；"
          "cubic 5 颗晶粒（含 1 条 60°<111> 孪晶带）")
