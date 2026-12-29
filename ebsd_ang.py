"""ebsd_ang.py —— 直接解析 EBSD 原始取向数据（.ang / .ctf），按取向差重建晶粒。

和 ipf_grain.py 的本质区别
-------------------------
ipf_grain 读的是「已经渲染好的 IPF 截图」，取向信息在出图那一刻就丢了；
本模块读的是每一点的三元欧拉角，所以能做商业软件那套：

  · 晶粒定义 = 相邻像素取向差 < 临界角（默认 15°）→ 区域生长，而不是"颜色块 + 暗线"
  · 取向差用点群对称性归约（hex 12 个操作 / cubic 24 个操作）
  · 每颗晶粒给出 GOS（晶内取向散布，再结晶判据）和 KAM（局部应变），而不只是尺寸

用法
----
  python ebsd_ang.py --ang "xxx.ang" --out ebsd_out
  python ebsd_ang.py --ctf "xxx.ctf" --out ebsd_out --thr 15 --min-px 5 --twin
  python ebsd_ang.py --ang xxx.ang --out ebsd_out --step 0.5   # 文件里没写步长时

输出
----
  ebsd_晶粒统计.xlsx   汇总 / 晶粒清单
  ebsd_晶粒图.png      按晶粒着色 + 晶界黑线
  ebsd_KAM.png         KAM 热图
  ebsd_取向图.png      φ1/Φ 近似着色（用于和原图对位）
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ================================================================ 1. 格式解析
def read_ebsd(path: str) -> dict:
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    head = "\n".join(lines[:40]).lower()
    if "channel text file" in head or p.suffix.lower() == ".ctf":
        return _read_ctf(lines, p)
    return _read_ang(lines, p)


def _num_grid(lines):
    """从头部取 X/Y Cells（.ctf 用 X Cells，.ang 用 # GRID Sqr <cols> <rows>）。"""
    nc = nr = None
    for ln in lines:
        low = ln.lower()
        m = re.search(r"(x\s*cells|x\s*-\s*cells)\s*[:=]?\s*(\d+)", low)
        if m:
            nc = int(m.group(2))
        m = re.search(r"(y\s*cells|y\s*-\s*cells)\s*[:=]?\s*(\d+)", low)
        if m:
            nr = int(m.group(2))
        m = re.search(r"grid\s+\w+\s+(\d+)\s+(\d+)", low)
        if m:
            nc, nr = int(m.group(1)), int(m.group(2))
    return nc, nr


def _num_step(lines):
    for ln in lines:
        low = ln.lower()
        if "tem_pixperum" in low:
            try:
                return float(ln.split()[-1])
            except ValueError:
                pass
        m = re.search(r"(x|y)?[-_ ]?step\s*[:=]?\s*([0-9.eE+-]+)", low)
        if m and "step" in low:
            try:
                return float(m.group(2))
            except ValueError:
                pass
    return None


def _read_ang(lines, p):
    """EDAX .ang：# 注释行；「# Phase i」块给相名与对称性；含 phi1 的 # 行是列名。"""
    col_idx = None
    for ln in lines:
        low = ln.lower()
        if low.startswith("#") and "phi1" in low and "phi2" in low:
            cols = [t.lower() for t in ln.lstrip("#").split()]
            col_idx = {c: k for k, c in enumerate(cols)}
            break
    if col_idx is None:
        raise ValueError(f"{p.name}: 找不到含 phi1/Phi/phi2 的列名行，可能不是标准 .ang")

    phases, cur = {}, None
    for ln in lines:
        low = ln.lower().strip()
        m = re.match(r"#\s*phase\s+(\d+)", low)
        if m:
            cur = int(m.group(1))
            phases.setdefault(cur, {})
            continue
        if cur is None:
            continue
        if "materialname" in low:
            phases[cur]["name"] = ln.split()[-1]
        elif "symmetry" in low:
            try:
                phases[cur]["sym"] = int(ln.split()[-1])
            except ValueError:
                pass

    data = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        try:
            data.append([float(t) for t in s.split()])
        except ValueError:
            continue
    arr = np.array(data, float)
    eul = arr[:, [col_idx["phi1"], col_idx["phi"], col_idx["phi2"]]]
    ph = arr[:, col_idx["phase"]].astype(int) if "phase" in col_idx else np.ones(len(arr), int)
    return _pack(p, eul, ph, _num_step(lines), _num_grid(lines), phases)


def _read_ctf(lines, p):
    """HKL .ctf：Phases N + N 行相定义 + 含 Euler1 的列名行。"""
    nph = 0
    for ln in lines:
        m = re.match(r"phases\s+(\d+)", ln.lower().strip())
        if m:
            nph = int(m.group(1))
            break
    col_idx, i_hdr = None, None
    for i, ln in enumerate(lines):
        if re.search(r"euler\s*1", ln, re.I):
            i_hdr = i
            cols = [t.lower() for t in re.split(r"[\s\t]+", ln.strip())]
            col_idx = {c: k for k, c in enumerate(cols) if c}
            break
    if col_idx is None:
        raise ValueError(f"{p.name}: 找不到含 Euler1 的列名行")

    phases = {}
    i_phases = None
    for i, ln in enumerate(lines):
        if re.match(r"phases\s+(\d+)", ln.lower().strip()):
            i_phases = i
            break
    if i_phases is not None and nph:
        cand = []
        for ln in lines[i_phases + 1:i_hdr]:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            tok = re.split(r"[\s\t]+", s)
            try:
                float(tok[0])          # 第一列是数字 → 不是相定义行
                continue
            except ValueError:
                cand.append(s)
        for k, s in enumerate(cand[:nph], start=1):
            toks = re.split(r"[\s\t]+", s)
            sym = None
            for want in (43, 62, 432, 6, 4, 32, 3):
                for t in toks[1:]:
                    try:
                        if abs(float(t) - want) < 0.01:
                            sym = want
                            break
                    except ValueError:
                        continue
                if sym:
                    break
            phases[k] = {"name": toks[0], "sym": sym}

    data = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        try:
            data.append([float(t) for t in re.split(r"[\s\t]+", s)])
        except ValueError:
            continue
    arr = np.array(data, float)
    eul = arr[:, [col_idx["euler1"], col_idx["euler2"], col_idx["euler3"]]]
    ph = arr[:, col_idx["phase"]].astype(int) if "phase" in col_idx else np.ones(len(arr), int)
    return _pack(p, eul, ph, _num_step(lines), _num_grid(lines), phases)


def _pack(p, eul, ph, step, grid, phases):
    n = len(eul)
    nc, nr = grid
    if nc is None or nr is None or nc * nr != n:
        nr = int(round(np.sqrt(n)))
        nc = int(round(n / nr)) if nr else n
        if nc * nr != n:
            nc, nr = n, 1
    sym = {k: v.get("sym") for k, v in phases.items()}
    return dict(path=str(p), eul=eul, phase=ph, step=step, ncols=nc, nrows=nr,
                n=n, phases=phases, sym=sym)


# ================================================================ 2. 取向数学
def euler_to_R(eul):
    """Bunge 欧拉角 → 旋转矩阵 R = Rz(φ1) Rx(Φ) Rz(φ2)。"""
    e = np.deg2rad(np.atleast_2d(eul))
    c1, s1 = np.cos(e[:, 0]), np.sin(e[:, 0])
    c, s = np.cos(e[:, 1]), np.sin(e[:, 1])
    c2, s2 = np.cos(e[:, 2]), np.sin(e[:, 2])
    R = np.empty((len(e), 3, 3))
    R[:, 0, 0] = c1 * c2 - s1 * s2 * c
    R[:, 0, 1] = -c1 * s2 - s1 * c2 * c
    R[:, 0, 2] = s1 * s
    R[:, 1, 0] = s1 * c2 + c1 * s2 * c
    R[:, 1, 1] = -s1 * s2 + c1 * c2 * c
    R[:, 1, 2] = -c1 * s
    R[:, 2, 0] = s2 * s
    R[:, 2, 1] = c2 * s
    R[:, 2, 2] = c
    return R


def symmetry_ops(sym):
    """点群真旋转操作：hex→12，cubic→24，其他→单位元。"""
    if sym in (6, 62, 622):
        ops = [np.eye(3)]
        for k in range(1, 6):
            a = np.deg2rad(60 * k)
            ops.append(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]))
        c2x = np.diag([1.0, -1.0, -1.0])
        for k in range(6):
            a = np.deg2rad(60 * k)
            rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
            ops.append(rz @ c2x)
        return np.array(ops)
    if sym in (43, 432, 4, 3, 23):
        ops = []
        for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)]:
            for sx in (1, -1):
                for sy in (1, -1):
                    M = np.zeros((3, 3))
                    signs = (sx, sy, sx * sy)
                    for r in range(3):
                        M[r, perm[r]] = signs[r]
                    if np.linalg.det(M) > 0.5:
                        ops.append(M)
        return np.array(ops)
    return np.array([np.eye(3)])


def mis_angle(Ri, Rj, ops):
    """一批配对的取向差角（度），已做对称性归约（左侧乘遍点群即可取到最小值）。"""
    M = np.einsum("nji,njk->nik", Ri, Rj)     # Ri^T · Rj
    best = np.full(len(M), 1e9)
    for S in ops:
        tr = np.trace(S @ M, axis1=1, axis2=2)
        ang = np.rad2deg(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
        best = np.minimum(best, ang)
    return best


def twin_link(Ri, Rj, ops, ang, tol_ang=5.0, axis=(1.0, 1.0, 1.0), tol_axis=5.0):
    """判断哪些配对是 Σ3 型孪晶关系：取向差 ≈60° 且转轴 ≈<111>。

    只对「角已经接近 60°」的少数配对再算轴，避免给所有配对多存一份矩阵。
    """
    res = np.zeros(len(ang), bool)
    cand = np.where(np.abs(ang - 60.0) <= tol_ang + 3.0)[0]
    if not len(cand):
        return res
    a_t = np.asarray(axis, float)
    a_t /= np.linalg.norm(a_t)
    cos_tol = np.cos(np.deg2rad(tol_axis))
    for i in cand:
        M = Ri[i].T @ Rj[i]
        for S in ops:
            D = S @ M
            tr = np.trace(D)
            a = np.rad2deg(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
            if abs(a - 60.0) > tol_ang:
                continue
            v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            nv = np.linalg.norm(v)
            if nv < 1e-9:
                continue
            if abs(float((v / nv) @ a_t)) >= cos_tol:
                res[i] = True
                break
    return res


def R_to_quat(R):
    n = len(R)
    q = np.zeros((n, 4))
    q[:, 0] = np.sqrt(np.maximum(1 + np.trace(R, axis1=1, axis2=2), 0)) / 2
    q[:, 1] = np.sqrt(np.maximum(1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], 0)) / 2
    q[:, 2] = np.sqrt(np.maximum(1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 0)) / 2
    q[:, 3] = np.sqrt(np.maximum(1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2], 0)) / 2
    q[:, 1] *= np.sign(R[:, 2, 1] - R[:, 1, 2])
    q[:, 2] *= np.sign(R[:, 0, 2] - R[:, 2, 0])
    q[:, 3] *= np.sign(R[:, 1, 0] - R[:, 0, 1])
    return q


def quat_to_R(q):
    v = np.asarray(q, float).ravel()
    v = v / np.linalg.norm(v)
    w, x, y, z = v
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mean_orientation(R):
    """一组旋转的平均：四元数外积的主特征向量。"""
    q = R_to_quat(R)
    w, v = np.linalg.eigh(q.T @ q)
    return quat_to_R(v[:, -1])


def R_to_euler(R):
    """旋转矩阵 → Bunge 欧拉角（度），euler_to_R 的逆。"""
    R = np.asarray(R)
    Phi = np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1)))
    if abs(R[2, 2]) < 0.999:
        phi1 = np.rad2deg(np.arctan2(R[0, 2], -R[1, 2]))
        phi2 = np.rad2deg(np.arctan2(R[2, 0], R[2, 1]))
    else:
        phi1 = np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))
        phi2 = 0.0
    return np.array([phi1 % 360, Phi, phi2 % 360])


# ================================================================ 3. 晶粒重建
def reconstruct(br, thr, min_px, twin):
    eul, ph, nc, nr = br["eul"], br["phase"], br["ncols"], br["nrows"]
    R = euler_to_R(eul)
    grid = np.arange(len(eul), dtype=np.int64).reshape(nr, nc)
    ops_of = {p: symmetry_ops(br["sym"].get(p) or 62) for p in np.unique(ph)}
    ops_of[0] = symmetry_ops(br["sym"].get(0) or 62)

    n = len(eul)
    parent = np.arange(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for dy, dx in ((0, 1), (1, 0)):
        a = grid[: nr - dy, : nc - dx].ravel()
        b = grid[dy:, dx:].ravel()
        pa, pb = ph.ravel()[a], ph.ravel()[b]
        same = pa == pb
        a, b, pa = a[same], b[same], pa[same]
        if len(a) == 0:
            continue
        ang = np.full(len(a), 1e9)
        for p in np.unique(pa):
            sel = pa == p
            ang[sel] = mis_angle(R[a[sel]], R[b[sel]], ops_of[p])
        link = ang < thr
        if twin:
            for p in np.unique(pa):
                sel = pa == p
                link[sel] |= twin_link(R[a[sel]], R[b[sel]], ops_of[p], ang[sel])
        for i, j in zip(a[link].tolist(), b[link].tolist()):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

    roots = np.array([find(i) for i in range(n)])
    lab = roots.reshape(nr, nc)
    # 连续编号
    _, inv = np.unique(lab, return_inverse=True)
    lab = (inv + 1).reshape(nr, nc).astype(np.int32)
    # 过滤噪声小晶粒
    sizes = np.bincount(lab.ravel())
    small = [i for i in range(1, len(sizes)) if sizes[i] < min_px]
    if small:
        lab = _absorb_small(lab, small)
    return lab


def _absorb_small(lab, small_ids, rounds=8):
    out = lab.copy()
    for _ in range(rounds):
        changed = False
        for sid in small_ids:
            m = out == sid
            if not m.any():
                continue
            cnt = {}
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                mv = np.zeros_like(m)
                ys, xs = np.nonzero(m)
                ys2 = ys + dy
                xs2 = xs + dx
                ok = (ys2 >= 0) & (ys2 < lab.shape[0]) & (xs2 >= 0) & (xs2 < lab.shape[1])
                v = lab[ys2[ok], xs2[ok]]
                for k in np.unique(v):
                    if k != sid:
                        cnt[int(k)] = cnt.get(int(k), 0) + 1
            if cnt:
                out[m] = max(cnt.items(), key=lambda kv: kv[1])[0]
                changed = True
        if not changed:
            break
    _, inv = np.unique(out, return_inverse=True)
    return (inv + 1).reshape(lab.shape).astype(np.int32)


# ================================================================ 4. 晶粒指标
def grain_metrics(br, lab, thr):
    eul, ph, nc, nr = br["eul"], br["phase"], br["ncols"], br["nrows"]
    step = br["step"] or 1.0
    R = euler_to_R(eul).reshape(nr, nc, 3, 3)
    PH = ph.reshape(nr, nc)
    ops_of = {p: symmetry_ops(br["sym"].get(p) or 62) for p in np.unique(ph)}

    # --- KAM：同晶粒内 4 邻域平均取向差
    ksum = np.zeros((nr, nc))
    kcnt = np.zeros((nr, nc))
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, nr - dy), slice(0, nc - dx))
        b = (slice(dy, nr), slice(dx, nc))
        same = (lab[a] == lab[b]) & (PH[a] == PH[b])
        if not same.any():
            continue
        R1, R2, P1 = R[a][same], R[b][same], PH[a][same]
        ang = np.zeros(len(R1))
        for p in np.unique(P1):
            sel = P1 == p
            ang[sel] = mis_angle(R1[sel], R2[sel], ops_of[p])
        # 散射回两张图
        sa = np.zeros_like(lab, dtype=bool)
        sb = np.zeros_like(lab, dtype=bool)
        sa[a] = same
        sb[b] = same
        ksum[sa] += ang
        ksum[sb] += ang
        kcnt[sa] += 1
        kcnt[sb] += 1
    kam = np.where(kcnt > 0, ksum / np.maximum(kcnt, 1), 0)

    # --- 逐晶粒
    from skimage.measure import regionprops
    rows = []
    for r in regionprops(lab):
        gid = r.label
        m = lab == gid
        ys, xs = np.nonzero(m)
        area_um2 = len(ys) * step * step
        d_eq = 2 * np.sqrt(area_um2 / np.pi)
        cy, cx = ys.mean(), xs.mean()
        if len(ys) > 2:
            cov = np.cov(np.stack([xs - cx, ys - cy]))
            w, _ = np.linalg.eigh(cov)
            sd = np.sqrt(np.maximum(w, 1e-9))
        else:
            sd = np.array([1, 1])
        long_um, short_um = 4 * sd[1] * step, 4 * sd[0] * step
        pid = int(PH[m][0])
        Rg = R[m]
        Rm = mean_orientation(Rg) if len(Rg) > 3 else Rg.mean(0)
        gos = (float(np.mean(mis_angle(Rg, np.repeat(Rm[None], len(Rg), 0),
                                      ops_of.get(pid, symmetry_ops(62)))))
               if len(Rg) > 3 else float("nan"))
        e_mean = R_to_euler(Rm)
        rows.append(dict(
            晶粒号=gid, 相=pid, 像素数=int(len(ys)),
            面积_um2=round(area_um2, 1), 等效直径_um=round(d_eq, 2),
            长轴_um=round(long_um, 2), 短轴_um=round(short_um, 2),
            长短轴比=round(long_um / max(short_um, 1e-9), 2),
            圆度=round(short_um / max(long_um, 1e-9), 3),
            贴边=bool(r.bbox[0] <= 1 or r.bbox[1] <= 1 or
                     r.bbox[2] >= nr - 1 or r.bbox[3] >= nc - 1),
            GOS_deg=round(gos, 2) if gos == gos else "",
            KAM均值=round(float(kam[m].mean()), 3),
            phi1=round(float(e_mean[0]), 1), Phi=round(float(e_mean[1]), 1),
            phi2=round(float(e_mean[2]), 1),
            质心x_px=round(float(cx), 1), 质心y_px=round(float(cy), 1)))
    df = pd.DataFrame(rows).sort_values("面积_um2", ascending=False)
    return df, kam


# ================================================================ 5. 出图
def _imwrite(path, img):
    """cv2.imwrite 在 Windows 上遇到中文路径会静默失败，改用 imencode + 写字节。"""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise IOError(f"编码失败: {path}")
    Path(path).write_bytes(buf.tobytes())


def save_maps(lab, kam, out):
    rng = np.random.default_rng(7)
    colors = rng.integers(70, 250, size=(int(lab.max()) + 1, 3), dtype=np.uint8)
    rgb = colors[lab]
    edges = np.zeros(lab.shape, bool)
    edges[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edges[1:, :] |= lab[1:, :] != lab[:-1, :]
    rgb[edges] = (0, 0, 0)
    _imwrite(out / "ebsd_晶粒图.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    hi = np.percentile(kam[kam > 0], 99) if (kam > 0).any() else 1.0
    k = np.clip(kam / max(hi, 1e-9), 0, 1)
    _imwrite(out / "ebsd_KAM.png",
             cv2.applyColorMap((k * 255).astype(np.uint8), cv2.COLORMAP_JET))


def save_orient(eul, nc, nr, out):
    hsv = np.zeros((nr, nc, 3), np.uint8)
    hsv[:, :, 0] = (eul[:, 0].reshape(nr, nc) * 255 / 360).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(60 + eul[:, 1].reshape(nr, nc) * 1.4, 0, 255).astype(np.uint8)
    _imwrite(out / "ebsd_取向图.png", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


# ================================================================ 6. 主流程
def run(a) -> dict:
    br = read_ebsd(a.ang or a.ctf)
    if a.step:
        br["step"] = a.step
    if br["step"] is None:
        raise ValueError("文件里没有步长信息，请用 --step 指定每像素 µm")
    for p in br["sym"]:
        if br["sym"][p] is None:
            br["sym"][p] = 62

    lab = reconstruct(br, a.thr, a.min_px, a.twin)
    df, kam = grain_metrics(br, lab, a.thr)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    area_total = br["n"] * br["step"] ** 2
    mm2 = area_total / 1e6
    inner = df[~df["贴边"]]
    area_pland = inner["面积_um2"].sum()

    def w_d50():
        if not len(inner):
            return ""
        s = inner.sort_values("面积_um2", ascending=False)
        cum = s["面积_um2"].cumsum() / s["面积_um2"].sum()
        return round(float(np.interp(0.5, cum, s["等效直径_um"])), 1)

    summary = {
        "数据文件": Path(br["path"]).name,
        "相": {k: v.get("name", f"Phase{k}") for k, v in br["phases"].items()} or "未标注",
        "晶粒临界角_deg": a.thr, "孪晶合并": "开" if a.twin else "关",
        "步长_um": br["step"], "视野": f"{br['ncols']}x{br['nrows']}",
        "扫描面积_mm2": round(mm2, 4),
        "晶粒总数": len(df), "贴边晶粒数": int(df["贴边"].sum()),
        "非贴边晶粒数": int(len(inner)),
        "晶粒面积分数_%": round(100 * df["像素数"].sum() / br["n"], 2),
        "非贴边数密度_个每mm2": round(len(inner) / mm2, 1) if mm2 else "",
        "数量中位直径_um": round(float(inner["等效直径_um"].median()), 1) if len(inner) else "",
        "数量平均直径_um": round(float(inner["等效直径_um"].mean()), 1) if len(inner) else "",
        "面积加权平均直径_um": round(float((inner["面积_um2"] * inner["等效直径_um"]).sum()
                                        / area_pland), 1) if len(inner) else "",
        "面积加权D50_um": w_d50(),
        "ASTM晶粒度号": round(1 + 3.32193 * np.log10((len(inner) / mm2) / 15.5), 2) if len(inner) and mm2 else "",
        "GOS中位_deg": round(float(inner["GOS_deg"].median()), 2) if len(inner) else "",
        "KAM中位": round(float(np.median(kam[kam > 0])), 3) if (kam > 0).any() else "",
    }
    with pd.ExcelWriter(out / "ebsd_晶粒统计.xlsx") as w:
        pd.DataFrame(list(summary.items()), columns=["项", "值"]).to_excel(w, sheet_name="汇总", index=False)
        df.to_excel(w, sheet_name="晶粒清单", index=False)
    df.to_csv(out / "ebsd_晶粒清单.csv", index=False, encoding="utf-8-sig")
    save_maps(lab, kam, out)
    save_orient(br["eul"], br["ncols"], br["nrows"], out)
    return dict(summary=summary, df=df, out=str(out))


def build_parser():
    ap = argparse.ArgumentParser(description="EBSD 原始取向数据 → 晶粒重建 + GOS/KAM")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ang", help="EDAX .ang 文件")
    g.add_argument("--ctf", help="HKL .ctf 文件")
    ap.add_argument("--step", type=float, default=None, help="步长 µm（文件无此信息时必填）")
    ap.add_argument("--thr", type=float, default=15.0, help="晶粒临界角（度）")
    ap.add_argument("--min-px", dest="min_px", type=int, default=5, help="最小晶粒像素数")
    ap.add_argument("--twin", action="store_true", help="Σ3 孪晶（≈60°）并入母晶")
    ap.add_argument("--out", default="ebsd_out")
    return ap


def main():
    a = build_parser().parse_args()
    r = run(a)
    print(pd.DataFrame(list(r["summary"].items()), columns=["项", "值"]).to_string(index=False))
    print(f"\n[done] {r['out']}")


if __name__ == "__main__":
    main()
