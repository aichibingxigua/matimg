"""tests_ebsd.py —— ebsd_ang.py 的自检：合成数据真值已知，直接断言结果。

跑法：python tests_ebsd.py

覆盖：
  ① 欧拉角↔旋转矩阵往返
  ② .ctf 与 .ang 两种格式解析出同样的点数/步长/相
  ③ 9 颗晶粒的六方样品 → 重建必须正好 9 颗，非贴边 1 颗，GOS 与噪声同量级
  ④ 立方样品里的 60°<111> 孪晶带：不开 --twin 应算 6 颗，开了应并成 5 颗
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ebsd_ang as ea

PY = sys.executable


def t(name, ok, detail=""):
    print(("[ok]  " if ok else "[FAIL]") + f" {name}" + (f"  {detail}" if detail else ""))
    return ok


def main():
    fails = 0
    # ① 欧拉角往返
    eul = np.array([[37.5, 22.0, 61.0], [0.0, 0.0, 0.0], [359.0, 89.0, 181.0]])
    back = np.array([ea.R_to_euler(r) for r in ea.euler_to_R(eul)])
    fails += not t("欧拉角→R→欧拉角 往返", np.allclose(back, eul, atol=1e-6), str(np.abs(back - eul).max()))

    # 造数据
    r = subprocess.run([PY, str(HERE / "make_ebsd_sample.py")], capture_output=True, text=True)
    if r.returncode != 0:
        print("[FAIL] 造样例数据失败:\n" + r.stderr[-500:])
        return 1

    d = HERE / "ebsd_testdata"
    out = d / "test_out"
    # ② 两种格式一致性
    a1 = ea.read_ebsd(str(d / "hex_sample.ctf"))
    a2 = ea.read_ebsd(str(d / "hex_sample.ang"))
    same = (a1["n"] == a2["n"] and a1["step"] == a2["step"]
            and np.allclose(a1["eul"], a2["eul"], atol=1e-3) and a1["ncols"] == a2["ncols"])
    fails += not t("ctf / ang 解析一致", same,
                   f"n={a1['n']}/{a2['n']} step={a1['step']}/{a2['step']}")

    # ③ 六方 9 颗
    for flag, path in (("--ctf", "hex_sample.ctf"), ("--ang", "hex_sample.ang")):
        pr = subprocess.run([PY, str(HERE / "ebsd_ang.py"), flag, str(d / path),
                             "--out", str(out / path.split(".")[-1])],
                            capture_output=True, text=True)
        ok = pr.returncode == 0
        if not ok:
            print(pr.stderr[-600:])
            fails += 1
            continue
        s = ea.run(ea.build_parser().parse_args(
            [flag, str(d / path), "--out", str(out / (path + "_chk"))]))["summary"]
        fails += not t(f"{path} 晶粒总数=9", s["晶粒总数"] == 9, f"实际 {s['晶粒总数']}")
        fails += not t(f"{path} 非贴边=1", s["非贴边晶粒数"] == 1, f"实际 {s['非贴边晶粒数']}")
        gos = s["GOS中位_deg"]
        fails += not t(f"{path} GOS 与噪声同量级(1–3°)", isinstance(gos, float) and 1.0 <= gos <= 3.0, str(gos))

    # ④ 孪晶
    cub = str(d / "cubic_twin.ang")
    s_off = ea.run(ea.build_parser().parse_args(["--ang", cub, "--out", str(out / "cub_off")]))["summary"]
    s_on = ea.run(ea.build_parser().parse_args(["--ang", cub, "--twin",
                                                "--out", str(out / "cub_on")]))["summary"]
    fails += not t("不开孪晶=6 颗", s_off["晶粒总数"] == 6, f"实际 {s_off['晶粒总数']}")
    fails += not t("开孪晶=5 颗（孪晶带并入母晶）", s_on["晶粒总数"] == 5, f"实际 {s_on['晶粒总数']}")

    print("\n" + ("全部通过" if not fails else f"{fails} 项未通过"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
