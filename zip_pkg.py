# -*- coding: utf-8 -*-
"""把 dist_clean 里的程序目录 + 使用说明打成可分发的 zip（UTF-8 文件名，资源管理器解压不乱码）"""
import os
import zipfile
from pathlib import Path

BASE = Path(r"C:\Users\qianx\Doubao\chats\2026-12-15\new-chat-1\matimg")
SRC = BASE / "dist_clean" / "材料图像分析"
DOC = BASE / "使用说明.txt"
OUT = BASE / "MatImg-win64.zip"

TOP = "材料图像分析"

if OUT.exists():
    OUT.unlink()

n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    if DOC.exists():
        z.write(DOC, f"{TOP}/使用说明.txt")
        n += 1
    for root, _dirs, files in os.walk(SRC):
        for f in files:
            p = Path(root) / f
            arc = Path(TOP) / p.relative_to(SRC)
            z.write(p, arc.as_posix())
            n += 1

size_mb = OUT.stat().st_size / 1024 / 1024
print(f"OK {OUT.name}  {size_mb:.0f} MB  {n} files")
