# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from PyInstaller.utils.hooks import collect_data_files

# tkinter 运行时库：PyInstaller 在 conda 环境下收不全，这里手动补齐，否则程序一启动就报 DLL load failed
_bin = os.path.join(sys.base_prefix, 'Library', 'bin')
_tk_bins = [(os.path.join(_bin, n), '.') for n in ('tcl86t.dll', 'tk86t.dll', 'zlib1.dll', 'libzstd.dll')
            if os.path.exists(os.path.join(_bin, n))]

datas = []
datas += collect_data_files('skimage')
datas += collect_data_files('matplotlib')


a = Analysis(
    ['matimg_gui.py'],
    pathex=[],
    binaries=_tk_bins,
    datas=datas,
    hiddenimports=['tifffile', 'imagecodecs', 'skimage.feature.peak_local_max', 'skimage.filters.rank', 'skimage.morphology'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['pytest', 'IPython', 'PyQt5', 'PySide2', 'wx', 'notebook', 'tornado',
              'sklearn', 'numba', 'llvmlite'],
    noarchive=False,
    optimize=0,
)
# 本工具不用 MPI/ScaLAPACK/TBB 这几套 MKL 组件，也不用 avx10 变体（需要很新的 CPU），
# 剔掉能省 ~150 MB：avx512 / avx2 / def 三档变体仍在，老机器也能跑
_DROP_MKL = ('mkl_blacs', 'mkl_scalapack', 'mkl_cdft', 'mkl_tbb_thread', 'mkl_sequential', 'avx10')
a.binaries = [b for b in a.binaries
              if not any(k in os.path.basename(b[0]).lower() for k in _DROP_MKL)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='材料图像分析',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='材料图像分析',
)
