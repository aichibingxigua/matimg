# -*- coding: utf-8 -*-
"""
matimg_gui.py —— 材料显微图像批量分析 图形界面

基于 matimg_analyze.py 的 7 个子命令，提供选文件夹、点按钮的操作方式。
打包：pyinstaller --noconfirm --clean --windowed --name 材料图像分析 matimg_gui.py
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

VERSION = "1.0"
APP_TITLE = "材料图像分析工具"

try:  # 高 DPI 下避免界面发虚
    import ctypes

    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

import matimg_analyze as ma

MODES = [
    ("尺寸与分布统计", "size"),
    ("相含量 / 孔隙率", "phase"),
    ("缺陷 / 裂纹", "defect"),
    ("图像增强 / 超分", "enhance"),
    ("批量标注出图", "annotate"),
    ("谱图寻峰 (XRD/EDS)", "xrd"),
    ("汇总 CSV 到 Excel", "report"),
]
LABEL2CMD = dict(MODES)
SUPERRES = {"不超分": 0, "2 倍": 2, "3 倍": 3, "4 倍": 4}

HELP_TEXT = {
    "size": "统计颗粒/晶粒数量、面积分数、等效直径、长短轴、圆度、D10/D50/D90，并给出 ASTM E112 平均截距。",
    "phase": "按灰度分成若干相，输出各相面积占比和伪彩相分布图，可当孔隙率用。",
    "defect": "统计孔隙、孔洞、裂纹的缺陷面积分数、数量与骨架总长。",
    "enhance": "CLAHE 增强 + 去噪 + 锐化，可选 2/3/4 倍超分（首次使用需联网下载 9MB 模型）。",
    "annotate": "批量加比例尺、文件名、目标轮廓，直接出论文用图。",
    "xrd": "读取两列谱图数据（XRD/EDS），自动寻峰并给出峰位、峰高、半高宽。",
    "report": "把输出目录下所有 CSV 汇总成一张 Excel。",
}


class _Writer:
    """把 print 的内容塞进队列，供界面日志区消费。"""

    def __init__(self, q: "queue.Queue"):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(s)

    def flush(self):
        pass

    def isatty(self):
        return False


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: "queue.Queue" = queue.Queue()
        self.running = False
        self.worker = None

        root.title(f"{APP_TITLE} v{VERSION}")
        root.geometry("940x720")
        root.minsize(880, 660)

        self._build_ui()
        self._on_mode_change()
        self.root.after(120, self._poll)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        pad = {"padx": 6, "pady": 4}
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except Exception:
            pass

        # ---- 路径
        frm_path = ttk.LabelFrame(self.root, text=" 1. 选择数据 ")
        frm_path.pack(fill="x", padx=12, pady=(12, 6))

        ttk.Label(frm_path, text="输入图片：").grid(row=0, column=0, sticky="w", **pad)
        self.in_var = tk.StringVar()
        ttk.Entry(frm_path, textvariable=self.in_var).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(frm_path, text="选文件夹", width=10,
                   command=self._pick_folder).grid(row=0, column=2, **pad)
        ttk.Button(frm_path, text="选单张图", width=10,
                   command=self._pick_file).grid(row=0, column=3, **pad)

        ttk.Label(frm_path, text="输出到：").grid(row=1, column=0, sticky="w", **pad)
        self.out_var = tk.StringVar(value=str(Path.cwd() / "输出"))
        ttk.Entry(frm_path, textvariable=self.out_var).grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(frm_path, text="浏览", width=10,
                   command=self._pick_out).grid(row=1, column=2, **pad)
        frm_path.columnconfigure(1, weight=1)

        # ---- 模式
        frm_mode = ttk.LabelFrame(self.root, text=" 2. 选择分析类型 ")
        frm_mode.pack(fill="x", padx=12, pady=6)

        self.mode_var = tk.StringVar(value=MODES[0][0])
        cb = ttk.Combobox(frm_mode, textvariable=self.mode_var, state="readonly",
                          values=[m[0] for m in MODES], width=24)
        cb.grid(row=0, column=0, sticky="w", **pad)
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_mode_change())
        self.lbl_help = ttk.Label(frm_mode, text="", foreground="#555", wraplength=640,
                                  justify="left")
        self.lbl_help.grid(row=0, column=1, sticky="w", **pad)
        frm_mode.columnconfigure(1, weight=1)

        # ---- 参数
        frm_p = ttk.LabelFrame(self.root, text=" 3. 参数（不确定就保持默认） ")
        frm_p.pack(fill="x", padx=12, pady=6)

        ttk.Label(frm_p, text="比例尺 µm/像素：").grid(row=0, column=0, sticky="w", **pad)
        self.scale_var = tk.StringVar(value="1.0")
        self.e_scale = ttk.Entry(frm_p, textvariable=self.scale_var, width=10)
        self.e_scale.grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(frm_p, text="（标尺 200 像素 = 50 µm，就填 0.25）",
                  foreground="#777").grid(row=0, column=2, columnspan=3, sticky="w", **pad)

        ttk.Label(frm_p, text="长度单位：").grid(row=1, column=0, sticky="w", **pad)
        self.unit_var = tk.StringVar(value="um")
        self.cb_unit = ttk.Combobox(frm_p, textvariable=self.unit_var, state="readonly",
                                    values=["um", "nm", "px"], width=8)
        self.cb_unit.grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(frm_p, text="阈值方法：").grid(row=1, column=2, sticky="e", **pad)
        self.method_var = tk.StringVar(value="otsu")
        self.cb_method = ttk.Combobox(frm_p, textvariable=self.method_var, state="readonly",
                                      values=["otsu", "triangle", "adaptive", "manual", "multi"],
                                      width=12)
        self.cb_method.grid(row=1, column=3, sticky="w", **pad)

        ttk.Label(frm_p, text="目标明暗：").grid(row=2, column=0, sticky="w", **pad)
        self.pol_var = tk.StringVar(value="dark")
        self.cb_pol = ttk.Combobox(frm_p, textvariable=self.pol_var, state="readonly",
                                   values=["dark", "bright"], width=8)
        self.cb_pol.grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(frm_p, text="dark = 目标比基体暗；bright = 目标比基体亮",
                  foreground="#777").grid(row=2, column=2, columnspan=3, sticky="w", **pad)

        ttk.Label(frm_p, text="最小目标面积(px)：").grid(row=3, column=0, sticky="w", **pad)
        self.minsize_var = tk.StringVar(value="64")
        self.e_min = ttk.Entry(frm_p, textvariable=self.minsize_var, width=10)
        self.e_min.grid(row=3, column=1, sticky="w", **pad)
        ttk.Label(frm_p, text="小于它的白点会被当噪点去掉",
                  foreground="#777").grid(row=3, column=2, columnspan=3, sticky="w", **pad)

        ttk.Label(frm_p, text="相数：").grid(row=4, column=0, sticky="w", **pad)
        self.classes_var = tk.StringVar(value="3")
        self.e_classes = ttk.Entry(frm_p, textvariable=self.classes_var, width=10)
        self.e_classes.grid(row=4, column=1, sticky="w", **pad)

        ttk.Label(frm_p, text="超分倍数：").grid(row=4, column=2, sticky="e", **pad)
        self.sr_var = tk.StringVar(value="不超分")
        self.cb_sr = ttk.Combobox(frm_p, textvariable=self.sr_var, state="readonly",
                                  values=list(SUPERRES), width=12)
        self.cb_sr.grid(row=4, column=3, sticky="w", **pad)

        self.split_var = tk.BooleanVar(value=False)
        self.chk_split = ttk.Checkbutton(frm_p, text="拆开粘连颗粒（分水岭）",
                                         variable=self.split_var)
        self.chk_split.grid(row=5, column=0, columnspan=2, sticky="w", **pad)

        self.contour_var = tk.BooleanVar(value=True)
        self.chk_contour = ttk.Checkbutton(frm_p, text="叠加目标轮廓",
                                           variable=self.contour_var)
        self.chk_contour.grid(row=5, column=2, sticky="w", **pad)

        self.idx_var = tk.BooleanVar(value=False)
        self.chk_idx = ttk.Checkbutton(frm_p, text="叠加文件名", variable=self.idx_var)
        self.chk_idx.grid(row=5, column=3, sticky="w", **pad)

        # ---- 操作
        frm_run = ttk.Frame(self.root)
        frm_run.pack(fill="x", padx=12, pady=(6, 4))
        self.btn_run = ttk.Button(frm_run, text="开始分析", command=self.run)
        self.btn_run.pack(side="left", padx=(0, 8))
        ttk.Button(frm_run, text="打开输出目录",
                   command=self._open_out).pack(side="left", padx=4)
        ttk.Button(frm_run, text="清空日志",
                   command=self._clear_log).pack(side="left", padx=4)
        self.pb = ttk.Progressbar(frm_run, mode="indeterminate", length=220)
        self.pb.pack(side="right")

        # ---- 日志
        frm_log = ttk.LabelFrame(self.root, text=" 运行日志 ")
        frm_log.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self.txt = tk.Text(frm_log, height=14, wrap="word", state="disabled",
                           bg="#1e1e1e", fg="#d6d6d6", insertbackground="#d6d6d6",
                           font=("Consolas", 9))
        sb = ttk.Scrollbar(frm_log, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)

        self.status = ttk.Label(self.root, text="就绪", anchor="w", foreground="#333")
        self.status.pack(fill="x", padx=14, pady=(0, 8))

    # ---------------------------------------------------------------- 交互
    def _pick_folder(self):
        d = filedialog.askdirectory(title="选择存放图片的文件夹")
        if d:
            self.in_var.set(d)
            if self.out_var.get().strip() in ("", str(Path.cwd() / "输出")):
                self.out_var.set(str(Path(d) / "输出"))

    def _pick_file(self):
        f = filedialog.askopenfilename(
            title="选择一张图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("全部", "*.*")])
        if f:
            self.in_var.set(f)
            if self.out_var.get().strip() in ("", str(Path.cwd() / "输出")):
                self.out_var.set(str(Path(f).parent / "输出"))

    def _pick_out(self):
        d = filedialog.askdirectory(title="选择输出目录")
        if d:
            self.out_var.set(d)

    def _open_out(self):
        out = Path(self.out_var.get().strip() or "输出")
        if out.exists():
            os.startfile(str(out))
        else:
            messagebox.showinfo("提示", "输出目录还不存在，先跑一次分析。")

    def _clear_log(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")

    def _on_mode_change(self):
        mode = LABEL2CMD[self.mode_var.get()]
        self.lbl_help.configure(text=HELP_TEXT.get(mode, ""))
        is_report = mode == "report"
        # 通用分割参数
        for w in (self.e_scale, self.e_min):
            w.configure(state="disabled" if is_report else "normal")
        for w in (self.cb_unit, self.cb_method, self.cb_pol):
            w.configure(state="disabled" if is_report else "readonly")
        # 专属参数
        self.e_classes.configure(state="normal" if mode == "phase" else "disabled")
        self.cb_sr.configure(state="readonly" if mode == "enhance" else "disabled")
        self.chk_split.configure(state="normal" if mode == "size" else "disabled")
        st = "normal" if mode == "annotate" else "disabled"
        self.chk_contour.configure(state=st)
        self.chk_idx.configure(state=st)

    # ---------------------------------------------------------------- 执行
    def _build_cmd(self):
        mode = LABEL2CMD[self.mode_var.get()]
        inp = self.in_var.get().strip()
        out = self.out_var.get().strip() or "输出"
        cmd = [mode, "-i", inp, "-o", out]
        if mode != "report":
            cmd += [
                "--scale", self.scale_var.get().strip() or "1.0",
                "--unit", self.unit_var.get(),
                "--method", self.method_var.get(),
                "--polarity", self.pol_var.get(),
                "--min-size", self.minsize_var.get().strip() or "64",
            ]
            if mode == "size" and self.split_var.get():
                cmd.append("--split")
            if mode == "phase":
                cmd += ["--classes", self.classes_var.get().strip() or "3"]
            if mode == "enhance":
                cmd += ["--superres", str(SUPERRES.get(self.sr_var.get(), 0))]
            if mode == "annotate":
                if self.contour_var.get():
                    cmd.append("--contour")
                if self.idx_var.get():
                    cmd.append("--index")
        return mode, cmd

    def run(self):
        if self.running:
            messagebox.showinfo("提示", "正在跑，等这次结束。")
            return
        inp = self.in_var.get().strip()
        if not inp or not Path(inp).exists():
            messagebox.showwarning("缺少输入", "先选一个图片文件夹或单张图片。")
            return
        try:
            float(self.scale_var.get().strip() or "1.0")
            int(self.minsize_var.get().strip() or "64")
        except ValueError:
            messagebox.showwarning("参数不对", "比例尺和最小面积要填数字。")
            return

        mode, cmd = self._build_cmd()
        self.append(f"\n===== 开始：{mode} =====\n")
        self.append("命令：" + " ".join(cmd) + "\n")
        self.running = True
        self.btn_run.configure(state="disabled")
        self.status.configure(text="运行中…… 大图或超分会比较慢，请勿关闭窗口")
        self.pb.start(12)
        self.worker = threading.Thread(target=self._work, args=(cmd,), daemon=True)
        self.worker.start()

    def _work(self, cmd):
        w = _Writer(self.q)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = w, w
        try:
            args = ma.build_parser().parse_args(cmd)
            Path(args.out).mkdir(parents=True, exist_ok=True)
            args.func(args)
            self.q.put(("__ok__", "全部完成"))
        except SystemExit as e:
            self.q.put(("__err__", f"参数错误（退出码 {e.code}），看上面的提示"))
        except Exception:
            self.q.put(("__err__", traceback.format_exc()))
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            self.q.put(("__end__", None))

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                if isinstance(item, tuple):
                    tag, msg = item
                    if tag == "__ok__":
                        self._finish(msg, ok=True)
                    elif tag == "__err__":
                        self.append("\n[!] " + msg + "\n")
                        self._finish(msg if len(msg) < 200 else "出错了，看日志", ok=False)
                    elif tag == "__end__":
                        self.running = False
                        self.btn_run.configure(state="normal")
                        self.pb.stop()
                else:
                    self.append(item)
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _finish(self, msg, ok):
        self.pb.stop()
        self.status.configure(text=("完成：" if ok else "失败：") + str(msg)[:80])
        if ok:
            if messagebox.askyesno("完成", "分析跑完了，现在打开输出目录看看？"):
                self._open_out()
        else:
            messagebox.showerror("出错了", str(msg)[:800])

    def append(self, s):
        self.txt.configure(state="normal")
        self.txt.insert("end", s)
        self.txt.see("end")
        self.txt.configure(state="disabled")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    if "--selftest" in sys.argv:  # 打包前自检，1.5 秒后自动关闭
        r = tk.Tk()
        App(r)
        r.after(1500, r.destroy)
        r.mainloop()
        print("SELFTEST OK")
        sys.exit(0)
    main()
