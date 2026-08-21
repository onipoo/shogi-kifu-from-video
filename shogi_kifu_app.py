# -*- coding: utf-8 -*-
"""将棋棋譜自動生成 デスクトップアプリ

動画を選び、対局の開始・終了時刻と勝敗を指定して棋譜を作る。
Python 標準の tkinter だけで動くので、追加のインストールは要らない。

    python shogi_kifu_app.py
"""
import os
import re
import sys
import queue
import shutil
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

ROOT = os.path.dirname(os.path.abspath(__file__))
RECORD_PATH = os.path.join(ROOT, "data", "output", "game_record.txt")
KIF_PATH = os.path.join(ROOT, "data", "output", "game_record.kif")
CHECK_IMAGE = os.path.join(ROOT, "data", "output", "corners_check.jpg")

WINNERS = [("指定しない", None), ("先手の勝ち", "sente"),
           ("後手の勝ち", "gote"), ("引き分け", "draw")]
REASONS = ["投了", "切れ負け", "反則負け", "詰み", "持将棋", "千日手"]


def parse_time(text):
    """"95" や "1:35" を秒に直す。空なら None、書式が違えば ValueError"""
    text = (text or "").strip()
    if not text:
        return None
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
    else:
        parts = [float(text)]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


class App:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.log_queue = queue.Queue()
        root.title("将棋 棋譜自動生成")
        root.geometry("760x600")

        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)

        # --- 動画の指定 ---
        ttk.Label(frm, text="動画ファイル").grid(row=0, column=0, sticky="w", **pad)
        self.video = tk.StringVar()
        ttk.Entry(frm, textvariable=self.video, width=60).grid(row=0, column=1, columnspan=2, sticky="we", **pad)
        ttk.Button(frm, text="参照...", command=self.choose_video).grid(row=0, column=3, **pad)

        # --- 対局の範囲 ---
        ttk.Label(frm, text="対局開始").grid(row=1, column=0, sticky="w", **pad)
        self.start = tk.StringVar()
        ttk.Entry(frm, textvariable=self.start, width=12).grid(row=1, column=1, sticky="w", **pad)
        ttk.Label(frm, text="空欄なら動画の最初から（例 5 または 0:05）",
                  foreground="#666").grid(row=1, column=2, columnspan=2, sticky="w", **pad)

        ttk.Label(frm, text="対局終了").grid(row=2, column=0, sticky="w", **pad)
        self.end = tk.StringVar()
        ttk.Entry(frm, textvariable=self.end, width=12).grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(frm, text="空欄なら動画の最後まで（感想戦は範囲外にしてください）",
                  foreground="#666").grid(row=2, column=2, columnspan=2, sticky="w", **pad)

        # --- 対局者 ---
        ttk.Label(frm, text="先手").grid(row=3, column=0, sticky="w", **pad)
        self.sente = tk.StringVar()
        ttk.Entry(frm, textvariable=self.sente, width=20).grid(row=3, column=1, sticky="w", **pad)
        ttk.Label(frm, text="後手").grid(row=3, column=2, sticky="e", **pad)
        self.gote = tk.StringVar()
        ttk.Entry(frm, textvariable=self.gote, width=20).grid(row=3, column=3, sticky="w", **pad)

        # --- 結果 ---
        ttk.Label(frm, text="勝敗").grid(row=4, column=0, sticky="w", **pad)
        self.winner = tk.StringVar(value=WINNERS[0][0])
        ttk.Combobox(frm, textvariable=self.winner, values=[w[0] for w in WINNERS],
                     state="readonly", width=12).grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(frm, text="終局理由").grid(row=4, column=2, sticky="e", **pad)
        self.reason = tk.StringVar(value=REASONS[0])
        ttk.Combobox(frm, textvariable=self.reason, values=REASONS,
                     state="readonly", width=12).grid(row=4, column=3, sticky="w", **pad)

        # --- 実行 ---
        btns = ttk.Frame(frm)
        btns.grid(row=5, column=0, columnspan=4, sticky="we", pady=(12, 4))
        self.run_btn = ttk.Button(btns, text="棋譜を作成", command=self.start_run)
        self.run_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(btns, text="中止", command=self.stop_run, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.check_btn = ttk.Button(btns, text="盤の検出結果を見る", command=self.open_check, state="disabled")
        self.check_btn.pack(side="left", padx=4)
        self.open_btn = ttk.Button(btns, text="棋譜を開く", command=self.open_record, state="disabled")
        self.open_btn.pack(side="left", padx=4)
        self.save_btn = ttk.Button(btns, text="棋譜を保存", command=self.save_record, state="disabled")
        self.save_btn.pack(side="left", padx=4)

        self.status = tk.StringVar(value="動画を選んでください")
        ttk.Label(frm, textvariable=self.status, foreground="#0a5").grid(
            row=6, column=0, columnspan=4, sticky="w", **pad)

        # --- ログ ---
        self.log = scrolledtext.ScrolledText(frm, height=22, font=("Consolas", 9))
        self.log.grid(row=7, column=0, columnspan=4, sticky="nsew", padx=8, pady=(4, 8))
        frm.rowconfigure(7, weight=1)
        frm.columnconfigure(2, weight=1)

        self.root.after(100, self.drain_log)

    # ------------------------------------------------------------------
    def choose_video(self):
        path = filedialog.askopenfilename(
            title="対局動画を選んでください",
            filetypes=[("動画", "*.mp4 *.mov *.avi *.mkv *.wmv"), ("すべて", "*.*")])
        if path:
            self.video.set(path)
            self.status.set("開始・終了時刻を入れて「棋譜を作成」を押してください")

    def write(self, text):
        self.log_queue.put(text)

    def drain_log(self):
        """別スレッドから届いたログを画面に流す"""
        try:
            while True:
                text = self.log_queue.get_nowait()
                self.log.insert("end", text)
                self.log.see("end")
        except queue.Empty:
            pass
        self.root.after(100, self.drain_log)

    # ------------------------------------------------------------------
    def start_run(self):
        video = self.video.get().strip()
        if not video or not os.path.exists(video):
            messagebox.showerror("エラー", "動画ファイルを選んでください")
            return
        try:
            start = parse_time(self.start.get())
            end = parse_time(self.end.get())
        except ValueError:
            messagebox.showerror("エラー", "時刻は 95 または 1:35 の形で入れてください")
            return
        if start is not None and end is not None and start >= end:
            messagebox.showerror("エラー", "対局終了は対局開始より後にしてください")
            return

        self.log.delete("1.0", "end")
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.check_btn.config(state="disabled")
        self.open_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.status.set("処理中です。しばらくお待ちください...")
        threading.Thread(target=self.run_pipeline, args=(video,), daemon=True).start()

    def stop_run(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.write("\n[中止しました]\n")

    def run_pipeline(self, video):
        ok = True
        try:
            cmd1 = [sys.executable, "backend/extract_frames.py", "--input", video]
            if self.start.get().strip():
                cmd1 += ["--start", self.start.get().strip()]
            if self.end.get().strip():
                cmd1 += ["--end", self.end.get().strip()]

            cmd2 = [sys.executable, "process_game.py"]
            code = dict(WINNERS)[self.winner.get()]
            if code:
                cmd2 += ["--winner", code, "--reason", self.reason.get()]
            if self.sente.get().strip():
                cmd2 += ["--sente", self.sente.get().strip()]
            if self.gote.get().strip():
                cmd2 += ["--gote", self.gote.get().strip()]

            for title, cmd in [("フレームの抽出", cmd1), ("棋譜の生成", cmd2)]:
                self.write(f"\n===== {title} =====\n")
                if not self.run_command(cmd):
                    ok = False
                    break
        except Exception as e:
            self.write(f"\n[エラー] {e}\n")
            ok = False
        self.root.after(0, lambda: self.finish(ok))

    def run_command(self, cmd):
        """子プロセスの出力をそのまま画面に流す"""
        # Windows では、出力先がパイプのとき Python は cp932 で書き出す。
        # こちらは UTF-8 で読むので、子側にも UTF-8 で出すよう指定しないと文字化けする。
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        self.proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        for line in self.proc.stdout:
            self.write(line)
        self.proc.wait()
        if self.proc.returncode != 0:
            self.write(f"\n[異常終了 コード {self.proc.returncode}]\n")
            return False
        return True

    def finish(self, ok):
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        if os.path.exists(CHECK_IMAGE):
            self.check_btn.config(state="normal")
        if ok and os.path.exists(RECORD_PATH):
            self.open_btn.config(state="normal")
            if os.path.exists(KIF_PATH):
                self.save_btn.config(state="normal")
            with open(RECORD_PATH, encoding="utf-8") as f:
                record = f.read().strip()
            n = len([l for l in record.splitlines() if l and l[0].isdigit()])
            self.status.set(f"完了しました（{n}行の棋譜）")
            self.write("\n===== 生成された棋譜 =====\n" + record + "\n")
            self.write(f"\nKIFファイル: {KIF_PATH}\n")
        else:
            self.status.set("処理が完了しませんでした。ログを確認してください")

    def open_check(self):
        os.startfile(CHECK_IMAGE)

    def open_record(self):
        # KIF があればそちらを開く（将棋ソフトに関連付けられている）
        os.startfile(KIF_PATH if os.path.exists(KIF_PATH) else RECORD_PATH)

    def default_name(self):
        """保存ダイアログに出す既定のファイル名。対局者名か動画名から作る"""
        s, g = self.sente.get().strip(), self.gote.get().strip()
        if s or g:
            name = f"{s or '先手'}-{g or '後手'}"
        elif self.video.get().strip():
            name = os.path.splitext(os.path.basename(self.video.get().strip()))[0]
        else:
            name = "棋譜"
        return re.sub(r'[\\/:*?"<>|]', "_", name) + ".kif"   # ファイル名に使えない文字を避ける

    def save_record(self):
        if not os.path.exists(KIF_PATH):
            messagebox.showwarning("保存できません", "棋譜がまだ作られていません。")
            return
        path = filedialog.asksaveasfilename(
            title="棋譜の保存先", defaultextension=".kif",
            initialfile=self.default_name(),
            filetypes=[("KIF棋譜", "*.kif"), ("すべてのファイル", "*.*")])
        if not path:
            return
        try:
            # 中身は Shift_JIS なので、文字を触らずそのままコピーする
            shutil.copyfile(KIF_PATH, path)
        except OSError as e:
            messagebox.showerror("保存できませんでした", str(e))
            return
        self.status.set(f"保存しました: {path}")
        self.write(f"\n棋譜を保存しました: {path}\n")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
