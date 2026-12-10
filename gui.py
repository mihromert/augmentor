#!/usr/bin/env python
"""Desktop GUI for augment.py (Tkinter, no extra dependencies).

    python gui.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

import augment as engine

SLIDERS = [
    # key, label, min, max, step, default, unit
    ("copies", "Copies per image", 1, 20, 1, 3, ""),
    ("rotation", "Rotation", 0, 90, 1, 15, "°"),
    ("hflip", "Horizontal flip", 0, 100, 1, 50, "%"),
    ("vflip", "Vertical flip", 0, 100, 1, 0, "%"),
    ("brightness", "Brightness", 0, 60, 1, 18, "%"),
    ("contrast", "Contrast", 0, 60, 1, 15, "%"),
    ("saturation", "Saturation", 0, 80, 1, 20, "%"),
    ("hue", "Hue", 0, 45, 1, 8, "°"),
    ("blur", "Blur", 0, 4, 0.1, 0.8, "px"),
    ("noise", "Noise", 0, 30, 0.5, 4, ""),
    ("min_visibility", "Min box visibility", 0, 1, 0.05, 0.0, ""),
]

PREVIEW_W, PREVIEW_H = 720, 480


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Augmentor")
        self.minsize(1080, 640)

        self.source: Path | None = None
        self.jobs: list[engine.Job] = []
        self.classes: list[str] = []
        self.selected = 0
        self.preview_seed = 8241
        self.preview_mode = "original"
        self.fmt = tk.StringVar(value="bbox")
        self.values: dict[str, tk.DoubleVar] = {}
        self.photo: tk.PhotoImage | None = None
        self.worker: threading.Thread | None = None
        self.cancel_flag = threading.Event()
        self.events: queue.Queue = queue.Queue()

        self._build()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        # left: controls
        left = ttk.Frame(root)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))

        ttk.Button(left, text="Choose dataset folder…", command=self.choose_dataset).pack(fill="x")
        self.source_label = ttk.Label(left, text="No dataset loaded", wraplength=300)
        self.source_label.pack(fill="x", pady=(4, 8))

        fmt_row = ttk.Frame(left)
        fmt_row.pack(fill="x", pady=(0, 8))
        ttk.Label(fmt_row, text="Labels:").pack(side="left")
        for text, value in (("BB standard", "bbox"), ("OBB corners", "obb")):
            ttk.Radiobutton(fmt_row, text=text, value=value, variable=self.fmt,
                            command=self.refresh_preview).pack(side="left", padx=4)

        for key, label, lo, hi, step, default, unit in SLIDERS:
            var = tk.DoubleVar(value=default)
            self.values[key] = var
            row = ttk.Frame(left)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, width=20).pack(side="left")
            val = ttk.Label(row, width=7, anchor="e")
            val.pack(side="right")

            def fmt_value(v: float, step=step, unit=unit) -> str:
                return (f"{v:.0f}" if step >= 1 else f"{v:.2f}".rstrip("0").rstrip(".")) + unit

            def on_move(v, var=var, val=val, step=step, fmt_value=fmt_value):
                snapped = round(float(v) / step) * step
                var.set(snapped)
                val.config(text=fmt_value(snapped))

            ttk.Scale(row, from_=lo, to=hi, variable=var, command=on_move).pack(
                side="left", fill="x", expand=True, padx=6)
            val.config(text=fmt_value(default))

        ttk.Separator(left).pack(fill="x", pady=8)
        self.workers_var = tk.IntVar(value=os.cpu_count() or 1)
        wrow = ttk.Frame(left)
        wrow.pack(fill="x")
        ttk.Label(wrow, text="Workers").pack(side="left")
        ttk.Spinbox(wrow, from_=1, to=max(1, os.cpu_count() or 1), textvariable=self.workers_var,
                    width=5).pack(side="right")
        self.draw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Burn boxes into output (checking only)",
                        variable=self.draw_var).pack(fill="x", pady=4)

        ttk.Separator(left).pack(fill="x", pady=8)
        self.run_btn = ttk.Button(left, text="Choose output & generate…", command=self.start_run)
        self.run_btn.pack(fill="x")
        self.cancel_btn = ttk.Button(left, text="Cancel", command=self.cancel_run, state="disabled")
        self.cancel_btn.pack(fill="x", pady=(4, 0))
        self.progress = ttk.Progressbar(left, maximum=100)
        self.progress.pack(fill="x", pady=(8, 0))
        self.status = ttk.Label(left, text="Choose a YOLO dataset folder to begin.", wraplength=300)
        self.status.pack(fill="x", pady=(4, 0))

        # right: preview
        right = ttk.Frame(root)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        bar = ttk.Frame(right)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(bar, text="◀", width=3, command=lambda: self.select(self.selected - 1)).pack(side="left")
        ttk.Button(bar, text="▶", width=3, command=lambda: self.select(self.selected + 1)).pack(side="left", padx=(2, 8))
        self.image_label = ttk.Label(bar, text="")
        self.image_label.pack(side="left")
        ttk.Button(bar, text="Shuffle augmentation", command=self.shuffle).pack(side="right")
        ttk.Button(bar, text="Augmented", command=lambda: self.set_mode("augmented")).pack(side="right", padx=2)
        ttk.Button(bar, text="Original", command=lambda: self.set_mode("original")).pack(side="right", padx=2)

        self.canvas = tk.Canvas(right, bg="#1b1f23", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.refresh_preview())

    # ------------------------------------------------------------------ helpers
    def settings(self) -> engine.Settings:
        v = {k: var.get() for k, var in self.values.items()}
        return engine.Settings(
            copies=int(v["copies"]), rotation=v["rotation"], hflip=v["hflip"], vflip=v["vflip"],
            brightness=v["brightness"], contrast=v["contrast"], saturation=v["saturation"],
            hue=v["hue"], blur=v["blur"], noise=v["noise"], min_visibility=v["min_visibility"],
            quality=92, draw_boxes=self.draw_var.get(), fmt=self.fmt.get(),
        )

    def set_status(self, text: str) -> None:
        self.status.config(text=text)

    # ------------------------------------------------------------------ dataset
    def choose_dataset(self) -> None:
        folder = filedialog.askdirectory(title="Dataset folder (contains images/, labels/, classes.txt)")
        if not folder:
            return
        try:
            jobs, classes_file = engine.discover(Path(folder))
        except SystemExit as exc:
            messagebox.showerror("Dataset", str(exc))
            return
        if not jobs:
            messagebox.showerror("Dataset", "No images found under images/.")
            return
        self.source = Path(folder)
        self.jobs = jobs
        self.classes = engine.load_classes(classes_file)
        self.selected = 0
        labeled = sum(1 for j in jobs if j.label_path)
        self.source_label.config(text=f"{self.source.name}  ·  {len(jobs)} images, {labeled} labeled, "
                                      f"{len(self.classes)} classes")
        self.set_status(f"Ready - {len(jobs)} images found.")
        self.preview_mode = "original"
        self.refresh_preview()

    def select(self, index: int) -> None:
        if not self.jobs:
            return
        self.selected = index % len(self.jobs)
        self.refresh_preview()

    def set_mode(self, mode: str) -> None:
        self.preview_mode = mode
        self.refresh_preview()

    def shuffle(self) -> None:
        self.preview_seed = int(np.random.default_rng().integers(0, 2_000_000_000))
        self.preview_mode = "augmented"
        self.refresh_preview()

    # ------------------------------------------------------------------ preview
    def refresh_preview(self) -> None:
        if not self.jobs:
            return
        job = self.jobs[self.selected]
        image = engine.read_image(job.image_path)
        if image is None:
            self.set_status(f"Could not decode {job.image_path.name}")
            return
        h, w = image.shape[:2]
        s = self.settings()
        labels = (engine.parse_labels(job.label_path.read_text(encoding="utf-8", errors="ignore"), s.fmt)
                  if job.label_path else [])

        if self.preview_mode == "augmented":
            rng = np.random.default_rng(self.preview_seed)
            t = engine.make_transform(s, rng)
            image = engine.render(image, t, rng)
            boxes = engine.transform_boxes(labels, t, w, h, s.fmt, s.min_visibility)
        else:
            boxes = labels
        engine.draw_boxes(image, boxes, self.classes, s.fmt)

        cw = max(64, self.canvas.winfo_width())
        ch = max(64, self.canvas.winfo_height())
        scale = min(cw / w, ch / h, 1.0)
        small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, ppm = cv2.imencode(".ppm", small)
        self.photo = tk.PhotoImage(data=ppm.tobytes())
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")
        self.image_label.config(text=f"{self.selected + 1}/{len(self.jobs)}  {job.rel_image}  "
                                     f"({w}x{h}, {len(boxes)} boxes, {self.preview_mode})")

    # ------------------------------------------------------------------ run
    def start_run(self) -> None:
        if not self.jobs or self.worker:
            return
        parent = filedialog.askdirectory(title="Parent folder for the augmented dataset")
        if not parent:
            return
        settings = self.settings()
        workers = self.workers_var.get()
        source = self.source
        self.cancel_flag.clear()
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self.set_status(f"Creating {len(self.jobs) * settings.copies} augmented images…")

        def work() -> None:
            try:
                result = engine.run(
                    source, settings, out_parent=Path(parent), workers=workers,
                    progress=lambda d, t, sec: self.events.put(("progress", d, t, sec)),
                    should_cancel=self.cancel_flag.is_set,
                )
                self.events.put(("done", result))
            except Exception as exc:  # surface in the UI
                self.events.put(("error", str(exc)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def cancel_run(self) -> None:
        self.cancel_flag.set()
        self.set_status("Stopping after the images in flight…")

    def _poll(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    _, done, total, sec = event
                    self.progress["value"] = done / total * 100
                    rate = done / sec if sec > 0 else 0
                    self.set_status(f"{done} of {total}  ·  {rate:.1f} img/s  ·  {sec:.0f}s")
                elif kind == "done":
                    r = event[1]
                    self.worker = None
                    self.run_btn.config(state="normal")
                    self.cancel_btn.config(state="disabled")
                    word = "Stopped" if r.cancelled else "Complete"
                    self.progress["value"] = r.done / r.total * 100 if r.total else 0
                    self.set_status(f"{word} - {r.done} images in {r.seconds:.1f}s -> {r.out_dir}"
                                    + (f"  ({len(r.errors)} errors)" if r.errors else ""))
                    if r.errors:
                        messagebox.showwarning("Finished with errors", "\n".join(r.errors[:20]))
                elif kind == "error":
                    self.worker = None
                    self.run_btn.config(state="normal")
                    self.cancel_btn.config(state="disabled")
                    self.set_status("The run stopped before completion.")
                    messagebox.showerror("Augmentation failed", event[1])
        except queue.Empty:
            pass
        self.after(100, self._poll)


def main() -> int:
    App().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
