"""Desktop GUI with before/after preview."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from a6000_enhancer import __version__
from a6000_enhancer.metadata import read_metadata
from a6000_enhancer.pipeline import DevelopOptions, preview_pair, process_batch
from a6000_enhancer.presets import all_presets, list_presets
from a6000_enhancer.raw_io import discover_images


class EnhancerApp(tk.Tk):
    PREVIEW_MAX = 420

    def __init__(self) -> None:
        super().__init__()
        self.title(f"a6000 Enhancer v{__version__}")
        self.geometry("980x720")
        self.minsize(900, 680)

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.preset_var = tk.StringVar(value="ethereal_glow")
        self.preset_file_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Load a photo to preview before/after.")
        self.meta_var = tk.StringVar(value="")
        self.preview_var = tk.BooleanVar(value=True)
        self.denoise_var = tk.BooleanVar(value=True)
        self.xmp_var = tk.BooleanVar(value=False)
        self.strength_var = tk.DoubleVar(value=100.0)

        self._before_photo: ImageTk.PhotoImage | None = None
        self._after_photo: ImageTk.PhotoImage | None = None
        self._preview_job: threading.Thread | None = None

        self._build_ui()
        self._refresh_preset_list()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)

        header = ttk.Label(
            outer,
            text="Sony a6000 Pre-Lightroom Enhancer",
            font=("Helvetica", 17, "bold"),
        )
        header.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        ttk.Label(
            outer,
            text="RAW develop · ISO denoise · creative presets · 16-bit TIFF export",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 10))

        controls = ttk.LabelFrame(outer, text="Controls", padding=10)
        controls.grid(row=2, column=0, sticky="nsew", padx=(0, 10))

        preview_frame = ttk.LabelFrame(outer, text="Before / After Preview", padding=10)
        preview_frame.grid(row=2, column=1, sticky="nsew")

        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(2, weight=1)

        self._add_path_row(controls, "Input", self.input_var, self._pick_input, 0)
        self._add_path_row(controls, "Output", self.output_var, self._pick_output, 1)

        ttk.Label(controls, text="Preset").grid(row=2, column=0, sticky="w", pady=(8, 2))
        self.preset_combo = ttk.Combobox(
            controls, textvariable=self.preset_var, state="readonly", width=28
        )
        self.preset_combo.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_change)

        self.preset_desc = ttk.Label(controls, text="", wraplength=280)
        self.preset_desc.grid(row=4, column=0, sticky="w", pady=(0, 8))

        ttk.Label(controls, text="Custom preset JSON (optional)").grid(row=5, column=0, sticky="w")
        pf_row = ttk.Frame(controls)
        pf_row.grid(row=6, column=0, sticky="ew", pady=(2, 8))
        ttk.Entry(pf_row, textvariable=self.preset_file_var, width=22).pack(side="left", fill="x", expand=True)
        ttk.Button(pf_row, text="…", width=3, command=self._pick_preset_file).pack(side="left", padx=(4, 0))

        ttk.Label(controls, text="Effect strength").grid(row=7, column=0, sticky="w")
        strength_row = ttk.Frame(controls)
        strength_row.grid(row=8, column=0, sticky="ew", pady=(2, 8))
        ttk.Scale(
            strength_row,
            from_=0,
            to=100,
            variable=self.strength_var,
            orient="horizontal",
            command=self._on_strength_change,
        ).pack(side="left", fill="x", expand=True)
        self.strength_label = ttk.Label(strength_row, text="100%", width=5)
        self.strength_label.pack(side="left", padx=(6, 0))

        ttk.Checkbutton(controls, text="ISO-aware denoise", variable=self.denoise_var).grid(
            row=9, column=0, sticky="w"
        )
        ttk.Checkbutton(controls, text="Export JPEG preview", variable=self.preview_var).grid(
            row=10, column=0, sticky="w"
        )
        ttk.Checkbutton(controls, text="Write XMP sidecar for Lightroom", variable=self.xmp_var).grid(
            row=11, column=0, sticky="w", pady=(0, 8)
        )

        btn_row = ttk.Frame(controls)
        btn_row.grid(row=12, column=0, sticky="ew", pady=(4, 8))
        ttk.Button(btn_row, text="Preview", command=self._run_preview).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Process All", command=self._start_processing).pack(side="left")

        self.progress = ttk.Progressbar(controls, mode="indeterminate")
        self.progress.grid(row=13, column=0, sticky="ew", pady=(4, 8))

        ttk.Label(controls, textvariable=self.meta_var, wraplength=280, foreground="#555").grid(
            row=14, column=0, sticky="w"
        )
        ttk.Label(controls, textvariable=self.status_var, wraplength=280).grid(row=15, column=0, sticky="w")

        images_row = ttk.Frame(preview_frame)
        images_row.pack(fill="both", expand=True)

        before_col = ttk.Frame(images_row)
        before_col.pack(side="left", fill="both", expand=True, padx=(0, 6))
        ttk.Label(before_col, text="Before").pack()
        self.before_canvas = tk.Label(before_col, bg="#222", width=48, height=16)
        self.before_canvas.pack(fill="both", expand=True, pady=4)

        after_col = ttk.Frame(images_row)
        after_col.pack(side="left", fill="both", expand=True, padx=(6, 0))
        ttk.Label(after_col, text="After").pack()
        self.after_canvas = tk.Label(after_col, bg="#222", width=48, height=16)
        self.after_canvas.pack(fill="both", expand=True, pady=4)

        self._on_preset_change()

    def _add_path_row(
        self, parent: ttk.Frame, label: str, var: tk.StringVar, cmd: object, row: int
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row * 2, column=0, sticky="w", pady=(6, 2))
        row_frame = ttk.Frame(parent)
        row_frame.grid(row=row * 2 + 1, column=0, sticky="ew", pady=(0, 4))
        ttk.Entry(row_frame, textvariable=var, width=30).pack(side="left", fill="x", expand=True)
        ttk.Button(row_frame, text="Browse…", command=cmd).pack(side="left", padx=(6, 0))

    def _refresh_preset_list(self) -> None:
        self.preset_combo["values"] = list_presets()

    def _pick_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select image or cancel and pick folder",
            filetypes=[
                ("Images", "*.ARW *.arw *.jpg *.jpeg *.tif *.tiff *.dng"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            path = filedialog.askdirectory(title="Select folder of photos")
        if path:
            self.input_var.set(path)
            p = Path(path)
            if p.is_file():
                self.output_var.set(str(p.parent / "output"))
                self._show_metadata(p)
                self._run_preview()
            else:
                self.output_var.set(str(p / "output"))
                try:
                    first = discover_images(p)[0]
                    self._show_metadata(first)
                except ValueError:
                    pass

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_var.set(path)

    def _pick_preset_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select preset JSON",
            filetypes=[("JSON presets", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.preset_file_var.set(path)

    def _show_metadata(self, path: Path) -> None:
        meta = read_metadata(path)
        parts = []
        if meta.camera_model:
            parts.append(meta.camera_model)
        if meta.iso:
            parts.append(f"ISO {meta.iso}")
        if meta.focal_length_mm:
            parts.append(f"{meta.focal_length_mm:.0f}mm")
        if meta.aperture:
            parts.append(f"f/{meta.aperture:.1f}")
        self.meta_var.set(" · ".join(parts) if parts else "No EXIF metadata")

    def _develop_options(self) -> DevelopOptions:
        return DevelopOptions(
            strength=self.strength_var.get() / 100.0,
            denoise=self.denoise_var.get(),
            write_preview=self.preview_var.get(),
            write_xmp=self.xmp_var.get(),
        )

    def _preset_file_path(self) -> Path | None:
        raw = self.preset_file_var.get().strip()
        return Path(raw) if raw else None

    def _preview_target(self) -> Path | None:
        raw = self.input_var.get().strip()
        if not raw:
            return None
        p = Path(raw)
        if p.is_file():
            return p
        try:
            return discover_images(p)[0]
        except ValueError:
            return None

    def _on_preset_change(self, _event: object = None) -> None:
        name = self.preset_var.get()
        presets = all_presets()
        if name in presets:
            self.preset_desc.config(text=presets[name]["description"])

    def _on_strength_change(self, _val: str) -> None:
        self.strength_label.config(text=f"{int(self.strength_var.get())}%")

    def _run_preview(self) -> None:
        target = self._preview_target()
        if not target:
            messagebox.showwarning("Preview", "Select an input file or folder with images.")
            return
        thread = threading.Thread(target=self._do_preview, args=(target,), daemon=True)
        thread.start()

    def _do_preview(self, target: Path) -> None:
        try:
            self.progress.start(10)
            self.status_var.set(f"Previewing {target.name}…")
            before, after = preview_pair(
                target,
                preset_name=self.preset_var.get(),
                preset_file=self._preset_file_path(),
                max_size=self.PREVIEW_MAX,
                options=self._develop_options(),
            )
            self.after(0, lambda: self._display_preview(before, after))
            self.after(0, lambda: self.status_var.set(f"Preview ready — {target.name}"))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Preview error", str(exc)))
            self.after(0, lambda: self.status_var.set(f"Error: {exc}"))
        finally:
            self.after(0, self.progress.stop)

    def _display_preview(self, before: np.ndarray, after: np.ndarray) -> None:
        self._before_photo = self._to_photo(before)
        self._after_photo = self._to_photo(after)
        self.before_canvas.config(image=self._before_photo)
        self.after_canvas.config(image=self._after_photo)

    def _to_photo(self, rgb: np.ndarray) -> ImageTk.PhotoImage:
        rgb8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        img = Image.fromarray(rgb8)
        return ImageTk.PhotoImage(img)

    def _start_processing(self) -> None:
        input_path = self.input_var.get().strip()
        output_path = self.output_var.get().strip()
        if not input_path or not output_path:
            messagebox.showwarning("Missing paths", "Please select input and output paths.")
            return
        threading.Thread(target=self._run_processing, daemon=True).start()

    def _run_processing(self) -> None:
        try:
            self.progress.start(12)
            self.status_var.set("Processing…")
            input_p = Path(self.input_var.get())
            output_p = Path(self.output_var.get())
            images = discover_images(input_p)
            pf = self._preset_file_path()
            results = process_batch(
                images,
                output_p,
                preset_name=None if pf else self.preset_var.get(),
                preset_file=pf,
                options=self._develop_options(),
            )
            msg = f"Done — {len(results)} file(s) → {output_p}"
            self.status_var.set(msg)
            messagebox.showinfo("Complete", msg)
        except Exception as exc:
            self.status_var.set(f"Error: {exc}")
            messagebox.showerror("Error", str(exc))
        finally:
            self.progress.stop()


def run_gui() -> None:
    app = EnhancerApp()
    app.mainloop()
