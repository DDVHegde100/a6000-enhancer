"""Simple desktop GUI."""
from __future__ import annotations
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from a6000_enhancer import __version__
from a6000_enhancer.pipeline import process_batch
from a6000_enhancer.presets import list_presets
from a6000_enhancer.raw_io import discover_images

class EnhancerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"a6000 enhancer v{__version__}")
        self.geometry("500x300")
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.preset_var = tk.StringVar(value="ethereal_glow")
        ttk.Label(self, text="a6000 enhancer").pack(pady=10)
        ttk.Entry(self, textvariable=self.input_var, width=48).pack()
        ttk.Button(self, text="pick photos", command=self._pick).pack(pady=4)
        ttk.Entry(self, textvariable=self.output_var, width=48).pack()
        ttk.Combobox(self, textvariable=self.preset_var, values=list_presets(), state="readonly").pack(pady=6)
        ttk.Button(self, text="go", command=self._go).pack(pady=8)

    def _pick(self):
        p = filedialog.askopenfilename() or filedialog.askdirectory()
        if p:
            self.input_var.set(p)
            path = Path(p)
            self.output_var.set(str((path.parent if path.is_file() else path) / "output"))

    def _go(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            process_batch(discover_images(Path(self.input_var.get())), Path(self.output_var.get()), self.preset_var.get())
            messagebox.showinfo("done", "done")
        except Exception as e:
            messagebox.showerror("err", str(e))

def run_gui():
    EnhancerApp().mainloop()
