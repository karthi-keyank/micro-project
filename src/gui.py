import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import os

from src.preprocess  import preprocess
from src.super_res   import super_resolve
from src.edge_detect import detect_and_export


# ── helpers ───────────────────────────────────────────────────
def cv2_to_tk(img, max_w=360, max_h=260):
    if img is None:
        return None
    if len(img.shape) == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w  = rgb.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    rgb   = cv2.resize(rgb, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_AREA)
    photo = ImageTk.PhotoImage(Image.fromarray(rgb))
    return photo

def set_img(label, photo):
    if photo:
        label.config(image=photo, text="")
        label._photo = photo


# ── GUI class ─────────────────────────────────────────────────
class EdgeSRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("EdgeSR Lab — Interactive Control Panel")
        self.root.configure(bg="#1a1a2e")
        self.root.geometry("1280x760")

        self.image_path = None
        self.orig_bgr   = None
        self.blurred    = None
        self.upscaled   = None
        self.contours   = None

        self._build_ui()

    # ── UI layout ─────────────────────────────────────────────
    def _build_ui(self):
        BG    = "#1a1a2e"
        PANEL = "#16213e"
        CARD  = "#0f3460"
        ACC   = "#e94560"
        TEXT  = "#eaeaea"
        MUTED = "#8892a4"
        GREEN = "#4caf7d"
        self.colors = dict(BG=BG, PANEL=PANEL, CARD=CARD,
                           ACC=ACC, TEXT=TEXT, MUTED=MUTED, GREEN=GREEN)

        # top bar
        top = tk.Frame(self.root, bg=BG, pady=8)
        top.pack(fill="x", padx=12)
        self._lbl(top, "EdgeSR Lab", ACC, 16, bold=True).pack(side="left")
        self._lbl(top, "  Super-Resolution & Edge Detection",
                  MUTED, 10).pack(side="left")

        for txt, cmd, col in [
            ("Save SVG",   self.save_svg,   ACC),
            ("Save All",   self.save_all,   GREEN),
            ("Load Image", self.load_image, CARD),
        ]:
            tk.Button(top, text=txt, command=cmd,
                      bg=col, fg=TEXT, relief="flat",
                      font=("Consolas", 10, "bold"),
                      padx=14, pady=5, cursor="hand2").pack(side="right", padx=4)

        self.file_lbl = self._lbl(top, "No image loaded", MUTED, 9)
        self.file_lbl.pack(side="right", padx=10)

        # main area
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=12, pady=6)

        ctrl = tk.Frame(main, bg=BG, width=270)
        ctrl.pack(side="left", fill="y", padx=(0, 10))
        ctrl.pack_propagate(False)

        prev = tk.Frame(main, bg=BG)
        prev.pack(side="left", fill="both", expand=True)

        self._build_controls(ctrl)
        self._build_previews(prev)

        # status bar
        sb = tk.Frame(self.root, bg=CARD, pady=4)
        sb.pack(fill="x", padx=12, pady=(0, 8))
        self._lbl(sb, "Release slider to apply  •  Combobox changes apply instantly",
                  MUTED, 9).pack(side="left", padx=8)
        self.stats_lbl = self._lbl(sb, "Contours: —   Density: —",
                                   GREEN, 9, bold=True)
        self.stats_lbl.pack(side="right", padx=8)

    def _build_controls(self, parent):
        C = self.colors

        # ── Phase 1 ───────────────────────────────────────────
        f1 = self._card(parent, "Phase 1 — Preprocessing")
        f1.pack(fill="x", pady=(0, 8))

        self.blur_var = tk.IntVar(value=5)
        self.blur_val = self._lbl(f1, "5x5", C["TEXT"], 10)
        self._slider_row(f1, "Blur kernel",
                         self.blur_var, 1, 31,
                         self._on_blur, self.blur_val)

        # ── Phase 2 ───────────────────────────────────────────
        f2 = self._card(parent, "Phase 2 — Super Resolution")
        f2.pack(fill="x", pady=(0, 8))

        self.scale_var = tk.IntVar(value=4)
        self.scale_val = self._lbl(f2, "÷4", C["TEXT"], 10)
        self._slider_row(f2, "Downscale",
                         self.scale_var, 2, 8,
                         self._on_phase2, self.scale_val)

        self._lbl(f2, "Method", C["MUTED"], 10).pack(anchor="w", pady=(6, 2))
        self.interp_var = tk.StringVar(value="Bicubic")
        cb = ttk.Combobox(f2, textvariable=self.interp_var,
                          values=["Nearest", "Bilinear", "Bicubic"],
                          state="readonly", width=14)
        cb.pack(anchor="w")
        # combobox is instant (no dragging cost) — keep as is
        cb.bind("<<ComboboxSelected>>", self._on_phase2)

        self.psnr_lbl = self._lbl(f2, "PSNR: —", C["GREEN"], 10, bold=True)
        self.psnr_lbl.pack(anchor="w", pady=(6, 0))

        # ── Phase 3 ───────────────────────────────────────────
        f3 = self._card(parent, "Phase 3 — Edge Detection")
        f3.pack(fill="x", pady=(0, 8))

        self.t1_var = tk.IntVar(value=30)
        self.t2_var = tk.IntVar(value=80)
        self.sw_var = tk.DoubleVar(value=1.0)
        self.t1_val = self._lbl(f3, "30",    C["TEXT"], 10)
        self.t2_val = self._lbl(f3, "80",    C["TEXT"], 10)
        self.sw_val = self._lbl(f3, "1.0px", C["TEXT"], 10)

        self._slider_row(f3, "Canny low ",
                         self.t1_var, 1, 200, self._on_phase3, self.t1_val)
        self._slider_row(f3, "Canny high",
                         self.t2_var, 1, 400, self._on_phase3, self.t2_val)
        self._slider_row(f3, "SVG stroke",
                         self.sw_var, 0.2, 5,  self._on_phase3, self.sw_val)

        # ── Tips ──────────────────────────────────────────────
        tips = self._card(parent, "Quick tips")
        tips.pack(fill="x")
        for t, d in [
            ("Dark image?",     "Lower both Canny values (try 10 / 50)"),
            ("Too many edges?", "Raise Canny low + high"),
            ("SVG too faint?",  "Increase SVG stroke to 1.5-3"),
            ("Blocky output?",  "Switch to Bicubic method"),
        ]:
            self._lbl(tips, f"• {t}", C["ACC"],  9, bold=True).pack(anchor="w")
            self._lbl(tips, f"  {d}", C["MUTED"], 9).pack(anchor="w", pady=(0, 3))

    def _build_previews(self, parent):
        C = self.colors
        parent.columnconfigure((0, 1, 2), weight=1)
        parent.rowconfigure((0, 1), weight=1)
        titles = [
            "Original",
            "Phase 1 — Blurred",
            "Phase 2 — Low-res",
            "Phase 2 — Upscaled",
            "Phase 3 — Canny edges",
            "Phase 3 — Contours",
        ]
        self.prev_labels = []
        for i, title in enumerate(titles):
            row, col = divmod(i, 3)
            f = tk.Frame(parent, bg=C["PANEL"], padx=6, pady=6)
            f.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            self._lbl(f, title, C["MUTED"], 9, bold=True).pack(anchor="w", pady=(0, 4))
            lbl = tk.Label(f, bg=C["PANEL"], text="Load an image",
                           fg=C["MUTED"], font=("Consolas", 9))
            lbl.pack()
            self.prev_labels.append(lbl)

    # ── widget helpers ────────────────────────────────────────
    def _lbl(self, parent, text, color, size, bold=False, **kw):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color,
                        font=("Consolas", size, "bold" if bold else "normal"), **kw)

    def _card(self, parent, title):
        C = self.colors
        f = tk.Frame(parent, bg=C["CARD"], padx=10, pady=8)
        self._lbl(f, title, C["ACC"], 10, bold=True).pack(anchor="w", pady=(0, 6))
        return f

    def _slider_row(self, parent, label, var, from_, to, cmd, val_lbl):
        """
        KEY CHANGE: no command= on the Scale widget.
        Uses <ButtonRelease-1> instead so the pipeline only runs
        after the user finishes dragging — keeps sliding smooth.
        The value label still updates live via a trace on the var.
        """
        C   = self.colors
        row = tk.Frame(parent, bg=C["CARD"])
        row.pack(fill="x", pady=3)
        self._lbl(row, label, C["MUTED"], 10).pack(side="left", padx=(0, 8))

        # Scale with NO command= argument
        s = ttk.Scale(row, from_=from_, to=to, variable=var,
                      orient="horizontal", length=140)
        # fires pipeline only on mouse release
        s.bind("<ButtonRelease-1>", cmd)
        s.pack(side="left")

        val_lbl.pack(side="left", padx=6)

        # live label update while dragging (cheap — just updates text, no CV2)
        def _update_label(*_):
            v = var.get()
            if isinstance(v, float):
                val_lbl.config(text=f"{v:.1f}")
            else:
                val_lbl.config(text=str(v))
        var.trace_add("write", _update_label)

    # ── callbacks ─────────────────────────────────────────────
    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif")])
        if not path:
            return
        self.image_path = path
        self.file_lbl.config(text=os.path.basename(path))
        self._run_phase1()

    def _on_blur(self, *_):
        if self.image_path:
            self._run_phase1()

    def _on_phase2(self, *_):
        if self.blurred is not None:
            self._run_phase2()

    def _on_phase3(self, *_):
        if self.upscaled is not None:
            self._run_phase3()

    # ── pipeline runners ──────────────────────────────────────
    def _run_phase1(self):
        ksize = int(self.blur_var.get())
        self.orig_bgr, self.blurred = preprocess(
            self.image_path, blur_ksize=ksize)
        set_img(self.prev_labels[0], cv2_to_tk(self.orig_bgr))
        set_img(self.prev_labels[1], cv2_to_tk(self.blurred))
        self._run_phase2()

    def _run_phase2(self):
        scale  = int(self.scale_var.get())
        method = self.interp_var.get()
        self.upscaled = super_resolve(
            self.blurred, scale=scale, method=method)

        h, w    = self.blurred.shape
        low_res = cv2.resize(self.blurred,
                             (max(1, w // scale), max(1, h // scale)),
                             interpolation=cv2.INTER_AREA)
        psnr = cv2.PSNR(self.blurred, self.upscaled)
        self.psnr_lbl.config(text=f"PSNR: {psnr:.1f} dB")
        self.scale_val.config(text=f"÷{scale}")

        set_img(self.prev_labels[2], cv2_to_tk(low_res))
        set_img(self.prev_labels[3], cv2_to_tk(self.upscaled))
        self._run_phase3()

    def _run_phase3(self):
        t1 = int(self.t1_var.get())
        t2 = int(self.t2_var.get())
        sw = float(self.sw_var.get())

        edges, _ = cv2.findContours(
            cv2.Canny(self.upscaled, t1, t2),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        edges_img   = cv2.Canny(self.upscaled, t1, t2)
        contours, _ = cv2.findContours(edges_img, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        canvas = np.zeros_like(self.upscaled)
        cv2.drawContours(canvas, contours, -1, 255, 1)

        self.contours = [c for c in contours if len(c) >= 5]
        edge_px = int(np.sum(edges_img > 0))
        density = edge_px / (self.upscaled.shape[0] * self.upscaled.shape[1]) * 100

        self.stats_lbl.config(
            text=f"Contours: {len(self.contours)}   Edge density: {density:.1f}%")

        set_img(self.prev_labels[4], cv2_to_tk(edges_img))
        set_img(self.prev_labels[5], cv2_to_tk(canvas))

    # ── save actions ──────────────────────────────────────────
    def save_svg(self):
        if self.contours is None:
            messagebox.showwarning("Nothing to save", "Load an image first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".svg", filetypes=[("SVG files", "*.svg")])
        if not path:
            return
        import svgwrite
        h, w = self.upscaled.shape
        sw   = float(self.sw_var.get())
        dwg  = svgwrite.Drawing(path, size=(w, h), profile="tiny")
        dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))
        for c in self.contours:
            pts = [(int(p[0][0]), int(p[0][1])) for p in c]
            dwg.add(dwg.polyline(points=pts, stroke="black",
                                 fill="none", stroke_width=sw))
        dwg.save()
        messagebox.showinfo("Saved", f"SVG saved:\n{path}")

    def save_all(self):
        if self.image_path is None:
            messagebox.showwarning("Nothing to save", "Load an image first.")
            return
        folder = filedialog.askdirectory(title="Choose output folder")
        if not folder:
            return
        detect_and_export(
            self.upscaled,
            base_out=os.path.join(folder, "phase3_edges"),
            svg_dir=os.path.join(folder, "svg_output"),
            canny_t1=int(self.t1_var.get()),
            canny_t2=int(self.t2_var.get()),
            stroke_width=float(self.sw_var.get())
        )
        messagebox.showinfo("Saved", f"All outputs saved to:\n{folder}")


def launch_gui():
    root = tk.Tk()
    app  = EdgeSRApp(root)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TScale",
                    background="#0f3460",
                    troughcolor="#16213e",
                    sliderlength=18)
    style.configure("TCombobox",
                    fieldbackground="#0f3460",
                    background="#0f3460",
                    foreground="#eaeaea")
    style.map("TCombobox",
              fieldbackground=[("readonly", "#0f3460")])

    root.mainloop()