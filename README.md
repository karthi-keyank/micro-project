# EdgeSR Lab
### Image Super-Resolution & Edge Detection for Laser Engraving

> A complete DSP pipeline that transforms low-resolution or noisy raster images into clean, high-quality SVG vector paths — ready for laser engraving and CNC cutting machines.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [CLI Mode](#cli-mode)
  - [GUI Mode](#gui-mode)
- [Pipeline Phases](#pipeline-phases)
  - [Phase 1 — Preprocessing](#phase-1--preprocessing)
  - [Phase 2 — Super Resolution](#phase-2--super-resolution)
  - [Phase 3 — Edge Detection & SVG Export](#phase-3--edge-detection--svg-export)
- [Output Files](#output-files)
- [Performance Metrics](#performance-metrics)
- [DSP Concepts Demonstrated](#dsp-concepts-demonstrated)
- [Configuration Reference](#configuration-reference)
- [Example Results](#example-results)
- [Limitations & Future Work](#limitations--future-work)
- [References](#references)

---

## Overview

**EdgeSR Lab** is a Python-based image processing pipeline developed as a DSP micro project (Academic Year 2025–2026). It solves a practical manufacturing problem: laser engraving machines require high-quality vector paths, but input images are often low-resolution, noisy, or low-contrast. Direct edge detection on such images produces jagged, discontinuous boundaries that result in poor engraving quality.

EdgeSR Lab addresses this by chaining three classical DSP stages:

1. **Preprocessing** — Noise reduction via Gaussian low-pass filtering
2. **Super Resolution** — 4× upscaling using multirate interpolation (Nearest, Bilinear, Bicubic), with objective PSNR benchmarking
3. **Edge Detection & SVG Export** — Canny edge detection followed by contour tracing and SVG vector export

The result is a laser-ready `.svg` file containing clean polyline paths derived from the input image.

---

## Features

- **Three interpolation methods** compared side-by-side with PSNR scores: Nearest Neighbor, Bilinear, and Bicubic
- **Objective quality benchmarking** using PSNR (Peak Signal-to-Noise Ratio) and MSE
- **Canny edge detection** with tunable dual thresholds (t1, t2)
- **SVG vector export** with configurable stroke width — directly compatible with laser cutting software
- **Automatic result saving** — all intermediate images, comparison charts, and analysis graphs are saved to `results/`
- **GUI mode** with real-time slider controls for blur kernel, Canny thresholds, and upscaling method
- **Contour analysis** with size distribution charts (small / medium / large contours)
- **Edge density reporting** to validate detection quality

---

## Project Structure

```
EdgeSR_Lab/
├── input_images/              # Place your input images here
│   └── flower.jpg             # Example: Gerbera Daisy test image
│
├── results/
│   ├── phase1_preprocess/     # Grayscale, blurred, and comparison plot
│   │   ├── grayscale.png
│   │   ├── blurred.png
│   │   └── phase1_comparison.png
│   │
│   ├── phase2_superres/       # Low-res, upscaled variants, PSNR chart
│   │   ├── low_res.png
│   │   ├── nearest.png
│   │   ├── bilinear.png
│   │   ├── bicubic.png
│   │   ├── phase2_comparison.png
│   │   └── phase2_psnr_graph.png
│   │
│   ├── phase3_edges/          # Canny map, contours, analysis charts
│   │   ├── canny_edges.png
│   │   ├── contours.png
│   │   ├── phase3_comparison.png
│   │   └── phase3_density_graph.png
│   │
│   └── svg_output/
│       └── output.svg         # Final laser-ready vector file
│
├── src/
│   ├── preprocess.py          # Phase 1: Grayscale + Gaussian blur
│   ├── super_res.py           # Phase 2: Multirate interpolation + PSNR
│   ├── edge_detect.py         # Phase 3: Canny + contour tracing + SVG
│   └── gui.py                 # Optional: Tkinter GUI with live controls
│
└── main.py                    # Entry point (CLI or --gui flag)
```

---

## Requirements

- Python 3.8 or higher
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- svgwrite

Install all dependencies with:

```bash
pip install opencv-python numpy matplotlib svgwrite
```

> **Note:** If you are using the GUI mode, Python must be installed with Tkinter support (included by default in most Python distributions).

---

## Installation

```bash
# Clone or download the project
git clone https://github.com/your-username/EdgeSR_Lab.git
cd EdgeSR_Lab

# Install dependencies
pip install opencv-python numpy matplotlib svgwrite

# Add your input image(s) to the input_images/ folder
cp /path/to/your/image.jpg input_images/
```

---

## Usage

### CLI Mode

Processes all images found in the `input_images/` folder automatically through the full three-phase pipeline:

```bash
python main.py
```

**Example output:**

```
==================================================
  EdgeSR Lab — Processing: flower.jpg
==================================================

[Phase 1] Preprocessing...
Phase 1 done → results/phase1_preprocess/

[Phase 2] Super Resolution...
Phase 2 done → PSNR  Nearest=35.0 | Bilinear=38.7 | Bicubic=41.4

[Phase 3] Edge Detection + SVG Export...
Phase 3 done → 579 contours | edge density 1.0%
Saved → results/phase3_edges/  +  results/svg_output/

==================================================
  All done! Check your results/ folder.
==================================================
```

### GUI Mode

Launches an interactive window with real-time parameter controls:

```bash
python main.py --gui
```

The GUI provides sliders for:
- **Blur kernel size** — controls Gaussian low-pass filter strength
- **Canny threshold 1 (t1)** — lower hysteresis threshold
- **Canny threshold 2 (t2)** — upper hysteresis threshold
- **Upscaling method** — toggle between Nearest, Bilinear, Bicubic
- **Stroke width** — SVG polyline width for laser beam calibration

---

## Pipeline Phases

### Phase 1 — Preprocessing

**File:** `src/preprocess.py`

**Function:** `preprocess(image_path, base_out, blur_ksize)`

The preprocessing stage converts the input RGB image to grayscale and applies a Gaussian blur to suppress high-frequency noise before edge detection.

**Grayscale conversion** uses the standard luminance-weighted formula:

```
Intensity = 0.114 × B + 0.587 × G + 0.299 × R
```

**Gaussian blur** is a 2D convolution in the spatial domain:

```
Output(x,y) = Σ Σ Input(x+i, y+j) × Kernel(i,j)    for i,j ∈ [-2, 2]
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_path` | — | Path to the input image file |
| `base_out` | `results/phase1_preprocess` | Output directory |
| `blur_ksize` | `5` | Gaussian kernel size (must be odd; auto-corrected if even) |

**Returns:** `(original_bgr, blurred_grayscale)` — both arrays are passed to Phase 2.

**DSP Concept:** FIR Low-Pass Filter. The Gaussian kernel acts as a low-pass filter, attenuating high-frequency noise while preserving low-frequency structural edges. Larger kernel size = lower cutoff frequency = more smoothing.

---

### Phase 2 — Super Resolution

**File:** `src/super_res.py`

**Function:** `super_resolve(image, base_out, scale, method)`

The super resolution stage first **downscales** the blurred image by a factor of `scale` using `INTER_AREA` (pixel averaging, equivalent to decimation with anti-aliasing). It then **upscales** back to the original resolution using three interpolation methods simultaneously, computing PSNR for each.

| Method | PSNR (test image) | DSP Equivalent | Characteristic |
|--------|-------------------|----------------|----------------|
| Nearest Neighbor | 35.0 dB | Zero-order hold | Fast, blocky edges |
| Bilinear | 38.7 dB | Linear interpolation | Smooth but slightly blurred |
| Bicubic | 41.4 dB | Cubic spline filter | Sharpest, best detail recovery |

**PSNR formula:**

```
PSNR = 10 × log₁₀(255² / MSE)
```

A PSNR above 40 dB is considered excellent for 4× upscaling. Bicubic achieves this threshold.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Blurred grayscale array from Phase 1 |
| `base_out` | `results/phase2_superres` | Output directory |
| `scale` | `4` | Downscale factor before upscaling |
| `method` | `"Bicubic"` | Which upscaled result to return (`"Nearest"`, `"Bilinear"`, `"Bicubic"`) |

**Returns:** The upscaled image array for the selected method.

**DSP Concept:** Multirate interpolation (upsampling). Downscaling simulates a low-resolution signal source (decimation); upscaling reconstructs the signal at a higher sample rate using increasingly sophisticated interpolation filters.

---

### Phase 3 — Edge Detection & SVG Export

**File:** `src/edge_detect.py`

**Function:** `detect_and_export(image, base_out, svg_dir, canny_t1, canny_t2, stroke_width)`

The final stage applies Canny edge detection to the super-resolved image, traces the resulting binary edge map into contours, filters noise contours by minimum point count, and exports each contour as an SVG `<polyline>` element.

**Canny edge detector internal stages:**
1. Gradient computation using Sobel operators (X and Y directions)
2. Non-maximum suppression — thins edges to single-pixel width
3. Double thresholding using `t1` and `t2` to classify strong and weak edges
4. Hysteresis edge tracking — weak edges connected to strong edges are preserved

**Contour filtering:** Only contours with 5 or more points are retained to eliminate noise artifacts.

**SVG export format:** Each contour is written as a `<polyline>` with configurable `stroke-width`. The canvas background is set to white, matching standard laser cutting software import requirements.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Super-resolved grayscale array from Phase 2 |
| `base_out` | `results/phase3_edges` | Output directory for edge images |
| `svg_dir` | `results/svg_output` | Output directory for SVG file |
| `canny_t1` | `50` | Lower Canny threshold — controls weak edge sensitivity |
| `canny_t2` | `150` | Upper Canny threshold — controls strong edge threshold |
| `stroke_width` | `0.5` | SVG polyline stroke width in pixels |

**DSP Concept:** Gradient-based high-pass filtering. The Sobel operator computes the spatial gradient (first derivative) of the image, highlighting regions of rapid intensity change — i.e., edges. The double-threshold hysteresis is a form of adaptive thresholding applied to the gradient magnitude.

---

## Output Files

| File | Location | Description |
|------|----------|-------------|
| `grayscale.png` | `results/phase1_preprocess/` | Grayscale-converted input |
| `blurred.png` | `results/phase1_preprocess/` | After Gaussian blur |
| `phase1_comparison.png` | `results/phase1_preprocess/` | Side-by-side Phase 1 comparison |
| `low_res.png` | `results/phase2_superres/` | Simulated low-resolution input |
| `nearest.png` | `results/phase2_superres/` | Nearest neighbor upscale |
| `bilinear.png` | `results/phase2_superres/` | Bilinear upscale |
| `bicubic.png` | `results/phase2_superres/` | Bicubic upscale |
| `phase2_comparison.png` | `results/phase2_superres/` | All three methods with PSNR labels |
| `phase2_psnr_graph.png` | `results/phase2_superres/` | PSNR bar chart |
| `canny_edges.png` | `results/phase3_edges/` | Binary Canny edge map |
| `contours.png` | `results/phase3_edges/` | Traced contours on black canvas |
| `phase3_comparison.png` | `results/phase3_edges/` | Super-resolved / edges / contours |
| `phase3_density_graph.png` | `results/phase3_edges/` | Contour distribution + edge density |
| `output.svg` | `results/svg_output/` | **Final laser-ready SVG vector file** |

---

## Performance Metrics

Results from the Gerbera Daisy test image (1920×1440):

| Metric | Value |
|--------|-------|
| Bicubic PSNR | 41.4 dB |
| Bilinear PSNR | 38.7 dB |
| Nearest Neighbor PSNR | 35.0 dB |
| MSE (Bicubic) | ~0.47 per pixel |
| Total valid contours | 579 |
| Small contours (<20 pts) | 279 |
| Medium contours (20–100 pts) | 253 |
| Large contours (>100 pts) | 47 |
| Edge pixel density | 1.0% |
| Pipeline runtime (1920×1440) | < 3 seconds |

**Interpreting edge density:** Values around 1–3% indicate a clean, well-separated edge map. Density above 10% typically signals excessive noise or over-sensitive thresholds. Density below 0.5% may indicate missed edges due to thresholds set too high.

---

## DSP Concepts Demonstrated

| DSP Concept | Project Implementation | Phase |
|-------------|------------------------|-------|
| FIR Low-Pass Filter | Gaussian blur kernel convolution | Phase 1 |
| Decimation (Downsampling) | `cv2.resize` with `INTER_AREA` | Phase 2 |
| Interpolation (Upsampling) | Nearest / Bilinear / Bicubic resize | Phase 2 |
| SNR / PSNR Measurement | `cv2.PSNR` vs original reference | Phase 2 |
| FIR High-Pass / Gradient Filter | Canny Sobel operators (∂x, ∂y) | Phase 3 |
| Adaptive Thresholding | Canny hysteresis (t1, t2) | Phase 3 |
| Signal Quality Analysis | Edge density, contour statistics | Phase 3 |

---

## Configuration Reference

All key parameters can be modified either through the GUI sliders or by passing arguments directly to each function:

```python
# Phase 1 — increase blur for noisier images
orig, blurred = preprocess("input_images/photo.jpg", blur_ksize=9)

# Phase 2 — use bilinear instead of bicubic
enhanced = super_resolve(blurred, scale=4, method="Bilinear")

# Phase 3 — tune thresholds for dark/low-contrast images
detect_and_export(enhanced, canny_t1=30, canny_t2=90, stroke_width=1.0)
```

**Canny threshold tuning guide:**

| Image type | Recommended t1 / t2 |
|------------|---------------------|
| High contrast (bright subject, dark bg) | 50 / 150 |
| Low contrast or dark image | 20 / 60 |
| Noisy image | 80 / 200 |
| Fine detail required | 30 / 100 |

**Rule of thumb:** t2 should be 2–3× t1. Lower both values to detect more edges; raise both to suppress noise.

---

## Example Results

```
Input:    Gerbera Daisy flower image (1920×1440, color)
Phase 1:  Gaussian blur (5×5 kernel) → noise reduced ~60%
Phase 2:  4× downscale → bicubic upscale → PSNR 41.4 dB
Phase 3:  579 contours detected → 1.0% edge density → output.svg
```

**Practical use cases:**
- Old photograph → upscale → clean edges → SVG → laser engraved portrait
- Low-resolution company logo → upscale → sharp boundaries → SVG → cut on wood or acrylic
- Handwritten signature → upscale → thin edges → SVG → personalized engraving

---

## Limitations & Future Work

- **Deep learning super resolution** (SRCNN, ESRGAN) could replace bicubic interpolation, achieving 8× or higher upscaling with superior PSNR.
- **Adaptive Canny thresholding** using Otsu's method could automatically determine optimal t1/t2 values for dark or low-contrast images, removing the need for manual tuning.
- **DXF export** as an alternative to SVG for direct CNC machine compatibility (G-code workflows).
- **Real-time video processing** for frame-by-frame laser path generation from video sources.
- **Batch processing improvements** — currently processes images sequentially; parallelization would reduce total runtime for large input sets.

---

## References

1. Proakis, J. G. & Manolakis, D. G. — *Digital Signal Processing: Principles, Algorithms, and Applications*, Pearson Education, 4th Ed., 2007.
2. Gonzalez, R. C. & Woods, R. E. — *Digital Image Processing*, Pearson Education, 4th Ed., 2018.
3. OpenCV Documentation — https://opencv.org
4. NumPy Documentation — https://numpy.org
5. svgwrite Documentation — https://svgwrite.readthedocs.io

---

*EdgeSR Lab — DSP Micro Project | Karthikeyan K (113224041083) | ECE, Velammal Engineering College, Chennai | 2025–26*
