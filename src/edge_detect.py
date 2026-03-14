import cv2
import numpy as np
import matplotlib.pyplot as plt
import svgwrite
import os

def detect_and_export(image,
                      base_out="results/phase3_edges",
                      svg_dir="results/svg_output",
                      canny_t1=50,
                      canny_t2=150,
                      stroke_width=0.5):
    os.makedirs(base_out, exist_ok=True)
    os.makedirs(svg_dir,  exist_ok=True)

    h, w = image.shape

    edges      = cv2.Canny(image, canny_t1, canny_t2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contour_canvas = np.zeros_like(image)
    cv2.drawContours(contour_canvas, contours, -1, 255, 1)

    cv2.imwrite(os.path.join(base_out, "canny_edges.png"), edges)
    cv2.imwrite(os.path.join(base_out, "contours.png"),    contour_canvas)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(image,          cmap="gray"); axes[0].set_title("Super Resolved"); axes[0].axis("off")
    axes[1].imshow(edges,          cmap="gray"); axes[1].set_title("Canny Edges");    axes[1].axis("off")
    axes[2].imshow(contour_canvas, cmap="gray"); axes[2].set_title("Contours");       axes[2].axis("off")
    plt.suptitle("Phase 3 — Edge Detection", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(base_out, "phase3_comparison.png"), dpi=150)
    plt.close()

    kept   = [c for c in contours if len(c) >= 5]
    sizes  = [len(c) for c in kept]
    small  = sum(1 for s in sizes if s < 20)
    medium = sum(1 for s in sizes if 20 <= s < 100)
    large  = sum(1 for s in sizes if s >= 100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(["Small\n(<20 pts)", "Medium\n(20-100)", "Large\n(>100 pts)"],
                [small, medium, large],
                color=["#e07b5a", "#5a9fd4", "#4caf7d"], edgecolor="white")
    axes[0].set_title("Contour Size Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate([small, medium, large]):
        axes[0].text(i, v + 0.5, str(v), ha="center", fontsize=11)

    edge_pixels  = int(np.sum(edges > 0))
    total_pixels = h * w
    other_pixels = total_pixels - edge_pixels
    density      = (edge_pixels / total_pixels) * 100
    axes[1].bar(["Edge pixels", "Background"],
                [edge_pixels, other_pixels],
                color=["#e07b5a", "#cccccc"], edgecolor="white")
    axes[1].set_title("Edge Pixel Coverage")
    axes[1].set_ylabel("Pixel count")
    axes[1].text(0, edge_pixels + total_pixels * 0.01,
                 f"{density:.1f}%", ha="center", fontsize=11)

    plt.suptitle(f"Phase 3 — Edge Analysis  |  Total contours: {len(kept)}", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(base_out, "phase3_density_graph.png"), dpi=150)
    plt.close()

    svg_path = os.path.join(svg_dir, "output.svg")
    dwg = svgwrite.Drawing(svg_path, size=(w, h), profile="tiny")
    dwg.add(dwg.rect(insert=(0, 0), size=(w, h), fill="white"))
    for contour in kept:
        points = [(int(pt[0][0]), int(pt[0][1])) for pt in contour]
        dwg.add(dwg.polyline(points=points, stroke="black",
                             fill="none", stroke_width=stroke_width))
    dwg.save()

    print(f"Phase 3 done → {len(kept)} contours | edge density {density:.1f}%")
    print("Saved → results/phase3_edges/  +  results/svg_output/")