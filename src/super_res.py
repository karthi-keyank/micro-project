import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

INTERP_MAP = {
    "Nearest":  cv2.INTER_NEAREST,
    "Bilinear": cv2.INTER_LINEAR,
    "Bicubic":  cv2.INTER_CUBIC,
}

def super_resolve(image, base_out="results/phase2_superres", scale=4, method="Bicubic"):
    os.makedirs(base_out, exist_ok=True)

    h, w    = image.shape
    low_res = cv2.resize(image, (max(1, w // scale), max(1, h // scale)),
                         interpolation=cv2.INTER_AREA)
    target  = (w, h)

    nearest  = cv2.resize(low_res, target, interpolation=cv2.INTER_NEAREST)
    bilinear = cv2.resize(low_res, target, interpolation=cv2.INTER_LINEAR)
    bicubic  = cv2.resize(low_res, target, interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(os.path.join(base_out, "low_res.png"),  low_res)
    cv2.imwrite(os.path.join(base_out, "nearest.png"),  nearest)
    cv2.imwrite(os.path.join(base_out, "bilinear.png"), bilinear)
    cv2.imwrite(os.path.join(base_out, "bicubic.png"),  bicubic)

    psnr_n = cv2.PSNR(image, nearest)
    psnr_b = cv2.PSNR(image, bilinear)
    psnr_c = cv2.PSNR(image, bicubic)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(image,    cmap="gray"); axes[0].set_title("Original");                      axes[0].axis("off")
    axes[1].imshow(nearest,  cmap="gray"); axes[1].set_title(f"Nearest\n{psnr_n:.1f} dB");    axes[1].axis("off")
    axes[2].imshow(bilinear, cmap="gray"); axes[2].set_title(f"Bilinear\n{psnr_b:.1f} dB");   axes[2].axis("off")
    axes[3].imshow(bicubic,  cmap="gray"); axes[3].set_title(f"Bicubic ⭐\n{psnr_c:.1f} dB"); axes[3].axis("off")
    plt.suptitle("Phase 2 — Super Resolution Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(base_out, "phase2_comparison.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Nearest", "Bilinear", "Bicubic"],
                  [psnr_n, psnr_b, psnr_c],
                  color=["#e07b5a", "#5a9fd4", "#4caf7d"], width=0.5, edgecolor="white")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR Comparison — Higher is Better")
    ax.set_ylim(0, max(psnr_n, psnr_b, psnr_c) + 8)
    for bar, val in zip(bars, [psnr_n, psnr_b, psnr_c]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f} dB", ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(base_out, "phase2_psnr_graph.png"), dpi=150)
    plt.close()

    print(f"Phase 2 done → PSNR  Nearest={psnr_n:.1f} | Bilinear={psnr_b:.1f} | Bicubic={psnr_c:.1f}")

    # return whichever method the user selected
    result_map = {"Nearest": nearest, "Bilinear": bilinear, "Bicubic": bicubic}
    return result_map.get(method, bicubic)