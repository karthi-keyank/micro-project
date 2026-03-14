import cv2
import matplotlib.pyplot as plt
import os

def preprocess(image_path, base_out="results/phase1_preprocess", blur_ksize=5):
    os.makedirs(base_out, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None, None

    if blur_ksize % 2 == 0:
        blur_ksize += 1   # kernel must be odd

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    cv2.imwrite(os.path.join(base_out, "grayscale.png"), gray)
    cv2.imwrite(os.path.join(base_out, "blurred.png"),   blurred)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title("Original");   axes[0].axis("off")
    axes[1].imshow(gray,    cmap="gray");                  axes[1].set_title("Grayscale");  axes[1].axis("off")
    axes[2].imshow(blurred, cmap="gray");                  axes[2].set_title("After Blur"); axes[2].axis("off")
    plt.suptitle("Phase 1 — Preprocessing", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(base_out, "phase1_comparison.png"), dpi=150)
    plt.close()

    print("Phase 1 done → results/phase1_preprocess/")
    return img, blurred   # now returns both original BGR and blurred