import os
import sys
import glob

from src.preprocess  import preprocess
from src.super_res   import super_resolve
from src.edge_detect import detect_and_export


def run_pipeline(image_path):
    print("\n" + "="*50)
    print(f"  EdgeSR Lab — Processing: {os.path.basename(image_path)}")
    print("="*50)

    print("\n[Phase 1] Preprocessing...")
    orig, blurred = preprocess(image_path)
    if blurred is None:
        print("Stopping — image could not be loaded.")
        return

    print("\n[Phase 2] Super Resolution...")
    enhanced = super_resolve(blurred)

    print("\n[Phase 3] Edge Detection + SVG Export...")
    detect_and_export(enhanced)

    print("\n" + "="*50)
    print("  All done! Check your results/ folder.")
    print("="*50 + "\n")


if __name__ == "__main__":
    # python main.py        → runs CLI pipeline
    # python main.py --gui  → launches GUI
    if "--gui" in sys.argv:
        from src.gui import launch_gui
        launch_gui()
    else:
        images = glob.glob("input_images/*.*")
        if not images:
            print("No images found in input_images/ folder.")
        else:
            for img_path in images:
                run_pipeline(img_path)
# ```

# ---

# ## Final file summary
# ```
# EdgeSR_Lab/
# ├── input_images/
# ├── results/
# ├── src/
# │   ├── preprocess.py   ← UPDATE  (add blur_ksize param, return orig+blurred)
# │   ├── super_res.py    ← UPDATE  (add method param, return selected result)
# │   ├── edge_detect.py  ← UPDATE  (add canny_t1, canny_t2, stroke_width params)
# │   └── gui.py          ← CREATE NEW
# └── main.py             ← UPDATE  (add --gui flag)