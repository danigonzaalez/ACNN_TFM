import glob
import os
import sys
import numpy as np
from PIL import Image

script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
project_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "tests" else script_dir
src_dir = os.path.join(project_root, "src") if os.path.isdir(os.path.join(project_root, "src")) else script_dir

if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from plot_results import _save_label_map_png

test_gt_dir = "/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/test_grayscale_masks"
test_masks = sorted(glob.glob(os.path.join(test_gt_dir, "*.png")))
raw_gt = np.array(Image.open(test_masks[0]))

print("Fichero:", os.path.basename(test_masks[0]), "| shape:", raw_gt.shape)
vals, cnts = np.unique(raw_gt, return_counts=True)
for v, c in zip(vals, cnts):
    print(f"  valor raw={int(v):3d}: {c} px")

# Convierte raw_gt (0 = unlabeled, 1..24 = clases) al formato interno 0..23 y 255 que espera _save_label_map_png
arr_0_23 = np.where(raw_gt == 0, 255, np.clip(raw_gt - 1, 0, 23))
_save_label_map_png(arr_0_23, "direct_raw_gt_img000.png", "Direct RAW GT — img000")