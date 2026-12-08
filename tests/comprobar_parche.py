import matplotlib
matplotlib.use("Agg")

import argparse
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def inspect_patch(patches_dir, raw_dir, gt_dir, img_idx=0, patch_idx=0, patch_size=224, out_path="check_patch.png"):
    # 1. Cargar parche preextraído actual (.npy)
    base = f"img{img_idx:03d}_p{patch_idx:04d}"
    img_npy_path = os.path.join(patches_dir, f"{base}_img.npy")
    mask_npy_path = os.path.join(patches_dir, f"{base}_mask.npy")

    patch_chw = np.load(img_npy_path).astype(np.float32)   # (4, P, P) en orden [R, G, B, NIR]
    mask_patch = np.load(mask_npy_path)                    # (P, P) en 0..23 y 255

    rgb_saved = np.clip(np.transpose(patch_chw[:3], (1, 2, 0)), 0.0, 1.0)

    # 2. Leer el .raw original respetando la cabecera (B, H, V) = (4, 7300, 6908)
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.raw")))
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.png")))

    # Reproducir el mismo shuffle(seed=42) que build_splits si estamos mirando train
    import random
    combined = list(zip(raw_files, gt_files))
    random.seed(42)
    random.shuffle(combined)
    raw_files, gt_files = zip(*combined)

    # En preextract_patches.py, train empieza después del 10% de validación
    num_val = int(len(raw_files) * 0.1)
    raw_path = raw_files[num_val + img_idx]
    gt_path = gt_files[num_val + img_idx]

    raw = np.fromfile(raw_path, dtype="<i4")
    B, H, V = int(raw[0]), int(raw[1]), int(raw[2])
    full_img_correct = raw[3:].reshape((V, H, B))  # (6908, 7300, 4)

    full_mask = np.array(Image.open(gt_path), dtype=np.int64)
    if full_mask.shape == (H, V):
        full_mask = full_mask.T

    # Coordenadas del parche patch_idx con dimensiones correctas (V=6908, H=7300)
    h_pad = H + ((patch_size - (H % patch_size)) % patch_size)
    n_cols = h_pad // patch_size
    row = patch_idx // n_cols
    col = patch_idx % n_cols
    y0, y1 = row * patch_size, (row + 1) * patch_size
    x0, x1 = col * patch_size, (col + 1) * patch_size

    crop_raw = full_img_correct[y0:y1, x0:x1, [2, 1, 0]].astype(np.float32)  # [R, G, B]
    p2, p98 = np.percentile(crop_raw, [2, 98])
    rgb_correct = np.clip((crop_raw - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
    mask_correct = full_mask[y0:y1, x0:x1]

    print(f"RAW file        : {os.path.basename(raw_path)}")
    print(f"Header (B, H, V): ({B}, {H}, {V}) -> reshape ({V}, {H}, {B})")
    print(f"Saved patch shape: {patch_chw.shape} | min={patch_chw.min():.3f}, max={patch_chw.max():.3f}")
    print(f"Saved mask unique: {np.unique(mask_patch).tolist()}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    axes[0, 0].imshow(rgb_saved)
    axes[0, 0].set_title(f"Parche guardado ({base}_img.npy)\n[reshape erróneo 7300x6908]")
    axes[0, 1].imshow(np.where(mask_patch == 255, 0, mask_patch + 1), cmap="tab20", vmin=0, vmax=24, interpolation="nearest")
    axes[0, 1].set_title(f"Máscara guardada ({base}_mask.npy)")

    axes[1, 0].imshow(rgb_correct)
    axes[1, 0].set_title(f"RAW leído con cabecera ({V}x{H})\n[fila={row}, col={col}]")
    axes[1, 1].imshow(mask_correct, cmap="tab20", vmin=0, vmax=24, interpolation="nearest")
    axes[1, 1].set_title("Máscara original alineada (6908x7300)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Guardado en: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patches_dir", required=True)
    parser.add_argument("--raw_dir", default="/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/train_16bit_raw")
    parser.add_argument("--gt_dir", default="/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/train_grayscale_masks")
    parser.add_argument("--img_idx", type=int, default=0)
    parser.add_argument("--patch_idx", type=int, default=50)
    parser.add_argument("--out", default="check_patch.png")
    args = parser.parse_args()

    inspect_patch(args.patches_dir, args.raw_dir, args.gt_dir, args.img_idx, args.patch_idx, out_path=args.out)