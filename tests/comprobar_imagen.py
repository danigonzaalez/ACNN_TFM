import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np


def _load_metadata(patches_dir, patch_size_arg, v_arg, h_arg):
    """Loads geometry metadata from metadata.json (in patches_dir or parent) with CLI overrides."""
    candidates = [
        os.path.join(patches_dir, "metadata.json"),
        os.path.join(os.path.dirname(os.path.abspath(patches_dir)), "metadata.json"),
    ]
    meta = {}
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r") as f:
                meta = json.load(f)
            break

    patch_size = patch_size_arg if patch_size_arg is not None else meta.get("patch_size", 224)
    v_orig = v_arg if v_arg is not None else meta.get("V", 7300)
    h_orig = h_arg if h_arg is not None else meta.get("H", 6908)
    return int(patch_size), int(v_orig), int(h_orig)


def _sorted_image_patches(patches_dir, img_idx):
    """Returns patch paths for a given image index sorted by patch counter (p0000, p0001, ...)."""
    pattern = os.path.join(patches_dir, f"img{img_idx:03d}_p*_img.npy")
    paths = glob.glob(pattern)

    def _patch_num(p):
        m = re.search(r"_p(\d+)_img\.npy$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    paths.sort(key=_patch_num)
    return paths


def reconstruct_image_from_patches(patches_dir, img_idx, patch_size=None, v_orig=None, h_orig=None):
    """Reconstructs a (C, V_orig, H_orig) array from pre-extracted CHW patches."""
    patch_size, v_orig, h_orig = _load_metadata(patches_dir, patch_size, v_orig, h_orig)
    patch_paths = _sorted_image_patches(patches_dir, img_idx)

    if not patch_paths:
        raise FileNotFoundError(
            f"No patches found matching img{img_idx:03d}_p*_img.npy in '{patches_dir}'."
        )

    pad_v = (patch_size - (v_orig % patch_size)) % patch_size
    pad_h = (patch_size - (h_orig % patch_size)) % patch_size
    v_pad = v_orig + pad_v
    h_pad = h_orig + pad_h

    n_rows = v_pad // patch_size
    n_cols = h_pad // patch_size
    expected_patches = n_rows * n_cols

    if len(patch_paths) != expected_patches:
        raise ValueError(
            f"Patch count mismatch for img{img_idx:03d}: found {len(patch_paths)}, "
            f"expected {expected_patches} ({n_rows} rows x {n_cols} cols of {patch_size}x{patch_size})."
        )

    first_patch = np.load(patch_paths[0])
    if first_patch.ndim != 3:
        raise ValueError(f"Expected 3D (C, P, P) patch, got shape {first_patch.shape}.")

    num_channels = first_patch.shape[0]
    mosaic_chw = np.zeros((num_channels, v_pad, h_pad), dtype=np.float32)

    idx = 0
    for row in range(n_rows):
        y0 = row * patch_size
        y1 = y0 + patch_size
        for col in range(n_cols):
            x0 = col * patch_size
            x1 = x0 + patch_size
            patch = np.load(patch_paths[idx]).astype(np.float32)
            mosaic_chw[:, y0:y1, x0:x1] = patch
            idx += 1

    # Crop back to original (V, H) before padding
    reconstructed_chw = mosaic_chw[:, :v_orig, :h_orig]
    return reconstructed_chw, {
        "num_patches": len(patch_paths),
        "patch_shape": first_patch.shape,
        "padded_shape": (num_channels, v_pad, h_pad),
        "cropped_shape": reconstructed_chw.shape,
    }


def save_rgb_preview(reconstructed_chw, out_path):
    """Saves an RGB visualization using bands [R, G, B] (indices 0, 1, 2)."""
    if reconstructed_chw.shape[0] < 3:
        raise ValueError(f"Expected at least 3 bands for RGB, got {reconstructed_chw.shape[0]}.")

    # Channels [0, 1, 2] correspond to [R, G, B] after preextract_patches reorder
    rgb = np.transpose(reconstructed_chw[:3, :, :], (1, 2, 0)).astype(np.float32)

    # Percentile contrast stretch for display (patches are already clipped to [0, 1])
    p_low, p_high = np.percentile(rgb, [2.0, 98.0])
    denom = max(float(p_high - p_low), 1e-6)
    rgb_vis = np.clip((rgb - p_low) / denom, 0.0, 1.0)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_vis)
    plt.title("Reconstructed Image (RGB = Bands 0, 1, 2)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct a full image from pre-extracted patches and display/save RGB."
    )
    parser.add_argument(
        "--patches_dir",
        type=str,
        required=True,
        help="Directory containing pre-extracted patch files (e.g., $STORE/patches_224/test)",
    )
    parser.add_argument(
        "--img_idx",
        type=int,
        default=0,
        help="Image index to reconstruct (e.g., 0 -> img000_p*_img.npy)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output PNG path (defaults to ./reconstructed_img<idx>_rgb.png)",
    )
    parser.add_argument("--patch_size", type=int, default=None, help="Override patch size")
    parser.add_argument("--v", type=int, default=None, help="Override original V (rows/height)")
    parser.add_argument("--h", type=int, default=None, help="Override original H (cols/width)")
    parser.add_argument("--no_show", action="store_true", help="Do not open interactive window")
    args = parser.parse_args()

    reconstructed_chw, info = reconstruct_image_from_patches(
        patches_dir=args.patches_dir,
        img_idx=args.img_idx,
        patch_size=args.patch_size,
        v_orig=args.v,
        h_orig=args.h,
    )

    print(f"Image index        : img{args.img_idx:03d}")
    print(f"Patches loaded     : {info['num_patches']}")
    print(f"Patch shape (C,P,P): {info['patch_shape']}")
    print(f"Padded shape       : {info['padded_shape']}")
    print(f"Cropped shape      : {info['cropped_shape']}")
    print(
        "Per-band min/max   : "
        + ", ".join(
            f"B{c}=[{reconstructed_chw[c].min():.4f}, {reconstructed_chw[c].max():.4f}]"
            for c in range(reconstructed_chw.shape[0])
        )
    )

    out_path = args.out or f"reconstructed_img{args.img_idx:03d}_rgb.png"
    save_rgb_preview(reconstructed_chw, out_path)
    print(f"Saved RGB preview  : {out_path}")

    if not args.no_show:
        rgb_display = np.clip(np.transpose(reconstructed_chw[:3, :, :], (1, 2, 0)), 0.0, 1.0)
        plt.figure(figsize=(8, 8))
        plt.imshow(rgb_display)
        plt.title(f"img{args.img_idx:03d} RGB")
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()