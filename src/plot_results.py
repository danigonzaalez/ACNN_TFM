import os
import matplotlib
if os.environ.get("MPLBACKEND") is None and os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")

import argparse
import glob
import json
import os
import re
from datetime import datetime
import textwrap

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch
from tqdm import tqdm

# Original FiveBillionPixels class names (0: unlabeled, 1..24: semantic classes)
# Percentages from Five-Billion-Pixels paper (Table 1)
RAW_CLASS_NAMES = {
    0: "0: unlabeled",
    1: "1: industrial area (3.57%)",
    2: "2: paddy field (2.40%)",
    3: "3: irrigated field (37.26%)",
    4: "4: dry cropland (6.65%)",
    5: "5: garden land (0.91%)",
    6: "6: arbor forest (8.05%)",
    7: "7: shrub forest (3.80%)",
    8: "8: park (0.05%)",
    9: "9: natural meadow (1.65%)",
    10: "10: artificial meadow (0.36%)",
    11: "11: river (5.08%)",
    12: "12: urban residential (5.60%)",
    13: "13: lake (9.87%)",
    14: "14: pond (1.03%)",
    15: "15: fish pond (1.12%)",
    16: "16: snow (0.03%)",
    17: "17: bareland (4.16%)",
    18: "18: rural residential (4.39%)",
    19: "19: stadium (0.02%)",
    20: "20: square (0.02%)",
    21: "21: road (3.57%)",
    22: "22: overpass (0.23%)",
    23: "23: railway station (0.08%)",
    24: "24: airport (0.09%)",
}

# Model outputs indices 0..23 corresponding to raw classes 1..24
MODEL_CLASS_LABELS = [RAW_CLASS_NAMES[i] for i in range(1, 25)]


def _model_idx_to_display_id(idx):
    """Maps model output index (0..23) to raw class ID (1..24); keeps 255 as ignore."""
    val = int(idx)
    if val == 255:
        return 255
    if 0 <= val <= 23:
        return val + 1
    return val


def _get_out_path(filename, suffix, config=None):
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    if config and config.get("OUTPUTDIR"):
        out_dir = config["OUTPUTDIR"]
    elif os.path.isdir("results"):
        out_dir = "results"
    else:
        out_dir = "."
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{suffix}_{timestamp}.png")


def _get_25_class_cmap():
    """Returns a 25-color colormap with distinct colors for IDs 0..24 (0 = black for unlabeled)."""
    c20 = plt.colormaps["tab20"].colors
    c20b = plt.colormaps["tab20b"].colors
    # Take 24 distinct colors from tab20 and tab20b
    palette_1_24 = list(c20) + list(c20b[:4])
    colors_0_24 = [(0.0, 0.0, 0.0, 1.0)] + palette_1_24  # index 0 = black (unlabeled)
    return ListedColormap(colors_0_24, name="fbp25")


def plot_results(filename, config=None):
    """Plot segmentation metrics (OA, AA, mIoU, fwIoU), per-class accuracy, and per-class IoU."""
    with open(filename, "r") as f:
        results = json.load(f)

    models = list(results.keys())
    if not models:
        print("No models found in results JSON.")
        return

    colors = plt.cm.tab10(range(max(len(models), 1)))
    num_classes = max(len(results[m].get("class_aa", [])) for m in models)

    if num_classes == 24:
        class_labels = MODEL_CLASS_LABELS
    elif num_classes == 25:
        class_labels = [RAW_CLASS_NAMES[i] for i in range(25)]
    else:
        class_labels = [f"Class {i}" for i in range(num_classes)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    for i, model in enumerate(models):
        oa = results[model].get("OA", 0.0)
        oa_dev = results[model].get("OA_dev", 0.0)
        bars = axes[0, 0].bar(model, oa, yerr=oa_dev, color=colors[i], capsize=5)
        axes[0, 0].bar_label(bars, labels=[f"{oa:.2f}%"], padding=3)
    axes[0, 0].set_title("Overall Accuracy (OA)", fontsize=13)
    axes[0, 0].set_ylabel("Accuracy (%)")

    for i, model in enumerate(models):
        aa = results[model].get("AA", 0.0)
        aa_dev = results[model].get("AA_dev", 0.0)
        bars = axes[0, 1].bar(model, aa, yerr=aa_dev, color=colors[i], capsize=5)
        axes[0, 1].bar_label(bars, labels=[f"{aa:.2f}%"], padding=3)
    axes[0, 1].set_title("Average Accuracy (AA)", fontsize=13)
    axes[0, 1].set_ylabel("Accuracy (%)")

    for i, model in enumerate(models):
        seg = results[model].get("Seg_results", {})
        miou = seg.get("mIoU", {}).get("mean", 0.0)
        miou_dev = seg.get("mIoU", {}).get("std_dev", 0.0)
        bars = axes[1, 0].bar(model, miou, yerr=miou_dev, color=colors[i], capsize=5)
        axes[1, 0].bar_label(bars, labels=[f"{miou:.2f}%"], padding=3)
    axes[1, 0].set_title("Mean IoU (mIoU)", fontsize=13)
    axes[1, 0].set_ylabel("IoU (%)")

    for i, model in enumerate(models):
        seg = results[model].get("Seg_results", {})
        fwiou = seg.get("fwIoU", {}).get("mean", 0.0)
        fwiou_dev = seg.get("fwIoU", {}).get("std_dev", 0.0)
        bars = axes[1, 1].bar(model, fwiou, yerr=fwiou_dev, color=colors[i], capsize=5)
        axes[1, 1].bar_label(bars, labels=[f"{fwiou:.2f}%"], padding=3)
    axes[1, 1].set_title("Frequency Weighted IoU (fwIoU)", fontsize=13)
    axes[1, 1].set_ylabel("fwIoU (%)")

    if config is not None:
        config_text = textwrap.fill(json.dumps(config), width=180)
        fig.text(
            0.5,
            0.005,
            config_text,
            ha="center",
            va="bottom",
            fontsize=6,
            parse_math=False,
            bbox=dict(facecolor="white", alpha=0.6),
        )

    metrics_path = _get_out_path(filename, "seg_metrics", config)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(metrics_path, dpi=200)
    plt.close(fig)
    print(f"Saved metrics plot to: {metrics_path}")

    # Per-Class Accuracy bar chart
    if num_classes > 0:
        fig_cls, ax_cls = plt.subplots(figsize=(18, 7))
        x = np.arange(num_classes)
        width = 0.8 / max(len(models), 1)

        for i, model in enumerate(models):
            class_aa = results[model].get("class_aa", [0.0] * num_classes)
            class_dev = results[model].get("class_aa_dev", [0.0] * num_classes)
            offset = (i - (len(models) - 1) / 2) * width
            ax_cls.bar(
                x + offset,
                class_aa[:num_classes],
                width=width,
                yerr=class_dev[:num_classes],
                label=model,
                color=colors[i],
                capsize=2,
            )

        ax_cls.set_title("Per-Class Accuracy (FiveBillionPixels)", fontsize=14)
        ax_cls.set_ylabel("Class Accuracy (%)")
        ax_cls.set_xticks(x)
        ax_cls.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=9)
        ax_cls.legend()
        plt.tight_layout()

        cls_path = _get_out_path(filename, "per_class_aa", config)
        plt.savefig(cls_path, dpi=200)
        plt.close(fig_cls)
        print(f"Saved per-class AA plot to: {cls_path}")

    # Per-Class IoU bar chart
    num_iou_classes = max((len(results[m].get("class_iou", [])) for m in models), default=0)
    if num_iou_classes > 0:
        if num_iou_classes == 24:
            iou_class_labels = MODEL_CLASS_LABELS
        elif num_iou_classes == 25:
            iou_class_labels = [RAW_CLASS_NAMES[i] for i in range(25)]
        else:
            iou_class_labels = [f"Class {i}" for i in range(num_iou_classes)]

        fig_iou, ax_iou = plt.subplots(figsize=(18, 7))
        x = np.arange(num_iou_classes)
        width = 0.8 / max(len(models), 1)

        for i, model in enumerate(models):
            class_iou = results[model].get("class_iou", [0.0] * num_iou_classes)
            class_iou_dev = results[model].get("class_iou_dev", [0.0] * num_iou_classes)
            offset = (i - (len(models) - 1) / 2) * width
            ax_iou.bar(
                x + offset,
                class_iou[:num_iou_classes],
                width=width,
                yerr=class_iou_dev[:num_iou_classes],
                label=model,
                color=colors[i],
                capsize=2,
            )

        ax_iou.set_title("Per-Class IoU (FiveBillionPixels)", fontsize=14)
        ax_iou.set_ylabel("Class IoU (%)")
        ax_iou.set_xticks(x)
        ax_iou.set_xticklabels(iou_class_labels, rotation=45, ha="right", fontsize=9)
        ax_iou.legend()
        plt.tight_layout()

        iou_path = _get_out_path(filename, "per_class_iou", config)
        plt.savefig(iou_path, dpi=200)
        plt.close(fig_iou)
        print(f"Saved per-class IoU plot to: {iou_path}")

    print("\nSummary of segmentation results:")
    print(f"{'Model':25}\t{'OA (%)':8}\t{'AA (%)':8}\t{'mIoU (%)':8}\t{'fwIoU (%)':9}")
    for model, res in results.items():
        seg = res.get("Seg_results", {})
        oa = res.get("OA", 0.0)
        aa = res.get("AA", 0.0)
        miou = seg.get("mIoU", {}).get("mean", 0.0)
        fwiou = seg.get("fwIoU", {}).get("mean", 0.0)
        print(f"{model:25}\t{oa:<8.2f}\t{aa:<8.2f}\t{miou:<8.2f}\t{fwiou:<9.2f}")

    print("\nPer-class accuracies:")
    for model, res in results.items():
        print(f"\n--- {model} ---")
        class_aa = res.get("class_aa", [])
        for idx, label in enumerate(class_labels):
            val = class_aa[idx] if idx < len(class_aa) else 0.0
            print(f"  {label:32}: {val:6.2f}%")

    if num_iou_classes > 0:
        print("\nPer-class IoU:")
        for model, res in results.items():
            print(f"\n--- {model} ---")
            class_iou = res.get("class_iou", [])
            for idx, label in enumerate(iou_class_labels):
                val = class_iou[idx] if idx < len(class_iou) else 0.0
                print(f"  {label:32}: {val:6.2f}%")


def _to_raw_class_vis(arr):
    """Converts remapped mask/prediction (0..23 -> 1..24, 255 -> 0) for plotting."""
    arr_int = arr.astype(np.int32)
    vis = np.zeros_like(arr_int, dtype=np.int32)
    valid = (arr_int >= 0) & (arr_int <= 23)
    vis[valid] = arr_int[valid] + 1
    # 255 (ignore/unlabeled) stays 0 ("0: unlabeled")
    return vis


def _save_label_map_png(label_arr_0_23_or_255, out_path, title):
    """Saves a full-resolution or high-DPI semantic label map (mapped to 0..24)."""
    vis = _to_raw_class_vis(label_arr_0_23_or_255)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ticks = np.arange(25)
    boundaries = np.arange(-0.5, 25.5, 1.0)
    cmap_cls = _get_25_class_cmap()
    norm = BoundaryNorm(boundaries, ncolors=25)

    fig, ax = plt.subplots(figsize=(11, 11))
    im = ax.imshow(vis, cmap=cmap_cls, norm=norm, interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax, ticks=ticks, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Raw Class ID (0: unlabeled, 1..24: classes)")
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved map to: {out_path}")


def _save_rgb_map_png(rgb_chw, out_path, title):
    """Saves an RGB preview from (C, V, H) array using channels [0, 1, 2] = [R, G, B]."""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rgb = np.transpose(rgb_chw[:3, :, :], (1, 2, 0)).astype(np.float32)
    rgb_vis = np.clip(rgb, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb_vis)
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved RGB preview to: {out_path}")


def _load_geometry_metadata(patches_dir, patch_size_arg=None, v_arg=None, h_arg=None):
    """Loads (patch_size, V, H) from metadata.json (in patches_dir or parent) with CLI overrides."""
    candidates = [
        os.path.join(patches_dir, "metadata.json"),
        os.path.join(os.path.dirname(os.path.abspath(patches_dir)), "metadata.json"),
    ]
    meta = {}
    for p in candidates:
        if os.path.isfile(p):
            with open(p, "r") as f:
                meta = json.load(f)
            break

    patch_size = patch_size_arg if patch_size_arg is not None else meta.get("patch_size", 224)
    v_orig = v_arg if v_arg is not None else meta.get("V", 6908)
    h_orig = h_arg if h_arg is not None else meta.get("H", 7300)
    return int(patch_size), int(v_orig), int(h_orig)


def _sorted_patches_for_image(patches_dir, img_idx, suffix="_img.npy"):
    """Returns patch paths for img_idx sorted by numeric patch counter pXXXX."""
    pattern = os.path.join(patches_dir, f"img{img_idx:03d}_p*{suffix}")
    paths = glob.glob(pattern)

    def _patch_num(p):
        m = re.search(rf"_p(\d+){re.escape(suffix)}$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    paths.sort(key=_patch_num)
    return paths


def _build_model(model_name, checkpoint_path, device, num_classes=24, in_channels=4):
    """Instantiates supported segmentation architecture and loads checkpoint weights."""
    name = model_name.lower()
    if name in ("mobilenetv4", "mnv4", "fpn_mobilenetv4", "mobilenetv4_kd"):
        import segmentation_models_pytorch as smp

        model = smp.FPN(
            encoder_name="tu-mobilenetv4_conv_medium",
            encoder_weights=None,
            in_channels=in_channels,
            classes=num_classes,
        )
    elif name in ("prithvi", "prithvi_eo_v2_300"):
        from prepared_models.prithvi import PrithviUperNet

        model = PrithviUperNet(
            backbone_name="timm_prithvi_eo_v2_300",
            bands=["RED", "GREEN", "BLUE", "NIR_NARROW"],
            pretrained=False,
            neck_indices=[5, 11, 17, 23],
            decoder_channels=256,
            num_classes=num_classes,
            head_dropout=0.1,
        )
    else:
        raise ValueError(f"Unsupported model '{model_name}'. Use 'mobilenetv4' or 'prithvi'.")

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def infer_and_stitch_test_image(
    patches_dir,
    test_img_idx,
    checkpoint_path,
    model_name="mobilenetv4",
    batch_size=64,
    patch_size=None,
    v_orig=None,
    h_orig=None,
    full_pred_out=None,
    full_gt_out=None,
    full_rgb_out=None,
):
    """Runs patch-wise inference on one test image, stitches patches, crops padding, and saves plots."""
    patch_size, v_orig, h_orig = _load_geometry_metadata(patches_dir, patch_size, v_orig, h_orig)
    img_patch_paths = _sorted_patches_for_image(patches_dir, test_img_idx, suffix="_img.npy")
    if not img_patch_paths:
        raise FileNotFoundError(
            f"No image patches matching img{test_img_idx:03d}_p*_img.npy in '{patches_dir}'."
        )

    pad_v = (patch_size - (v_orig % patch_size)) % patch_size
    pad_h = (patch_size - (h_orig % patch_size)) % patch_size
    v_pad = v_orig + pad_v
    h_pad = h_orig + pad_h

    n_rows = v_pad // patch_size
    n_cols = h_pad // patch_size
    expected_patches = n_rows * n_cols

    if len(img_patch_paths) != expected_patches:
        raise ValueError(
            f"Patch count mismatch for img{test_img_idx:03d}: found {len(img_patch_paths)}, "
            f"expected {expected_patches} ({n_rows}x{n_cols} of {patch_size}x{patch_size})."
        )

    first_patch = np.load(img_patch_paths[0])
    in_channels = int(first_patch.shape[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=24,
        in_channels=in_channels,
    )

    pred_mosaic_pad = np.zeros((v_pad, h_pad), dtype=np.uint8)
    rgb_mosaic_pad = np.zeros((in_channels, v_pad, h_pad), dtype=np.float32) if full_rgb_out else None

    patch_idx = 0
    with torch.no_grad():
        for start in tqdm(
            range(0, expected_patches, batch_size),
            desc=f"Inferring img{test_img_idx:03d} ({model_name})",
        ):
            batch_paths = img_patch_paths[start : start + batch_size]
            batch_np = np.stack([np.load(p).astype(np.float32) for p in batch_paths], axis=0)
            batch_tensor = torch.from_numpy(batch_np).to(device, non_blocking=True)

            logits = model(batch_tensor)
            preds_np = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for b_i in range(preds_np.shape[0]):
                p_global = start + b_i
                row = p_global // n_cols
                col = p_global % n_cols
                y0, y1 = row * patch_size, (row + 1) * patch_size
                x0, x1 = col * patch_size, (col + 1) * patch_size

                pred_mosaic_pad[y0:y1, x0:x1] = preds_np[b_i]
                if rgb_mosaic_pad is not None:
                    rgb_mosaic_pad[:, y0:y1, x0:x1] = batch_np[b_i]
                patch_idx += 1

    # Remove padding to recover exact (V, H) dimensions
    full_pred = pred_mosaic_pad[:v_orig, :h_orig]
    print(f"Reconstructed full prediction for img{test_img_idx:03d}: shape={full_pred.shape} (padding removed)")

    if full_pred_out:
        _save_label_map_png(
            full_pred,
            full_pred_out,
            title=f"{model_name} Prediction — img{test_img_idx:03d} ({v_orig}x{h_orig})",
        )

    if rgb_mosaic_pad is not None and full_rgb_out:
        _save_rgb_map_png(
            rgb_mosaic_pad[:, :v_orig, :h_orig],
            full_rgb_out,
            title=f"Input RGB — img{test_img_idx:03d} ({v_orig}x{h_orig})",
        )

    # Reconstruct & save Ground Truth independently if requested or for comparison
    mask_patch_paths = _sorted_patches_for_image(patches_dir, test_img_idx, suffix="_mask.npy")
    if len(mask_patch_paths) == expected_patches:
        gt_mosaic_pad = np.full((v_pad, h_pad), 255, dtype=np.uint8)
        for p_global, m_path in enumerate(mask_patch_paths):
            row = p_global // n_cols
            col = p_global % n_cols
            y0, y1 = row * patch_size, (row + 1) * patch_size
            x0, x1 = col * patch_size, (col + 1) * patch_size
            gt_mosaic_pad[y0:y1, x0:x1] = np.load(m_path)

        full_gt = gt_mosaic_pad[:v_orig, :h_orig]

        if full_gt_out:
            _save_label_map_png(
                full_gt,
                full_gt_out,
                title=f"Ground Truth — img{test_img_idx:03d} ({v_orig}x{h_orig})",
            )

        valid = (full_gt != 255) & (full_gt >= 0) & (full_gt < 24)
        if np.any(valid):
            oa = 100.0 * np.mean(full_pred[valid] == full_gt[valid])
            print(f"Single-image img{test_img_idx:03d} valid Pixel Accuracy (OA): {oa:.2f}%")
    elif full_gt_out:
        print(
            f"Warning: expected {expected_patches} mask patches for img{test_img_idx:03d}, "
            f"found {len(mask_patch_paths)}; skipping GT plot."
        )

    return full_pred


def plot_prediction_comparison(pred_path, gt_path=None, rgb_path=None, out_path="test_prediction_vis.png"):
    """Visualize predicted class mask (0..23 -> 1..24) alongside GT (with 255 -> 0) and RGB."""
    pred = np.squeeze(np.load(pred_path) if pred_path.endswith(".npy") else np.array(plt.imread(pred_path)))
    pred_vis = _to_raw_class_vis(pred)

    panels = [("Prediction (1..24, 0=other)", pred_vis)]

    if gt_path is not None:
        gt = np.squeeze(np.load(gt_path) if gt_path.endswith(".npy") else np.array(plt.imread(gt_path)))
        gt_vis = _to_raw_class_vis(gt)
        panels.insert(0, ("Ground Truth (1..24, 0=255/ignore)", gt_vis))

    if rgb_path is not None:
        img = np.load(rgb_path) if rgb_path.endswith(".npy") else np.array(plt.imread(rgb_path))
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
            img = np.transpose(img, (1, 2, 0))
        rgb = np.clip(img[:, :, :3].astype(np.float32), 0.0, 1.0)
        panels.insert(0, ("Input (R,G,B)", rgb))

    ticks = np.arange(25)
    boundaries = np.arange(-0.5, 25.5, 1.0)
    cmap_cls = _get_25_class_cmap()
    norm = BoundaryNorm(boundaries, ncolors=25)

    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 6.5))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, arr) in zip(axes, panels):
        if title.startswith("Input"):
            ax.imshow(arr)
        else:
            im = ax.imshow(arr, cmap=cmap_cls, norm=norm, interpolation="nearest")
            cbar = plt.colorbar(im, ax=ax, ticks=ticks, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label("Raw Class ID (0..24)")
        ax.set_title(title)
        ax.axis("off")

    unique_vals, counts = np.unique(pred, return_counts=True)
    print("Predicted raw indices (0..23) mapped to classes (1..24):")
    for idx_val, cnt in zip(unique_vals, counts):
        disp_id = _model_idx_to_display_id(idx_val)
        cls_name = RAW_CLASS_NAMES.get(disp_id, f"ID {disp_id}")
        print(f"  pred_idx={int(idx_val):2d} -> {cls_name:24}: {cnt} px ({100.0 * cnt / pred.size:.2f}%)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved prediction comparison to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", help="Name of the JSON file with segmentation results", default=None)
    parser.add_argument("--config", help="Name of the configuration JSON file", default=None)
    parser.add_argument("--pred", help="Optional path to predicted mask (.npy or image)", default=None)
    parser.add_argument("--gt", help="Optional path to ground truth mask (.npy or image)", default=None)
    parser.add_argument("--rgb", help="Optional path to input image/patch (.npy or image)", default=None)
    parser.add_argument("--vis_out", help="Output path for prediction comparison", default="test_prediction_vis.png")

    # Full-image patch inference & stitching arguments
    parser.add_argument("--patches_dir", help="Directory with pre-extracted split patches (e.g., $STORE/patches_224/test)", default=None)
    parser.add_argument("--test_img_idx", type=int, help="Image index to infer and reconstruct (e.g., 0)", default=None)
    parser.add_argument("--checkpoint", help="Path to trained model checkpoint (.ckpt or .pth)", default=None)
    parser.add_argument("--model", help="Model architecture ('mobilenetv4' or 'prithvi')", default="mobilenetv4")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--v", type=int, default=None)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--full_pred_out", help="Output PNG path for full reconstructed prediction", default=None)
    parser.add_argument("--full_gt_out", help="Optional independent output PNG path for full reconstructed ground truth", default=None)
    parser.add_argument("--full_rgb_out", help="Optional output PNG path for full reconstructed RGB image", default=None)

    args = parser.parse_args()

    cfg = json.load(open(args.config)) if args.config is not None else None

    if args.filename is not None:
        plot_results(args.filename, cfg)

    if args.patches_dir is not None and args.test_img_idx is not None:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when running full-image inference with --patches_dir and --test_img_idx.")
        infer_and_stitch_test_image(
            patches_dir=args.patches_dir,
            test_img_idx=args.test_img_idx,
            checkpoint_path=args.checkpoint,
            model_name=args.model,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            v_orig=args.v,
            h_orig=args.h,
            full_pred_out=args.full_pred_out or f"full_pred_img{args.test_img_idx:03d}.png",
            full_gt_out=args.full_gt_out,
            full_rgb_out=args.full_rgb_out,
        )

    if args.pred is not None:
        plot_prediction_comparison(args.pred, args.gt, args.rgb, args.vis_out)


"""
Usage examples (run from `src/`):

1. Plot global metrics (OA, AA, mIoU, fwIoU), per-class AA, and per-class IoU from a results JSON:
    python plot_results.py \
        --filename ./results/prithvi_baseline/results_20261208_213457.json \
        --config configs_prithvi/config_prithvi_lr1e-4_wd1e-1_bs64.json

2. Run full-image patch inference, stitch the scene, and save Prediction, GT, and RGB maps:
   - MobileNetV4:
    python plot_results.py \
        --patches_dir "$STORE/patches_224/test" \
        --test_img_idx 0 \
        --checkpoint "./results/mobilenetv4_baseline/model_mobilenetv4_exp1.ckpt" \
        --model mobilenetv4 \
        --batch_size 64 \
        --full_pred_out "./results/mobilenetv4_baseline/test_img000_pred.png" \
        --full_gt_out "./results/mobilenetv4_baseline/test_img000_gt.png" \
        --full_rgb_out "./results/mobilenetv4_baseline/test_img000_rgb.png"

   - Prithvi-EO-V2-300:
    python plot_results.py \
        --patches_dir "$STORE/patches_224/test" \
        --test_img_idx 0 \
        --checkpoint "./results/prithvi_baseline/model_prithvi_exp1.ckpt" \
        --model prithvi \
        --batch_size 64 \
        --full_pred_out "./results/prithvi_baseline/test_img000_pred.png" \
        --full_gt_out "./results/prithvi_baseline/test_img000_gt.png" \
        --full_rgb_out "./results/prithvi_baseline/test_img000_rgb.png"

   - MobileNetV4 KD (student):
    python plot_results.py \
        --patches_dir "$STORE/patches_224/test" \
        --test_img_idx 0 \
        --checkpoint "./results/mobilenetv4_kd/model_mobilenetv4_kd_exp1.ckpt" \
        --model mobilenetv4_kd \
        --batch_size 64 \
        --full_pred_out "./results/mobilenetv4_kd/test_img000_pred.png" \
        --full_gt_out "./results/mobilenetv4_kd/test_img000_gt.png" \
        --full_rgb_out "./results/mobilenetv4_kd/test_img000_rgb.png"

3. Visualize and compare a single saved prediction mask (.npy or image) against GT and RGB:
    python plot_results.py \
        --pred ./results/sample_pred.npy \
        --gt "$STORE/patches_224/test/img000_p0000_mask.npy" \
        --rgb "$STORE/patches_224/test/img000_p0000_img.npy" \
        --vis_out ./results/sample_comparison.png
"""