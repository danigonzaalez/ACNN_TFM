import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def calculate_seg_mean_dev(seg_results):
    # Initialize a dictionary to store lists of values for each key
    results_by_key = {key: [] for key in seg_results[0].keys()}

    # Collect values for each key across all experiments
    for result in seg_results:
        for key, value in result.items():
            results_by_key[key].append(value)

    # Calculate mean and standard deviation for each key
    stats = {}
    for key, values in results_by_key.items():
        ddof = 1 if len(values) > 1 else 0
        stats[key] = {"mean": float(np.mean(values)), "std_dev": float(np.std(values, ddof=ddof))}

    return stats


def plot_learning_curves(history, output_dir, exp_number):
    """
    Plots and saves the training and validation learning curves (Loss, OA, and mIoU).
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    has_val_acc = len(history.get("val_acc", [])) > 0
    has_val_miou = len(history.get("val_miou", [])) > 0

    num_plots = 1 + int(has_val_acc) + int(has_val_miou)
    plt.figure(figsize=(6 * num_plots, 5))

    plot_idx = 1

    # 1. Plot Loss
    plt.subplot(1, num_plots, plot_idx)
    plt.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    if len(history.get("val_loss", [])) > 0:
        plt.plot(epochs, history["val_loss"], "r-", label="Val Loss")
    plt.title("Loss Evolution")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plot_idx += 1

    # 2. Plot Validation Overall Accuracy (OA)
    if has_val_acc:
        plt.subplot(1, num_plots, plot_idx)
        plt.plot(epochs, history["val_acc"], "g-", label="Val OA (Pixel Acc)")
        plt.title("Validation OA Evolution")
        plt.xlabel("Epochs")
        plt.ylabel("OA")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.7)
        plot_idx += 1

    # 3. Plot Validation mIoU
    if has_val_miou:
        plt.subplot(1, num_plots, plot_idx)
        plt.plot(epochs, history["val_miou"], "m-", label="Val mIoU")
        plt.title("Validation mIoU Evolution")
        plt.xlabel("Epochs")
        plt.ylabel("mIoU")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"learning_curves_exp{exp_number}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()