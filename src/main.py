import argparse
import json
import contextlib
import os
from datetime import datetime
import numpy as np
import torch

from prepared_models.mobilenetv4 import main as mobilenetv4
from prepared_models.prithvi import main as prithvi
from prepared_models.mobilenetv4_kd import main as mobilenetv4_kd

from utils.torch_utils import accuracy_mean_deviation
from utils.general_utils import calculate_seg_mean_dev, NumpyEncoder
# import plot_results as plr   # utilities for plotting AD graphics using results file

model_functions = {
    "mobilenetv4": mobilenetv4,
    "prithvi": prithvi,
    "mobilenetv4_kd": mobilenetv4_kd,
}


def main(config):
    """Program for testing models over a complete dataset directory
    args:       config: dictionary containing directories and parameters
    return:     None
    """

    # Save the results in a dictionary
    results = {}

    EXP_NUMBER = config.get("EXP_NUMBER", 1)
    models = config.get("models", ["mobilenetv4"])

    print(f"EXP_NUMBER: {EXP_NUMBER}")
    print(f"Patches Directory: {config.get('PATCHES_DIR')}")
    print(f"Raw Train Directory (preextract): {config.get('train_dir')}")
    print(f"Raw Train GT Directory (preextract): {config.get('train_gt_dir')}")
    print(f"Raw Test Directory (preextract): {config.get('test_dir')}")
    print(f"Raw Test GT Directory (preextract): {config.get('test_gt_dir')}")

    for model in models:
        print(f"[{models.index(model) + 1}/{len(models)}] Testing model {model}")
        OA = [0] * EXP_NUMBER
        AA = [0] * EXP_NUMBER
        aa = [0] * EXP_NUMBER
        seg_stats = [None] * EXP_NUMBER
        class_iou = [None] * EXP_NUMBER

        for exp in range(EXP_NUMBER):
            print(f"Experiment {exp + 1}/{EXP_NUMBER} for model {model}")
            try:
                model_function = model_functions[model]

                # Create log folder if it does not exist
                os.makedirs("log", exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_name = os.path.basename(os.path.normpath(config.get("OUTPUTDIR", "default")))
                log_path = f"log/results_{model}_{run_name}_exp{exp + 1}_{timestamp}.txt"

                with open(log_path, "w") as f:
                    with contextlib.redirect_stdout(f):
                        result = model_function(exp + 1, config)

                        # Unpack based on the length of the result
                        if len(result) == 5:
                            OA[exp], AA[exp], aa[exp], seg_stats[exp], class_iou[exp] = result
                        elif len(result) == 4:
                            OA[exp], AA[exp], aa[exp], seg_stats[exp] = result
                            class_iou[exp] = None
                        else:
                            OA[exp], AA[exp], aa[exp] = result
                            seg_stats[exp] = None
                            class_iou[exp] = None

            except KeyError:
                print(f"Model {model} not found. Skipping...")
                continue
            except torch.cuda.OutOfMemoryError:
                print(f"CUDA OutOfMemoryError during model {model} (exp {exp + 1}). Aborting.")
                raise
            except Exception as e:
                print(f"An error occurred while testing model {model}: {e}")
                import traceback
                traceback.print_exc()
                continue

            # Clear GPU memory cache after each experiment
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Add the evaluation metrics to the global results
        if class_iou[0] is not None:
            OAm, AAm, OAd, AAd, aam, aad, ioum, ioud = accuracy_mean_deviation(OA, AA, aa, class_iou)
            results[model] = {
                "OA": OAm,
                "AA": AAm,
                "class_aa": aam,
                "class_iou": ioum,
                "OA_dev": OAd,
                "AA_dev": AAd,
                "class_aa_dev": aad,
                "class_iou_dev": ioud,
            }
        else:
            OAm, AAm, OAd, AAd, aam, aad = accuracy_mean_deviation(OA, AA, aa)
            results[model] = {
                "OA": OAm,
                "AA": AAm,
                "class_aa": aam,
                "OA_dev": OAd,
                "AA_dev": AAd,
                "class_aa_dev": aad,
            }

        if seg_stats[0] is not None:
            # Calculate the mean and deviation of the Segmentation results
            mean_seg_stats = calculate_seg_mean_dev(seg_stats)
            # Add the Segmentation results to the global results
            results[model]["Seg_results"] = mean_seg_stats

    # Save the results in a file inside OUTPUTDIR (fallback to "results" if not set)
    results_folder = config.get("OUTPUTDIR", "results")
    os.makedirs(results_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(results_folder, f"results_{timestamp}.json")

    with open(results_file, "w") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    # Print clean summary of the Segmentation results
    print("\nSummary of the Segmentation results:")
    print(f"{'Model':<20} {'OA (%)':<15} {'AA (%)':<15} {'mIoU (%)':<15} {'fwIoU (%)':<15}")
    for model_name in models:
        if model_name in results:
            m_OA = np.mean(results[model_name]["OA"])
            m_AA = np.mean(results[model_name]["AA"])

            seg_res = results[model_name].get("Seg_results", {})

            # general_utils.calculate_seg_mean_dev creates {"mean": X, "std_dev": Y}
            m_mIoU = seg_res.get("mIoU", {}).get("mean", 0)
            m_fwIoU = seg_res.get("fwIoU", {}).get("mean", 0)

            print(f"{model_name:<20} {m_OA:<15.2f} {m_AA:<15.2f} {m_mIoU:<15.2f} {m_fwIoU:<15.2f}")

            # Print efficiency metrics if available
            t_tot = seg_res.get("train_time_total_s", {})
            t_eff = seg_res.get("train_time_effective_s", {})
            mem = seg_res.get("peak_gpu_mem_mb", {})
            t_inf = seg_res.get("test_inference_time_s", {})
            fps = seg_res.get("test_fps", {})
            print(
                f"  -> Efficiency ({model_name}): "
                f"Train Total={t_tot.get('mean', 0):.1f}±{t_tot.get('std_dev', 0):.1f}s | "
                f"Train Eff={t_eff.get('mean', 0):.1f}±{t_eff.get('std_dev', 0):.1f}s | "
                f"Peak VRAM={mem.get('mean', 0):.1f}±{mem.get('std_dev', 0):.1f}MB | "
                f"Test Inf={t_inf.get('mean', 0):.2f}±{t_inf.get('std_dev', 0):.2f}s | "
                f"FPS={fps.get('mean', 0):.1f}±{fps.get('std_dev', 0):.1f}"
            )

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", help="List of models to test")
    parser.add_argument("--config", type=str, help="Path to the config file")

    args = parser.parse_args()

    if args.config:
        config = json.load(open(args.config))
    else:
        config = {}

    # Override models in config if passed by command line
    if args.models:
        config["models"] = args.models

    # Launch main with the config
    main(config)