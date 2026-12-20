import argparse
import glob
import json
import os
import numpy as np
from tqdm import tqdm

CLASS_NAMES = [
    "1: industrial area", "2: paddy field", "3: irrigated field", "4: dry cropland",
    "5: garden land", "6: arbor forest", "7: shrub forest", "8: park",
    "9: natural meadow", "10: artificial meadow", "11: river", "12: urban residential",
    "13: lake", "14: pond", "15: fish pond", "16: snow",
    "17: bareland", "18: rural residential", "19: stadium", "20: square",
    "21: road", "22: overpass", "23: railway station", "24: airport",
]


def main():
    store_env = os.environ.get("STORE", ".")
    default_train_dir = os.path.join(store_env, "patches_224", "train")
    default_out_dir = os.path.join(store_env, "patches_224", "subsets")

    parser = argparse.ArgumentParser(description="Create stratified train patch subsets.")
    parser.add_argument("--train-dir", type=str, default=default_train_dir)
    parser.add_argument("--out-dir", type=str, default=default_out_dir)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.10, 0.25, 0.50])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_dir = os.path.expandvars(args.train_dir)
    out_dir = os.path.expandvars(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    mask_paths = sorted(glob.glob(os.path.join(train_dir, "*_mask.npy")))
    if not mask_paths:
        raise ValueError(f"No '*_mask.npy' files found in {train_dir}")

    patch_ids = [os.path.basename(p).replace("_mask.npy", "") for p in mask_paths]
    n_patches = len(patch_ids)
    num_classes = 24

    # 1. Count pixels per class (0..23) in every patch
    counts = np.zeros((n_patches, num_classes), dtype=np.uint32)
    for i, m_path in enumerate(tqdm(mask_paths, desc="Counting class pixels")):
        mask = np.load(m_path)
        bc = np.bincount(mask.ravel(), minlength=256)
        counts[i] = bc[:num_classes]

    total_per_class = counts.sum(axis=0, dtype=np.int64)
    total_valid_px = total_per_class.sum()
    full_pct = 100.0 * total_per_class / max(total_valid_px, 1)

    # 2. Assign each patch to the stratum of its rarest present class (-1 if all 255)
    rarity_order = np.argsort(total_per_class)
    strata = np.full(n_patches, -1, dtype=np.int32)
    for i in range(n_patches):
        row = counts[i]
        for c in rarity_order:
            if row[c] > 0:
                strata[i] = int(c)
                break

    # 3. Shuffle indices within each stratum once (ensures nested subsets: 10% ⊂ 25% ⊂ 50%)
    rng = np.random.default_rng(args.seed)
    stratum_indices = {}
    for s in sorted(np.unique(strata)):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        stratum_indices[int(s)] = idx

    # 4. Build, verify, and save each subset
    for ratio in sorted(args.ratios):
        selected_idx = []
        for s, idx in stratum_indices.items():
            m = len(idx)
            k = int(round(m * ratio))
            if m > 0 and ratio > 0 and k == 0:
                k = 1
            selected_idx.append(idx[:k])

        selected_idx = np.sort(np.concatenate(selected_idx))
        selected_ids = [patch_ids[i] for i in selected_idx]

        sub_per_class = counts[selected_idx].sum(axis=0, dtype=np.int64)
        sub_pct = 100.0 * sub_per_class / max(sub_per_class.sum(), 1)
        diffs = sub_pct - full_pct

        pct_int = int(round(ratio * 100))
        out_path = os.path.join(out_dir, f"train_subset_{pct_int}.json")

        payload = {
            "ratio": ratio,
            "seed": args.seed,
            "num_patches": len(selected_ids),
            "total_patches": n_patches,
            "actual_ratio": len(selected_ids) / n_patches,
            "class_pct_full": [round(float(x), 4) for x in full_pct],
            "class_pct_subset": [round(float(x), 4) for x in sub_pct],
            "patch_ids": selected_ids,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f)

        print(f"\n=== Subset {pct_int}% ({len(selected_ids)}/{n_patches} patches) -> {out_path} ===")
        print(f"{'Class':24} | {'Full (%)':>8} | {'Sub (%)':>8} | {'Diff':>8}")
        print("-" * 57)
        for c in range(num_classes):
            print(f"{CLASS_NAMES[c]:24} | {full_pct[c]:8.3f} | {sub_pct[c]:8.3f} | {diffs[c]:+8.3f}")
        print(f"Max abs diff: {np.max(np.abs(diffs)):.4f}% | Mean abs diff: {np.mean(np.abs(diffs)):.4f}%")


if __name__ == "__main__":
    main()