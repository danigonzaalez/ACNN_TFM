# Stratified Training Subsets (10%, 25%, 50%)

This document explains how the reduced training subsets were generated to evaluate whether **Knowledge Distillation (KD)** preserves its advantage over the standalone **FPN-MobileNetV4** student under limited-data regimes, while keeping class distributions consistent with the full training set.

---

## 1. Stratification Logic

Because FiveBillionPixels is heavily imbalanced (several classes account for less than $0.1\%$ of pixels) and each `224x224` patch contains multiple semantic classes, sampling was performed at the **patch level** rather than the image level (where $10\%$ of 108 images would be ~11 scenes, risking dropping rare classes completely).

To preserve the pixel-level class proportions of the full training set (`110,484` patches) without duplicating data on disk:

1. **Pixel Counting:** Valid pixels per class (`0..23`, ignoring `255`) are counted for every training patch.
2. **Rarest-Class Stratum Assignment:** Classes are ordered from rarest to most frequent in the full training set. Each patch is assigned to the stratum of the **rarest class present** inside it (patches with only `255`/unlabeled pixels get their own stratum).
3. **Nested Uniform Sampling:** Indices within each stratum are shuffled once with a fixed seed (`seed = 42`), and the first $r \in \{0.10, 0.25, 0.50\}$ fraction is selected.
   * Sampling the exact same fraction $r$ from every disjoint stratum guarantees that, in expectation, **all 24 classes** maintain their original pixel proportions while protecting rare classes from random under-representation.
   * Using a single fixed shuffle per stratum ensures **nested subsets** ($10\% \subset 25\% \subset 50\% \subset 100\%$).

---

## 2. Code Changes

No changes to `preextract_patches.py` or re-extraction of patches were required. Only three lightweight additions were made:

### 1. Subset Generator (`src/create_stratified_subsets.py`)
A standalone script that scans `$STORE/patches_224/train/*_mask.npy`, applies the rarest-class stratification, prints a verification table comparing full vs. subset class percentages, and saves lightweight JSON files (`train_subset_10.json`, `train_subset_25.json`, `train_subset_50.json`) containing the selected `patch_ids`.

### 2. Optional Filtering in `PreextractedPatchDataset` (`src/utils/torch_utils.py`)
Added an optional `subset_file=None` argument to `__init__`. When provided, it loads `patch_ids` from the JSON file instead of globbing the entire directory:

```python
if subset_file is not None:
    subset_path = os.path.expandvars(subset_file)
    with open(subset_path, "r") as f:
        data = json.load(f)
    patch_ids = data["patch_ids"] if isinstance(data, dict) else data
    self.img_paths = [os.path.join(patches_dir, f"{pid}_img.npy") for pid in patch_ids]
    self.mask_paths = [os.path.join(patches_dir, f"{pid}_mask.npy") for pid in patch_ids]
```

### 3. Training Scripts & Config Integration (`mobilenetv4.py`, `mobilenetv4_kd.py`, `config.json`)
The training scripts read an optional `"TRAIN_SUBSET_FILE"` key from the configuration file and pass it **only** to the training `PreextractedPatchDataset` (leaving validation and test sets untouched):

```python
train_subset_file = config.get("TRAIN_SUBSET_FILE", None)
train_dataset = PreextractedPatchDataset(
    train_patches_dir,
    transform_flag=transform_flag,
    subset_file=train_subset_file,
)
```

In each reduced-data experiment config, the subset is enabled via:

```json
"TRAIN_SUBSET_FILE": "$STORE/patches_224/subsets/train_subset_10.json"
```

This guarantees that both the standalone student and the KD student are trained on the exact same patches and evaluated on the exact same validation and test splits.