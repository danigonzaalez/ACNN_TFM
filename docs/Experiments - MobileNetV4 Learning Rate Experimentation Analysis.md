# MobileNetV4 Learning Rate Experimentation Analysis

## 1. Experimental Setup
We evaluated four learning rates for training **FPN-MobileNetV4** from scratch (`encoder_weights=None`) on pre-extracted `224x224` patches from the **FiveBillionPixels** (GF-2) dataset on CESGA Finisterrae-III (`STORE` patches directory: `$STORE/patches_224`).

* **Dataset split:** 108 train scenes (110,484 patches), 12 validation scenes (12,276 patches), 30 test scenes (30,690 patches).
* **Fixed hyperparameters:**
  * `MOBILENETV4_EPOCHS`: `100`
  * `MOBILENETV4_BATCH_SIZE`: `16`
  * `PATCH_SIZE`: `224`
  * `MOBILENETV4_WEIGHT_DECAY`: `0.0001`
  * `ADA` (LR Scheduler): `3` (`CosineAnnealingLR`, `T_max=EPOCHS`, `eta_min=1e-6`)
  * `PATIENCE` (Early Stopping): `20` (monitoring `Val Loss`)

---

## 2. Results Summary

| Experiment | Learning Rate | Weight Decay | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenetv4_lr1e-4_wd1e-4` | `0.0001` | `0.0001` | `2.2566` (Ep. 2) | 22 | 32.28 | 9.15 | 5.05 | 17.24 | 8345 |
| `mobilenetv4_lr3e-4_wd1e-4` | `0.0003` | `0.0001` | `2.3249` (Ep. 1) | 21 | 30.66 | 7.39 | 3.75 | 15.18 | 6825 |
| `mobilenetv4_lr1e-3_wd1e-4` | `0.0010` | `0.0001` | `2.4822` (Ep. 1) | 21 | 29.23 | 6.57 | 3.32 | 13.70 | 6807 |
| `mobilenetv4_lr3e-3_wd1e-4` | `0.0030` | `0.0001` | `2.3645` (Ep. 2) | 22 | 33.26 | 9.14 | 5.26 | 16.97 | 7906 |

### Per-Class Accuracy (`class_aa`) Observations
Across all tested learning rates, predictions concentrate on a small subset of dominant land-cover classes (such as classes 3, 4, 6, 11, 12, 13, and 17), while most minority and less frequent classes remain at `0.0%` accuracy.

---

## 3. Key Findings and Hypothesis Assessment

1. **Consistent early overfitting / validation instability:**
   Across all four runs, training loss decreases steadily while validation loss reaches its minimum in epoch 1 or 2 and then rises or oscillates erratically, triggering early stopping around epochs 21–22. Changing the learning rate alone within `[1e-4, 3e-3]` produces similar overall behavior, with `LR = 0.003` achieving the highest test `mIoU` (`5.26%`) and `LR = 0.0001` close behind (`5.05%`).
2. **Regional domain shift across scenes:**
   Because scenes in FiveBillionPixels represent distinct geographic regions in China with varying radiometry, seasonal appearance, and class distributions, a scene-level split with only **12 validation scenes** introduces a noticeable domain shift when training a randomly initialized encoder (`encoder_weights=None`). The model quickly fits training-scene patterns while failing to generalize to unseen validation scenes.
3. **Role of regularization (`weight_decay`), batch size, and data augmentation:**
   * Increasing `weight_decay` provides a direct regularization test against early overfitting on the training set.
   * Increasing `batch_size` (in powers of two, as high as GPU memory allows) can stabilize gradient updates during training, though it may need to be scaled back to `16` later for **Prithvi** and **Knowledge Distillation** memory constraints.
   * Adding data transformations—specifically **vertical and horizontal flips** (`transform_flag=True` on the training dataset only)—acts as an effective regularization mechanism to improve generalization across scenes without altering validation or test evaluation.

---

## 4. Next Steps

1. **Run the `weight_decay` ablation** (`1e-5`, `1e-3`, `1e-2`, compared against `1e-4`) keeping the current baseline setup and using a conservative learning rate (`LR = 0.0001`) given the early validation divergence observed so far.
2. **Explore larger batch sizes (powers of two) and data augmentation:** once the `weight_decay` runs finish, repeat experiments—or evaluate the best configuration—by increasing `batch_size` as much as GPU memory allows (e.g., `32`, `64`) and enabling data augmentation (vertical and horizontal flips) on the training dataset to improve generalization.
3. **Align with downstream stages:** keep in mind potential `batch_size` adjustments back to `16` (and corresponding LR/regularization checks) when moving to **Prithvi** and **Knowledge Distillation**.