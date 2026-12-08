# MobileNetV4 Weight Decay Experimentation and Overall Hyperparameter Analysis

## 1. Experimental Setup
Following the learning rate ablation (`LR` in `[1e-4, 3e-4, 1e-3, 3e-3]`), we evaluated regularization via `MOBILENETV4_WEIGHT_DECAY` on **FPN-MobileNetV4** trained from scratch (`encoder_weights=None`) using pre-extracted `224x224` patches from **FiveBillionPixels** on CESGA Finisterrae-III (`$STORE/patches_224`).

* **Dataset split:** 108 train scenes (110,484 patches), 12 validation scenes (12,276 patches), 30 test scenes (30,690 patches).
* **Fixed hyperparameters for this stage:**
  * `MOBILENETV4_LR`: `0.0001`
  * `MOBILENETV4_EPOCHS`: `100`
  * `MOBILENETV4_BATCH_SIZE`: `16`
  * `PATCH_SIZE`: `224`
  * `ADA` (LR Scheduler): `3` (`CosineAnnealingLR`, `T_max=EPOCHS`, `eta_min=1e-6`)
  * `PATIENCE` (Early Stopping): `20` (monitoring `Val Loss`)
  * `MOBILENETV4_WEIGHT_DECAY` tested: `1e-5`, `1e-4` (from prior LR run), `1e-3`, `1e-2`.

---

## 2. Weight Decay Results (`LR = 0.0001`)

| Experiment | Learning Rate | Weight Decay | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenetv4_lr1e-4_wd1e-5` | `0.0001` | `0.00001` | `2.4562` (Ep. 1) | 21 | 30.57 | 7.48 | 3.99 | 14.44 | 7761 |
| `mobilenetv4_lr1e-4_wd1e-4` | `0.0001` | `0.00010` | `2.2566` (Ep. 2) | 22 | 32.28 | 9.15 | 5.05 | 17.24 | 8345 |
| `mobilenetv4_lr1e-4_wd1e-3` | `0.0001` | `0.00100` | `2.1993` (Ep. 1) | 21 | 29.99 | 6.77 | 3.34 | 14.21 | 6732 |
| `mobilenetv4_lr1e-4_wd1e-2` | `0.0001` | `0.01000` | `2.4291` (Ep. 1) | 21 | 29.78 | 7.30 | 3.97 | 14.17 | 7375 |

---

## 3. General Conclusions Across LR and Weight Decay Experiments

1. **Limited sensitivity to LR and weight decay under the current setup:**
   Across both the `LR` sweep (`1e-4` to `3e-3`) and the `weight_decay` sweep (`1e-5` to `1e-2`), test performance remains modest (`mIoU` roughly between `3.32%` and `5.26%`, `OA` between `29.23%` and `33.26%`) and per-class accuracy stays concentrated on a handful of dominant classes while many minority classes remain near `0.0%`.
2. **Early validation divergence is the main bottleneck:**
   In every experiment, training loss decreases smoothly while validation loss reaches its best value in epoch 1 or 2 and then increases or fluctuates erratically, triggering early stopping around epochs 21–22. Weight decay alone does not prevent this rapid validation divergence on the 12 validation scenes.
3. **Scene-level domain shift and training from scratch:**
   Training a randomly initialized `MobileNetV4 + FPN` (`encoder_weights=None`) on scene-disjoint splits where each scene represents distinct regional/radiometric conditions in FiveBillionPixels makes generalization difficult without stronger data diversity or pretrained representations.

---

## 4. Recommended Next Steps

1. **Test larger batch sizes (powers of two) with training data augmentation:**
   Run experiments with `MOBILENETV4_LR = 0.0001`, a moderate/baseline weight decay (e.g., `0.001` or `0.0001`), `transform_flag=True` (vertical and horizontal flips on the training set only), and increased `batch_size` (`32`, then `64` if GPU memory permits) to test whether smoother batch updates and geometric augmentation improve generalization.
2. **Account for downstream constraints:**
   Keep in mind that `batch_size` may need to return to `16` later for **Prithvi** and **Knowledge Distillation**, where transferring knowledge from a pretrained teacher model is also expected to help with representation quality and class coverage.