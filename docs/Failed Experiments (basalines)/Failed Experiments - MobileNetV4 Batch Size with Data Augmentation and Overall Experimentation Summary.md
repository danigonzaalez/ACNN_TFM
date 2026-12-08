# MobileNetV4 Batch Size with Data Augmentation and Overall Experimentation Summary

## 1. Experimental Setup
After evaluating learning rates and weight decay values at `batch_size = 16` without data augmentation, we tested larger batch sizes (**`32`**, **`64`**, and **`128`**) combined with training-set data augmentation (**horizontal and vertical flips**, `transform_flag=True` on train only; `False` on validation and test) for **FPN-MobileNetV4** trained from scratch (`encoder_weights=None`) on **FiveBillionPixels** (`$STORE/patches_224`).

* **Dataset split:** 108 train scenes (110,484 patches), 12 validation scenes (12,276 patches), 30 test scenes (30,690 patches).
* **Fixed hyperparameters:**
  * `MOBILENETV4_LR`: `0.0001`
  * `MOBILENETV4_WEIGHT_DECAY`: `0.0001`
  * `MOBILENETV4_EPOCHS`: `100`
  * `PATCH_SIZE`: `224`
  * `ADA` (LR Scheduler): `3` (`CosineAnnealingLR`, `T_max=EPOCHS`, `eta_min=1e-6`)
  * `PATIENCE` (Early Stopping): `20` (monitoring `Val Loss`)

---

## 2. Batch Size + Augmentation Comparison (vs. Baseline `BS = 16`)

| Experiment | Batch Size | Train Aug (`flips`) | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenetv4_lr1e-4_wd1e-4` | `16` | No | `2.2566` (Ep. 2) | 22 | 32.28 | 9.15 | 5.05 | 17.24 | 8345 |
| `mobilenetv4_lr1e-4_wd1e-4_bs32_aug` | `32` | Yes | `2.1771` (Ep. 1) | 21 | 30.93 | 7.18 | 3.81 | 15.19 | 4829 |
| `mobilenetv4_lr1e-4_wd1e-4_bs64_aug` | `64` | Yes | `2.3801` (Ep. 3) | 23 | 35.05 | 9.70 | 5.46 | 17.89 | 4347 |
| `mobilenetv4_lr1e-4_wd1e-4_bs128_aug` | `128` | Yes | `2.1561` (Ep. 1) | 21 | 31.56 | 8.44 | 4.69 | 16.24 | 3836 |

### Observations on Batch Size and Augmentation
* **Best overall MobileNetV4 run so far:** `batch_size = 64` with training flips achieves the highest test `mIoU` (`5.46%`), `OA` (`35.05%`), `AA` (`9.70%`), and `fwIoU` (`17.89%`), and reaches its best validation loss slightly later (epoch 3, stopping at epoch 23).
* **Substantial runtime reduction:** Larger batch sizes cut wall-clock runtime roughly in half compared to `batch_size = 16` (`3836 s`–`4829 s` vs. `8345 s`) due to fewer optimizer steps per epoch and higher GPU utilization on `224x224` patches.
* **No monotonic gain at `BS = 128`:** Increasing batch size to `128` accelerates training further (`3836 s`) but drops test `mIoU` to `4.69%` (`OA = 31.56%`), with validation loss again peaking at epoch 1.

---

## 3. Cross-Experiment Synthesis for MobileNetV4 (From Scratch)

Across all three ablation groups—**Learning Rate** (`1e-4` to `3e-3`), **Weight Decay** (`1e-5` to `1e-2` at `LR = 1e-4`), and **Batch Size + Flips** (`32`, `64`, `128` at `LR = 1e-4, WD = 1e-4`)—several consistent patterns emerge:

1. **Narrow performance band and class imbalance:** Test `mIoU` stays between `3.32%` and `5.46%`, and `OA` stays between `29.23%` and `35.05%`. Across all runs, `class_aa` remains concentrated on a small subset of classes while most minority classes stay at `0.0%`.
2. **Early validation divergence persists:** Training loss steadily decreases in every run, whereas validation loss hits its minimum within epochs 1–3 and rises or fluctuates afterwards, triggering early stopping between epochs 21 and 23.
3. **Structural limits of training from scratch under scene-level domain shift:** Because FiveBillionPixels spans diverse geographic regions and radiometric/seasonal conditions across China—and validation uses only 12 held-out scenes under fixed train-derived percentile normalization (`p1`/`p99`)—a randomly initialized `FPN-MobileNetV4` quickly overfits training scenes regardless of standard hyperparameter tuning within these ranges.

---

## 4. Conclusions and Next Steps

* **Record `BS = 64` + training flips (`5.46%` mIoU) as the strongest standalone from-scratch `MobileNetV4` baseline** under the current patch pipeline, rather than repeating the full hyperparameter grid at `BS = 128`.
* **Proceed to Prithvi:** Evaluate **Prithvi** to test whether geospatial pretraining improves generalization and minority-class recognition across diverse scenes.
* **Proceed to Knowledge Distillation:** Distill representations into `MobileNetV4`, keeping in mind that memory constraints on Prithvi or joint distillation setups may require lowering `batch_size` back toward `16` and re-verifying training stability.