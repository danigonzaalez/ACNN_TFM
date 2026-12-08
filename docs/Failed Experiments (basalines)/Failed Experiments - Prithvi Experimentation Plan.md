# Prithvi-EO-2.0-300M Experimentation Plan

## 1. Objective and Baseline Setup
The goal of this experimentation phase is to establish a strong fine-tuned segmentation baseline with **Prithvi-EO-2.0-300M** (`UPerNet` decoder) on the **FiveBillionPixels** dataset (`$STORE/patches_224`), following a systematic ablation protocol parallel to the one conducted for `FPN-MobileNetV4`.

* **Architecture:** `PrithviUperNet` (`timm_prithvi_eo_v2_300`, `pretrained=True`, `neck_indices=[5, 11, 17, 23]`, `decoder_channels=256`, `head_dropout=0.1`).
* **Input bands:** `["RED", "GREEN", "BLUE", "NIR_NARROW"]` (`224x224` patches).
* **Dataset split:** Scene-disjoint split with 108 train scenes (110,484 patches), 12 validation scenes (12,276 patches), and 30 test scenes (30,690 patches).
* **Training schedule & hardware settings:**
  * `PRITHVI_BATCH_SIZE`: `64` (maximum power-of-two batch size fitting within the 40 GB VRAM of an NVIDIA A100 GPU; `128` triggered CUDA OOM).
  * `PRITHVI_EPOCHS`: `50` (`--time=72:00:00` on `medium` partition).
  * `PATIENCE` (Early Stopping): `20` (monitoring `Val Loss`).
  * `ADA` (LR Scheduler): `3` (`CosineAnnealingLR`, `T_max=EPOCHS`, `eta_min=1e-6`).

---

## 2. Phase 1: Learning Rate Ablation
With `batch_size = 64`, `weight_decay = 0.1` (`1e-1`), `head_dropout = 0.1`, and no data augmentation (`PRITHVI_TRANSFORM_FLAG = false`), we evaluate four learning rates centered around the standard fine-tuning reference (`1e-4`):

* **`1e-5` (`0.00001`):** Conservative fine-tuning rate to minimize catastrophic forgetting of pretrained geospatial representations.
* **`5e-5` (`0.00005`):** Moderate fine-tuning rate balancing backbone stability and decoder adaptation.
* **`1e-4` (`0.0001`):** Reference learning rate used in standard Prithvi-EO-2.0 downstream examples.
* **`5e-4` (`0.0005`):** Higher learning rate to test faster adaptation vs. potential optimization instability.

| Experiment | LR | Weight Decay | Train Aug (`flips`) | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prithvi_lr1e-5_wd1e-1_bs64` | `1e-5` | `1e-1` | No | `2.3819` (Ep. 1) | 21 | 33.89 | 9.77 | 5.42 | 17.82 | 60496 |
| `prithvi_lr5e-5_wd1e-1_bs64` | `5e-5` | `1e-1` | No | `2.3582` (Ep. 1) | 21 | 32.54 | 9.57 | **5.64** | 17.28 | 61106 |
| `prithvi_lr1e-4_wd1e-1_bs64` | `1e-4` | `1e-1` | No | `2.4333` (Ep. 1) | 21 | 30.61 | 9.36 | 5.48 | 16.79 | 60967 |
| `prithvi_lr5e-4_wd1e-1_bs64` | `5e-4` | `1e-1` | No | *In progress* (`3.3261` at Ep. 31) | *Running* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

### Phase 1 Conclusions
* **Best learning rate so far:** `5e-5` achieves the highest test `mIoU` (`5.64%`), slightly surpassing `1e-4` (`5.48%`) and `1e-5` (`5.42%`), as well as the best from-scratch `MobileNetV4` run (`5.46%` mIoU with `bs=64 + aug`).
* **`5e-4` is too aggressive:** Up to epoch 31, `Val Loss` exhibits strong spikes (up to `62.99` at epoch 8 and `3.3261` at epoch 31 vs. `Train Loss = 0.7256`), confirming optimization instability at high learning rates.
* **Early validation minimum persists:** For `1e-5`, `5e-5`, and `1e-4`, `Val Loss` reaches its minimum at epoch 1 and early stopping triggers at epoch 21 while `Train Loss` keeps dropping (`~0.30–0.41`), indicating rapid scene-level overfitting and domain/class-imbalance challenges between the randomly initialized `UPerNet` decoder, pretrained GF-2/HLS domain shift, and the 12 held-out validation scenes.

---

## 3. Phase 2: Weight Decay Ablation
Using the best learning rate selected from Phase 1 (`LR* = 5e-5`, pending confirmation once `5e-4` finishes), we evaluate four `AdamW` weight decay values (`1e-1` is already covered in Phase 1) to control overfitting across scene-disjoint splits:

* **`1e-2` (`0.01`):** Light weight regularization, allowing greater parameter adaptation.
* **`5e-2` (`0.05`):** Standard Vision Transformer fine-tuning regularization.
* **`1e-1` (`0.1`):** Baseline strong regularization (evaluated in Phase 1).
* **`2e-1` (`0.2`):** Heavy regularization to test whether stronger weight decay further delays validation divergence.

| Experiment | LR | Weight Decay | Train Aug (`flips`) | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prithvi_lr5e-5_wd1e-2_bs64` | `5e-5` | `1e-2` | No | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prithvi_lr5e-5_wd5e-2_bs64` | `5e-5` | `5e-2` | No | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `prithvi_lr5e-5_wd1e-1_bs64` | `5e-5` | `1e-1` | No | `2.3582` (Ep. 1) | 21 | 32.54 | 9.57 | **5.64** | 17.28 | 61106 |
| `prithvi_lr5e-5_wd2e-1_bs64` | `5e-5` | `2e-1` | No | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

---

## 4. Phase 3: Data Augmentation on Best Configuration
Once the optimal `(LR*, WD*)` pair is identified, we run an additional experiment enabling synchronized training-set **horizontal and vertical flips** (`PRITHVI_TRANSFORM_FLAG = true` on train; `false` on validation and test) to assess whether spatial augmentation improves generalization and minority-class segmentation without altering spectral statistics.

| Experiment | LR | Weight Decay | Train Aug (`flips`) | Best Val Loss (Epoch) | Stopped Epoch | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prithvi_lr<LR*>_wd<WD*>_bs64` | `<LR*>` | `<WD*>` | No | *From Phase 1/2* | *From Phase 1/2* | *From Phase 1/2* | *From Phase 1/2* | *From Phase 1/2* | *From Phase 1/2* | *From Phase 1/2* |
| `prithvi_lr<LR*>_wd<WD*>_bs64_aug` | `<LR*>` | `<WD*>` | Yes | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

*(Optional follow-up: if validation overfitting persists after Phase 3, test increasing `PRITHVI_HEAD_DROPOUT` from `0.1` to `0.2`–`0.3` on the winning configuration before proceeding to Knowledge Distillation.)*