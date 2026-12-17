# Hyperparameter Selection (Learning Rate and Weight Decay)

The hyperparameter search was conducted in two sequential phases for both models, using `batch_size = 64`, `CosineAnnealingLR` (`ADA = 3`), `patience = 20`, and data augmentation enabled (`TRANSFORM_FLAG = true`). The primary selection criterion was minimizing **Validation Loss**, while also accounting for training stability during the first phase.

---

## 1. FPN-MobileNetV4 (trained from scratch)

* **Learning Rate sweep** (with `weight_decay = 1e-4`): `1e-4`, `3e-4`, `1e-3`, `3e-3`.
  * **Selected LR:** **`3e-3`** (`Val Loss: 0.3450`), achieving the lowest validation loss with stable convergence.
* **Weight Decay sweep** (fixing `lr = 3e-3`):

| Weight Decay | Best Val Loss | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1e-5` | 0.3745 | 82.20 | 54.45 | 44.51 | 71.41 |
| `1e-4` | 0.3450 | 83.45 | 60.97 | 51.11 | 73.34 |
| **`1e-3`** | **0.3195** | **84.29** | 60.02 | 50.00 | **74.17** |
| `1e-2` | 0.4010 | 79.32 | 50.57 | 41.80 | 67.77 |

* **Final configuration:** `LR = 3e-3`, `WD = 1e-3`.

---

## 2. Prithvi-EO-V2-300 + UperNetDecoder (fine-tuning)

* **Learning Rate sweep** (with `weight_decay = 1e-1`): `1e-5`, `5e-5`, `1e-4`, `5e-4`.
  * **Selected LR:** **`1e-5`** (`Val Loss: 0.2983`). Although `5e-5` reached a very similar and slightly lower `Val Loss` (`0.2908`), its training was noticeably more unstable; therefore, `1e-5` was prioritized for the subsequent weight decay sweep to avoid instability issues.
* **Weight Decay sweep** (fixing `lr = 1e-5`):

| Weight Decay | Best Val Loss | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1e-2` (`0.01`) | 0.3074 | 82.56 | 61.79 | 51.52 | 72.38 |
| `5e-2` (`0.05`) | 0.2949 | 84.25 | 60.56 | 50.19 | 74.16 |
| `1e-1` (`0.1`) | 0.2983 | **85.32** | 62.11 | 53.08 | **75.43** |
| **`2e-1` (`0.2`)** | **0.2768** | 84.36 | **63.80** | **53.73** | 74.56 |

* **Final configuration:** `LR = 1e-5`, `WD = 2e-1` (`0.2`).

---

## Summary of Optimal Configurations

| Model | Learning Rate | Weight Decay | Best Val Loss | Test OA (%) | Test mIoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FPN-MobileNetV4** | `3e-3` | `1e-3` | 0.3195 | 84.29 | 50.00 |
| **Prithvi-EO-V2-300** | `1e-5` | `2e-1` | 0.2768 | 84.36 | 53.73 |