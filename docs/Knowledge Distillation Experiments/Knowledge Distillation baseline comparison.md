# Results Comparison: Knowledge Distillation (KD)

This document summarizes the performance and training behavior comparison of the first **Knowledge Distillation baseline (`mobilenetv4_kd_baseline`)** against the *student* model trained from scratch and the *teacher* model used.

## 1. Configuration of the compared experiments

* **Student (without KD):** `FPN-MobileNetV4` (`lr=3e-3`, `wd=1e-4`, `bs=64`, `ADA=3`, `TRANSFORM_FLAG=true`).
* **Student with KD:** `FPN-MobileNetV4` (`lr=3e-3`, `wd=1e-4`, `bs=64`, `ADA=3`, `TRANSFORM_FLAG=true`) distilled from the frozen *teacher* with `Temperature (T) = 4.0` and `Alpha (CE weight) = 0.5`.
* **Teacher:** `Prithvi-EO-V2-300 + UperNetDecoder` (`lr=1e-5`, `wd=1e-1`, `bs=64`, `ADA=3`, `TRANSFORM_FLAG=true`).

## 2. Comparison Table (Validation and Test)

| Model / Experiment | Best Epoch (Stop) | Val Loss | Val OA (%) | Val mIoU (%) | Test OA (%) | Test AA (%) | Test mIoU (%) | Test fwIoU (%) | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Student (`mobilenetv4` without KD)** | 35 (55) | 0.3450 | 87.84 | — | 83.45 | **60.97** | 51.11 | 73.34 | 9,763 s (~2 h 43 min) |
| **Student KD (`mobilenetv4_kd_baseline`)** | 60 (80) | 0.3407 | 90.19 | 53.54 | **85.81** | 60.46 | **52.09** | **75.80** | 88,456 s (~24 h 34 min) |
| **Teacher (`prithvi` base LR)** | 7 (27) | **0.2983** | **90.96** | — | 85.32 | **62.11** | **53.08** | 75.43 | 85,393 s (~23 h 43 min) |

> *Note: `Val mIoU` values are missing in the previous runs (`student` and `teacher`) because that per-epoch metric was added to the validation loop later.*

## 3. Performance and Training Analysis

### Test Performance

* **Clear improvement over the undistilled *student*:** the KD version improves by **+2.36%** in `OA`, **+2.46%** in `fwIoU`, and **+0.98%** in `mIoU`.
* **Outperforms the *teacher* on pixel-weighted metrics:** `mobilenetv4_kd_baseline` reaches **85.81% OA** and **75.80% fwIoU**, slightly above Prithvi (`85.32%` and `75.43%`, respectively).
* **Minority classes (`AA` and `mIoU`):** the KD *student* stays within less than 1 point of the *teacher* in `mIoU` (`52.09%` vs. `53.08%`), although `AA` drops slightly compared to the *student* without KD (`60.46%` vs. `60.97%`), indicating that `T=4.0` and `Alpha=0.5` mainly benefit the most frequent classes.

### Training Dynamics and Computational Cost

* **Longer convergence:** KD training requires more epochs to reach its optimum (best `Val Loss` at epoch **60** and early stopping at epoch **80**), compared to the standalone *student* (epoch 35 / stop 55) and the *teacher* (epoch 7 / stop 27).
* **Higher validation oscillation:** although it lowers `Val Loss` to `0.3407` (beating the `0.3450` of the standalone *student*), the validation curve shows sharper spikes between consecutive epochs when combining Cross-Entropy with softened KL divergence.
* **Execution time:** the computational cost of KD (**~24.6 h**) is about **9 times higher** than training MobileNetV4 alone (~2.7 h) and practically equivalent to training Prithvi (~23.7 h), due to the additional *teacher* forward pass on every batch.

## 4. Suggested Next Steps

For the next distillation experiments, it is advisable to update the base models to the best configurations found after the weight decay sweep: **MobileNetV4 (`lr=3e-3`, `wd=1e-3`)** as *student* and **Prithvi (`lr=1e-5`, `wd=2e-1`)** as *teacher*, as well as to explore variations in `TEMPERATURE` and `ALPHA`.