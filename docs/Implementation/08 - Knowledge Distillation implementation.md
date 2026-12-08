# Knowledge Distillation: Prithvi-EO-V2-300 (Teacher) → FPN-MobileNetV4 (Student)

## 1. Objective and Experimental Scope

This document defines the design and implementation plan for applying **Knowledge Distillation (KD)** on **GF-2** (*FiveBillionPixels*, 4 bands, 24 semantic classes + `unlabeled` mapped to `ignore_index=255`) using **Prithvi-EO-V2-300 (`UperNetDecoder`)** as the **teacher** and **FPN-MobileNetV4** as the **student**.

Key design choices for this phase:
- **Logit distillation only:** we align the student's output logits with the teacher's output logits (no intermediate feature-map distillation in this first stage).
- **Frozen teacher:** the best trained Prithvi checkpoint acts strictly as a frozen teacher (`eval()` mode, no gradient updates).
- **Student trained from scratch (no pretrained weights):** MobileNetV4 starts without pretrained weights so the final performance can be compared fairly against the non-distilled MobileNetV4 baseline under the same setup.
- **Prerequisites before launching KD experiments:** finish baseline runs, inspect Prithvi baseline results, and complete hyperparameter exploration (`learning_rate` and `weight_decay`) for both models.

---

## 2. How Logit-Based Knowledge Distillation Works

In dense semantic segmentation with $C = 24$ classes, both the teacher and the student output raw **logits** of shape `(B, 24, H, W)` for a batch of size `B` and spatial patch dimensions `(H, W)`.

### What logits are and why we use `argmax` at inference
- **Logits** are the unnormalized raw class scores produced by the final segmentation head for each pixel and class (they can be negative, zero, or positive). During training, loss functions operate on these continuous scores so gradients can flow via backpropagation.
- At inference/evaluation time, `logits.argmax(dim=1)` selects, per pixel, the class index `0..23` with the highest score (which coincides with the highest `softmax` probability, since `softmax` is strictly increasing).

### Softmax, Log-Softmax, Temperature ($T$), and KL Divergence
Hard ground-truth labels only assign `1.0` to one class and `0.0` to the rest. Softened teacher distributions expose relative class similarities ("dark knowledge") across pixels.

1. **Temperature scaling ($T > 1$):** dividing logits by $T$ before `softmax` / `log_softmax` softens the probability distribution so secondary plausible classes are visible alongside the top class.
2. **Why `log_softmax` on the student and `softmax` on the teacher:** PyTorch's `F.kl_div` defines KL divergence as:
   $$D_{\text{KL}}(P_{\text{teacher}} \,\|\, P_{\text{student}}) = \sum_c P_{\text{teacher}}(c) \left(\log P_{\text{teacher}}(c) - \log P_{\text{student}}(c)\right)$$
   Passing `log_softmax(logits_student / T, dim=1)` as `input` (log-probabilities) and `softmax(logits_teacher / T, dim=1)` as `target` (probabilities) matches `F.kl_div`'s mathematical contract directly and avoids numerical issues.

### Combined Loss Function
For each training step, we combine the standard supervised cross-entropy loss against the ground truth with the temperature-scaled KL divergence loss against the teacher:

$$\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{CE}}(\text{logits}_S, y_{\text{GT}}) + (1 - \alpha) \cdot T^2 \cdot \mathcal{L}_{\text{KL}}\!\left(\text{softmax}\!\left(\frac{\text{logits}_T}{T}\right),\, \text{log\_softmax}\!\left(\frac{\text{logits}_S}{T}\right)\right)$$

Multiplying the KL term by $T^2$ compensates for the gradient scaling reduction caused by dividing logits by $T$.

---

## 3. KD Hyperparameters and Loss Function Components

| Term / Parameter | Role | Notes |
| :--- | :--- | :--- |
| **KL Divergence (`F.kl_div`)** | **Loss function** (not a hyperparameter) | Measures divergence between teacher soft probabilities and student soft log-probabilities. |
| **Temperature ($T$)** | **KD hyperparameter** | Controls distribution softening (`T = 1.0` gives standard softmax; `T > 1.0`, e.g., `2.0` or `4.0`, softens logits). |
| **Weight ($\alpha$)** | **KD hyperparameter** | Balances supervised GT loss vs. teacher KD loss. With the formula above, **higher $\alpha$ gives more weight to the ground-truth loss** on the batch, and **$(1 - \alpha)$ gives more weight to the teacher loss**. |

---

## 4. Concrete Implementation Steps

Once the baselines and `lr` / `weight_decay` experiments are completed:

1. **Load and freeze the teacher model (Prithvi):**
   - Instantiate `PrithviUperNet` using the matching experiment configuration (`BANDS`, `NECK_INDICES`, `DECODER_CHANNELS`, `num_classes=24`) and load the best Prithvi checkpoint weights.
   - Set `teacher.eval()` and disable gradients on all teacher parameters (`param.requires_grad = False`), wrapping teacher forward passes in `with torch.no_grad():`.

2. **Instantiate the student model from scratch (FPN-MobileNetV4):**
   - Build `smp.FPN` with `encoder_weights=None` (no pretraining) and `classes=24` so it trains from scratch under the same regime used for comparison.

3. **Implement the KD + CE loss with `ignore_index=255`:**
   - Compute `loss_ce = criterion_ce(student_logits, targets)` using `ignore_index=255`.
   - Compute pixel-wise KL divergence over `dim=1` using `F.kl_div(..., reduction="none").sum(dim=1)` (shape `(B, H, W)`), mask out ignored pixels (`valid_mask = (targets != 255)`), take the mean over valid pixels, and scale by $T^2$.
   - Combine with $\alpha$: `loss = alpha * loss_ce + (1.0 - alpha) * (T ** 2) * loss_kd`.

4. **Update training loop, configuration, and cluster resources:**
   - Add KD fields to `config.json` (e.g., `KD_ENABLED`, `TEACHER_CKPT`, `KD_TEMPERATURE`, `KD_ALPHA`).
   - Run `student` with gradients enabled and `teacher` under `torch.no_grad()`, calling `loss.backward()` and `optimizer.step()` only on the student parameters.
   - Monitor GPU VRAM and runtime in `run_job.sh` because running Prithvi on every batch increases memory usage and step time compared to training MobileNetV4 alone (adjust `BATCH_SIZE` or gradient accumulation if needed).

5. **Evaluate and compare identically to baselines:**
   - Save checkpoints, logs, and results JSON under `results/` and evaluate with the same metrics (`OA`, `AA`, `mIoU`, `fwIoU`, and per-class accuracy) and full-scene visualizations (`plot_results.py`) as the non-distilled MobileNetV4 and Prithvi baselines.

---

## 5. Key Technical Nuances Implemented

To ensure a mathematically sound and stable distillation process, the following technical details are strictly enforced in the training script:

- **KD Loss Isolated from Padding (`ignore_index=255`):** Standard `F.kl_div(..., reduction='batchmean')` would force the student to mimic the teacher's noise on unlabeled pixels and image boundaries. By using `reduction='none'`, summing over the class dimension (`dim=1`), and extracting only the valid pixels via `valid_mask = (labels != 255)`, we ensure knowledge is distilled *only* where valid ground-truth information exists.
- **Quadratic Temperature Scaling ($T^2$):** Dividing logits by $T$ shrinks the numerical magnitude of the gradients. Multiplying the KD loss by $T^2$ counteracts this shrinking, ensuring the relative weighting controlled by $\alpha$ remains balanced and predictable regardless of the $T$ value chosen.
- **Pure Cross-Entropy Validation:** During the validation loop, the KD divergence is omitted; only `loss_ce` is computed. Validation must strictly measure how well the model generalizes against real ground-truth labels, not how well it mimics the teacher.