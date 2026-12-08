
# Diagnosis and Fix of Spatial Misalignment in FiveBillionPixels Patch Extraction

## 1. Context and Motivation

During the initial ablation experiments with both `FPN-MobileNetV4` (from scratch) and `Prithvi-EO-2.0-300M` (`UPerNet` decoder, pretrained), test `mIoU` stagnated around `5.4%–5.6%` and validation loss reached its minimum at epoch 1 before diverging rapidly.

To verify whether this behavior was caused by dataset domain shift or by an underlying bug in the data preprocessing pipeline, we performed a systematic diagnostic of:

1. Full-scene reconstruction from pre-extracted `224x224` patches.
2. Binary `.raw` file header inspection and mask alignment verification.
3. Patch-level visual comparison between pre-extracted `.npy` patches and direct `.raw` reads.

---

## 2. Diagnostic Tests Performed

### Test 1: Full-Image Reconstruction from Pre-Extracted Patches (`tests/comprobar_imagen.py`)

We implemented `tests/comprobar_imagen.py` to load all `1,023` pre-extracted `224x224` patches (`img000_p0000_img.npy` to `img000_p1022_img.npy`) of a training scene, reassemble them into the padded grid `(4, 7392, 6944)`, crop back to `(4, 7300, 6908)`, and render an RGB preview (`bands [0, 1, 2]`).

- **Observation:** The reconstructed image showed severe horizontal striping artifacts and an artificial vertical color gradient, with no recognizable terrain structures (fields, roads, water bodies, or buildings).
- **Value range check:** Per-band min/max values fell within `[0.0000, 1.0000]`, ruling out pure NaN/overflow issues and pointing toward a spatial reshaping or row-stride misalignment.

### Test 2: Raw Binary Header and Ground Truth Mask Inspection

To verify the exact binary layout of the FiveBillionPixels `.raw` files against the reference reader (`read_rawPV`, which reads `B = raw[0]`, `H = raw[1]`, `V = raw[2]` as `int32` and reshapes `raw[3:]` into `(V, H, B)`), we inspected the first training `.raw` scene and its corresponding `.png` ground truth mask:

- **RAW header (`int32[0..2]`):** `[4, 7300, 6908]` $\rightarrow$ `B = 4`, `H = 7300` (columns/width), `V = 6908` (rows/height).
- **Element count verification:** `(file_size - 12) / 4 = 201,713,600 = 6908 × 7300 × 4` (exact match).
- **PNG mask shape (`np.array(Image.open(gt_path)).shape`):** `(6908, 7300)` (`V = 6908` rows, `H = 7300` columns).

### Test 3: Single-Patch Comparison (`tests/comprobar_parche.py`)

We created `tests/comprobar_parche.py` to compare a single pre-extracted patch (`img000_p0050_img.npy` and `img000_p0050_mask.npy`) side-by-side with the same crop read directly from the original `.raw` file using the header dimensions `(V=6908, H=7300, B=4)`:

- **Pre-extracted patch (`7300x6908` reshape):** Corrupted with horizontal striping and misaligned with the ground truth mask.
- **Direct `.raw` crop (`6908x7300` reshape):** Sharp, spatially coherent satellite imagery (roads, canals, and agricultural parcels clearly visible) and aligned with the ground truth mask.

---

## 3. Root Cause Identified

In `preextract_patches.py` and `utils/torch_utils.py`, the spatial dimensions were swapped:

```python
# Incorrect (caused row-stride offset of 392 pixels per row):
H, V, B = 6908, 7300, 4
full_image = raw_data.reshape((V, H, B))  # Reshaped to (7300, 6908, 4)
```

Because the binary data is stored with `V = 6908` rows and `H = 7300` columns (`(6908, 7300, 4)`), reshaping into `(7300, 6908, 4)` shifted every subsequent row by `7300 - 6908 = 392` pixels, destroying spatial structure and completely misaligning input images from their segmentation masks.

## 4. Fix Applied and Next Steps

### Code Changes

1. **`src/preextract_patches.py`:** Updated spatial dimension constants to match the binary header and ground truth masks:

   ```python
   # H, V, B = 6908, 7300, 4
   H, V, B = 7300, 6908, 4
   ```

2. **`src/utils/torch_utils.py`:** Updated default arguments in `compute_band_percentiles` to `H=7300, V=6908, B=4` for consistency.

3. **`src/plot_results.py`:** Updated evaluation and visualization utilities from legacy binary anomaly detection to 24/25-class semantic segmentation (`0..23` model indices mapped to raw classes `1..24`, with `255` handled as `ignore_index` / `unlabeled`).

### Next Steps

1. Re-run `preextract_patches.py` to regenerate all `train`, `val`, and `test` patches in `$STORE/patches_224` with the corrected `(6908, 7300, 4)` geometry.
2. Re-run `tests/comprobar_imagen.py` and `tests/comprobar_parche.py` on the newly generated patches to confirm clean full-scene reconstruction and pixel-level mask alignment.
3. Re-evaluate baseline training runs (`MobileNetV4` and `Prithvi-EO-2.0-300M`) on the corrected dataset.
