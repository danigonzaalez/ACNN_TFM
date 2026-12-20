# Semantic Segmentation on GF-2 Satellite Imagery

Dense semantic segmentation pipeline for 16-bit raw multispectral satellite imagery from **GF-2** (*FiveBillionPixels*, 4 bands, 24 classes + unlabeled pixels mapped to `ignore_index=255`), designed to compare **FPN-MobileNetV4** and **Prithvi-EO-V2-300 (`UperNetDecoder`)** as baselines for upcoming knowledge distillation experiments.

---

## 1. Environment Setup

On the cluster, activate your configured environment (e.g., `env_tfm`), or create a local virtual environment. On FT3, it is recommended to create it in the `$STORE` directory to avoid quota issues.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

To deactivate the environment when finished:

```bash
deactivate
```

## 2. Install Requirements

With the virtual environment activated, install or verify the required dependencies (including PyTorch with CUDA support, segmentation-models-pytorch, and `terratorch==0.99.7` for Prithvi):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements_TFM.txt
```

## 3. Configuration (`config.json`)

The `config.json` file centralizes dataset paths, train/validation split proportions, shared training parameters, and model-specific settings:

```json
{
    "EXP_NUMBER": 1,
    "models": ["mobilenetv4"],
    "train_dir": "/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/train_16bit_raw",
    "train_gt_dir": "/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/train_grayscale_masks",
    "test_dir": "/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/test_16bit_raw",
    "test_gt_dir": "/mnt/lustre/scratch/nlsas/home/usc/ci/dgf/FiveBillionPixels/test_grayscale_masks",
    "PATCHES_DIR": "$STORE/patches_224",
    "SAMPLES": [0.9, 0.1],
    "EPOCHS": 50,
    "BATCH_SIZE": 64,
    "PATCH_SIZE": 224,
    "PATIENCE": 20,
    "ADA": 3,
    "OUTPUTDIR": "./results/mobilenetv4_baseline/",

    "MOBILENETV4_EPOCHS": 100,
    "MOBILENETV4_BATCH_SIZE": 64,
    "MOBILENETV4_LR": 0.0001,
    "MOBILENETV4_WEIGHT_DECAY": 0.0001,

    "PRITHVI_EPOCHS": 50,
    "PRITHVI_BATCH_SIZE": 64,
    "PRITHVI_LR": 0.0001,
    "PRITHVI_WEIGHT_DECAY": 0.1,
    "DECODER_CHANNELS": 256,
    "BANDS": ["RED", "GREEN", "BLUE", "NIR_NARROW"],
    "NECK_INDICES": [5, 11, 17, 23],
    "HEAD_DROPOUT": 0.1
}
```

## 4. Execution

Run the pipeline in **two stages**: first pre-extract normalized patches (`*_img.npy` and `*_mask.npy`) and per-band training percentiles (`metadata.json`) into `$STORE`, and then launch model training runs.

### Step 1: Pre-extract Patches ($STORE)

Before training, generate the pre-extracted patches required by the training dataloaders:

```bash
python preextract_patches.py --config config.json
```

Or via Slurm:

```bash
sbatch run_preextract.sh
```

### Step 1b (Optional): Generate Stratified Training Subsets

For low-data regime experiments (e.g., 10%, 25%, and 50% of the training data), generate nested stratified subsets of the pre-extracted training patches. Each patch is stratified by its rarest present class to preserve the original per-class pixel distribution without duplicating `.npy` files on disk:

```bash
python create_stratified_subsets.py
```

Or via Slurm:

```bash
sbatch run_subsets.sh
```

### Step 2: Train Models

Once patch pre-extraction completes, run training locally or on a compute node:

```bash
python main.py --config config.json
```

You can also override the model list from the command line:

```bash
python main.py --config config.json --models mobilenetv4
```

Or submit training jobs via Slurm (for GPU training runs, e.g., NVIDIA A100):

```bash
sbatch --job-name=mobilenetv4 run_job.sh config.json
```

**Note:** Make sure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is exported in your launch script when training with small batch sizes and large spatial dimensions

### Step 3: Plot Results & Reconstruct Test Predictions (`plot_results.py`)

Use `plot_results.py` (from `src/` with your virtual environment active) to plot evaluation metrics from a results JSON, compare individual patch masks, or run patch-wise inference on a full test scene. The script can stitch the predicted patches together, crop padding back to the original `(V, H)` dimensions, and optionally save the ground truth map independently.

#### A. Plot segmentation metrics and per-class accuracy from JSON

```bash
python plot_results.py \
  --filename ./results/mobilenetv4_baseline/results_<timestamp>.json \
  --config config.json
```

#### B. Reconstruct a full test image by running inference on all its patches

```bash
python plot_results.py \
  --patches_dir "$STORE/patches_224/test" \
  --test_img_idx 0 \
  --checkpoint "./results/mobilenetv4_baseline/model_mobilenetv4_exp1.ckpt" \
  --model mobilenetv4 \
  --batch_size 64 \
  --full_pred_out "./results/mobilenetv4_baseline/test_img000_pred.png" \
  --full_gt_out "./results/mobilenetv4_baseline/test_img000_gt.png" \
  --full_rgb_out "./results/mobilenetv4_baseline/test_img000_rgb.png"
```

Output arguments:

- `--full_pred_out`: saves the full reconstructed prediction map, with padding removed.
- `--full_gt_out`: optional; saves the reconstructed ground truth map in a separate PNG file for side-by-side inspection.
- `--full_rgb_out`: optional; saves the reconstructed RGB preview from the input patches.

#### C. Compare a single predicted patch against ground truth and RGB

```bash
python plot_results.py \
  --pred path/to/pred_patch.npy \
  --gt "$STORE/patches_224/test/img000_p0050_mask.npy" \
  --rgb "$STORE/patches_224/test/img000_p0050_img.npy" \
  --vis_out "./results/patch_050_comparison.png"
```

## 5. Outputs & Tracking

- Pre-extracted patches & percentile metadata: `$STORE/patches_1024/` (or configured `PATCHES_DIR`)
- Per-model/experiment logs: `log/results_<model>_<timestamp>.txt`
- Slurm job logs: `logs_slurm/` (depending on your `run_job.sh` configuration)
- Global metrics (JSON), checkpoints, and learning curves: `results/` (or the path specified in `OUTPUTDIR`)
- Technical notes and change logs: `docs/`
