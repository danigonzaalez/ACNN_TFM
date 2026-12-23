import os
import time
import glob
import copy
import random
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import segmentation_models_pytorch as smp

from utils.torch_utils import PreextractedPatchDataset, EarlyStopping
from utils.metrics import SegmentationMetrics
from utils.general_utils import plot_learning_curves

def main(EXP_NUMBER, config):
    print(f"* MobileNetV4 exp: {EXP_NUMBER}")

    # Directory and parameter configuration from config.json
    raw_patches_dir = config.get("PATCHES_DIR", "$STORE/patches_224")
    PATCHES_DIR = os.path.expandvars(raw_patches_dir)

    # SAMPLES format: [train_proportion, val_proportion]
    SAMPLES = config.get("SAMPLES", [0.9, 0.1])  # Default: 90% train, 10% validation

    default_epochs = config.get("EPOCHS", 50)
    EPOCHS = config.get("MOBILENETV4_EPOCHS", default_epochs)

    default_batch_size = config.get("BATCH_SIZE", 64)
    BATCH_SIZE = config.get("MOBILENETV4_BATCH_SIZE", default_batch_size)

    default_transform_flag = config.get("TRANSFORM_FLAG", False)
    TRANSFORM_FLAG = config.get("MOBILENETV4_TRANSFORM_FLAG", default_transform_flag)

    PATCH_SIZE = config.get("PATCH_SIZE", 224)
    TRAIN_SUBSET_FILE = config.get("TRAIN_SUBSET_FILE", None)
    PATIENCE = config.get("PATIENCE", 20)
    ADA = config.get("ADA", 3)
    LR = config.get("MOBILENETV4_LR", 1e-4)
    WEIGHT_DECAY = config.get("MOBILENETV4_WEIGHT_DECAY", 1e-4)
    OUTPUTDIR = config.get("OUTPUTDIR", "./results/")
    os.makedirs(OUTPUTDIR, exist_ok=True)

    # Config logging
    print(f"* Patches Directory: {PATCHES_DIR}")
    print(f"* Samples proportions: {SAMPLES}")
    print(f"* Train Subset File: {TRAIN_SUBSET_FILE}")
    print(f"* Epochs: {EPOCHS}")
    print(f"* Batch Size: {BATCH_SIZE}")
    print(f"* Patch Size: {PATCH_SIZE}")
    print(f"* Learning Rate: {LR} | Weight Decay: {WEIGHT_DECAY}")
    print(f"* Transform Flag (train): {TRANSFORM_FLAG}")
    print(f"* Early Stopping Patience: {PATIENCE}")
    print(f"* ADA (LR Scheduler): {ADA}")
    print(f"* Output Directory: {OUTPUTDIR}")

    time_start = time.time()

    # Device configuration
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    print(f"* Device: {device}")

    nclases = 24

    # Optional: read metadata.json if present to log pre-extracted percentiles and image counts
    meta_path = os.path.join(PATCHES_DIR, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r") as mf:
            meta = json.load(mf)
        print(
            f"* Metadata -> Train imgs: {meta.get('num_train_images')} | "
            f"Val imgs: {meta.get('num_val_images')} | Test imgs: {meta.get('num_test_images')}"
        )
        print(f"* Train percentiles p1: {meta.get('p_low')} | p99: {meta.get('p_high')}")

    # Instantiate Datasets and DataLoaders from pre-extracted patches
    train_patches_dir = os.path.join(PATCHES_DIR, "train")
    val_patches_dir = os.path.join(PATCHES_DIR, "val")
    test_patches_dir = os.path.join(PATCHES_DIR, "test")

    train_dataset = PreextractedPatchDataset(train_patches_dir, transform_flag=TRANSFORM_FLAG, subset_file=TRAIN_SUBSET_FILE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    if os.path.isdir(val_patches_dir) and len(os.listdir(val_patches_dir)) > 0:
        val_dataset = PreextractedPatchDataset(val_patches_dir, transform_flag=False)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    else:
        val_loader = None

    test_dataset = PreextractedPatchDataset(test_patches_dir, transform_flag=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    val_len = len(val_dataset) if val_loader is not None else 0
    print(
        f"* Split patches -> Train: {len(train_dataset)} | "
        f"Val: {val_len} | Test: {len(test_dataset)}"
    )

    # Model Definition (SMP FPN + timm MobileNetV4)
    # Using 'tu-' instructs SMP to use timm, applying features_only=True automatically.
    model = smp.FPN(
        encoder_name="tu-mobilenetv4_conv_medium",
        encoder_weights=None,      # pretrained=False
        in_channels=4,             # RGB + NIR
        classes=nclases,           # Automatic classification head included in FPN
    ).to(device)

    # Loss, optimizer, scheduler, and Early Stopping
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    if ADA == 2:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[EPOCHS // 2, (5 * EPOCHS) // 6], gamma=0.1)
    elif ADA == 3:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    elif ADA == 4:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    early_stopping = EarlyStopping(patience=PATIENCE, min_delta=0.0001)

    # Train the model
    print(f"* Training FPN-MobileNetV4, exp.{EXP_NUMBER}")
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_miou': []}

    # Initialize best model weights for saving the best model based on validation loss
    best_val_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())

    # GPU memory reset, syncronzation and training start time
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    train_start_time = time.time()
    train_time_effective = 0.0
    best_epoch = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        if ADA > 1:
            scheduler.step()

        # Dense validation phase
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_metric_calculator = SegmentationMetrics(num_classes=nclases, ignore_index=255)
            with torch.no_grad():
                for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                    inputs = inputs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)

                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    val_metric_calculator.update(outputs, labels)

            avg_val_loss = val_loss / len(val_loader)
            val_global_metrics, _ = val_metric_calculator.get_results()
            avg_val_acc = val_global_metrics["pAcc"]
            avg_val_miou = val_global_metrics["mIoU"]

            if avg_val_loss < best_val_loss - early_stopping.min_delta:
                best_val_loss = avg_val_loss
                best_model_weights = copy.deepcopy(model.state_dict())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_time_effective = time.time() - train_start_time
                best_epoch = epoch + 1

            history["val_loss"].append(avg_val_loss)
            history["val_acc"].append(avg_val_acc)
            history["val_miou"].append(avg_val_miou)

            print(
                f"  Epoch: {epoch+1:3d}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | OA: {avg_val_acc:.4f} | mIoU: {avg_val_miou:.4f}"
            )

            early_stopping(avg_val_loss)
            if early_stopping.early_stop:
                print(f"  -> Early stopping triggered at epoch {epoch+1}!")
                break
        else:
            print(f"  Epoch: {epoch+1:3d}/{EPOCHS} | Train Loss: {avg_train_loss:.4f}")

    # Finish training time and get peak GPU memory usage
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_gpu_mem_mb = 0.0

    train_time_total = time.time() - train_start_time
    if val_loader is None or best_epoch == 0:
        train_time_effective = train_time_total

    # Restore best model weights if validation was used
    if val_loader is not None:
        model.load_state_dict(best_model_weights)
        print(f"* Restored best model weights (Val Loss: {best_val_loss:.4f})")

    plot_learning_curves(history, OUTPUTDIR, EXP_NUMBER)

    # Test the model
    print(f"* Testing MobileNetV4, exp.{EXP_NUMBER}")
    model.eval()
    
    metric_calculator = SegmentationMetrics(num_classes=nclases, ignore_index=255)

    test_inference_time = 0.0
    num_test_samples = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            outputs = model(inputs)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            test_inference_time += time.perf_counter() - t0
            num_test_samples += inputs.size(0)
            
            metric_calculator.update(outputs, labels)

    test_fps = num_test_samples / test_inference_time if test_inference_time > 0 else 0.0
                
    # Fetch results
    global_metrics, per_class_metrics = metric_calculator.get_results()
    
    pAcc = global_metrics['pAcc'] * 100
    mAcc = global_metrics['mAcc'] * 100
    mIoU = global_metrics['mIoU'] * 100
    fwIoU = global_metrics['fwIoU'] * 100
    
    print(f"* Results exp.{EXP_NUMBER}:")
    print(f"  Pixel Accuracy (OA): {pAcc:.2f}%")
    print(f"  Mean Accuracy (AA):  {mAcc:.2f}%")
    print(f"  Mean IoU (mIoU):     {mIoU:.2f}%")
    print(f"  Freq Weighted IoU:   {fwIoU:.2f}%")
    print(f"  Train Time (Total):     {train_time_total:.2f} s")
    print(f"  Train Time (Effective): {train_time_effective:.2f} s (best epoch: {best_epoch})")
    print(f"  Peak GPU Memory:        {peak_gpu_mem_mb:.2f} MB")
    print(f"  Test Inference Time:    {test_inference_time:.2f} s")
    print(f"  Test Throughput (FPS):  {test_fps:.2f} patches/s")
    
    class_aa = [0.0] + (per_class_metrics['acc'] * 100).tolist()
    class_iou = [0.0] + (per_class_metrics["iou"] * 100).tolist()
    
    torch.save(model.state_dict(), os.path.join(OUTPUTDIR, f"model_mobilenetv4_exp{EXP_NUMBER}.ckpt"))
    print(f"* Model saved to {os.path.join(OUTPUTDIR, f'model_mobilenetv4_exp{EXP_NUMBER}.ckpt')}")

    time_end = time.time()
    print(f"* Total time: {time_end - time_start:.0f} s")

    segmentation_stats = {
        "mIoU": mIoU,
        "fwIoU": fwIoU,
        "train_time_total_s": train_time_total,
        "train_time_effective_s": train_time_effective,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "test_inference_time_s": test_inference_time,
        "test_fps": test_fps,
    }
    
    return (pAcc, mAcc, class_aa, segmentation_stats, class_iou)