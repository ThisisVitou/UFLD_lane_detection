# UFLD Training Guide

Complete guide for training the Ultra-Fast Lane Detection (UFLD) model on CULane dataset.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Dataset Preparation](#dataset-preparation)
- [Quick Start](#quick-start)
- [Training Parameters](#training-parameters)
- [Training Examples](#training-examples)
- [Monitoring Training](#monitoring-training)
- [Troubleshooting](#troubleshooting)
- [Advanced Training](#advanced-training)

---

## Overview

The `training.py` script provides a high-performance training pipeline for UFLD with:

- **Mixed Precision Training** (AMP) for faster training
- **Gradient Clipping** to prevent exploding gradients
- **Polynomial Learning Rate Decay**
- **TensorBoard Integration** for real-time monitoring
- **Multi-GPU Support** (single GPU in this version)
- **Checkpoint Resume** capability
- **Combined Loss Function** (Classification + Existence + Relation)

**Optimized for:**
- RTX 3050Ti (4-8GB VRAM)
- RTX 5090 (24GB+ VRAM)
- Any CUDA-compatible GPU

---

## Prerequisites

### System Requirements

**Minimum:**
- GPU: 4GB+ VRAM (RTX 3050Ti, GTX 1660)
- RAM: 16GB
- Disk Space: 50GB (for dataset + checkpoints)
- CUDA: 11.7+
- cuDNN: 8.0+

**Recommended:**
- GPU: 8GB+ VRAM (RTX 3080, RTX 4070, RTX 5090)
- RAM: 32GB+
- SSD Storage
- CUDA: 12.0+

### Software Requirements

```bash
# Python 3.7+
python --version

# PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Other dependencies
pip install opencv-python numpy tqdm tensorboard matplotlib
```

### Verify CUDA Installation

```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}')"
```

---

## Dataset Preparation

### Download CULane Dataset

1. **Official CULane Dataset**: 
   ```bash
   # Download from https://xingangpan.github.io/projects/CULane.html
   # The dataset is ~10GB
   ```

2. **Directory Structure**:
   ```
   /path/to/CULane/
   ├── driver_23_30frame/
   ├── driver_37_30frame/
   ├── driver_100_30frame/
   ├── driver_161_90frame/
   ├── driver_182_30frame/
   ├── driver_193_90frame/
   ├── laneseg_label_w16/
   └── list/
       ├── train.txt
       ├── train_gt.txt
       ├── test.txt
       └── test_gt.txt
   ```

3. **Verify Dataset**:
   ```bash
   python -c "import os; path='/path/to/CULane'; print('train.txt exists:', os.path.exists(os.path.join(path, 'list/train.txt')))"
   ```

---

## Quick Start

### Basic Training (RTX 3050Ti - 4GB VRAM)

```bash
python training.py \
    --data_root /path/to/CULane \
    --epochs 12 \
    --batch_size 8 \
    --train_samples 20000 \
    --val_samples 1000 \
    --num_workers 4 \
    --lr 0.01 \
    --backbone resnet18 \
    --use_amp \
    --save_dir ./checkpoints \
    --log_dir ./logs
```

### Fast Training (RTX 5090 - 24GB VRAM)

```bash
python training.py \
    --data_root /path/to/CULane \
    --epochs 12 \
    --batch_size 32 \
    --train_samples 88880 \
    --val_samples 9675 \
    --num_workers 8 \
    --lr 0.01 \
    --backbone resnet34 \
    --use_amp \
    --save_dir ./checkpoints \
    --log_dir ./logs
```

### Full Dataset Training

```bash
python training.py \
    --data_root /path/to/CULane \
    --epochs 50 \
    --batch_size 16 \
    --train_samples 88880 \
    --val_samples 9675 \
    --num_workers 8 \
    --lr 0.01 \
    --backbone resnet34 \
    --use_amp \
    --save_dir ./checkpoints_full \
    --log_dir ./logs_full
```

---

## Training Parameters

### Required Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--data_root` | Path to CULane dataset root | `/data/CULane` |

### Dataset Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--img_width` | `800` | Input image width (must match model) |
| `--img_height` | `288` | Input image height (must match model) |
| `--cut_height` | `0` | Pixels to cut from top (for removing sky) |
| `--train_samples` | `20000` | Number of training samples to use |
| `--val_samples` | `1000` | Number of validation samples to use |

### UFLD Model Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--num_lanes` | `4` | Maximum number of lanes to detect |
| `--num_row` | `18` | Number of row anchors (vertical sampling points) |
| `--num_cell_row` | `200` | Number of horizontal grid cells per row |
| `--backbone` | `resnet18` | Backbone architecture (`resnet18`, `resnet34`) |

### Training Hyperparameters

| Parameter | Default | Description | Notes |
|-----------|---------|-------------|-------|
| `--epochs` | `12` | Number of training epochs | 12-50 recommended |
| `--batch_size` | `8` | Batch size per GPU | Adjust based on VRAM |
| `--num_workers` | `4` | Number of data loading workers | 4-8 recommended |
| `--lr` | `0.01` | Initial learning rate | 0.01 for SGD |
| `--momentum` | `0.9` | SGD momentum | Don't change |
| `--weight_decay` | `1e-4` | L2 regularization weight | Don't change |

### Mixed Precision Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use_amp` | `True` | Enable automatic mixed precision (faster) |
| `--no_amp` | - | Disable AMP (use for debugging) |

### Loss Weights

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--cls_weight` | `1.0` | Classification loss weight (main task) |
| `--exist_weight` | `0.1` | Lane existence loss weight |
| `--relation_weight` | `0.0` | Inter-lane relation loss weight (experimental) |
| `--focal_gamma` | `2.0` | Focal loss gamma parameter |

### Checkpointing

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--save_dir` | `./test_checkpoints` | Directory to save checkpoints |
| `--log_dir` | `./test_logs` | Directory for TensorBoard logs |
| `--log_interval` | `50` | Log metrics every N batches |
| `--resume` | `None` | Path to checkpoint to resume from |
| `--pretrained` | `None` | Path to pretrained model weights |

### Hardware

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--gpu` | `0` | GPU device ID to use |

---

## Training Examples

### Example 1: Quick Test (Small Dataset)

Test your setup with minimal data:

```bash
python training.py \
    --data_root /data/CULane \
    --epochs 2 \
    --batch_size 4 \
    --train_samples 1000 \
    --val_samples 100 \
    --num_workers 2 \
    --save_dir ./test_run \
    --log_dir ./test_logs
```

**Expected:**
- 2 epochs in ~5-10 minutes
- Verify data loading and training loop work

### Example 2: Medium Training (RTX 3050Ti)

Balanced training for 4GB VRAM GPU:

```bash
python training.py \
    --data_root /data/CULane \
    --epochs 12 \
    --batch_size 8 \
    --train_samples 20000 \
    --val_samples 2000 \
    --num_workers 4 \
    --lr 0.01 \
    --backbone resnet18 \
    --use_amp \
    --save_dir ./checkpoints_medium \
    --log_dir ./logs_medium
```

**Expected:**
- ~4-6 hours total training time
- ~60-70% accuracy on validation

### Example 3: Full Training (RTX 5090)

Maximum performance with large GPU:

```bash
python training.py \
    --data_root /data/CULane \
    --epochs 50 \
    --batch_size 32 \
    --train_samples 88880 \
    --val_samples 9675 \
    --num_workers 8 \
    --lr 0.01 \
    --backbone resnet34 \
    --use_amp \
    --cls_weight 1.0 \
    --exist_weight 0.1 \
    --save_dir ./checkpoints_full \
    --log_dir ./logs_full
```

**Expected:**
- ~12-18 hours total training time
- 70-75%+ accuracy on validation

### Example 4: Resume Training

Continue from a saved checkpoint:

```bash
python training.py \
    --data_root /data/CULane \
    --resume ./checkpoints/best_model.pth \
    --epochs 20 \
    --batch_size 16 \
    --save_dir ./checkpoints_resumed \
    --log_dir ./logs_resumed
```

### Example 5: Transfer Learning

Start from pretrained weights:

```bash
python training.py \
    --data_root /data/CULane \
    --pretrained ./pretrained/culane_resnet18.pth \
    --epochs 12 \
    --batch_size 8 \
    --lr 0.001 \
    --save_dir ./checkpoints_transfer
```

**Note:** Use lower learning rate for transfer learning

### Example 6: High Resolution Training

Train with larger input size:

```bash
python training.py \
    --data_root /data/CULane \
    --img_width 1600 \
    --img_height 320 \
    --num_cell_row 400 \
    --epochs 12 \
    --batch_size 4 \
    --backbone resnet34 \
    --save_dir ./checkpoints_highres
```

**Note:** Requires more VRAM

---

## Monitoring Training

### TensorBoard

Launch TensorBoard to visualize training:

```bash
tensorboard --logdir ./logs --port 6006
```

Then open in browser: `http://localhost:6006`

**Available Metrics:**

**Training Tab:**
- `Train/Loss` - Overall training loss
- `Train/Cls_Loss` - Classification loss
- `Train/Exist_Loss` - Lane existence loss
- `Train/Relation_Loss` - Inter-lane relation loss
- `Train/LR` - Learning rate over time
- `Train/BatchTime` - Time per batch
- `Train/GPU_Memory_GB` - GPU memory usage

**Validation Tab:**
- `Val/Loss` - Overall validation loss
- `Val/Cls_Loss` - Validation classification loss
- `Val/Exist_Loss` - Validation existence loss
- `Val/Relation_Loss` - Validation relation loss

### Console Output

During training, you'll see:

```
Epoch 5/12: 100%|████████| 2500/2500 [12:34<00:00, 3.31it/s, 
    Loss=0.4523, Cls=0.4012, Exist=0.0511, LR=0.008234, 
    Time=0.30s, GPU=3.2GB]

Validation: 100%|████████| 250/250 [01:23<00:00, 3.01it/s, 
    Loss=0.5123, Cls=0.4587, Exist=0.0536]

================================================================================
Epoch 5/12 completed in 14.2 minutes
Train Loss: 0.4523 | Val Loss: 0.5123
GPU Memory Used: 3.45 GB
Elapsed time: 1.18 hours
ETA: 1.65 hours
================================================================================

✓ Checkpoint saved. Best loss: 0.5012
```

### Checkpoint Files

Training saves checkpoints in `--save_dir`:

```
checkpoints/
├── config_ufld.json          # Training configuration
├── best_model.pth            # Best validation loss model
├── latest.pth                # Latest checkpoint
├── ufld_epoch_1.pth         # Epoch checkpoints
├── ufld_epoch_2.pth
└── ...
```

**Checkpoint Contents:**
- `state_dict` - Model weights
- `optimizer` - Optimizer state
- `scheduler` - Learning rate scheduler state
- `scaler` - AMP scaler state
- `epoch` - Current epoch number
- `best_loss` - Best validation loss so far
- `args` - Training arguments

---

## Troubleshooting

### Issue: CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB
```

**Solutions:**

1. **Reduce batch size:**
   ```bash
   --batch_size 4  # or even 2
   ```

2. **Reduce image size:**
   ```bash
   --img_width 640 --img_height 192 --num_cell_row 160
   ```

3. **Use lighter backbone:**
   ```bash
   --backbone resnet18
   ```

4. **Reduce workers:**
   ```bash
   --num_workers 2
   ```

5. **Disable AMP (not recommended):**
   ```bash
   --no_amp
   ```

### Issue: Data Loading Too Slow

**Symptoms:**
- Low GPU utilization
- Long data loading time per batch

**Solutions:**

1. **Increase workers:**
   ```bash
   --num_workers 8
   ```

2. **Use SSD storage** for dataset

3. **Reduce augmentation complexity**

4. **Enable pinned memory** (already enabled by default)

### Issue: Training Not Improving

**Symptoms:**
- Loss not decreasing
- Validation loss stuck

**Solutions:**

1. **Increase learning rate:**
   ```bash
   --lr 0.02
   ```

2. **Train longer:**
   ```bash
   --epochs 50
   ```

3. **Increase dataset size:**
   ```bash
   --train_samples 88880
   ```

4. **Check data quality:**
   - Verify labels are correct
   - Check image preprocessing

5. **Adjust loss weights:**
   ```bash
   --cls_weight 1.0 --exist_weight 0.2
   ```

### Issue: Validation Loss Increases

**Symptoms:**
- Training loss decreases
- Validation loss increases (overfitting)

**Solutions:**

1. **Increase weight decay:**
   ```bash
   --weight_decay 5e-4
   ```

2. **Use more training data:**
   ```bash
   --train_samples 88880
   ```

3. **Add dropout** (requires code modification)

4. **Early stopping** (stop when val loss stops improving)

### Issue: NaN Loss

**Error:**
```
Loss = NaN
```

**Solutions:**

1. **Reduce learning rate:**
   ```bash
   --lr 0.001
   ```

2. **Enable gradient clipping** (already enabled by default)

3. **Check data normalization**

4. **Disable AMP temporarily:**
   ```bash
   --no_amp
   ```

### Issue: Resume Training Fails

**Error:**
```
KeyError: 'state_dict' or RuntimeError: size mismatch
```

**Solutions:**

1. **Check checkpoint compatibility:**
   ```bash
   python -c "import torch; ckpt=torch.load('checkpoint.pth'); print(ckpt.keys())"
   ```

2. **Use correct model parameters:**
   - Ensure `--num_lanes`, `--num_row`, `--num_cell_row` match

3. **Use `--pretrained` instead of `--resume`:**
   ```bash
   --pretrained checkpoint.pth  # Load weights only
   ```

---

## Advanced Training

### Custom Loss Weights

Experiment with different loss weights:

```bash
# Focus more on lane existence
python training.py \
    --data_root /data/CULane \
    --cls_weight 1.0 \
    --exist_weight 0.2 \
    --relation_weight 0.0

# Add relation loss
python training.py \
    --data_root /data/CULane \
    --cls_weight 1.0 \
    --exist_weight 0.1 \
    --relation_weight 0.05
```

### Learning Rate Schedule

The script uses polynomial decay by default:

```python
lr(t) = initial_lr × (1 - t/total_iterations)^0.9
```

To modify, edit `get_scheduler()` in `training.py`.

### Data Augmentation

Augmentation is controlled in `data_process.py`. Current augmentations:

- Random horizontal flip
- Random rotation (±6°)
- Color jittering
- Random affine transformation

### Multi-GPU Training

To enable multi-GPU training (requires code modification):

```python
# In training.py, after model creation
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
```

Then run:
```bash
CUDA_VISIBLE_DEVICES=0,1 python training.py --batch_size 16
```

### Mixed Precision Training Details

AMP uses:
- **fp16** for forward/backward pass (faster)
- **fp32** for loss computation and weight updates (stable)

Benefits:
- ~2x faster training
- ~50% less memory usage
- Minimal accuracy loss

To disable:
```bash
--no_amp
```

### Gradient Accumulation

For simulating larger batch sizes with limited VRAM:

```python
# Add to training.py
accumulation_steps = 4

for i, batch in enumerate(train_loader):
    loss = ...
    loss = loss / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

## Training Best Practices

### 1. Start Small

Always test with small dataset first:
```bash
--train_samples 1000 --val_samples 100 --epochs 2
```

### 2. Monitor GPU Usage

```bash
# In another terminal
watch -n 1 nvidia-smi
```

Aim for:
- GPU Utilization: 95-100%
- Memory Usage: 80-90% of available VRAM

### 3. Save Checkpoints Regularly

Checkpoints are saved automatically every epoch.

### 4. Use TensorBoard

Always monitor training curves:
```bash
tensorboard --logdir ./logs
```

### 5. Experiment Systematically

Change one parameter at a time:
1. Start with default settings
2. Adjust batch size for your GPU
3. Tune learning rate
4. Adjust loss weights
5. Try different backbones

### 6. Validate on Full Dataset

After training, validate on entire test set:
```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source test_images/
```

---

## Expected Training Times

| Configuration | GPU | Epochs | Time | Val Loss |
|---------------|-----|--------|------|----------|
| Small (20K samples) | RTX 3050Ti | 12 | 4-6h | 0.50-0.55 |
| Medium (50K samples) | RTX 3080 | 12 | 8-10h | 0.45-0.50 |
| Full (88K samples) | RTX 5090 | 50 | 12-18h | 0.35-0.40 |

*Times are approximate and vary by system*

---

## Sample Training Script

Create `train.sh` for reproducible training:

```bash
#!/bin/bash

# Configuration
DATA_ROOT="/data/CULane"
SAVE_DIR="./checkpoints_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="./logs_$(date +%Y%m%d_%H%M%S)"

# Train
python training.py \
    --data_root $DATA_ROOT \
    --epochs 12 \
    --batch_size 16 \
    --train_samples 88880 \
    --val_samples 9675 \
    --num_workers 8 \
    --lr 0.01 \
    --backbone resnet34 \
    --use_amp \
    --save_dir $SAVE_DIR \
    --log_dir $LOG_DIR \
    --gpu 0

echo "Training completed!"
echo "Model saved to: $SAVE_DIR"
echo "Logs saved to: $LOG_DIR"
```

Run:
```bash
chmod +x train.sh
./train.sh
```

---

## Next Steps

After training:

1. **Evaluate on test set:**
   ```bash
   python evaluation.py --checkpoint checkpoints/best_model.pth --source test_video.mp4
   ```

2. **Fine-tune on specific scenarios:**
   - Night driving
   - Rain/snow
   - Curved roads

3. **Export for deployment:**
   - ONNX format
   - TensorRT optimization
   - Quantization (INT8)

4. **Benchmark speed:**
   - Measure FPS on target hardware
   - Profile with different input sizes

---

## FAQ

### Q: How long should I train?

**A:** 
- Quick test: 2-5 epochs
- Good results: 12-20 epochs
- Best results: 50+ epochs

Monitor validation loss - stop when it stops improving.

### Q: What batch size should I use?

**A:**
- 4GB VRAM: batch_size = 4-8
- 8GB VRAM: batch_size = 8-16
- 12GB+ VRAM: batch_size = 16-32

Use largest batch size that fits in memory.

### Q: ResNet18 vs ResNet34?

**A:**
- **ResNet18**: Faster (150 FPS), less accurate
- **ResNet34**: Balanced (100 FPS), more accurate

Use ResNet18 for real-time applications, ResNet34 for better accuracy.

### Q: How much data do I need?

**A:**
- Minimum: 10,000 samples (quick test)
- Recommended: 50,000+ samples
- Best: Full dataset (88,880 samples)

More data = better generalization.

### Q: Can I train on CPU?

**A:** Not recommended. Training on CPU would take weeks. Use Google Colab (free GPU) if you don't have a local GPU.

### Q: Training crashes with "Killed"?

**A:** Out of RAM. Solutions:
- Reduce `--num_workers`
- Reduce `--train_samples`
- Close other applications
- Add more swap space

---

## Credits

**Author**: ThisisVitou  
**Date**: 2025-11-23  
**Model**: Ultra-Fast Lane Detection (UFLD)  
**Dataset**: CULane

---

## Support

For training issues:

1. Check [Troubleshooting](#troubleshooting) section
2. Verify dataset structure
3. Monitor GPU/RAM usage with `nvidia-smi` and `htop`
4. Check TensorBoard for training curves
5. Ensure all dependencies are installed

---

## License

See project LICENSE file for details.