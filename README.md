# UFLD (Ultra Fast Lane Detection) Pipeline

Complete implementation of UFLD for real-time lane detection, optimized for Jetson Nano deployment.

**Author:** ThisisVitou  
**Date:** 2025-11-23  
**Framework:** PyTorch

---

## 📋 Overview

UFLD is a fast lane detection method that uses row-wise classification instead of pixel-wise segmentation, making it **10x faster** than SCNN while maintaining good accuracy.

### Key Features
- ✅ **Ultra Fast**: 50-70 FPS on Jetson Nano (vs 5-8 FPS for SCNN)
- ✅ **Lightweight**: Same parameters as SCNN (~11M) but much faster inference
- ✅ **CULane Dataset**: Uses same dataset as SCNN
- ✅ **Easy Deployment**: TensorRT-friendly architecture
- ✅ **Mixed Precision**: FP16 training support

### Performance Comparison

| Model | RTX 3050Ti | RTX 5090 | Jetson Nano | Accuracy (F1) |
|-------|------------|----------|-------------|---------------|
| SCNN | 60 FPS | 120 FPS | **5-8 FPS** ❌ | 71-73% |
| UFLD | 90 FPS | 200 FPS | **50-70 FPS** ✅ | 68-70% |

---

## 📁 File Structure

```
ufld/
└── data_proccesing/
    ├── dataset.py      # CULane dataset loader with grid labels 
    ├── data_process.py # Transforms and row anchor generation 
    ├── dataloader.py   # DataLoader wrapper 
└── model/
    ├── model.py        # UFLD model architecture 
└── utility/
    ├── losses.py       # Loss functions (Focal, Relation) 
    ├── utils.py        # Utility functions 
├── train_fast.py       # Training script 
├── evaluate.py         # Evaluation script 
├── test.py             # Inference script 
└── README.md           # This file
```
---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n ufld python=3.9
conda activate ufld

# Install PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install opencv-python tqdm tensorboard numpy
```
### 2. Download CULane Dataset
Download from [CULane official website](https://xingangpan.github.io/projects/CULane.html) and extract to `./culane/`

Expected structure:
```
culane/
├── driver_23_30frame/
├── driver_37_30frame/
├── driver_100_30frame/
├── driver_161_90frame/
├── driver_182_30frame/
└── list/
    ├── train_gt.txt
    ├── test.txt
    └── ...
```

---

## 🎓 Training

### On RTX 3050Ti (Laptop - Quick Training)
```bash
python train_fast.py \
  --data_root /path/to/culane \
  --batch_size 16 \
  --train_samples 20000 \
  --epochs 12 \
  --lr 0.01 \
  --num_workers 2 \
  --img_width 800 \
  --img_height 288 \
  --use_amp \
  --save_dir ./checkpoints_ufld \
  --log_dir ./logs_ufld
```
#### Expected:
- Training time: ~2-3 hours
- GPU Memory: ~2GB
- Speed: ~500 iterations/min

### On RTX 5090
```bash
python train_fast.py \
  --data_root /path/to/culane \
  --batch_size 48 \
  --train_samples 88880 \
  --epochs 50 \
  --lr 0.01 \
  --num_workers 8 \
  --img_width 1640 \
  --img_height 590 \
  --use_amp \
  --save_dir ./checkpoints_ufld \
  --log_dir ./logs_ufld
```
#### Expected:
- Training time: ~6-8 hours for 50 epochs
- GPU Memory: ~8GB
- Speed: ~2000 iterations/min

---
### Training Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data_root`     | Required  | Path to CULane dataset |
| `--batch_size` | 8     | Number of validation samples |
| `--epochs`   | 12     | Number of validation samples |
| `--lr`        | 0.01        | Learning rate |
| `--img_width`     | 800       | Input image width |
| `--img_height`    | 288       | Input image height |
| `--num_row`       | 18         | Number of row anchors |
| `--num_cell_row`  | 200         | Grid cells per row |
| `--num_lanes`       | 4         | Number of lanes (CULane) |
| `--backbone`       | resnet18         | Backbone (resnet18/resnet34) |
| `--use_amp`       | True         | Use mixed precision |
| `--save_dir`       | ./checkpoints_ufld         | Save directory |
| `--log_dir`       | ./logs_ufld         | TensorBoard log directory |

---
### 📊 Monitoring Training

```bash
# Launch TensorBoard
tensorboard --logdir ./logs_ufld --port 6006

# Open browser to http://localhost:6006
```
#### Metrics logged:
- Training/Validation Loss
- Classification Loss
- Existence Loss
- Learning Rate
- GPU Memory Usage
- Batch Processing Time



---
## 📝 License

Nahh if you get in trouble with this repo, it is not my problem.

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## 📧 Contact

**Author:** ThisisVitou  
**GitHub:** [@ThisisVitou](https://github.com/ThisisVitou)

---

**Last Updated:** N/A


