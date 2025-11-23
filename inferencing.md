# UFLD Inference Guide

Complete guide for running lane detection inference using the UFLD model.

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Parameters](#parameters)
- [Troubleshooting](#troubleshooting)
- [Performance Tips](#performance-tips)

---

## Overview

The `evaluation.py` script provides an easy-to-use interface for running UFLD lane detection on:
- Single images
- Video files
- Live camera feed

**Features:**
- Real-time FPS display
- Multiple lane visualization with color coding
- Support for both GPU and CPU inference
- Configurable model parameters
- Video output support

---

## Requirements

### System Requirements

- Python 3.7+
- CUDA-compatible GPU (recommended) or CPU
- 4GB+ RAM
- Webcam (optional, for live inference)

### Python Dependencies

```bash
torch>=1.7.0
torchvision>=0.8.0
numpy
opencv-python
```

---

## Installation

1. **Clone the repository** (if not already done):
   ```bash
   git clone <your-repo-url>
   cd <repo-directory>
   ```

2. **Install dependencies**:
   ```bash
   pip install torch torchvision numpy opencv-python
   ```

3. **Download or train a model checkpoint**:
   - Place your `.pth` checkpoint file in a known location
   - Example: `checkpoints/best_model.pth`

---

## Quick Start

### Run on a Single Image

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source test_images/road.jpg
```

### Run on a Video File

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source test_videos/highway.mp4 \
    --output output_videos/result.mp4
```

### Run on Webcam

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source 0
```

---

## Usage Examples

### Example 1: Process Image and Save Result

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source input/test.jpg \
    --output output/result.jpg
```

**Output:**
- Displays the image with detected lanes
- Saves the visualization to `output/result.jpg`
- Shows processing FPS in console

### Example 2: Process Video with Custom Parameters

```bash
python evaluation.py \
    --checkpoint checkpoints/culane_resnet34.pth \
    --source videos/dashcam.mp4 \
    --output videos/detected.mp4 \
    --backbone resnet34 \
    --num_lanes 4 \
    --img_width 800 \
    --img_height 288
```

### Example 3: Real-time Webcam Detection

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source 0 \
    --device cuda:0
```

**Controls:**
- Press `Q` to quit

### Example 4: CPU-only Inference

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source test.jpg \
    --device cpu
```

### Example 5: High-Resolution Processing

```bash
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source high_res_video.mp4 \
    --img_width 1600 \
    --img_height 320 \
    --num_cell_row 400
```

---

## Parameters

### Required Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--checkpoint` | Path to model checkpoint file (.pth) | `checkpoints/best_model.pth` |
| `--source` | Input source (image, video, or camera) | `test.jpg`, `video.mp4`, `0` |

### Optional Parameters

#### Model Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--backbone` | `resnet18` | Backbone architecture (`resnet18`, `resnet34`, `resnet50`) |
| `--num_lanes` | `4` | Maximum number of lanes to detect |
| `--num_row` | `18` | Number of row anchors |
| `--num_cell_row` | `200` | Number of grid cells per row |
| `--img_width` | `800` | Input image width |
| `--img_height` | `288` | Input image height |

#### Input/Output

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--output` | `None` | Output file path (optional) |
| `--device` | `cuda:0` | Device to run on (`cuda:0`, `cpu`) |

---

## Understanding the Output

### Visual Output

The script overlays detected lanes on the input with color coding:

- **Red**: Lane 1 (typically leftmost)
- **Green**: Lane 2
- **Blue**: Lane 3
- **Yellow**: Lane 4 (typically rightmost)

### Console Output

```
================================================================================
UFLD Inference
================================================================================
Checkpoint: checkpoints/best_model.pth
Source: test.jpg
Device: cuda:0
================================================================================
Loading model...
✓ Model loaded

Processing image...
Processing speed: 45.3 FPS
✓ Saved to output/result.jpg
```

### FPS Display

- Shown in top-left corner of output
- Includes preprocessing, inference, and post-processing time
- Real-time indicator of performance

---

## File Structure

Recommended project structure:

```
project/
├── evaluation.py           # Inference script
├── model/
│   └── model.py           # Model definition
├── checkpoints/
│   ├── best_model.pth     # Trained models
│   └── culane_resnet34.pth
├── test_images/
│   ├── road1.jpg
│   └── road2.jpg
├── test_videos/
│   └── highway.mp4
└── output/
    ├── images/
    └── videos/
```

---

## Troubleshooting

### Issue: "No module named 'model'"

**Solution:** Make sure you're in the correct directory with the `model/` folder.

```bash
cd <project-root>
python evaluation.py --checkpoint ...
```

### Issue: "CUDA out of memory"

**Solutions:**
1. Reduce batch size (for video processing)
2. Use smaller input size:
   ```bash
   --img_width 640 --img_height 192
   ```
3. Switch to CPU:
   ```bash
   --device cpu
   ```

### Issue: "Failed to load image/video"

**Check:**
- File path is correct
- File format is supported (.jpg, .png, .mp4, .avi)
- File permissions

### Issue: Low FPS

**Solutions:**
1. Use GPU instead of CPU
2. Reduce input resolution
3. Use lighter backbone:
   ```bash
   --backbone resnet18
   ```
4. Close other GPU-intensive applications

### Issue: Camera not opening

**Solutions:**
1. Try different camera index:
   ```bash
   --source 0  # or 1, 2, etc.
   ```
2. Check camera permissions
3. Test with:
   ```bash
   python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"
   ```

---

## Performance Tips

### Maximize Speed

1. **Use GPU**: Always use CUDA if available
   ```bash
   --device cuda:0
   ```

2. **Optimize resolution**: Balance between accuracy and speed
   ```bash
   --img_width 800 --img_height 288  # Good balance
   --img_width 640 --img_height 192  # Faster
   ```

3. **Use lighter backbone**:
   ```bash
   --backbone resnet18  # Fastest
   --backbone resnet34  # Balanced
   --backbone resnet50  # Most accurate
   ```

### Maximize Accuracy

1. **Higher resolution**:
   ```bash
   --img_width 1600 --img_height 320
   ```

2. **More grid cells**:
   ```bash
   --num_cell_row 400
   ```

3. **Deeper backbone**:
   ```bash
   --backbone resnet50
   ```

### Expected Performance

| Configuration | GPU (RTX 3090) | GPU (GTX 1080) | CPU |
|---------------|----------------|----------------|-----|
| ResNet18 (800×288) | ~150 FPS | ~80 FPS | ~5 FPS |
| ResNet34 (800×288) | ~100 FPS | ~50 FPS | ~3 FPS |
| ResNet50 (800×288) | ~70 FPS | ~35 FPS | ~2 FPS |

*Note: Actual performance varies by system*

---

## Advanced Usage

### Batch Processing Multiple Images

Create a bash script `batch_process.sh`:

```bash
#!/bin/bash

CHECKPOINT="checkpoints/best_model.pth"
INPUT_DIR="test_images"
OUTPUT_DIR="output_images"

mkdir -p $OUTPUT_DIR

for img in $INPUT_DIR/*.jpg; do
    filename=$(basename "$img")
    python evaluation.py \
        --checkpoint $CHECKPOINT \
        --source "$img" \
        --output "$OUTPUT_DIR/$filename"
done
```

Run:
```bash
chmod +x batch_process.sh
./batch_process.sh
```

### Using as a Python Module

```python
from evaluation import UFLDInference
import cv2

# Initialize
inference = UFLDInference(
    checkpoint_path='checkpoints/best_model.pth',
    num_lanes=4,
    device='cuda:0'
)

# Process single image
img = cv2.imread('test.jpg')
img_vis, fps = inference.process_image(img)

# Save result
cv2.imwrite('result.jpg', img_vis)
print(f'FPS: {fps:.1f}')
```

### Custom Visualization

Modify the `colors` in the `UFLDInference` class:

```python
# In evaluation.py, line ~95
self.colors = [
    (0, 0, 255),      # Red
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta (for more lanes)
    (255, 255, 0)     # Cyan
]
```

---

## FAQ

### Q: What input formats are supported?

**A:** 
- **Images**: .jpg, .jpeg, .png, .bmp
- **Videos**: .mp4, .avi, .mov, .mkv (any format OpenCV supports)
- **Camera**: Integer index (0, 1, 2, ...)

### Q: Can I detect more than 4 lanes?

**A:** Yes, use `--num_lanes` parameter:
```bash
--num_lanes 6
```
Make sure your model was trained with the same number of lanes.

### Q: How do I know which checkpoint to use?

**A:** Use the checkpoint from your training that had:
- Best validation accuracy
- Best F1 score
- Usually named `best_model.pth` or similar

### Q: Can I run this on Raspberry Pi?

**A:** Yes, but use CPU mode and expect lower FPS:
```bash
--device cpu --img_width 640 --img_height 192
```

### Q: How accurate is the detection?

**A:** Depends on:
- Model training quality
- Input image quality
- Lighting conditions
- Road type similarity to training data

---

## Examples with Screenshots

### Example Output Structure

```
Input Image (test.jpg)
          ↓
    [UFLD Model]
          ↓
Output Visualization
- Colored lane lines
- FPS counter
- Lane points marked
```

### Interpreting Results

- **Solid lines**: High confidence detection
- **Gaps in lines**: Lower confidence in that region
- **Missing lanes**: Model couldn't detect lane (confidence < 50%)

---

## Support

For issues or questions:

1. Check the [Troubleshooting](#troubleshooting) section
2. Verify all dependencies are installed
3. Ensure model checkpoint is compatible
4. Check that input files exist and are readable

---

## Credits

**Author**: ThisisVitou  
**Date**: 2025-11-23  
**Model**: Ultra-Fast Lane Detection (UFLD)

---

## License

See project LICENSE file for details.

---

## Changelog

### Version 1.0 (2025-11-23)
- Initial release
- Support for image, video, and camera input
- ResNet18/34/50 backbones
- Real-time FPS display
- Configurable parameters