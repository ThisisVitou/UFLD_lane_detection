# UFLD Video Processing Guide

Complete guide for processing videos with UFLD lane detection on Windows.

## Overview

Due to OpenCV codec limitations on Windows, we use a **two-step workflow**:

1. **Step 1**: Process video with UFLD → Save as uncompressed AVI
2. **Step 2**: Compress AVI to H.264 MP4 using ffmpeg

This ensures maximum compatibility and quality.

---

## Quick Start

### Step 1: Install ffmpeg

**Option A: Using winget (Windows 10/11)**
```powershell
winget install ffmpeg
```

**Option B: Manual installation**
1. Download from: https://ffmpeg.org/download.html#build-windows
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to PATH
4. Restart terminal

**Verify installation:**
```bash
ffmpeg -version
```

### Step 2: Process Video

```bash
# Process with UFLD (creates uncompressed AVI)
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source input_video.mp4 \
    --output result \
    --no_display

# Output will be: result_uncompressed.avi
```

### Step 3: Compress Video

```bash
# Compress to MP4
python compress_video.py result_uncompressed.avi result.mp4

# Output: result.mp4 (much smaller!)
```

---

## Complete Workflow

### Processing a Single Video

```bash
# Step 1: Process with UFLD
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source dashcam.mp4 \
    --output dashcam_detected \
    --no_display

# This creates: dashcam_detected_uncompressed.avi (large file ~1GB)

# Step 2: Compress
python compress_video.py \
    dashcam_detected_uncompressed.avi \
    dashcam_detected.mp4

# Final output: dashcam_detected.mp4 (small file ~50MB)

# Step 3 (Optional): Delete uncompressed file
del dashcam_detected_uncompressed.avi
```

### Automated Workflow (One Command)

Create `process_video.bat`:

```batch
@echo off
echo ======================================
echo UFLD Video Processing Pipeline
echo ======================================

set INPUT=%1
set CHECKPOINT=%2
set OUTPUT=%3

if "%INPUT%"=="" (
    echo Usage: process_video.bat input.mp4 checkpoint.pth output
    exit /b 1
)

if "%CHECKPOINT%"=="" (
    set CHECKPOINT=checkpoints/best_model.pth
)

if "%OUTPUT%"=="" (
    set OUTPUT=output
)

echo Input: %INPUT%
echo Checkpoint: %CHECKPOINT%
echo Output: %OUTPUT%.mp4
echo.

echo [1/3] Processing with UFLD...
python evaluation.py ^
    --checkpoint %CHECKPOINT% ^
    --source %INPUT% ^
    --output %OUTPUT% ^
    --no_display

if errorlevel 1 (
    echo ERROR: UFLD processing failed!
    exit /b 1
)

echo.
echo [2/3] Compressing video...
python compress_video.py ^
    %OUTPUT%_uncompressed.avi ^
    %OUTPUT%.mp4 ^
    --delete-original

if errorlevel 1 (
    echo ERROR: Compression failed!
    exit /b 1
)

echo.
echo [3/3] Complete!
echo Output: %OUTPUT%.mp4
```

Usage:
```bash
# Basic
process_video.bat input.mp4

# With custom checkpoint
process_video.bat input.mp4 checkpoints/resnet34.pth

# With custom output name
process_video.bat input.mp4 checkpoints/best_model.pth my_output
```

---

## Compression Options

### Quality Settings (CRF)

| CRF | Quality | File Size | Use Case |
|-----|---------|-----------|----------|
| **18** | Excellent | Large | Archival, high quality |
| **23** | Good (default) | Medium | General use ⭐ |
| **28** | Acceptable | Small | Sharing, web |
| **32** | Poor | Very small | Quick preview |

```bash
# High quality
python compress_video.py input.avi output.mp4 --crf 18

# Default quality (recommended)
python compress_video.py input.avi output.mp4 --crf 23

# Smaller file
python compress_video.py input.avi output.mp4 --crf 28
```

### Speed Presets

| Preset | Speed | Compression | CPU Usage |
|--------|-------|-------------|-----------|
| **ultrafast** | Very fast | Poor | Low |
| **fast** | Fast | Good | Medium |
| **medium** | Moderate (default) | Better | Medium ⭐ |
| **slow** | Slow | Best | High |
| **veryslow** | Very slow | Best | Very high |

```bash
# Fast encoding (for testing)
python compress_video.py input.avi output.mp4 --preset fast

# Best compression (slower)
python compress_video.py input.avi output.mp4 --preset slow
```

### GPU Acceleration (NVIDIA)

**10x faster** if you have an NVIDIA GPU:

```bash
# Check if available
ffmpeg -codecs | findstr nvenc

# Use GPU encoding
python compress_video.py input.avi output.mp4 --codec h264_nvenc
```

**GPU Comparison:**

| Method | Speed | Quality |
|--------|-------|---------|
| CPU (libx264) | 1x | Best |
| GPU (h264_nvenc) | 10x | Very good ⭐ |
| GPU (hevc_nvenc) | 8x | Excellent |

---

## Batch Processing

### Batch Process Multiple Videos

```bash
# Process all videos in a folder
python compress_video.py input_folder output_folder --batch
```

### Complete Batch Workflow

Create `batch_process.bat`:

```batch
@echo off
echo ======================================
echo Batch Video Processing
echo ======================================

set INPUT_DIR=%1
set OUTPUT_DIR=%2

if "%INPUT_DIR%"=="" (
    echo Usage: batch_process.bat input_dir output_dir
    exit /b 1
)

if "%OUTPUT_DIR%"=="" (
    set OUTPUT_DIR=output
)

mkdir %OUTPUT_DIR%\temp 2>nul

echo Step 1: Processing all videos with UFLD...
for %%f in (%INPUT_DIR%\*.mp4 %INPUT_DIR%\*.avi) do (
    echo Processing: %%~nf
    python evaluation.py ^
        --checkpoint checkpoints/best_model.pth ^
        --source "%%f" ^
        --output %OUTPUT_DIR%\temp\%%~nf ^
        --no_display
)

echo.
echo Step 2: Compressing all videos...
python compress_video.py ^
    %OUTPUT_DIR%\temp ^
    %OUTPUT_DIR% ^
    --batch ^
    --delete-original

echo.
echo Complete! Output in: %OUTPUT_DIR%
rmdir %OUTPUT_DIR%\temp 2>nul
```

Usage:
```bash
batch_process.bat input_videos output_videos
```

---

## Troubleshooting

### Issue: "ffmpeg not found"

**Solution:**
1. Install ffmpeg (see Quick Start)
2. Add to PATH
3. Restart terminal
4. Verify: `ffmpeg -version`

### Issue: Uncompressed AVI is huge (1GB+)

**This is normal!** Uncompressed AVI stores raw frames.

**Size comparison:**
- Original MP4: 50 MB
- Uncompressed AVI: 1000 MB (20x larger) ✅ Expected
- Compressed MP4: 55 MB (similar to original)

**Solution:** Always compress after processing.

### Issue: Compression is slow

**Solutions:**

1. **Use faster preset:**
   ```bash
   python compress_video.py input.avi output.mp4 --preset fast
   ```

2. **Use GPU encoding:**
   ```bash
   python compress_video.py input.avi output.mp4 --codec h264_nvenc
   ```

3. **Use higher CRF (lower quality, faster):**
   ```bash
   python compress_video.py input.avi output.mp4 --crf 28
   ```

### Issue: Output video is too large

**Solutions:**

1. **Increase CRF (lower quality, smaller file):**
   ```bash
   python compress_video.py input.avi output.mp4 --crf 28
   ```

2. **Use HEVC (H.265):**
   ```bash
   python compress_video.py input.avi output.mp4 --codec libx265 --crf 28
   ```

### Issue: Output video quality is poor

**Solutions:**

1. **Decrease CRF (better quality):**
   ```bash
   python compress_video.py input.avi output.mp4 --crf 18
   ```

2. **Use slower preset:**
   ```bash
   python compress_video.py input.avi output.mp4 --preset slow
   ```

---

## Performance Tips

### Maximize Speed

```bash
# Use GPU + fast preset
python compress_video.py input.avi output.mp4 \
    --codec h264_nvenc \
    --preset fast
```

**Expected speed:**
- CPU: 30-60 FPS
- GPU: 300-600 FPS (10x faster!)

### Maximize Quality

```bash
# Use slow preset + low CRF
python compress_video.py input.avi output.mp4 \
    --crf 18 \
    --preset slow
```

### Balance (Recommended)

```bash
# Default settings are well balanced
python compress_video.py input.avi output.mp4
```

---

## Advanced Usage

### Custom FFmpeg Options

Edit `compress_video.py` to add custom options:

```python
# In compress_video function, modify cmd list:
cmd = [
    'ffmpeg',
    '-i', input_file,
    '-c:v', codec,
    '-crf', str(crf),
    '-preset', preset,
    '-pix_fmt', 'yuv420p',
    
    # ADD CUSTOM OPTIONS HERE:
    '-b:v', '5M',          # Fixed bitrate
    '-maxrate', '5M',      # Max bitrate
    '-bufsize', '10M',     # Buffer size
    '-g', '60',            # GOP size
    '-bf', '2',            # B-frames
    
    '-y',
    output_file
]
```

### Two-Pass Encoding (Best Quality)

For highest quality at target file size:

```bash
# First pass
ffmpeg -i input.avi -c:v libx264 -b:v 5M -pass 1 -f null NUL

# Second pass
ffmpeg -i input.avi -c:v libx264 -b:v 5M -pass 2 output.mp4
```

### Extract Specific Segment

```bash
# Extract 30 seconds starting at 1:00
ffmpeg -ss 00:01:00 -i input.mp4 -t 30 -c copy output.mp4
```

---

## Disk Space Management

### Estimate Space Needed

For a 1-minute video at 1080p@30fps:

| Stage | Size | Duration |
|-------|------|----------|
| Original MP4 | 50 MB | Instant |
| Uncompressed AVI | 1000 MB | 2-5 min (processing) |
| Compressed MP4 | 55 MB | 1-2 min (compression) |

**Total peak space needed:** ~1100 MB (original + uncompressed)

### Automatic Cleanup

Use `--delete-original` flag:

```bash
python compress_video.py input.avi output.mp4 --delete-original
```

This deletes the uncompressed AVI after successful compression.

---

## Quality Comparison

### Visual Quality Guide

**CRF 18 (Excellent - 100 MB)**
- Indistinguishable from source
- Use for: Archival, professional work

**CRF 23 (Good - 50 MB) ⭐ Recommended**
- Excellent quality
- Small file size
- Use for: General purpose

**CRF 28 (Acceptable - 25 MB)**
- Visible compression
- Very small file
- Use for: Sharing, streaming

**CRF 32 (Poor - 15 MB)**
- Noticeable artifacts
- Tiny file
- Use for: Quick preview only

### Codec Comparison

| Codec | Quality | Speed | Compatibility | File Size |
|-------|---------|-------|---------------|-----------|
| **H.264 (libx264)** | Good | Medium | Excellent | Medium ⭐ |
| **H.265 (libx265)** | Excellent | Slow | Good | Small |
| **H.264 (nvenc)** | Good | Very fast | Excellent | Medium ⭐⭐ |
| **H.265 (hevc_nvenc)** | Excellent | Fast | Good | Small |

**Recommendation:** Use `h264_nvenc` if you have NVIDIA GPU, otherwise `libx264`.

---

## Examples

### Example 1: Quick Processing (Low Quality)

```bash
# Fast processing + fast compression
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source video.mp4 \
    --output result \
    --no_display \
    --save_interval 2

python compress_video.py \
    result_uncompressed.avi \
    result.mp4 \
    --crf 28 \
    --preset fast \
    --delete-original

# Total time: ~3 minutes for 1-minute video
```

### Example 2: High Quality Processing

```bash
# Full processing + high quality compression
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source video.mp4 \
    --output result \
    --no_display

python compress_video.py \
    result_uncompressed.avi \
    result.mp4 \
    --crf 18 \
    --preset slow \
    --delete-original

# Total time: ~10 minutes for 1-minute video
```

### Example 3: GPU Accelerated

```bash
# Process + GPU compression
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source video.mp4 \
    --output result \
    --no_display

python compress_video.py \
    result_uncompressed.avi \
    result.mp4 \
    --codec h264_nvenc \
    --delete-original

# Total time: ~2 minutes for 1-minute video
```

---

## Summary

### Recommended Workflow ⭐

```bash
# 1. Process video
python evaluation.py \
    --checkpoint checkpoints/best_model.pth \
    --source input.mp4 \
    --output output \
    --no_display

# 2. Compress (with GPU if available)
python compress_video.py \
    output_uncompressed.avi \
    output.mp4 \
    --codec h264_nvenc \
    --delete-original

# Done! output.mp4 is ready
```

### Key Points

✅ **Always use `--no_display`** for faster processing  
✅ **Always compress** the uncompressed AVI  
✅ **Use GPU encoding** if available (10x faster)  
✅ **Use `--delete-original`** to save disk space  
✅ **Default settings** (CRF 23, medium preset) are good for most cases  

---

## Credits

**Author**: ThisisVitou  
**Date**: 2025-11-23  
**Tools**: UFLD + FFmpeg

---