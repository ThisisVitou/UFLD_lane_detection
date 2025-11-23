"""
Video Compression Script
Compress uncompressed AVI files to H.264 MP4
Requires ffmpeg to be installed
Author: ThisisVitou
Date: 2025-11-23
"""

import os
import sys
import argparse
import subprocess
import shutil
from pathlib import Path


def check_ffmpeg():
    """Check if ffmpeg is installed"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def get_video_info(input_file):
    """Get video information using ffprobe"""
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-count_packets',
            '-show_entries', 'stream=width,height,r_frame_rate,nb_read_packets',
            '-of', 'csv=p=0',
            input_file
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            parts = result.stdout.strip().split(',')
            if len(parts) >= 4:
                width = int(parts[0])
                height = int(parts[1])
                fps_str = parts[2]
                frames = int(parts[3])
                
                # Parse FPS (e.g., "30/1" -> 30.0)
                if '/' in fps_str:
                    num, den = fps_str.split('/')
                    fps = float(num) / float(den)
                else:
                    fps = float(fps_str)
                
                return {
                    'width': width,
                    'height': height,
                    'fps': fps,
                    'frames': frames
                }
    except:
        pass
    
    return None


def compress_video(input_file, output_file, crf=23, preset='medium', codec='libx264'):
    """
    Compress video using ffmpeg
    
    Args:
        input_file: Input video path
        output_file: Output video path
        crf: Constant Rate Factor (0-51, lower=better quality, 23=default)
        preset: Encoding preset (ultrafast, fast, medium, slow, veryslow)
        codec: Video codec (libx264, libx265, h264_nvenc)
    
    Returns:
        success: bool
    """
    
    print(f'\n🎬 Compressing video...')
    print(f'   Input:  {input_file}')
    print(f'   Output: {output_file}')
    print(f'   Codec:  {codec}')
    print(f'   CRF:    {crf}')
    print(f'   Preset: {preset}')
    print()
    
    # Build ffmpeg command
    cmd = [
        'ffmpeg',
        '-i', input_file,
        '-c:v', codec,
        '-crf', str(crf),
        '-preset', preset,
        '-pix_fmt', 'yuv420p',  # Better compatibility
        '-y',  # Overwrite output
        output_file
    ]
    
    try:
        # Run ffmpeg with progress
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True
        )
        
        # Print progress
        for line in process.stderr:
            if 'frame=' in line:
                print(f'\r{line.strip()}', end='', flush=True)
        
        process.wait()
        
        if process.returncode == 0:
            print('\n\n✅ Compression successful!')
            return True
        else:
            print('\n\n❌ Compression failed!')
            return False
            
    except Exception as e:
        print(f'\n\n❌ Error: {e}')
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Compress uncompressed video files using ffmpeg',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic compression (default quality)
  python compress_video.py input.avi output.mp4
  
  # High quality (lower CRF = better quality)
  python compress_video.py input.avi output.mp4 --crf 18
  
  # Fast encoding
  python compress_video.py input.avi output.mp4 --preset fast
  
  # GPU encoding (NVIDIA)
  python compress_video.py input.avi output.mp4 --codec h264_nvenc
  
  # Batch compress all AVI files
  python compress_video.py . output_dir --batch
        """
    )
    
    parser.add_argument('input', type=str,
                       help='Input video file or directory (for batch mode)')
    parser.add_argument('output', type=str,
                       help='Output video file or directory (for batch mode)')
    
    # Quality settings
    parser.add_argument('--crf', type=int, default=23,
                       help='Constant Rate Factor: 0-51, lower=better (default: 23)')
    parser.add_argument('--preset', type=str, default='medium',
                       choices=['ultrafast', 'superfast', 'veryfast', 'faster', 
                               'fast', 'medium', 'slow', 'slower', 'veryslow'],
                       help='Encoding speed (default: medium)')
    parser.add_argument('--codec', type=str, default='libx264',
                       choices=['libx264', 'libx265', 'h264_nvenc', 'hevc_nvenc'],
                       help='Video codec (default: libx264)')
    
    # Batch mode
    parser.add_argument('--batch', action='store_true',
                       help='Batch process all videos in input directory')
    
    # Options
    parser.add_argument('--delete-original', action='store_true',
                       help='Delete original file after successful compression')
    parser.add_argument('--info', action='store_true',
                       help='Show video info only, do not compress')
    
    args = parser.parse_args()
    
    # Check ffmpeg
    print('='*80)
    print('Video Compression Tool')
    print('='*80)
    
    if not check_ffmpeg():
        print('\n❌ ERROR: ffmpeg not found!')
        print('\nPlease install ffmpeg:')
        print('  Windows: Download from https://ffmpeg.org/download.html')
        print('           Or use: winget install ffmpeg')
        print('  Linux:   sudo apt install ffmpeg')
        print('  Mac:     brew install ffmpeg')
        sys.exit(1)
    
    print('✅ ffmpeg found\n')
    
    # Info mode
    if args.info:
        if os.path.isfile(args.input):
            info = get_video_info(args.input)
            if info:
                print(f'Video: {args.input}')
                print(f'  Resolution: {info["width"]}x{info["height"]}')
                print(f'  FPS: {info["fps"]:.2f}')
                print(f'  Frames: {info["frames"]}')
                print(f'  Size: {os.path.getsize(args.input)/(1024**2):.2f} MB')
            else:
                print('❌ Could not read video info')
        return
    
    # Batch mode
    if args.batch:
        if not os.path.isdir(args.input):
            print(f'❌ ERROR: Input must be a directory for batch mode: {args.input}')
            sys.exit(1)
        
        if not os.path.exists(args.output):
            os.makedirs(args.output)
        elif not os.path.isdir(args.output):
            print(f'❌ ERROR: Output must be a directory for batch mode: {args.output}')
            sys.exit(1)
        
        # Find all video files
        video_extensions = ['.avi', '.mp4', '.mov', '.mkv', '.flv', '.wmv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(Path(args.input).glob(f'*{ext}'))
        
        if not video_files:
            print(f'❌ No video files found in {args.input}')
            sys.exit(1)
        
        print(f'📁 Found {len(video_files)} video files')
        print()
        
        success_count = 0
        
        for i, input_path in enumerate(video_files, 1):
            print(f'\n[{i}/{len(video_files)}] Processing: {input_path.name}')
            
            # Create output path
            output_name = input_path.stem + '_compressed.mp4'
            output_path = Path(args.output) / output_name
            
            # Compress
            success = compress_video(
                str(input_path),
                str(output_path),
                crf=args.crf,
                preset=args.preset,
                codec=args.codec
            )
            
            if success:
                success_count += 1
                
                # Show size comparison
                input_size = input_path.stat().st_size / (1024**2)
                output_size = output_path.stat().st_size / (1024**2)
                ratio = (1 - output_size/input_size) * 100
                
                print(f'   Input size:  {input_size:.2f} MB')
                print(f'   Output size: {output_size:.2f} MB')
                print(f'   Reduction:   {ratio:.1f}%')
                
                # Delete original if requested
                if args.delete_original:
                    input_path.unlink()
                    print(f'   🗑️  Deleted original file')
        
        print(f'\n{"="*80}')
        print(f'✅ Batch processing complete!')
        print(f'   Successful: {success_count}/{len(video_files)}')
        print(f'{"="*80}')
        
        return
    
    # Single file mode
    if not os.path.isfile(args.input):
        print(f'❌ ERROR: Input file not found: {args.input}')
        sys.exit(1)
    
    # Get input info
    input_size = os.path.getsize(args.input) / (1024**2)
    info = get_video_info(args.input)
    
    if info:
        print(f'📹 Input video info:')
        print(f'   Resolution: {info["width"]}x{info["height"]}')
        print(f'   FPS: {info["fps"]:.2f}')
        print(f'   Frames: {info["frames"]}')
        print(f'   Size: {input_size:.2f} MB')
    
    # Compress
    success = compress_video(
        args.input,
        args.output,
        crf=args.crf,
        preset=args.preset,
        codec=args.codec
    )
    
    if success:
        # Show results
        output_size = os.path.getsize(args.output) / (1024**2)
        ratio = (1 - output_size/input_size) * 100
        
        print(f'\n{"="*80}')
        print(f'📊 Compression Results:')
        print(f'{"="*80}')
        print(f'Input size:  {input_size:.2f} MB')
        print(f'Output size: {output_size:.2f} MB')
        print(f'Reduction:   {ratio:.1f}%')
        print(f'Output:      {args.output}')
        print(f'{"="*80}')
        
        # Delete original if requested
        if args.delete_original:
            os.remove(args.input)
            print(f'\n🗑️  Deleted original file: {args.input}')
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()