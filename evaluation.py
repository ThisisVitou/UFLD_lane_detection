"""
UFLD Inference Script - FIXED VERSION
Run inference on images or video
Author: ThisisVitou
Date: 2025-11-23
"""

import os
import sys
import argparse
import time

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms

from model.model import UFLD


class UFLDInference:
    """UFLD inference wrapper"""
    
    def __init__(self, checkpoint_path, num_lanes=4, num_row=18, num_cell_row=200,
                 input_size=(800, 288), backbone='resnet18', device='cuda:0'):
        """
        Args:
            checkpoint_path: path to model checkpoint
            num_lanes: number of lanes
            num_row: number of row anchors
            num_cell_row: number of grid cells per row
            input_size: (width, height) tuple
            backbone: backbone network
            device: device to run on
        """
        self.device = torch.device(device)
        self.num_lanes = num_lanes
        self.num_row = num_row
        self.num_cell_row = num_cell_row
        self.input_width, self.input_height = input_size
        
        # Row anchors for CULane
        self.row_anchor = []
        start_y = 589
        end_y = 270
        step = (start_y - end_y) / (num_row - 1)
        for i in range(num_row):
            y = int(start_y - i * step)
            self.row_anchor.append(y)
        self.row_anchor = np.array(self.row_anchor)
        
        # Create model
        print('Loading model...')
        self.model = UFLD(
            num_lanes=num_lanes,
            num_row=num_row,
            num_cell_row=num_cell_row,
            input_size=input_size,
            backbone=backbone,
            pretrained=False
        )
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print('✓ Model loaded')
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Lane colors (BGR)
        self.colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 255, 255)   # Yellow
        ]
    
    def preprocess(self, img):
        """
        Preprocess image
        
        Args:
            img: numpy array [H, W, 3] BGR
        
        Returns:
            img_tensor: [1, 3, H, W]
            scale_w, scale_h: scale factors
        """
        ori_h, ori_w = img.shape[:2]
        
        # Resize
        img_resized = cv2.resize(img, (self.input_width, self.input_height))
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # To tensor
        img_tensor = self.transform(img_rgb)
        img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
        
        # Calculate scale factors
        scale_w = ori_w / self.input_width
        scale_h = ori_h / self.input_height
        
        return img_tensor, scale_w, scale_h
    
    def predict(self, img_tensor):
        """
        Run model prediction
        
        Args:
            img_tensor: [1, 3, H, W]
        
        Returns:
            lanes: list of lanes, each lane is [(x, y), ...]
        """
        with torch.no_grad():
            img_tensor = img_tensor.to(self.device)
            cls_pred, exist_pred = self.model(img_tensor)
            
            # Get predictions
            pred_cells = torch.argmax(cls_pred[0], dim=1)  # [num_row, num_lanes]
            exist_prob = torch.sigmoid(exist_pred[0])  # [num_lanes]
            
            lanes = []
            
            for lane_idx in range(self.num_lanes):
                # Check if lane exists
                if exist_prob[lane_idx] < 0.5:
                    lanes.append([])
                    continue
                
                lane_points = []
                
                for row_idx in range(self.num_row):
                    cell_idx = pred_cells[row_idx, lane_idx].item()
                    
                    # 0 means no lane
                    if cell_idx == 0:
                        continue
                    
                    # Convert grid cell to x coordinate
                    x = (cell_idx - 1) * self.input_width / self.num_cell_row
                    
                    # Get y coordinate from row anchor
                    y = self.row_anchor[row_idx] * self.input_height / 590.0
                    
                    lane_points.append((x, y))
                
                lanes.append(lane_points)
        
        return lanes
    
    def visualize(self, img, lanes, scale_w, scale_h):
        """
        Visualize lanes on image
        
        Args:
            img: original image
            lanes: predicted lanes
            scale_w, scale_h: scale factors
        
        Returns:
            img_vis: image with lanes drawn
        """
        img_vis = img.copy()
        
        for lane_idx, lane_points in enumerate(lanes):
            if len(lane_points) == 0:
                continue
            
            color = self.colors[lane_idx % len(self.colors)]
            
            # Scale points back to original image size
            scaled_points = []
            for x, y in lane_points:
                x_scaled = int(x * scale_w)
                y_scaled = int(y * scale_h)
                scaled_points.append((x_scaled, y_scaled))
            
            # Draw lane
            for i in range(len(scaled_points) - 1):
                cv2.line(img_vis, scaled_points[i], scaled_points[i+1], color, 3)
            
            # Draw points
            for pt in scaled_points:
                cv2.circle(img_vis, pt, 5, color, -1)
        
        return img_vis
    
    def process_image(self, img):
        """
        Process single image
        
        Args:
            img: numpy array [H, W, 3] BGR
        
        Returns:
            img_vis: image with lanes drawn
            fps: processing speed
        """
        start_time = time.time()
        
        # Preprocess
        img_tensor, scale_w, scale_h = self.preprocess(img)
        
        # Predict
        lanes = self.predict(img_tensor)
        
        # Visualize
        img_vis = self.visualize(img, lanes, scale_w, scale_h)
        
        # Calculate FPS - FIX DIVISION BY ZERO
        elapsed = time.time() - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 999.9
        
        # Draw FPS
        cv2.putText(img_vis, f'FPS: {fps:.1f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return img_vis, fps


def test_video_writer(width, height, fps):
    """Test different video codecs to find one that works"""
    print('\n🔍 Testing video codecs...')
    
    codecs_to_try = [
        ('XVID', '.avi', 'XVID (AVI)'),
        ('MJPG', '.avi', 'Motion JPEG (AVI)'),
        ('mp4v', '.mp4', 'MPEG-4 (MP4)'),
        ('avc1', '.mp4', 'H.264 (MP4)'),
        ('X264', '.mp4', 'X264 (MP4)'),
        ('H264', '.mp4', 'H264 (MP4)'),
    ]
    
    test_frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    working_codecs = []
    
    for fourcc_str, ext, name in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            test_file = f'test_codec{ext}'
            
            writer = cv2.VideoWriter(test_file, fourcc, fps, (width, height))
            
            if writer.isOpened():
                # Try to write a test frame
                success = writer.write(test_frame)
                writer.release()
                
                if success and os.path.exists(test_file):
                    file_size = os.path.getsize(test_file)
                    if file_size > 0:
                        working_codecs.append((fourcc_str, ext, name))
                        print(f'  ✓ {name} - Working')
                    else:
                        print(f'  ✗ {name} - Zero size file')
                else:
                    print(f'  ✗ {name} - Write failed')
                
                # Clean up test file
                if os.path.exists(test_file):
                    os.remove(test_file)
            else:
                print(f'  ✗ {name} - Cannot open writer')
                
        except Exception as e:
            print(f'  ✗ {name} - Error: {e}')
    
    if not working_codecs:
        print('\n⚠️  WARNING: No working codecs found!')
        print('   Trying fallback: raw AVI')
        working_codecs.append(('MJPG', '.avi', 'Motion JPEG (Fallback)'))
    
    return working_codecs


def create_video_writer(output_path, width, height, fps):
    """Create video writer with automatic codec selection"""
    
    # Test codecs
    working_codecs = test_video_writer(width, height, fps)
    
    print(f'\n📝 Creating video writer for: {output_path}')
    
    # Try each working codec
    for fourcc_str, ext, name in working_codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            
            # Adjust output path extension
            base_name = os.path.splitext(output_path)[0]
            final_path = base_name + ext
            
            writer = cv2.VideoWriter(final_path, fourcc, fps, (width, height))
            
            if writer.isOpened():
                # Test write
                test_frame = np.zeros((height, width, 3), dtype=np.uint8)
                success = writer.write(test_frame)
                
                if success:
                    print(f'✓ Using codec: {name}')
                    print(f'✓ Output: {final_path}')
                    return writer, final_path
                else:
                    writer.release()
            
        except Exception as e:
            print(f'✗ Failed with {name}: {e}')
            continue
    
    # Last resort: try without compression
    print('\n⚠️  Trying uncompressed AVI...')
    try:
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        final_path = os.path.splitext(output_path)[0] + '_uncompressed.avi'
        writer = cv2.VideoWriter(final_path, fourcc, fps, (width, height))
        
        if writer.isOpened():
            return writer, final_path
    except:
        pass
    
    return None, None


def main():
    parser = argparse.ArgumentParser(description='UFLD Inference')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--backbone', type=str, default='resnet18')
    parser.add_argument('--num_lanes', type=int, default=4)
    parser.add_argument('--num_row', type=int, default=18)
    parser.add_argument('--num_cell_row', type=int, default=200)
    parser.add_argument('--img_width', type=int, default=800)
    parser.add_argument('--img_height', type=int, default=288)
    
    # Input/Output
    parser.add_argument('--source', type=str, required=True,
                       help='Image file, video file, or camera (0)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file (optional)')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda:0')
    
    # Video processing options
    parser.add_argument('--no_display', action='store_true',
                       help='Do not display video (faster processing)')
    parser.add_argument('--save_interval', type=int, default=1,
                       help='Save every Nth frame (1=all frames)')
    
    args = parser.parse_args()
    
    print('='*80)
    print('UFLD Inference')
    print('='*80)
    print(f'Checkpoint: {args.checkpoint}')
    print(f'Source: {args.source}')
    print(f'Device: {args.device}')
    print('='*80)
    
    # Create inference engine
    inference = UFLDInference(
        checkpoint_path=args.checkpoint,
        num_lanes=args.num_lanes,
        num_row=args.num_row,
        num_cell_row=args.num_cell_row,
        input_size=(args.img_width, args.img_height),
        backbone=args.backbone,
        device=args.device
    )
    
    # Determine source type
    if args.source.isdigit():
        # Camera
        source = int(args.source)
        is_video = True
    elif os.path.isfile(args.source):
        if args.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            # Image
            is_video = False
        else:
            # Video
            source = args.source
            is_video = True
    else:
        print(f'ERROR: Invalid source: {args.source}')
        sys.exit(1)
    
    if not is_video:
        # Process image
        print('\nProcessing image...')
        img = cv2.imread(args.source)
        if img is None:
            print(f'ERROR: Failed to load image: {args.source}')
            sys.exit(1)
        
        img_vis, fps = inference.process_image(img)
        
        print(f'Processing speed: {fps:.1f} FPS')
        
        # Save or display
        if args.output:
            cv2.imwrite(args.output, img_vis)
            print(f'✓ Saved to {args.output}')
        else:
            cv2.imshow('UFLD Detection', img_vis)
            print('Press any key to exit...')
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    else:
        # Process video
        print('\nProcessing video...')
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f'ERROR: Failed to open video: {source}')
            sys.exit(1)
        
        # Get video properties
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f'Input: {width}x{height} @ {fps_in:.1f} FPS')
        print(f'Total frames: {total_frames}')
        
        # Create video writer if output specified
        out = None
        output_path = None
        
        if args.output:
            out, output_path = create_video_writer(args.output, width, height, fps_in)
            
            if out is None:
                print('\n❌ ERROR: Could not create video writer!')
                print('   Continuing without saving (display only)...')
                args.output = None
            else:
                args.output = output_path
        
        frame_count = 0
        saved_count = 0
        total_fps = []
        
        print('\n' + '='*80)
        if args.output:
            print('🎬 Processing and saving video...')
            print('   This will take a while. Please be patient!')
        else:
            print('🎬 Processing video (display only)...')
            print('   Press Q to quit')
        print('='*80 + '\n')
        
        try:
            pbar_update_interval = max(1, total_frames // 100)  # Update progress bar 100 times
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                try:
                    frame_vis, fps = inference.process_image(frame)
                    total_fps.append(fps)
                except Exception as e:
                    print(f'\n⚠️  Error processing frame {frame_count}: {e}')
                    frame_vis = frame
                
                frame_count += 1
                
                # Save frame
                if out is not None and frame_count % args.save_interval == 0:
                    success = out.write(frame_vis)
                    if success:
                        saved_count += 1
                    elif saved_count == 0:
                        print('\n⚠️  WARNING: Failed to write first frame!')
                        print('   Video writer may not be working properly.')
                
                # Progress indicator
                if frame_count % pbar_update_interval == 0 or frame_count == 1:
                    progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                    avg_fps = np.mean(total_fps) if total_fps else 0
                    eta_seconds = (total_frames - frame_count) / avg_fps if avg_fps > 0 else 0
                    eta_min = eta_seconds / 60
                    
                    print(f'\r📊 Progress: {frame_count}/{total_frames} ({progress:.1f}%) | '
                          f'Avg FPS: {avg_fps:.1f} | ETA: {eta_min:.1f}min | '
                          f'Saved: {saved_count} frames', end='', flush=True)
                
                # Display (if not disabled)
                if not args.no_display and args.output is None:
                    cv2.imshow('UFLD Detection', frame_vis)
                    
                    # Check for quit
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print('\n\n⚠️  User interrupted! Saving processed frames...')
                        break
        
        except KeyboardInterrupt:
            print('\n\n⚠️  Keyboard interrupt! Saving processed frames...')
        
        except Exception as e:
            print(f'\n\n❌ ERROR during processing: {e}')
            import traceback
            traceback.print_exc()
        
        finally:
            # Cleanup
            print('\n\n🔄 Cleaning up...')
            cap.release()
            
            if out is not None:
                print('💾 Flushing video writer...')
                out.release()
                time.sleep(0.5)  # Give time for file to be written
            
            cv2.destroyAllWindows()
        
        # Stats
        print('\n' + '='*80)
        print('📊 Processing Complete!')
        print('='*80)
        
        avg_fps = np.mean(total_fps) if total_fps else 0
        print(f'Processed frames: {frame_count}/{total_frames}')
        print(f'Saved frames: {saved_count}')
        print(f'Average processing FPS: {avg_fps:.1f}')
        print(f'Processing time: {(frame_count/avg_fps)/60:.1f} minutes' if avg_fps > 0 else 'N/A')
        
        if args.output:
            # Verify output file
            if os.path.exists(args.output):
                file_size = os.path.getsize(args.output) / (1024**2)  # MB
                print(f'\n✅ Output saved: {args.output}')
                print(f'   File size: {file_size:.2f} MB')
                
                # Verify with OpenCV
                print('\n🔍 Verifying output video...')
                test_cap = cv2.VideoCapture(args.output)
                if test_cap.isOpened():
                    output_frames = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    output_fps = test_cap.get(cv2.CAP_PROP_FPS)
                    test_cap.release()
                    
                    print(f'   Output frames: {output_frames}')
                    print(f'   Output FPS: {output_fps:.1f}')
                    
                    if output_frames < frame_count * 0.9:  # Allow 10% loss
                        print(f'\n⚠️  WARNING: Output has significantly fewer frames!')
                        print(f'   Expected: {frame_count}, Got: {output_frames}')
                        print('   Some frames may have been dropped.')
                    else:
                        print('\n✅ Video verification passed!')
                else:
                    print('   ⚠️  Could not open output file for verification')
            else:
                print(f'\n❌ ERROR: Output file was not created: {args.output}')
        
        print('='*80)


if __name__ == '__main__':
    main()