"""
UFLD Inference Script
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
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1.0 / elapsed
        
        # Draw FPS
        cv2.putText(img_vis, f'FPS: {fps:.1f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return img_vis, fps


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
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # ADD THIS
        
        print(f'Input: {width}x{height} @ {fps_in:.1f} FPS')
        print(f'Total frames: {total_frames}')  # ADD THIS
        
        # Create video writer if output specified
        if args.output:
            # Try different codecs for better compatibility
            fourcc_list = [
                ('mp4v', '.mp4'),
                ('avc1', '.mp4'),  # H.264
                ('X264', '.mp4'),  # H.264
                ('MJPG', '.avi'),  # Motion JPEG
            ]
            
            out = None
            for fourcc_code, ext in fourcc_list:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
                    output_path = args.output if args.output.endswith(ext) else args.output + ext
                    out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))
                    
                    if out.isOpened():
                        print(f'✓ Using codec: {fourcc_code}')
                        args.output = output_path
                        break
                    else:
                        out.release()
                        out = None
                except:
                    continue
            
            if out is None or not out.isOpened():
                print('ERROR: Could not create video writer')
                sys.exit(1)
        else:
            out = None
        
        frame_count = 0
        total_fps = []
        
        print('Processing... (press Q to quit)')
        print('NOTE: Do NOT press Q if you want full video processing!')  # ADD THIS
        
        try:  # ADD TRY-EXCEPT
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                frame_vis, fps = inference.process_image(frame)
                total_fps.append(fps)
                
                frame_count += 1
                
                # Progress indicator  # ADD THIS
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                    print(f'\rProgress: {frame_count}/{total_frames} ({progress:.1f}%) - Avg FPS: {np.mean(total_fps):.1f}', end='', flush=True)
                
                # Write output
                if out is not None:
                    success = out.write(frame_vis)  # CHECK WRITE SUCCESS
                    if not success and frame_count == 1:
                        print('\nWARNING: Failed to write first frame!')
                
                # Display (optional for video processing)
                if args.output is None:  # Only show window if not saving
                    cv2.imshow('UFLD Detection', frame_vis)
                    
                    # Check for quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print('\n\nUser interrupted! Partial video saved.')
                        break
        
        except KeyboardInterrupt:
            print('\n\nKeyboard interrupt! Saving processed frames...')
        
        finally:  # ENSURE CLEANUP
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
                print(f'\n✓ Flushing video writer...')
            cv2.destroyAllWindows()
        
        # Stats
        avg_fps = np.mean(total_fps) if total_fps else 0
        print(f'\n✓ Processed {frame_count} frames')
        print(f'Average FPS: {avg_fps:.1f}')
        
        if args.output:
            # Verify output file
            if os.path.exists(args.output):
                file_size = os.path.getsize(args.output) / (1024**2)  # MB
                print(f'✓ Saved to {args.output} ({file_size:.2f} MB)')
                
                # Verify with OpenCV
                test_cap = cv2.VideoCapture(args.output)
                output_frames = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                test_cap.release()
                print(f'✓ Output video has {output_frames} frames')
                
                if output_frames < frame_count:
                    print(f'⚠️  WARNING: Output has fewer frames than processed! ({output_frames} vs {frame_count})')
                    print('   Try using a different codec or format.')
            else:
                print(f'ERROR: Output file not created: {args.output}')


if __name__ == '__main__':
    main()