"""
Data Processing and Transformations for UFLD
Converts segmentation masks to row-wise grid classification labels
Author: ThisisVitou
Date: 2025-11-23
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms


class UFLDTransform:
    """
    Transform pipeline for UFLD
    Converts segmentation mask to row-wise grid labels
    """
    def __init__(self, split='train', img_size=(800, 288), cut_height=0, 
                 num_cell_row=200, num_row=18, num_lanes=4):
        """
        Args:
            split: 'train' or 'test'
            img_size: (width, height) tuple
            cut_height: pixels to crop from top (0 for CULane)
            num_cell_row: number of grid cells per row (200 for CULane)
            num_row: number of rows to sample (18 for CULane)
            num_lanes: number of lanes (4 for CULane)
        """
        self.split = split
        self.img_width, self.img_height = img_size
        self.cut_height = cut_height
        self.num_cell_row = num_cell_row
        self.num_row = num_row
        self.num_lanes = num_lanes
        
        # Generate row anchors (Y coordinates to sample)
        # For CULane 590x1640 → 288x800
        # Sample from bottom to top
        ori_img_h = 590
        self.row_anchor = self._generate_row_anchor(ori_img_h, num_row)
        
        # Normalization for ImageNet pretrained models
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        self.to_tensor = transforms.ToTensor()
    
    def _generate_row_anchor(self, ori_img_h, num_row):
        """
        Generate row anchor positions
        For CULane: sample from y=589 to y=270 (18 rows)
        """
        row_anchor = []
        start_y = ori_img_h - 1  # 589
        end_y = 270
        step = (start_y - end_y) / (num_row - 1)
        
        for i in range(num_row):
            y = int(start_y - i * step)
            row_anchor.append(y)
        
        return np.array(row_anchor)
    
    def _mask_to_lanes(self, mask):
        """
        Extract lane coordinates from segmentation mask
        
        Args:
            mask: segmentation mask [H, W], values 0-4 (0=bg, 1-4=lanes)
        
        Returns:
            lanes: list of lane coordinates, each lane is [(x, y), ...]
        """
        lanes = []
        
        for lane_id in range(1, self.num_lanes + 1):
            # Extract pixels for this lane
            lane_mask = (mask == lane_id)
            
            if not lane_mask.any():
                lanes.append([])
                continue
            
            # Get coordinates
            ys, xs = np.where(lane_mask)
            
            if len(ys) == 0:
                lanes.append([])
                continue
            
            # Sort by y coordinate
            indices = np.argsort(ys)
            xs = xs[indices]
            ys = ys[indices]
            
            # Combine into points
            points = list(zip(xs, ys))
            lanes.append(points)
        
        return lanes
    
    def _lanes_to_grid_labels(self, lanes, img_h, img_w):
        """
        Convert lane coordinates to grid classification labels
        
        Args:
            lanes: list of lanes, each is [(x, y), ...]
            img_h, img_w: image dimensions after resize
        
        Returns:
            cls_label: [num_row, num_lanes] grid cell indices
                       value = 0 to num_cell_row (0 means no lane)
        """
        # Initialize with 0 (no lane)
        cls_label = np.zeros((self.num_row, self.num_lanes), dtype=np.int64)
        
        # Scale row anchors to resized image
        scale_y = img_h / 590.0  # Original CULane height
        scaled_row_anchor = (self.row_anchor * scale_y).astype(np.int32)
        
        for lane_idx, lane_points in enumerate(lanes):
            if len(lane_points) == 0:
                continue
            
            # Convert lane points to arrays
            lane_xs = np.array([p[0] for p in lane_points])
            lane_ys = np.array([p[1] for p in lane_points])
            
            # For each row anchor, find the corresponding x coordinate
            for row_idx, anchor_y in enumerate(scaled_row_anchor):
                # Find closest points in lane to this y coordinate
                y_diffs = np.abs(lane_ys - anchor_y)
                
                # Only consider points within threshold
                threshold = 5  # pixels
                valid_indices = y_diffs < threshold
                
                if not valid_indices.any():
                    continue
                
                # Get x coordinate at this y
                closest_idx = np.argmin(y_diffs)
                x_coord = lane_xs[closest_idx]
                
                # Convert x coordinate to grid cell index
                # Grid cell: 0 to num_cell_row-1
                # Add 1 because 0 is reserved for "no lane"
                cell_idx = int(x_coord * self.num_cell_row / img_w) + 1
                cell_idx = np.clip(cell_idx, 1, self.num_cell_row)
                
                cls_label[row_idx, lane_idx] = cell_idx
        
        return cls_label
    
    def __call__(self, img, mask=None, lane_exist=None):
        """
        Apply transformations
        
        Args:
            img: numpy array [H, W, 3]
            mask: numpy array [H, W] (only for training)
            lane_exist: numpy array [num_lanes] (only for training)
        
        Returns:
            If training:
                img_tensor: [3, H, W]
                cls_label: [num_row, num_lanes]
                lane_exist: [num_lanes]
            If testing:
                img_tensor: [3, H, W]
        """
        ori_h, ori_w = img.shape[:2]
        
        # Crop top if needed
        if self.cut_height > 0:
            img = img[self.cut_height:, :, :]
            if mask is not None:
                mask = mask[self.cut_height:, :]
        
        # Data augmentation (only for training)
        if self.split == 'train' and mask is not None:
            # Random horizontal flip
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)
                # Flip lane labels: [0,1,2,3] → [3,2,1,0]
                # Swap lane IDs in mask
                mask_flipped = mask.copy()
                for i in range(1, self.num_lanes + 1):
                    mask_flipped[mask == i] = self.num_lanes - i + 1
                mask = mask_flipped
                # Flip lane_exist
                lane_exist = lane_exist[::-1].copy()
            
            # Random rotation (small angles)
            if np.random.rand() < 0.5:
                angle = np.random.uniform(-6, 6)
                h, w = img.shape[:2]
                M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
                if mask is not None:
                    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        
        # Resize
        img = cv2.resize(img, (self.img_width, self.img_height), 
                        interpolation=cv2.INTER_LINEAR)
        
        if mask is not None:
            mask = cv2.resize(mask, (self.img_width, self.img_height), 
                            interpolation=cv2.INTER_NEAREST)
            
            # Convert mask to lane coordinates
            lanes = self._mask_to_lanes(mask)
            
            # Convert lanes to grid labels
            cls_label = self._lanes_to_grid_labels(lanes, self.img_height, self.img_width)
            
            # Convert to tensor
            img_tensor = self.to_tensor(img)
            img_tensor = self.normalize(img_tensor)
            cls_label = torch.from_numpy(cls_label).long()
            lane_exist = torch.from_numpy(lane_exist).float()
            
            return img_tensor, cls_label, lane_exist
        else:
            # Test mode
            img_tensor = self.to_tensor(img)
            img_tensor = self.normalize(img_tensor)
            return img_tensor


if __name__ == '__main__':
    # Test transform
    print("Testing UFLD Transform...")
    
    # Create dummy data
    img = np.random.randint(0, 255, (590, 1640, 3), dtype=np.uint8)
    mask = np.zeros((590, 1640), dtype=np.uint8)
    
    # Add some fake lanes to mask
    mask[400:580, 500:510] = 1  # Lane 1
    mask[400:580, 700:710] = 2  # Lane 2
    mask[400:580, 900:910] = 3  # Lane 3
    mask[400:580, 1100:1110] = 4  # Lane 4
    
    lane_exist = np.array([1, 1, 1, 1], dtype=np.float32)
    
    # Create transform
    transform = UFLDTransform(
        split='train',
        img_size=(800, 288),
        cut_height=0,
        num_cell_row=200,
        num_row=18,
        num_lanes=4
    )
    
    # Apply transform
    img_tensor, cls_label, lane_exist_tensor = transform(img, mask, lane_exist)
    
    print(f"Image tensor shape: {img_tensor.shape}")
    print(f"Cls label shape: {cls_label.shape}")
    print(f"Lane exist shape: {lane_exist_tensor.shape}")
    print(f"Cls label sample (first 3 rows):\n{cls_label[:3]}")
    print(f"Cls label dtype: {cls_label.dtype}")
    print(f"Cls label range: {cls_label.min()} to {cls_label.max()}")
    
    print("\n✓ UFLD Transform test passed!")