"""
DataLoader creation for UFLD training
Author: ThisisVitou
Date: 2025-11-23
"""

import torch
from torch.utils.data import DataLoader

from dataset import CULaneDataset
from data_process import UFLDTransform


def create_dataloaders(data_root, batch_size=8, num_workers=4, 
                       img_size=(800, 288), cut_height=0,
                       num_cell_row=200, num_row=18, num_lanes=4):
    """
    Create training and validation dataloaders for UFLD
    
    Args:
        data_root: Path to CULane dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        img_size: (width, height) tuple
        cut_height: Pixels to crop from top
        num_cell_row: Number of grid cells per row (200 for CULane)
        num_row: Number of rows to sample (18 for CULane)
        num_lanes: Number of lanes (4 for CULane)
    
    Returns:
        train_loader: Training dataloader
        val_loader: Validation dataloader
    """
    # Training dataset
    print("Creating training dataset...")
    train_transform = UFLDTransform(
        split='train',
        img_size=img_size,
        cut_height=cut_height,
        num_cell_row=num_cell_row,
        num_row=num_row,
        num_lanes=num_lanes
    )
    train_dataset = CULaneDataset(
        data_root=data_root,
        split='train',
        transform=train_transform
    )
    
    # Create validation split (use first 1000 samples)
    print("Creating validation dataset...")
    val_transform = UFLDTransform(
        split='train',  # Use train split but no augmentation for val
        img_size=img_size,
        cut_height=cut_height,
        num_cell_row=num_cell_row,
        num_row=num_row,
        num_lanes=num_lanes
    )
    val_dataset = CULaneDataset(
        data_root=data_root,
        split='train',
        transform=val_transform
    )
    
    # Use subset for validation
    val_size = min(1000, len(val_dataset))
    val_dataset.data_list = val_dataset.data_list[:val_size]
    
    # Remove validation samples from training
    train_dataset.data_list = train_dataset.data_list[val_size:]
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test dataloader
    print("Testing UFLD DataLoader...")
    
    # Change this to your CULane path
    data_root = 'D:\\code\\detection_lane\\culane'
    
    train_loader, val_loader = create_dataloaders(
        data_root=data_root,
        batch_size=8,
        num_workers=2,
        img_size=(800, 288),
        cut_height=0,
        num_cell_row=200,
        num_row=18,
        num_lanes=4
    )
    
    print(f"\nTraining batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Test loading one batch
    print("\nLoading first training batch...")
    for imgs, cls_labels, lane_exist in train_loader:
        print(f"Images shape: {imgs.shape}")           # [8, 3, 288, 800]
        print(f"Cls labels shape: {cls_labels.shape}") # [8, 18, 4]
        print(f"Lane exist shape: {lane_exist.shape}") # [8, 4]
        print(f"Images dtype: {imgs.dtype}")
        print(f"Cls labels dtype: {cls_labels.dtype}")
        print(f"Lane exist dtype: {lane_exist.dtype}")
        print(f"Cls labels range: {cls_labels.min()} to {cls_labels.max()}")
        break
    
    print("\n✓ UFLD DataLoader test passed!")