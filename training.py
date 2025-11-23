"""
UFLD Fast Training Script
Optimized for both RTX 3050Ti and RTX 5090
Author: ThisisVitou
Date: 2025-11-23
"""

import os
import sys
import time
import argparse
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

from data_proccesing.dataset import CULaneDataset
from data_proccesing.data_process import UFLDTransform
from model.model import UFLD
from utility.loss import CombinedLoss
from utility.utils import AverageMeter, save_checkpoint, load_checkpoint



def get_optimizer(model, args):
    """Create optimizer"""
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    return optimizer


def get_scheduler(optimizer, args):
    """Create learning rate scheduler"""
    total_iters = args.epochs * args.iters_per_epoch
    lambda_poly = lambda iteration: (1 - iteration / total_iters) ** 0.9
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_poly)
    return scheduler


def train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, epoch, args, writer):
    """Train for one epoch"""
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    cls_losses = AverageMeter()
    exist_losses = AverageMeter()
    relation_losses = AverageMeter()
    
    end = time.time()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
    
    for batch_idx, (imgs, cls_labels, lane_exist) in enumerate(pbar):
        data_time.update(time.time() - end)
        
        # Move to GPU
        imgs = imgs.to(args.device, non_blocking=True)
        cls_labels = cls_labels.to(args.device, non_blocking=True)
        lane_exist = lane_exist.to(args.device, non_blocking=True)
        
        # Mixed precision forward pass
        with autocast('cuda', enabled=args.use_amp):
            cls_pred, exist_pred = model(imgs)
            loss, loss_cls, loss_exist, loss_relation = criterion(
                cls_pred, cls_labels, exist_pred, lane_exist
            )
        
        # Backward pass
        optimizer.zero_grad()
        if args.use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
        
        scheduler.step()
        
        # Update metrics
        losses.update(loss.item(), imgs.size(0))
        cls_losses.update(loss_cls.item(), imgs.size(0))
        exist_losses.update(loss_exist.item(), imgs.size(0))
        relation_losses.update(loss_relation.item(), imgs.size(0))
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{losses.avg:.4f}',
            'Cls': f'{cls_losses.avg:.4f}',
            'Exist': f'{exist_losses.avg:.4f}',
            'LR': f'{optimizer.param_groups[0]["lr"]:.6f}',
            'Time': f'{batch_time.avg:.2f}s',
            'GPU': f'{torch.cuda.memory_allocated(args.device)/1024**3:.1f}GB'
        })
        
        # TensorBoard logging
        if batch_idx % args.log_interval == 0:
            global_step = epoch * len(train_loader) + batch_idx
            writer.add_scalar('Train/Loss', losses.avg, global_step)
            writer.add_scalar('Train/Cls_Loss', cls_losses.avg, global_step)
            writer.add_scalar('Train/Exist_Loss', exist_losses.avg, global_step)
            writer.add_scalar('Train/Relation_Loss', relation_losses.avg, global_step)
            writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], global_step)
            writer.add_scalar('Train/BatchTime', batch_time.avg, global_step)
            writer.add_scalar('Train/GPU_Memory_GB', torch.cuda.memory_allocated(args.device)/1024**3, global_step)
    
    return losses.avg


def validate(model, val_loader, criterion, epoch, args, writer):
    """Validate the model"""
    model.eval()
    
    losses = AverageMeter()
    cls_losses = AverageMeter()
    exist_losses = AverageMeter()
    relation_losses = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        
        for batch_idx, (imgs, cls_labels, lane_exist) in enumerate(pbar):
            imgs = imgs.to(args.device, non_blocking=True)
            cls_labels = cls_labels.to(args.device, non_blocking=True)
            lane_exist = lane_exist.to(args.device, non_blocking=True)
            
            with autocast('cuda', enabled=args.use_amp):
                cls_pred, exist_pred = model(imgs)
                loss, loss_cls, loss_exist, loss_relation = criterion(
                    cls_pred, cls_labels, exist_pred, lane_exist
                )
            
            losses.update(loss.item(), imgs.size(0))
            cls_losses.update(loss_cls.item(), imgs.size(0))
            exist_losses.update(loss_exist.item(), imgs.size(0))
            relation_losses.update(loss_relation.item(), imgs.size(0))
            
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Cls': f'{cls_losses.avg:.4f}',
                'Exist': f'{exist_losses.avg:.4f}'
            })
    
    writer.add_scalar('Val/Loss', losses.avg, epoch)
    writer.add_scalar('Val/Cls_Loss', cls_losses.avg, epoch)
    writer.add_scalar('Val/Exist_Loss', exist_losses.avg, epoch)
    writer.add_scalar('Val/Relation_Loss', relation_losses.avg, epoch)
    
    return losses.avg


def main():
    parser = argparse.ArgumentParser(description='UFLD Fast Training')
    
    # Dataset parameters
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to CULane dataset')
    parser.add_argument('--img_width', type=int, default=800)
    parser.add_argument('--img_height', type=int, default=288)
    parser.add_argument('--cut_height', type=int, default=0)
    parser.add_argument('--train_samples', type=int, default=20000)
    parser.add_argument('--val_samples', type=int, default=1000)
    
    # UFLD specific parameters
    parser.add_argument('--num_lanes', type=int, default=4,
                       help='Number of lanes (4 for CULane)')
    parser.add_argument('--num_row', type=int, default=18,
                       help='Number of row anchors (18 for CULane)')
    parser.add_argument('--num_cell_row', type=int, default=200,
                       help='Number of grid cells per row (200 for CULane)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    
    # Mixed precision
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--no_amp', dest='use_amp', action='store_false')
    
    # Model parameters
    parser.add_argument('--backbone', type=str, default='resnet18',
                       choices=['resnet18', 'resnet34'],
                       help='Backbone network')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to pretrained model')
    
    # Loss weights
    parser.add_argument('--cls_weight', type=float, default=1.0)
    parser.add_argument('--exist_weight', type=float, default=0.1)
    parser.add_argument('--relation_weight', type=float, default=0.0)
    parser.add_argument('--focal_gamma', type=float, default=2.0)
    
    # Logging and saving
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--save_dir', type=str, default='./checkpoints_ufld')
    parser.add_argument('--log_dir', type=str, default='./logs_ufld')
    parser.add_argument('--resume', type=str, default=None)
    
    # GPU settings
    parser.add_argument('--gpu', type=int, default=0)
    
    args = parser.parse_args()
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        sys.exit(1)
    
    # Set device
    args.device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(args.device)
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    print('='*80)
    print('UFLD Fast Training Configuration')
    print('='*80)
    print(f'PyTorch Version: {torch.__version__}')
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(args.device)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(args.device).total_memory/1024**3:.2f} GB')
    print('-'*80)
    print(f'Data root: {args.data_root}')
    print(f'Image size: {args.img_width}x{args.img_height}')
    print(f'Training samples: {args.train_samples}')
    print(f'Validation samples: {args.val_samples}')
    print(f'Batch size: {args.batch_size}')
    print(f'Epochs: {args.epochs}')
    print(f'Learning rate: {args.lr}')
    print(f'Backbone: {args.backbone}')
    print(f'Mixed Precision: {args.use_amp}')
    print(f'Num lanes: {args.num_lanes}')
    print(f'Num rows: {args.num_row}')
    print(f'Num cells per row: {args.num_cell_row}')
    print('='*80)
    
    # Create datasets
    print('\nLoading datasets...')
    train_transform = UFLDTransform(
        split='train',
        img_size=(args.img_width, args.img_height),
        cut_height=args.cut_height,
        num_cell_row=args.num_cell_row,
        num_row=args.num_row,
        num_lanes=args.num_lanes
    )
    train_dataset = CULaneDataset(
        data_root=args.data_root,
        split='train',
        transform=train_transform
    )
    
    val_transform = UFLDTransform(
        split='train',
        img_size=(args.img_width, args.img_height),
        cut_height=args.cut_height,
        num_cell_row=args.num_cell_row,
        num_row=args.num_row,
        num_lanes=args.num_lanes
    )
    val_dataset = CULaneDataset(
        data_root=args.data_root,
        split='train',
        transform=val_transform
    )
    
    # Split data
    total_available = len(train_dataset.data_list)
    train_size = min(args.train_samples, total_available)
    val_size = min(args.val_samples, total_available)
    
    val_dataset.data_list = val_dataset.data_list[:val_size]
    train_dataset.data_list = train_dataset.data_list[val_size:val_size + train_size]
    
    print(f'Training on: {len(train_dataset)} samples')
    print(f'Validating on: {len(val_dataset)} samples')
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False
    )
    
    args.iters_per_epoch = len(train_loader)
    print(f'Iterations per epoch: {args.iters_per_epoch}')
    
    # Create model
    print('\nCreating model...')
    model = UFLD(
        num_lanes=args.num_lanes,
        num_row=args.num_row,
        num_cell_row=args.num_cell_row,
        input_size=(args.img_width, args.img_height),
        backbone=args.backbone,
        pretrained=True
    )
    model = model.to(args.device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')
    
    # Load pretrained if specified
    start_epoch = 0
    best_loss = float('inf')
    
    if args.pretrained:
        print(f'\nLoading pretrained weights from {args.pretrained}')
        checkpoint = torch.load(args.pretrained, map_location=args.device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
    
    # Create criterion
    criterion = CombinedLoss(
        cls_weight=args.cls_weight,
        exist_weight=args.exist_weight,
        relation_weight=args.relation_weight,
        gamma=args.focal_gamma
    )
    
    # Create optimizer and scheduler
    optimizer = get_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args)
    scaler = GradScaler('cuda', enabled=args.use_amp)
    
    # Resume if specified
    if args.resume:
        print(f'\nResuming from checkpoint: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint['best_loss']
        if 'scaler' in checkpoint and args.use_amp:
            scaler.load_state_dict(checkpoint['scaler'])
        print(f'Resumed from epoch {start_epoch}, best loss: {best_loss:.4f}')
    
    # TensorBoard
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(os.path.join(args.log_dir, f'ufld_{timestamp}'))
    
    # Save config
    config_path = os.path.join(args.save_dir, 'config_ufld.json')
    with open(config_path, 'w') as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=4)
    
    print('\n' + '='*80)
    print('Starting UFLD training...')
    print('='*80 + '\n')
    
    # Training loop
    start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            epoch, args, writer
        )
        
        val_loss = validate(model, val_loader, criterion, epoch, args, writer)
        
        epoch_time = time.time() - epoch_start
        elapsed_time = time.time() - start_time
        
        print(f'\n{"="*80}')
        print(f'Epoch {epoch+1}/{args.epochs} completed in {epoch_time/60:.1f} minutes')
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        print(f'GPU Memory Used: {torch.cuda.max_memory_allocated(args.device)/1024**3:.2f} GB')
        print(f'Elapsed time: {elapsed_time/3600:.2f} hours')
        
        # ETA
        avg_epoch_time = elapsed_time / (epoch - start_epoch + 1)
        remaining_epochs = args.epochs - epoch - 1
        eta = (avg_epoch_time * remaining_epochs) / 3600
        print(f'ETA: {eta:.2f} hours')
        print(f'{"="*80}\n')
        
        # Save checkpoint
        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_loss': best_loss,
            'args': vars(args)
        }, is_best, args.save_dir, f'ufld_epoch_{epoch+1}.pth')
        
        print(f'✓ Checkpoint saved. Best loss: {best_loss:.4f}\n')
        
        torch.cuda.reset_peak_memory_stats(args.device)
    
    total_time = time.time() - start_time
    writer.close()
    
    print('\n' + '='*80)
    print('🎉 UFLD Training completed!')
    print(f'Total training time: {total_time/3600:.2f} hours')
    print(f'Best validation loss: {best_loss:.4f}')
    print(f'Model saved to: {args.save_dir}')
    print('='*80)


if __name__ == '__main__':
    main()