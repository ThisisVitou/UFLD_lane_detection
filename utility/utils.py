"""
Utility functions for UFLD training
Author: ThisisVitou
Date: 2025-11-23
"""

import os
import torch
import shutil


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, is_best, save_dir, filename='checkpoint.pth'):
    """
    Save checkpoint
    
    Args:
        state: checkpoint dict containing model, optimizer, etc.
        is_best: whether this is the best model so far
        save_dir: directory to save checkpoint
        filename: checkpoint filename
    """
    os.makedirs(save_dir, exist_ok=True)
    
    filepath = os.path.join(save_dir, filename)
    torch.save(state, filepath)
    
    if is_best:
        best_path = os.path.join(save_dir, 'best_model.pth')
        shutil.copyfile(filepath, best_path)
        print(f'✓ Best model saved to {best_path}')


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    Load checkpoint
    
    Args:
        checkpoint_path: path to checkpoint file
        model: model to load weights into
        optimizer: optimizer to load state into (optional)
        scheduler: scheduler to load state into (optional)
    
    Returns:
        epoch: epoch number from checkpoint
        best_loss: best loss from checkpoint
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    
    checkpoint = torch.load(checkpoint_path)
    
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    if scheduler is not None and 'scheduler' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler'])
    
    epoch = checkpoint.get('epoch', 0)
    best_loss = checkpoint.get('best_loss', float('inf'))
    
    print(f'✓ Loaded checkpoint from epoch {epoch}')
    
    return epoch, best_loss


if __name__ == '__main__':
    # Test AverageMeter
    print("Testing AverageMeter...")
    meter = AverageMeter()
    
    for i in range(10):
        meter.update(i)
    
    print(f"Average: {meter.avg}")
    print(f"Sum: {meter.sum}")
    print(f"Count: {meter.count}")
    
    print("\n✓ Utils test passed!")