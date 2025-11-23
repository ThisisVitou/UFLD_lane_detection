"""
Loss functions for UFLD
Author: ThisisVitou
Date: 2025-11-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftmaxFocalLoss(nn.Module):
    """
    Focal Loss for classification
    Helps with class imbalance (many "no lane" cells vs few "lane" cells)
    """
    def __init__(self, gamma=2.0, ignore_index=255):
        """
        Args:
            gamma: focusing parameter (higher = focus more on hard examples)
            ignore_index: index to ignore in loss calculation
        """
        super(SoftmaxFocalLoss, self).__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        """
        Args:
            pred: predictions [batch, num_row, num_classes, num_lanes]
            target: ground truth [batch, num_row, num_lanes]
        
        Returns:
            loss: scalar loss value
        """
        batch_size, num_row, num_classes, num_lanes = pred.shape
        
        # Reshape for cross entropy
        # pred: [batch*num_row*num_lanes, num_classes]
        # target: [batch*num_row*num_lanes]
        pred = pred.permute(0, 1, 3, 2).contiguous()  # [batch, num_row, num_lanes, num_classes]
        pred = pred.view(-1, num_classes)
        target = target.view(-1)
        
        # Get softmax probabilities
        pred_softmax = F.softmax(pred, dim=1)
        
        # Get probability of true class
        pred_prob = pred_softmax.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Focal weight
        focal_weight = (1 - pred_prob) ** self.gamma
        
        # Cross entropy loss
        ce_loss = F.cross_entropy(pred, target, reduction='none', ignore_index=self.ignore_index)
        
        # Apply focal weight
        focal_loss = focal_weight * ce_loss
        
        # Average over valid elements
        valid_mask = (target != self.ignore_index)
        if valid_mask.sum() > 0:
            loss = focal_loss[valid_mask].mean()
        else:
            loss = focal_loss.mean()
        
        return loss


class ParsingRelationLoss(nn.Module):
    """
    Structural loss to encourage smoothness between adjacent rows
    Helps lanes be continuous across rows
    """
    def __init__(self):
        super(ParsingRelationLoss, self).__init__()
    
    def forward(self, pred):
        """
        Args:
            pred: predictions [batch, num_row, num_classes, num_lanes]
        
        Returns:
            loss: scalar loss value
        """
        batch_size, num_row, num_classes, num_lanes = pred.shape
        
        if num_row <= 1:
            return torch.tensor(0.0, device=pred.device)
        
        # Get predicted class for each row
        pred_indices = torch.argmax(pred, dim=2)  # [batch, num_row, num_lanes]
        
        # Calculate difference between adjacent rows
        # Lanes should be smooth (small difference between adjacent rows)
        diff = torch.abs(pred_indices[:, 1:, :] - pred_indices[:, :-1, :]).float()
        
        # Average difference
        loss = diff.mean()
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for UFLD training
    """
    def __init__(self, cls_weight=1.0, exist_weight=0.1, relation_weight=0.0, gamma=2.0):
        """
        Args:
            cls_weight: weight for classification loss
            exist_weight: weight for existence loss
            relation_weight: weight for relation loss (0 to disable)
            gamma: focal loss gamma parameter
        """
        super(CombinedLoss, self).__init__()
        self.cls_weight = cls_weight
        self.exist_weight = exist_weight
        self.relation_weight = relation_weight
        
        self.cls_loss = SoftmaxFocalLoss(gamma=gamma)
        self.exist_loss = nn.BCEWithLogitsLoss()
        
        if relation_weight > 0:
            self.relation_loss = ParsingRelationLoss()
        else:
            self.relation_loss = None
    
    def forward(self, cls_pred, cls_target, exist_pred, exist_target):
        """
        Args:
            cls_pred: classification predictions [batch, num_row, num_classes, num_lanes]
            cls_target: classification targets [batch, num_row, num_lanes]
            exist_pred: existence predictions [batch, num_lanes]
            exist_target: existence targets [batch, num_lanes]
        
        Returns:
            total_loss: combined loss
            loss_cls: classification loss
            loss_exist: existence loss
            loss_relation: relation loss (if enabled)
        """
        # Classification loss
        loss_cls = self.cls_loss(cls_pred, cls_target)
        
        # Existence loss
        loss_exist = self.exist_loss(exist_pred, exist_target)
        
        # Relation loss
        if self.relation_loss is not None:
            loss_relation = self.relation_loss(cls_pred)
            total_loss = (self.cls_weight * loss_cls + 
                         self.exist_weight * loss_exist + 
                         self.relation_weight * loss_relation)
        else:
            loss_relation = torch.tensor(0.0, device=cls_pred.device)
            total_loss = self.cls_weight * loss_cls + self.exist_weight * loss_exist
        
        return total_loss, loss_cls, loss_exist, loss_relation


if __name__ == '__main__':
    print("Testing UFLD Loss Functions...")
    
    # Dummy data
    batch_size = 4
    num_row = 18
    num_classes = 201  # 200 cells + 1 for "no lane"
    num_lanes = 4
    
    cls_pred = torch.randn(batch_size, num_row, num_classes, num_lanes)
    cls_target = torch.randint(0, num_classes, (batch_size, num_row, num_lanes))
    exist_pred = torch.randn(batch_size, num_lanes)
    exist_target = torch.randint(0, 2, (batch_size, num_lanes)).float()
    
    # Test losses
    criterion = CombinedLoss(cls_weight=1.0, exist_weight=0.1, relation_weight=0.1)
    
    total_loss, loss_cls, loss_exist, loss_relation = criterion(
        cls_pred, cls_target, exist_pred, exist_target
    )
    
    print(f"Total loss: {total_loss.item():.4f}")
    print(f"Classification loss: {loss_cls.item():.4f}")
    print(f"Existence loss: {loss_exist.item():.4f}")
    print(f"Relation loss: {loss_relation.item():.4f}")
    
    print("\n✓ Loss functions test passed!")