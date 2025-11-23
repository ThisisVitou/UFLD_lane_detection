"""
UFLD Model with ResNet Backbone
Ultra Fast Lane Detection for real-time inference
Author: ThisisVitou
Date: 2025-11-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights


class UFLD(nn.Module):
    """
    Ultra Fast Lane Detection
    Uses row-wise classification instead of segmentation
    Much faster than SCNN, perfect for Jetson Nano deployment
    """
    def __init__(self, num_lanes=4, num_row=18, num_cell_row=200, 
                 input_size=(800, 288), backbone='resnet18', pretrained=True):
        """
        Args:
            num_lanes: Number of lanes (4 for CULane)
            num_row: Number of row anchors (18 for CULane)
            num_cell_row: Number of grid cells per row (200 for CULane)
            input_size: (width, height) tuple
            backbone: 'resnet18' or 'resnet34'
            pretrained: Use ImageNet pretrained weights
        """
        super(UFLD, self).__init__()
        
        self.num_lanes = num_lanes
        self.num_row = num_row
        self.num_cell_row = num_cell_row
        self.input_width, self.input_height = input_size
        
        # Total number of classes per lane: num_cell_row + 1 (for "no lane")
        self.num_classes = num_cell_row + 1
        
        # Load pretrained ResNet backbone
        if backbone == 'resnet18':
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = resnet18(weights=weights)
            self.feature_channels = 512
        elif backbone == 'resnet34':
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = resnet34(weights=weights)
            self.feature_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Extract ResNet layers (remove fc and avgpool)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head
        # Output: [batch, num_row * num_classes * num_lanes]
        self.cls_head = nn.Sequential(
            nn.Linear(self.feature_channels, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(2048, num_row * self.num_classes * num_lanes)
        )
        
        # Lane existence prediction head
        self.exist_head = nn.Sequential(
            nn.Linear(self.feature_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_lanes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize classification head weights"""
        for m in self.cls_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        for m in self.exist_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: input tensor [batch, 3, H, W]
        
        Returns:
            cls_out: classification output [batch, num_row, num_cell_row+1, num_lanes]
            exist_out: existence output [batch, num_lanes]
        """
        # ResNet backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Classification head
        cls_out = self.cls_head(x)
        # Reshape: [batch, num_row, num_classes, num_lanes]
        cls_out = cls_out.view(-1, self.num_row, self.num_classes, self.num_lanes)
        
        # Existence head
        exist_out = self.exist_head(x)
        
        return cls_out, exist_out


if __name__ == '__main__':
    print("Testing UFLD Model...")
    
    # Test with ResNet-18
    model = UFLD(
        num_lanes=4,
        num_row=18,
        num_cell_row=200,
        input_size=(800, 288),
        backbone='resnet18',
        pretrained=True
    )
    
    # Dummy input
    x = torch.randn(2, 3, 288, 800)
    
    # Forward pass
    cls_out, exist_out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Classification output shape: {cls_out.shape}")  # [2, 18, 201, 4]
    print(f"Existence output shape: {exist_out.shape}")     # [2, 4]
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test inference speed
    model.eval()
    with torch.no_grad():
        import time
        warmup = 10
        test_runs = 100
        
        # Warmup
        for _ in range(warmup):
            _ = model(x)
        
        # Benchmark
        start = time.time()
        for _ in range(test_runs):
            _ = model(x)
        end = time.time()
        
        avg_time = (end - start) / test_runs
        fps = 1.0 / avg_time
        
        print(f"\nInference time: {avg_time*1000:.2f} ms")
        print(f"FPS: {fps:.1f}")
    
    print("\n✓ UFLD Model test passed!")