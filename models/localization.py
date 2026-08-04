"""Localization modules."""

import torch
import torch.nn as nn


def decode_bbox_parameters(
    raw_bbox: torch.Tensor,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
   
    x_center = torch.sigmoid(raw_bbox[:, 0]) * float(image_width)
    y_center = torch.sigmoid(raw_bbox[:, 1]) * float(image_height)
    width = torch.sigmoid(raw_bbox[:, 2]) * float(image_width)
    height = torch.sigmoid(raw_bbox[:, 3]) * float(image_height)
    return torch.stack([x_center, y_center, width, height], dim=1)


class VGG11Localizer(nn.Module):
  

    def __init__(self, in_channels: int = 3):
        """Initialize VGG11 Localizer.
        
        Args:
            in_channels: Number of input channels (default: 3 for RGB).
        """
        super().__init__()
        
        from .vgg11 import VGG11Encoder
        from .layers import CustomDropout
        
        # Encoder with fine-tuned weights
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
    
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Localization head: Extract spatial features and regress bbox
        self.regression_head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 2048),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(1024, 4),  # Output: [x_center, y_center, width, height]
        )
        
        # Initialize regression head weights
        self._init_regression_head()

    def _init_regression_head(self):
        """Initialize regression head weights for stable training."""
        linear_layers = [layer for layer in self.regression_head if isinstance(layer, nn.Linear)]
        for layer in linear_layers[:-1]:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)


        final_layer = linear_layers[-1]
        nn.init.constant_(final_layer.weight, 0.0)
        if final_layer.bias is not None:
            nn.init.constant_(final_layer.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      
        features = self.encoder(x, return_features=False)
        
       
        features = self.avgpool(features)
        
      
        features = torch.flatten(features, 1)
        
        raw_bbox = self.regression_head(features)
        bbox = decode_bbox_parameters(raw_bbox, x.shape[-2], x.shape[-1])
        
        return bbox
