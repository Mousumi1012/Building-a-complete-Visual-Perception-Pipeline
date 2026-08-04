"""Classification components
"""

import torch
import torch.nn as nn


class VGG11Classifier(nn.Module):
    """Full classifier = VGG11Encoder + ClassificationHead."""

    def __init__(self, num_classes: int = 37, in_channels: int = 3, dropout_p: float = 0.3):
      
        super().__init__()
        
        from .vgg11 import VGG11Encoder
        from .layers import CustomDropout
        
        self.encoder = VGG11Encoder(in_channels=in_channels)
              
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))  
        

        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, num_classes),
        )
        self._initialize_classifier()

    def _initialize_classifier(self) -> None:
        """Use conservative linear-layer initialization for the FC head."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
       
        x = self.encoder(x, return_features=False)
        
        x = self.avgpool(x)
      
        x = torch.flatten(x, 1)
        
        x = self.classifier(x)
        
        return x
