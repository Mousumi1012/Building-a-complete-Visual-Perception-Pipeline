"""VGG11 encoder
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn


class VGG11(nn.Module):
  

    def __init__(self, in_channels: int = 3):
       
        super().__init__()
        
        from .layers import CustomDropout
        
        # Stage 1: 64 channels
        self.conv1_1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        # Keep encoder dropout disabled during feature extraction. The custom
        # dropout required by the assignment is still used in the task heads,
        # while the backbone learns more stably from scratch.
        self.drop1_1 = CustomDropout(p=0.0)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Stage 2: 128 channels
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.drop2_1 = CustomDropout(p=0.0)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Stage 3: 256 channels
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.drop3_1 = CustomDropout(p=0.0)
        
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.drop3_2 = CustomDropout(p=0.0)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Stage 4: 512 channels
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512)
        self.drop4_1 = CustomDropout(p=0.0)
        
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512)
        self.drop4_2 = CustomDropout(p=0.0)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Stage 5: 512 channels (bottleneck)
        self.conv5_1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn5_1 = nn.BatchNorm2d(512)
        self.drop5_1 = CustomDropout(p=0.0)
        
        self.conv5_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn5_2 = nn.BatchNorm2d(512)
        self.drop5_2 = CustomDropout(p=0.0)
        self.maxpool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.relu = nn.ReLU(inplace=True)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Use VGG-friendly initialization for stable training from scratch."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Forward pass.

        Args:
            x: input image tensor [B, 3, H, W].
            return_features: if True, also return skip maps for U-Net decoder.

        Returns:
            - if return_features=False: bottleneck feature tensor [B, 512, H/32, W/32].
            - if return_features=True: (bottleneck, feature_dict) where
              feature_dict contains intermediate feature maps for skip connections.
        """
        features = {}
        
        # Stage 1: 64 channels
        x = self.conv1_1(x)
        x = self.bn1_1(x)
        x = self.relu(x)
        x = self.drop1_1(x)
        if return_features:
            features["stage1"] = x
        x = self.maxpool1(x)
        
        # Stage 2: 128 channels
        x = self.conv2_1(x)
        x = self.bn2_1(x)
        x = self.relu(x)
        x = self.drop2_1(x)
        if return_features:
            features["stage2"] = x
        x = self.maxpool2(x)
        
        # Stage 3: 256 channels
        x = self.conv3_1(x)
        x = self.bn3_1(x)
        x = self.relu(x)
        x = self.drop3_1(x)
        
        x = self.conv3_2(x)
        x = self.bn3_2(x)
        x = self.relu(x)
        x = self.drop3_2(x)
        if return_features:
            features["stage3"] = x
        x = self.maxpool3(x)
        
        # Stage 4: 512 channels
        x = self.conv4_1(x)
        x = self.bn4_1(x)
        x = self.relu(x)
        x = self.drop4_1(x)
        
        x = self.conv4_2(x)
        x = self.bn4_2(x)
        x = self.relu(x)
        x = self.drop4_2(x)
        if return_features:
            features["stage4"] = x
        x = self.maxpool4(x)
        
        # Stage 5: 512 channels (bottleneck)
        x = self.conv5_1(x)
        x = self.bn5_1(x)
        x = self.relu(x)
        x = self.drop5_1(x)
        
        x = self.conv5_2(x)
        x = self.bn5_2(x)
        x = self.relu(x)
        x = self.drop5_2(x)
        if return_features:
            features["stage5"] = x
        x = self.maxpool5(x)
        
        # Bottleneck output
        bottleneck = x
        
        if return_features:
            return bottleneck, features
        return bottleneck


# Alias for backward compatibility (if needed)
VGG11Encoder = VGG11
