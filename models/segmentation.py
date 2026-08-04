"""Segmentation model
"""

import torch
import torch.nn as nn

class VGG11UNet(nn.Module):
  

    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        """Initialize VGG11 U-Net segmentation model.
        
        Args:
            num_classes: Number of segmentation classes (default: 3).
            in_channels: Number of input channels (default: 3 for RGB).
        """
        super().__init__()
        
        from .vgg11 import VGG11Encoder
        
        # Encoder (contracting path from VGG11)
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # Decoder (expanding path - mirror of encoder)
        # Decoder Stage 5->4: 512 -> 256 with skip connection
        self.deconv5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.bn_dec5 = nn.BatchNorm2d(512)
        
        self.conv_dec5_1 = nn.Conv2d(512 + 512, 512, kernel_size=3, padding=1)  # 512 + skip
        self.bn_dec5_1 = nn.BatchNorm2d(512)
        self.conv_dec5_2 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.bn_dec5_2 = nn.BatchNorm2d(256)
        
        # Decoder Stage 4->3: 256 upsampled channels + 512 skip channels
        self.deconv4 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.bn_dec4 = nn.BatchNorm2d(256)
        
        self.conv_dec4_1 = nn.Conv2d(256 + 512, 256, kernel_size=3, padding=1)
        self.bn_dec4_1 = nn.BatchNorm2d(256)
        self.conv_dec4_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn_dec4_2 = nn.BatchNorm2d(256)
        
        # Decoder Stage 3->2: 256 -> 128 with skip connection
        self.deconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.bn_dec3 = nn.BatchNorm2d(128)
        
        self.conv_dec3_1 = nn.Conv2d(128 + 256, 128, kernel_size=3, padding=1)  # 128 + skip
        self.bn_dec3_1 = nn.BatchNorm2d(128)
        self.conv_dec3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn_dec3_2 = nn.BatchNorm2d(128)
        
        # Decoder Stage 2->1: 128 -> 64 with skip connection
        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.bn_dec2 = nn.BatchNorm2d(64)
        
        self.conv_dec2_1 = nn.Conv2d(64 + 128, 64, kernel_size=3, padding=1)  # 64 + skip
        self.bn_dec2_1 = nn.BatchNorm2d(64)
        self.conv_dec2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn_dec2_2 = nn.BatchNorm2d(64)
        
        # Decoder Stage 1->output: 64 -> num_classes
        self.deconv1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.bn_dec1 = nn.BatchNorm2d(64)
        
        self.conv_dec1_1 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)  # 64 + skip
        self.bn_dec1_1 = nn.BatchNorm2d(64)
        self.conv_dec1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn_dec1_2 = nn.BatchNorm2d(64)
        
        # Final 1x1 convolution for class prediction
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model.
        
        Args:
            x: Input image tensor [B, 3, H, W].
            
        Returns:
            Segmentation logits [B, num_classes, H, W].
        """
        # Encoder forward pass with skip connections
        bottleneck, features = self.encoder(x, return_features=True)
        
        # feature_dict keys: "stage1", "stage2", "stage3", "stage4", "stage5"
        stage1 = features["stage1"]  # [B, 64, H, W]
        stage2 = features["stage2"]  # [B, 128, H/2, W/2]
        stage3 = features["stage3"]  # [B, 256, H/4, W/4]
        stage4 = features["stage4"]  # [B, 512, H/8, W/8]
        stage5 = features["stage5"]  # [B, 512, H/16, W/16]
        
        # Decoder Stage 5->4
        x = self.deconv5(bottleneck)  # [B, 512, H/16, W/16]
        x = self.bn_dec5(x)
        x = self.relu(x)
        
        # Concatenate with stage5 skip connection
        x = torch.cat([x, stage5], dim=1)  # [B, 1024, H/16, W/16]
        x = self.conv_dec5_1(x)
        x = self.bn_dec5_1(x)
        x = self.relu(x)
        x = self.conv_dec5_2(x)  # [B, 256, H/16, W/16]
        x = self.bn_dec5_2(x)
        x = self.relu(x)
        
        # Decoder Stage 4->3
        x = self.deconv4(x)  # [B, 256, H/8, W/8]
        x = self.bn_dec4(x)
        x = self.relu(x)
        
        # Concatenate with stage4 skip connection
        x = torch.cat([x, stage4], dim=1)  # [B, 512, H/8, W/8]
        x = self.conv_dec4_1(x)
        x = self.bn_dec4_1(x)
        x = self.relu(x)
        x = self.conv_dec4_2(x)  # [B, 256, H/8, W/8]
        x = self.bn_dec4_2(x)
        x = self.relu(x)
        
        # Decoder Stage 3->2
        x = self.deconv3(x)  # [B, 128, H/4, W/4]
        x = self.bn_dec3(x)
        x = self.relu(x)
        
        # Concatenate with stage3 skip connection
        x = torch.cat([x, stage3], dim=1)  # [B, 384, H/4, W/4]
        x = self.conv_dec3_1(x)
        x = self.bn_dec3_1(x)
        x = self.relu(x)
        x = self.conv_dec3_2(x)  # [B, 128, H/4, W/4]
        x = self.bn_dec3_2(x)
        x = self.relu(x)
        
        # Decoder Stage 2->1
        x = self.deconv2(x)  # [B, 64, H/2, W/2]
        x = self.bn_dec2(x)
        x = self.relu(x)
        
        # Concatenate with stage2 skip connection
        x = torch.cat([x, stage2], dim=1)  # [B, 192, H/2, W/2]
        x = self.conv_dec2_1(x)
        x = self.bn_dec2_1(x)
        x = self.relu(x)
        x = self.conv_dec2_2(x)  # [B, 64, H/2, W/2]
        x = self.bn_dec2_2(x)
        x = self.relu(x)
        
        # Decoder Stage 1->Output
        x = self.deconv1(x)  # [B, 64, H, W]
        x = self.bn_dec1(x)
        x = self.relu(x)
        
        # Concatenate with stage1 skip connection
        x = torch.cat([x, stage1], dim=1)  # [B, 128, H, W]
        x = self.conv_dec1_1(x)
        x = self.bn_dec1_1(x)
        x = self.relu(x)
        x = self.conv_dec1_2(x)  # [B, 64, H, W]
        x = self.bn_dec1_2(x)
        x = self.relu(x)
        
        # Final prediction
        x = self.final_conv(x)  # [B, num_classes, H, W]
        
        return x

