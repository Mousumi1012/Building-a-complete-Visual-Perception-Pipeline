"""Unified multi-task model."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model."""

    def __init__(
        self,
        num_breeds: int = 37,
        seg_classes: int = 3,
        in_channels: int = 3,
        classifier_path: str = "classifier.pth",
        localizer_path: str = "localizer.pth",
        unet_path: str = "unet.pth",
    ):
        super().__init__()

        import gdown
        gdown.download(id="1D_A9aRxWSnyHZpKEg3kpnoh2XyUQFtO4", output=classifier_path, quiet=False)
        gdown.download(id="1dOTWQLbOTzBqfIu9cqgGSm9ej9zx7ASW", output=localizer_path, quiet=False)
        gdown.download(id="1TnFIRGaMoKAA2zQd2o8xqbAT6_kKjIFB", output=unet_path, quiet=False)
        
        from .classification import VGG11Classifier
        from .localization import VGG11Localizer
        from .segmentation import VGG11UNet

        self.classifier_path = self._resolve_checkpoint_path(classifier_path)
        self.localizer_path = self._resolve_checkpoint_path(localizer_path)
        self.unet_path = self._resolve_checkpoint_path(unet_path)

        classifier = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        localizer = VGG11Localizer(in_channels=in_channels)
        unet = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)

        self._load_individual_checkpoints(classifier, localizer, unet)
        
        # ========== Extract and Share Encoder ==========
        # Use classifier's encoder as the shared backbone
        self.encoder = classifier.encoder
        self.localization_encoder = localizer.encoder
        self.segmentation_encoder = unet.encoder
        
        # ========== Task 1: Classification Head ==========
        self.avgpool_class = classifier.avgpool
        self.classifier = classifier.classifier
        
        # ========== Task 2: Localization Head ==========
        self.avgpool_loc = localizer.avgpool
        self.regression_head = localizer.regression_head
        
        # ========== Task 3: Segmentation Head (U-Net Decoder) ==========
        # Copy all decoder components from U-Net
        
        # Decoder Stage 5->4
        self.deconv5 = unet.deconv5
        self.bn_dec5 = unet.bn_dec5
        
        self.conv_dec5_1 = unet.conv_dec5_1
        self.bn_dec5_1 = unet.bn_dec5_1
        self.conv_dec5_2 = unet.conv_dec5_2
        self.bn_dec5_2 = unet.bn_dec5_2
        
        # Decoder Stage 4->3
        self.deconv4 = unet.deconv4
        self.bn_dec4 = unet.bn_dec4
        
        self.conv_dec4_1 = unet.conv_dec4_1
        self.bn_dec4_1 = unet.bn_dec4_1
        self.conv_dec4_2 = unet.conv_dec4_2
        self.bn_dec4_2 = unet.bn_dec4_2
        
        # Decoder Stage 3->2
        self.deconv3 = unet.deconv3
        self.bn_dec3 = unet.bn_dec3
        
        self.conv_dec3_1 = unet.conv_dec3_1
        self.bn_dec3_1 = unet.bn_dec3_1
        self.conv_dec3_2 = unet.conv_dec3_2
        self.bn_dec3_2 = unet.bn_dec3_2
        
        # Decoder Stage 2->1
        self.deconv2 = unet.deconv2
        self.bn_dec2 = unet.bn_dec2
        
        self.conv_dec2_1 = unet.conv_dec2_1
        self.bn_dec2_1 = unet.bn_dec2_1
        self.conv_dec2_2 = unet.conv_dec2_2
        self.bn_dec2_2 = unet.bn_dec2_2
        
        # Decoder Stage 1->Output
        self.deconv1 = unet.deconv1
        self.bn_dec1 = unet.bn_dec1
        
        self.conv_dec1_1 = unet.conv_dec1_1
        self.bn_dec1_1 = unet.bn_dec1_1
        self.conv_dec1_2 = unet.conv_dec1_2
        self.bn_dec1_2 = unet.bn_dec1_2
        
        # Final segmentation output
        self.final_conv = unet.final_conv
        
        self.relu = nn.ReLU(inplace=True)

    def _resolve_checkpoint_path(self, checkpoint_path: str) -> Path:
        """Resolve a checkpoint path while keeping the public API relative-path based."""
        path = Path(checkpoint_path)
        repo_root = Path(__file__).resolve().parents[1]
        candidates = [path]

        if not path.is_absolute():
            candidates.extend(
                [
                    Path.cwd() / path,
                    Path.cwd() / "checkpoints" / path.name,
                    repo_root / path,
                    repo_root / "checkpoints" / path.name,
                ]
            )

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return candidates[0]

    def _load_checkpoint_state(self, checkpoint_path: Path) -> Optional[dict]:
        """Load a checkpoint and unwrap train.py's serialized state dict."""
        if not checkpoint_path.exists():
            return None

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        return checkpoint

    def _load_individual_checkpoints(
        self,
        classifier: nn.Module,
        localizer: nn.Module,
        unet: nn.Module,
    ) -> None:
        """Best-effort initialization from the standalone task checkpoints."""
        checkpoint_specs = [
            ("classifier", classifier, self.classifier_path),
            ("localizer", localizer, self.localizer_path),
            ("unet", unet, self.unet_path),
        ]

        for name, module, path in checkpoint_specs:
            try:
                state_dict = self._load_checkpoint_state(path)
                if state_dict is None:
                    print(f"Warning: {name} checkpoint not found at {path}")
                    continue
                module.load_state_dict(state_dict)
                print(f"Loaded {name} checkpoint from {path}")
            except Exception as exc:
                print(f"Warning: Could not load {name} checkpoint from {path}: {exc}")

    def forward(self, x: torch.Tensor):
        """Forward pass for multi-task model."""
        # ==================== Shared Encoder ====================
        bottleneck, features = self.encoder(x, return_features=True)
        loc_bottleneck = self.localization_encoder(x, return_features=False)
        seg_bottleneck, seg_features = self.segmentation_encoder(x, return_features=True)
        
        # ==================== Task 1: Classification ====================
        class_feat = self.avgpool_class(bottleneck)
        class_feat = torch.flatten(class_feat, 1)
        classification_logits = self.classifier(class_feat)
        
        # ==================== Task 2: Localization ====================
        loc_feat = self.avgpool_loc(loc_bottleneck)
        loc_feat = torch.flatten(loc_feat, 1)
        from .localization import decode_bbox_parameters

        raw_localization_bbox = self.regression_head(loc_feat)
        localization_bbox = decode_bbox_parameters(
            raw_localization_bbox,
            x.shape[-2],
            x.shape[-1],
        )
        
        # ==================== Task 3: Segmentation ====================
        # Extract skip features
        stage1 = seg_features["stage1"]  # [B, 64, H, W]
        stage2 = seg_features["stage2"]  # [B, 128, H/2, W/2]
        stage3 = seg_features["stage3"]  # [B, 256, H/4, W/4]
        stage4 = seg_features["stage4"]  # [B, 512, H/8, W/8]
        stage5 = seg_features["stage5"]  # [B, 512, H/16, W/16]
        
        # Decoder Stage 5->4
        seg = self.deconv5(seg_bottleneck)
        seg = self.bn_dec5(seg)
        seg = self.relu(seg)
        seg = torch.cat([seg, stage5], dim=1)
        seg = self.conv_dec5_1(seg)
        seg = self.bn_dec5_1(seg)
        seg = self.relu(seg)
        seg = self.conv_dec5_2(seg)
        seg = self.bn_dec5_2(seg)
        seg = self.relu(seg)
        
        # Decoder Stage 4->3
        seg = self.deconv4(seg)
        seg = self.bn_dec4(seg)
        seg = self.relu(seg)
        seg = torch.cat([seg, stage4], dim=1)
        seg = self.conv_dec4_1(seg)
        seg = self.bn_dec4_1(seg)
        seg = self.relu(seg)
        seg = self.conv_dec4_2(seg)
        seg = self.bn_dec4_2(seg)
        seg = self.relu(seg)
        
        # Decoder Stage 3->2
        seg = self.deconv3(seg)
        seg = self.bn_dec3(seg)
        seg = self.relu(seg)
        seg = torch.cat([seg, stage3], dim=1)
        seg = self.conv_dec3_1(seg)
        seg = self.bn_dec3_1(seg)
        seg = self.relu(seg)
        seg = self.conv_dec3_2(seg)
        seg = self.bn_dec3_2(seg)
        seg = self.relu(seg)
        
        # Decoder Stage 2->1
        seg = self.deconv2(seg)
        seg = self.bn_dec2(seg)
        seg = self.relu(seg)
        seg = torch.cat([seg, stage2], dim=1)
        seg = self.conv_dec2_1(seg)
        seg = self.bn_dec2_1(seg)
        seg = self.relu(seg)
        seg = self.conv_dec2_2(seg)
        seg = self.bn_dec2_2(seg)
        seg = self.relu(seg)
        
        # Decoder Stage 1->Output
        seg = self.deconv1(seg)
        seg = self.bn_dec1(seg)
        seg = self.relu(seg)
        seg = torch.cat([seg, stage1], dim=1)
        seg = self.conv_dec1_1(seg)
        seg = self.bn_dec1_1(seg)
        seg = self.relu(seg)
        seg = self.conv_dec1_2(seg)
        seg = self.bn_dec1_2(seg)
        seg = self.relu(seg)
        
        # Final segmentation prediction
        segmentation_logits = self.final_conv(seg)
        
        # Return all three outputs in a dictionary
        return {
            'classification': classification_logits,
            'localization': localization_bbox,
            'segmentation': segmentation_logits,
        }
