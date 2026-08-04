"""Training entrypoint for DA6401 Assignment-2
Implements training loops for classification, localization, segmentation, and multi-task learning.
"""

import argparse
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
from sklearn.metrics import f1_score

# Import custom modules
from models import (
    VGG11Classifier,
    VGG11Localizer,
    VGG11UNet,
    MultiTaskPerceptionModel,
)
from losses import IoULoss
from data.pets_dataset import OxfordIIITPetDataset


class Trainer:
    """Training orchestrator for all tasks."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = Path(args.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize wandb if enabled
        if args.use_wandb:
            wandb.init(project="da6401-assignment2", name=args.experiment_name)
        
        print(f"Using device: {self.device}")

    def train_classification(self):
        """Train Task 1: Image Classification"""
        args = self.args
        print("\n" + "="*60)
        print("TASK 1: Image Classification")
        print("="*60)
        
        # Initialize model
        model = VGG11Classifier(
            num_classes=args.num_classes,
            in_channels=3,
            dropout_p=args.dropout_p
        ).to(self.device)
        
        # Data loaders
        train_loader = self._get_dataloader(
            task="classification",
            split="train",
            batch_size=args.batch_size
        )
        val_loader = self._get_dataloader(
            task="classification",
            split="val",
            batch_size=args.batch_size
        )
        
        # Optimizer and loss
        # A scratch-trained VGG-style classifier is sensitive to large Adam
        # steps, so we use a conservative default LR and clip gradients.
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.num_epochs),
            eta_min=args.learning_rate * 0.1,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        
        best_accuracy = 0.0
        best_f1 = 0.0
        
        for epoch in range(args.num_epochs):
            # Training phase
            train_loss = self._train_epoch_classification(
                model, train_loader, optimizer, criterion
            )
            
            # Validation phase
            val_loss, val_accuracy, val_f1 = self._validate_classification(
                model, val_loader, criterion
            )
            
            print(f"Epoch [{epoch+1}/{args.num_epochs}] "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Accuracy: {val_accuracy:.4f} | "
                  f"Val Macro-F1: {val_f1:.4f}")
            
            # Log to wandb
            if args.use_wandb:
                wandb.log({
                    "classification/train_loss": train_loss,
                    "classification/val_loss": val_loss,
                    "classification/val_accuracy": val_accuracy,
                    "classification/val_f1_macro": val_f1,
                    "classification/learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch": epoch
                })
            
            # Save best model
            best_accuracy = max(best_accuracy, val_accuracy)
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_accuracy = val_accuracy
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_f1,
                }
                torch.save(checkpoint, self.checkpoint_dir / "classifier.pth")
                print(
                    f"Saved best classifier (Macro-F1: {best_f1:.4f}, "
                    f"Accuracy: {best_accuracy:.4f})"
                )

            scheduler.step()

    def train_localization(self):
        """Train Task 2: Bounding Box Localization"""
        args = self.args
        print("\n" + "="*60)
        print("TASK 2: Bounding Box Localization")
        print("="*60)
        
        # Initialize model
        model = VGG11Localizer(in_channels=3).to(self.device)
        
        # Data loaders
        train_loader = self._get_dataloader(
            task="localization",
            split="train",
            batch_size=args.batch_size
        )
        val_loader = self._get_dataloader(
            task="localization",
            split="val",
            batch_size=args.batch_size
        )
        
        # Optimizer and loss
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        mse_loss = nn.MSELoss()
        iou_loss = IoULoss(reduction="mean")
        
        best_iou = -1.0
        
        for epoch in range(args.num_epochs):
            # Training phase
            train_loss = self._train_epoch_localization(
                model, train_loader, optimizer, mse_loss, iou_loss
            )
            
            # Validation phase
            val_loss, val_iou = self._validate_localization(
                model, val_loader, mse_loss, iou_loss
            )
            
            print(f"Epoch [{epoch+1}/{args.num_epochs}] "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val IoU: {val_iou:.4f}")
            
            # Log to wandb
            if args.use_wandb:
                wandb.log({
                    "localization/train_loss": train_loss,
                    "localization/val_loss": val_loss,
                    "localization/val_iou": val_iou,
                    "epoch": epoch
                })
            
            # Save best model
            if val_iou > best_iou:
                best_iou = val_iou
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_iou,
                }
                torch.save(checkpoint, self.checkpoint_dir / "localizer.pth")
                print(f"Saved best localizer (IoU: {best_iou:.4f})")

    def train_segmentation(self):
        """Train Task 3: Semantic Segmentation"""
        args = self.args
        print("\n" + "="*60)
        print("TASK 3: Semantic Segmentation")
        print("="*60)
        
        # Initialize model
        model = VGG11UNet(num_classes=args.seg_classes, in_channels=3).to(self.device)
        
        # Data loaders
        train_loader = self._get_dataloader(
            task="segmentation",
            split="train",
            batch_size=args.batch_size
        )
        val_loader = self._get_dataloader(
            task="segmentation",
            split="val",
            batch_size=args.batch_size
        )
        
        # Optimizer and loss
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        seg_class_weights = torch.tensor([0.2, 1.0, 1.0], device=self.device)
        criterion = nn.CrossEntropyLoss(weight=seg_class_weights)
        
        best_iou = 0.0
        
        for epoch in range(args.num_epochs):
            # Training phase
            train_loss = self._train_epoch_segmentation(
                model, train_loader, optimizer, criterion
            )
            
            # Validation phase
            val_loss, val_iou = self._validate_segmentation(
                model, val_loader, criterion
            )
            
            print(f"Epoch [{epoch+1}/{args.num_epochs}] "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val mIoU: {val_iou:.4f}")
            
            # Log to wandb
            if args.use_wandb:
                wandb.log({
                    "segmentation/train_loss": train_loss,
                    "segmentation/val_loss": val_loss,
                    "segmentation/val_miou": val_iou,
                    "epoch": epoch
                })
            
            # Save best model
            if val_iou > best_iou:
                best_iou = val_iou
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_iou,
                }
                torch.save(checkpoint, self.checkpoint_dir / "unet.pth")
                print(f"Saved best U-Net (mIoU: {best_iou:.4f})")

    def train_multitask(self):
        """Train Task 4: Multi-task Learning with shared backbone"""
        args = self.args
        print("\n" + "="*60)
        print("TASK 4: Multi-Task Learning")
        print("="*60)
        
        # Initialize multi-task model
        model = MultiTaskPerceptionModel(
            num_breeds=args.num_classes,
            seg_classes=args.seg_classes,
            in_channels=3,
            classifier_path=str(self.checkpoint_dir / "classifier.pth"),
            localizer_path=str(self.checkpoint_dir / "localizer.pth"),
            unet_path=str(self.checkpoint_dir / "unet.pth"),
        ).to(self.device)
        
        # Data loaders
        train_loader = self._get_dataloader(
            task="multitask",
            split="train",
            batch_size=args.batch_size
        )
        val_loader = self._get_dataloader(
            task="multitask",
            split="val",
            batch_size=args.batch_size
        )
        
        # Optimizer
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        
        # Losses for each task
        cls_loss = nn.CrossEntropyLoss()
        mse_loss = nn.MSELoss()
        iou_loss = IoULoss(reduction="mean")
        seg_loss = nn.CrossEntropyLoss()
        
        best_combined_score = 0.0
        
        for epoch in range(args.num_epochs):
            # Training phase
            train_losses = self._train_epoch_multitask(
                model, train_loader, optimizer, cls_loss, mse_loss, iou_loss, seg_loss
            )
            
            # Validation phase
            val_losses, val_metrics = self._validate_multitask(
                model, val_loader, cls_loss, mse_loss, iou_loss, seg_loss
            )
            
            combined_score = (
                val_metrics["cls_acc"] * 0.3 +
                val_metrics["loc_iou"] * 0.3 +
                val_metrics["seg_iou"] * 0.4
            )
            
            print(f"Epoch [{epoch+1}/{args.num_epochs}]")
            print(f"  Train - Cls: {train_losses['cls']:.4f}, "
                  f"Loc: {train_losses['loc']:.4f}, "
                  f"Seg: {train_losses['seg']:.4f}")
            print(f"  Val - Cls Acc: {val_metrics['cls_acc']:.4f}, "
                  f"Loc IoU: {val_metrics['loc_iou']:.4f}, "
                  f"Seg mIoU: {val_metrics['seg_iou']:.4f}")
            print(f"  Combined Score: {combined_score:.4f}")
            
            # Log to wandb
            if args.use_wandb:
                wandb.log({
                    "multitask/train_cls_loss": train_losses['cls'],
                    "multitask/train_loc_loss": train_losses['loc'],
                    "multitask/train_seg_loss": train_losses['seg'],
                    "multitask/val_cls_acc": val_metrics['cls_acc'],
                    "multitask/val_loc_iou": val_metrics['loc_iou'],
                    "multitask/val_seg_iou": val_metrics['seg_iou'],
                    "multitask/combined_score": combined_score,
                    "epoch": epoch
                })
            
            # Save best model
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_combined_score,
                }
                torch.save(checkpoint, self.checkpoint_dir / "multitask.pth")
                print(f"Saved best multi-task model (Score: {best_combined_score:.4f})")

    # ============ Training epoch methods ============
    
    def _train_epoch_classification(self, model, loader, optimizer, criterion):
        model.train()
        total_loss = 0.0
        
        for images, labels, _, _ in loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=self.args.grad_clip_norm
            )
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)

    def _train_epoch_localization(self, model, loader, optimizer, mse_loss, iou_loss):
        model.train()
        total_loss = 0.0
        
        for images, _, boxes, _ in loader:
            images = images.to(self.device)
            boxes = boxes.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = self._compute_localization_loss(outputs, boxes, mse_loss, iou_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=self.args.grad_clip_norm
            )
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)

    def _train_epoch_segmentation(self, model, loader, optimizer, criterion):
        model.train()
        total_loss = 0.0
        
        for images, _, _, masks in loader:
            images = images.to(self.device)
            masks = masks.long().to(self.device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=self.args.grad_clip_norm
            )
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)

    def _train_epoch_multitask(self, model, loader, optimizer, cls_loss, mse_loss, iou_loss, seg_loss):
        args = self.args
        model.train()
        losses = {"cls": 0.0, "loc": 0.0, "seg": 0.0}
        
        for images, labels, boxes, masks in loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            boxes = boxes.to(self.device)
            masks = masks.long().to(self.device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            # Compute losses for each task
            loss_cls = cls_loss(outputs["classification"], labels)
            loss_loc = self._compute_localization_loss(
                outputs["localization"], boxes, mse_loss, iou_loss
            )
            loss_seg = seg_loss(outputs["segmentation"], masks)
            
            # Combined loss with task weights
            total_loss = (
                args.cls_weight * loss_cls +
                args.loc_weight * loss_loc +
                args.seg_weight * loss_seg
            )
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=self.args.grad_clip_norm
            )
            optimizer.step()
            
            losses["cls"] += loss_cls.item()
            losses["loc"] += loss_loc.item()
            losses["seg"] += loss_seg.item()
        
        return {k: v / len(loader) for k, v in losses.items()}

    # ============ Validation methods ============
    
    def _validate_classification(self, model, loader, criterion):
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels, _, _ in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                
                predicted = torch.argmax(outputs, dim=1)
                all_preds.extend(predicted.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
        
        preds_tensor = torch.tensor(all_preds)
        labels_tensor = torch.tensor(all_labels)
        accuracy = (preds_tensor == labels_tensor).float().mean().item()
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return total_loss / len(loader), accuracy, macro_f1

    def _validate_localization(self, model, loader, mse_loss, iou_loss):
        model.eval()
        total_loss = 0.0
        total_iou = 0.0
        
        with torch.no_grad():
            for images, _, boxes, _ in loader:
                images = images.to(self.device)
                boxes = boxes.to(self.device)
                
                outputs = model(images)
                loss = self._compute_localization_loss(outputs, boxes, mse_loss, iou_loss)
                
                total_loss += loss.item()
                iou = self._compute_bbox_iou(outputs, boxes)
                total_iou += iou.item()
        
        avg_iou = total_iou / len(loader)
        return total_loss / len(loader), avg_iou

    def _validate_segmentation(self, model, loader, criterion):
        model.eval()
        total_loss = 0.0
        total_iou = 0.0
        
        with torch.no_grad():
            for images, _, _, masks in loader:
                images = images.to(self.device)
                masks = masks.long().to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                
                total_loss += loss.item()
                miou = self._compute_segmentation_miou(outputs, masks)
                total_iou += miou
        
        avg_miou = total_iou / len(loader)
        return total_loss / len(loader), avg_miou

    def _validate_multitask(self, model, loader, cls_loss, mse_loss, iou_loss, seg_loss):
        model.eval()
        losses = {"cls": 0.0, "loc": 0.0, "seg": 0.0}
        metrics = {"cls_acc": 0.0, "loc_iou": 0.0, "seg_iou": 0.0}
        
        with torch.no_grad():
            for images, labels, boxes, masks in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                boxes = boxes.to(self.device)
                masks = masks.long().to(self.device)
                
                outputs = model(images)
                
                # Losses
                losses["cls"] += cls_loss(outputs["classification"], labels).item()
                losses["loc"] += self._compute_localization_loss(
                    outputs["localization"], boxes, mse_loss, iou_loss
                ).item()
                losses["seg"] += seg_loss(outputs["segmentation"], masks).item()
                
                # Metrics
                _, predicted = torch.max(outputs["classification"], 1)
                metrics["cls_acc"] += (predicted == labels).sum().item() / labels.size(0)
                
                metrics["loc_iou"] += self._compute_bbox_iou(
                    outputs["localization"], boxes
                ).item()
                
                metrics["seg_iou"] += self._compute_segmentation_miou(
                    outputs["segmentation"], masks
                )
        
        num_batches = len(loader)
        losses = {k: v / num_batches for k, v in losses.items()}
        metrics = {k: v / num_batches for k, v in metrics.items()}
        
        return losses, metrics

    # ============ Utility methods ============
    
    def _get_dataloader(self, task: str, split: str, batch_size: int) -> DataLoader:
        """Create a DataLoader for the specified task and split."""
        args = self.args
        dataset = OxfordIIITPetDataset(
            root_dir=args.data_dir,
            task=task,
            split=split,
            transform=self._get_transforms(split, task),
            image_size=args.image_size,
            val_ratio=args.val_ratio,
            split_seed=args.split_seed,
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=args.num_workers
        )

    def _get_transforms(self, split: str, task: str):
        """Get albumentations transforms for the dataset."""
        try:
            import albumentations as A
        except ImportError:
            return None

        transforms = [A.Resize(self.args.image_size, self.args.image_size)]
        if split == "train":
            transforms.append(A.HorizontalFlip(p=0.5))
            if task == "classification":
                transforms.append(
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.05,
                        p=0.5,
                    )
                )

        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["bbox_labels"],
                min_visibility=0.0,
            ),
        )

    def _compute_bbox_iou(self, pred_boxes, target_boxes):
        """Compute Intersection over Union for bounding boxes."""
        pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2.0
        pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2.0
        pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2.0
        pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2.0

        target_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2.0
        target_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2.0
        target_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2.0
        target_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2.0

        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)

        inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
        inter_area = inter_w * inter_h

        pred_area = torch.clamp(pred_boxes[:, 2], min=0.0) * torch.clamp(pred_boxes[:, 3], min=0.0)
        target_area = torch.clamp(target_boxes[:, 2], min=0.0) * torch.clamp(target_boxes[:, 3], min=0.0)
        union = pred_area + target_area - inter_area

        iou = inter_area / (union + 1e-6)
        return iou.mean()

    def _compute_localization_loss(self, pred_boxes, target_boxes, mse_loss, iou_loss):
        """Compute the configured localization objective.

        Supported modes:
        - `iou`: IoU loss only.
        - `mse_iou`: MSE + IoU loss.
        """
        if self.args.localization_loss_mode == "iou":
            return iou_loss(pred_boxes, target_boxes)
        if self.args.localization_loss_mode == "mse_iou":
            return mse_loss(pred_boxes, target_boxes) + iou_loss(pred_boxes, target_boxes)
        raise ValueError(
            f"Unsupported localization loss mode: {self.args.localization_loss_mode}"
        )

    def _compute_segmentation_miou(self, pred_masks, target_masks):
        """Compute mean Intersection over Union for segmentation."""
        # Get predicted class for each pixel
        pred_classes = torch.argmax(pred_masks, dim=1)
        
        # Compute IoU for each class and average
        num_classes = pred_masks.shape[1]
        miou = 0.0
        
        for cls in range(num_classes):
            pred_mask = pred_classes == cls
            target_mask = target_masks == cls
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            if union > 0:
                miou += (intersection / union).item()
            else:
                miou += 1.0  # If no pixels of this class, consider it perfect
        
        return miou / num_classes

    def _load_pretrained_weights(self, model):
        """Backward-compatible shim for older notebooks.

        Multi-task checkpoint loading is handled directly inside
        `MultiTaskPerceptionModel.__init__` when a checkpoint directory is passed.
        """
        del model
        print("Multi-task pretraining is handled during model construction.")


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-task perception model on Oxford-IIIT Pet dataset"
    )
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default="./data/oxford_iiit_pet",
                        help="Path to Oxford-IIIT Pet dataset")
    parser.add_argument("--num_classes", type=int, default=37,
                        help="Number of pet breeds")
    parser.add_argument("--seg_classes", type=int, default=3,
                        help="Number of segmentation classes")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Square image size used for training and inference")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="Fraction of trainval samples reserved for validation")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Random seed used for the train/validation split")
    
    # Training arguments
    parser.add_argument("--num_epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--grad_clip_norm", type=float, default=5.0,
                        help="Gradient clipping norm for training stability")
    parser.add_argument("--dropout_p", type=float, default=0.3,
                        help="Dropout probability")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="Weight decay used by the optimizer")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing used for classification training")
    parser.add_argument(
        "--localization_loss_mode",
        type=str,
        choices=["iou", "mse_iou"],
        default="iou",
        help="Localization loss to optimize for bounding box regression",
    )
    
    # Multi-task weights
    parser.add_argument("--cls_weight", type=float, default=1.0,
                        help="Weight for classification loss")
    parser.add_argument("--loc_weight", type=float, default=1.0,
                        help="Weight for localization loss")
    parser.add_argument("--seg_weight", type=float, default=1.0,
                        help="Weight for segmentation loss")
    
    # Checkpoint and logging
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use Weights & Biases for logging")
    parser.add_argument("--experiment_name", type=str, default="da6401-assignment2",
                        help="Experiment name for logging")
    
    # Hardware
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    
    # Tasks to run
    parser.add_argument("--task", type=str, choices=["classification", "localization", 
                                                       "segmentation", "multitask", "all"],
                        default="all",
                        help="Which task(s) to train")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = Trainer(args)
    
    # Run selected tasks
    if args.task in ["classification", "all"]:
        trainer.train_classification()
    
    if args.task in ["localization", "all"]:
        trainer.train_localization()
    
    if args.task in ["segmentation", "all"]:
        trainer.train_segmentation()
    
    if args.task in ["multitask", "all"]:
        trainer.train_multitask()
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)


if __name__ == "__main__":
    main()
