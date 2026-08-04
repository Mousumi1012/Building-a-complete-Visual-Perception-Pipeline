"""Inference and evaluation module for DA6401 Assignment-2
Provides inference pipelines for classification, localization, segmentation, and multi-task learning.
"""

import argparse
from pathlib import Path
from typing import Dict
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

# Import custom modules
from models import (
    VGG11Classifier,
    VGG11Localizer,
    VGG11UNet,
    MultiTaskPerceptionModel,
)
from data.pets_dataset import OxfordIIITPetDataset, load_image_tensor


class Evaluator:
    """Evaluation orchestrator for all tasks."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = Path(args.checkpoint_dir)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Using device: {self.device}")

    # ============ TASK 1: Classification Inference ============
    
    def evaluate_classification(self):
        """Evaluate Task 1: Image Classification"""
        print("\n" + "="*60)
        print("TASK 1: Image Classification Evaluation")
        print("="*60)
        
        # Load model
        model = VGG11Classifier(num_classes=self.args.num_classes).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "classifier.pth",
            map_location=self.device
        )
        
        # Load state dict
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Test loader
        test_loader = self._get_dataloader("classification", "test")
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels, _, _ in test_loader:
                images = images.to(self.device)
                
                outputs = model(images)
                probs = F.softmax(outputs, dim=1)
                
                _, predicted = torch.max(probs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Compute metrics
        metrics = self._compute_classification_metrics(all_preds, all_labels)
        
        # Print results
        print(f"\nClassification Results:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
        print(f"  F1-Score (macro): {metrics['f1_macro']:.4f}")
        
        # Save confusion matrix
        self._plot_confusion_matrix(all_labels, all_preds, "classification")
        
        # Save metrics
        self._save_metrics(metrics, "classification")
        
        return metrics

    def predict_classification(self, image_path: str) -> Dict:
        """Run inference on a single image for classification."""
        model = VGG11Classifier(num_classes=self.args.num_classes).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "classifier.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Load and preprocess image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = model(image)
            probs = F.softmax(output, dim=1)
            confidence, pred_class = torch.max(probs, 1)
        
        return {
            "predicted_class": pred_class.item(),
            "confidence": confidence.item(),
            "probabilities": probs.cpu().numpy()[0],
        }

    # ============ TASK 2: Localization Inference ============
    
    def evaluate_localization(self):
        """Evaluate Task 2: Bounding Box Localization"""
        print("\n" + "="*60)
        print("TASK 2: Bounding Box Localization Evaluation")
        print("="*60)
        
        # Load model
        model = VGG11Localizer(in_channels=3).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "localizer.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Test loader
        test_loader = self._get_dataloader("localization", "test")
        
        all_pred_boxes = []
        all_target_boxes = []
        all_ious = []
        
        with torch.no_grad():
            for images, _, boxes, _ in test_loader:
                images = images.to(self.device)
                
                pred_boxes = model(images)
                
                all_pred_boxes.extend(pred_boxes.cpu().numpy())
                all_target_boxes.extend(boxes.numpy())
                
                # Compute IoU for each box
                ious = self._compute_batch_iou(pred_boxes, boxes.to(self.device))
                all_ious.extend(ious.cpu().numpy())
        
        all_ious = np.array(all_ious)
        
        # Compute metrics
        metrics = self._compute_localization_metrics(all_ious)
        
        # Print results
        print(f"\nLocalization Results:")
        print(f"  mAP@0.50: {metrics['map_50']:.4f}")
        print(f"  mAP@0.50:0.95: {metrics['map_50_95']:.4f}")
        print(f"  Mean IoU: {metrics['mean_iou']:.4f}")
        
        # Save metrics
        self._save_metrics(metrics, "localization")
        
        return metrics

    def predict_localization(self, image_path: str) -> Dict:
        """Run inference on a single image for localization."""
        model = VGG11Localizer(in_channels=3).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "localizer.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Load and preprocess image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            pred_box = model(image)
        
        return {
            "bounding_box": pred_box.cpu().numpy()[0],  # [x_c, y_c, w, h]
        }

    # ============ TASK 3: Segmentation Inference ============
    
    def evaluate_segmentation(self):
        """Evaluate Task 3: Semantic Segmentation"""
        print("\n" + "="*60)
        print("TASK 3: Semantic Segmentation Evaluation")
        print("="*60)
        
        # Load model
        model = VGG11UNet(num_classes=self.args.seg_classes).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "unet.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Test loader
        test_loader = self._get_dataloader("segmentation", "test")
        
        all_pred_masks = []
        all_target_masks = []
        all_ious_per_class = [[] for _ in range(self.args.seg_classes)]
        all_dice_per_class = [[] for _ in range(self.args.seg_classes)]
        pixel_accuracies = []
        
        with torch.no_grad():
            for images, _, _, masks in test_loader:
                images = images.to(self.device)
                masks = masks.long().to(self.device)
                
                outputs = model(images)
                pred_masks = torch.argmax(outputs, dim=1)
                
                all_pred_masks.extend(pred_masks.cpu().numpy())
                all_target_masks.extend(masks.cpu().numpy())
                pixel_accuracies.append((pred_masks == masks).float().mean().item())
                
                # Compute per-class IoU
                for cls in range(self.args.seg_classes):
                    iou = self._compute_class_iou(pred_masks, masks, cls)
                    all_ious_per_class[cls].append(iou)
                    dice = self._compute_class_dice(pred_masks, masks, cls)
                    all_dice_per_class[cls].append(dice)
        
        all_pred_masks = np.array(all_pred_masks)
        all_target_masks = np.array(all_target_masks)
        
        # Compute metrics
        miou_per_class = [np.mean(ious) if ious else 0.0 
                          for ious in all_ious_per_class]
        dice_per_class = [np.mean(scores) if scores else 0.0
                          for scores in all_dice_per_class]
        metrics = {
            "miou": np.mean(miou_per_class),
            "miou_per_class": miou_per_class,
            "dice": np.mean(dice_per_class),
            "dice_per_class": dice_per_class,
            "pixel_accuracy": np.mean(pixel_accuracies) if pixel_accuracies else 0.0,
        }
        
        # Print results
        print(f"\nSegmentation Results:")
        print(f"  Mean IoU: {metrics['miou']:.4f}")
        print(f"  Mean Dice: {metrics['dice']:.4f}")
        print(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
        for cls, iou in enumerate(miou_per_class):
            print(f"  IoU Class {cls}: {iou:.4f}")
        
        # Save metrics
        self._save_metrics(metrics, "segmentation")
        
        return metrics

    def predict_segmentation(self, image_path: str) -> Dict:
        """Run inference on a single image for segmentation."""
        model = VGG11UNet(num_classes=self.args.seg_classes).to(self.device)
        checkpoint = torch.load(
            self.checkpoint_dir / "unet.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Load and preprocess image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = model(image)
            pred_mask = torch.argmax(output, dim=1)
        
        return {
            "segmentation_mask": pred_mask.cpu().numpy()[0],
            "class_probabilities": F.softmax(output, dim=1).cpu().numpy()[0],
        }

    # ============ TASK 4: Multi-Task Inference ============
    
    def evaluate_multitask(self):
        """Evaluate Task 4: Multi-Task Learning"""
        print("\n" + "="*60)
        print("TASK 4: Multi-Task Learning Evaluation")
        print("="*60)
        
        # Load model
        model = MultiTaskPerceptionModel(
            num_breeds=self.args.num_classes,
            seg_classes=self.args.seg_classes
        ).to(self.device)
        
        checkpoint = torch.load(
            self.checkpoint_dir / "multitask.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Test loader
        test_loader = self._get_dataloader("multitask", "test")
        
        all_cls_preds = []
        all_cls_labels = []
        all_loc_ious = []
        all_seg_ious = []
        all_seg_dice = []
        
        with torch.no_grad():
            for images, labels, boxes, masks in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                boxes = boxes.to(self.device)
                masks = masks.long().to(self.device)
                
                outputs = model(images)
                
                # Classification
                cls_probs = F.softmax(outputs["classification"], dim=1)
                _, cls_preds = torch.max(cls_probs, 1)
                all_cls_preds.extend(cls_preds.cpu().numpy())
                all_cls_labels.extend(labels.cpu().numpy())
                
                # Localization
                loc_ious = self._compute_batch_iou(outputs["localization"], boxes)
                all_loc_ious.extend(loc_ious.cpu().numpy())
                
                # Segmentation
                seg_preds = torch.argmax(outputs["segmentation"], dim=1)
                for cls in range(self.args.seg_classes):
                    seg_iou = self._compute_class_iou(seg_preds, masks, cls)
                    all_seg_ious.append(seg_iou)
                    seg_dice = self._compute_class_dice(seg_preds, masks, cls)
                    all_seg_dice.append(seg_dice)
        
        all_cls_preds = np.array(all_cls_preds)
        all_cls_labels = np.array(all_cls_labels)
        all_loc_ious = np.array(all_loc_ious)
        all_seg_ious = np.array(all_seg_ious)
        all_seg_dice = np.array(all_seg_dice)
        
        # Compute metrics
        cls_metrics = self._compute_classification_metrics(all_cls_preds, all_cls_labels)
        loc_metrics = self._compute_localization_metrics(all_loc_ious)
        seg_miou = np.mean(all_seg_ious)
        seg_dice = np.mean(all_seg_dice)
        
        metrics = {
            "classification_accuracy": cls_metrics["accuracy"],
            "classification_f1_macro": cls_metrics["f1_macro"],
            "localization_map_50": loc_metrics["map_50"],
            "localization_map_50_95": loc_metrics["map_50_95"],
            "localization_mean_iou": loc_metrics["mean_iou"],
            "segmentation_miou": seg_miou,
            "segmentation_dice": seg_dice,
            "combined_score": (
                cls_metrics["f1_macro"] * 0.3 + loc_metrics["map_50_95"] * 0.3 + seg_dice * 0.4
            ),
        }
        
        # Print results
        print(f"\nMulti-Task Results:")
        print(f"  Classification Accuracy: {metrics['classification_accuracy']:.4f}")
        print(f"  Classification Macro F1: {metrics['classification_f1_macro']:.4f}")
        print(f"  Localization mAP@0.50: {metrics['localization_map_50']:.4f}")
        print(f"  Localization mAP@0.50:0.95: {metrics['localization_map_50_95']:.4f}")
        print(f"  Segmentation mIoU: {seg_miou:.4f}")
        print(f"  Segmentation Dice: {seg_dice:.4f}")
        print(f"  Combined Score: {metrics['combined_score']:.4f}")
        
        # Save metrics
        self._save_metrics(metrics, "multitask")
        
        return metrics

    def predict_multitask(self, image_path: str) -> Dict:
        """Run inference on a single image for all tasks."""
        model = MultiTaskPerceptionModel(
            num_breeds=self.args.num_classes,
            seg_classes=self.args.seg_classes
        ).to(self.device)
        
        checkpoint = torch.load(
            self.checkpoint_dir / "multitask.pth",
            map_location=self.device
        )
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Load and preprocess image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = model(image)
        
        cls_probs = F.softmax(outputs["classification"], dim=1)
        seg_probs = F.softmax(outputs["segmentation"], dim=1)
        
        _, cls_pred = torch.max(cls_probs, 1)
        seg_pred = torch.argmax(outputs["segmentation"], dim=1)
        
        return {
            "classification": {
                "predicted_class": cls_pred.item(),
                "confidence": cls_probs.max().item(),
            },
            "localization": {
                "bounding_box": outputs["localization"].cpu().numpy()[0],
            },
            "segmentation": {
                "mask": seg_pred.cpu().numpy()[0],
                "class_probabilities": seg_probs.cpu().numpy()[0],
            },
        }

    # ============ Utility Methods ============
    
    def _get_dataloader(self, task: str, split: str) -> DataLoader:
        """Create a DataLoader for the specified task and split."""
        dataset = OxfordIIITPetDataset(
            root_dir=self.args.data_dir,
            task=task,
            split=split,
            transform=None,
            image_size=self.args.image_size,
            val_ratio=self.args.val_ratio,
            split_seed=self.args.split_seed,
        )
        
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers
        )

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess a single image."""
        return load_image_tensor(image_path, image_size=self.args.image_size)

    def _compute_classification_metrics(self, preds: np.ndarray, labels: np.ndarray) -> Dict:
        """Compute classification metrics."""
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        }

    def _compute_localization_metrics(self, ious: np.ndarray) -> Dict:
        """Compute mAP-style localization metrics from per-sample IoUs.

        The model predicts one box per image without a confidence score, so the
        local evaluator approximates single-object mAP with threshold hit rates
        averaged across the standard IoU thresholds.
        """
        thresholds = np.arange(0.50, 1.00, 0.05)
        ap_per_threshold = [float(np.mean(ious >= threshold)) for threshold in thresholds]

        return {
            "map_50": ap_per_threshold[0],
            "map_50_95": float(np.mean(ap_per_threshold)),
            "mean_iou": float(np.mean(ious)),
            "ap_per_threshold": ap_per_threshold,
        }

    def _compute_batch_iou(self, pred_boxes: torch.Tensor, 
                           target_boxes: torch.Tensor) -> torch.Tensor:
        """Compute IoU for a batch of bounding boxes.
        Assumes format: (x_center, y_center, width, height)
        """
        # Convert center format to corner format (x1, y1, x2, y2)
        pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
        pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
        pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
        pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2
        
        target_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
        target_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
        target_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
        target_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2
        
        # Compute intersection
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h
        
        # Compute union
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area
        
        # Compute IoU
        iou = inter_area / (union_area + 1e-6)
        
        return iou

    def _compute_class_iou(self, pred_mask: torch.Tensor, target_mask: torch.Tensor, 
                           class_id: int) -> float:
        """Compute IoU for a specific class."""
        pred_class = pred_mask == class_id
        target_class = target_mask == class_id
        
        intersection = (pred_class & target_class).sum().float()
        union = (pred_class | target_class).sum().float()
        
        if union == 0:
            return 1.0  # If no pixels of this class, consider it perfect
        
        return (intersection / union).item()

    def _compute_class_dice(
        self,
        pred_mask: torch.Tensor,
        target_mask: torch.Tensor,
        class_id: int,
    ) -> float:
        """Compute Dice score for a specific class."""
        pred_class = pred_mask == class_id
        target_class = target_mask == class_id

        intersection = (pred_class & target_class).sum().float()
        total = pred_class.sum().float() + target_class.sum().float()

        if total == 0:
            return 1.0

        return (2.0 * intersection / total).item()

    def _plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               task: str):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        plt.imshow(cm, cmap="Blues")
        plt.colorbar()
        plt.title(f"Confusion Matrix - {task}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")

        if cm.shape[0] <= 20:
            threshold = cm.max() / 2.0 if cm.size else 0.0
            for row_index in range(cm.shape[0]):
                for col_index in range(cm.shape[1]):
                    color = "white" if cm[row_index, col_index] > threshold else "black"
                    plt.text(
                        col_index,
                        row_index,
                        str(cm[row_index, col_index]),
                        ha="center",
                        va="center",
                        color=color,
                    )
        
        save_path = self.output_dir / f"confusion_matrix_{task}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved confusion matrix to {save_path}")

    def _save_metrics(self, metrics: Dict, task: str):
        """Save metrics to JSON file."""
        save_path = self.output_dir / f"metrics_{task}.json"
        
        # Convert numpy types to Python types for JSON serialization
        metrics_serializable = {}
        for key, value in metrics.items():
            if isinstance(value, np.ndarray):
                metrics_serializable[key] = value.tolist()
            elif isinstance(value, (np.floating, np.integer)):
                metrics_serializable[key] = float(value)
            else:
                metrics_serializable[key] = value
        
        with open(save_path, 'w') as f:
            json.dump(metrics_serializable, f, indent=4)
        
        print(f"Saved metrics to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate multi-task perception model on Oxford-IIIT Pet dataset"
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
    
    # Checkpoint and output
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                        help="Directory containing saved checkpoints")
    parser.add_argument("--output_dir", type=str, default="./eval_results",
                        help="Directory to save evaluation results")
    
    # Inference arguments
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    
    # Tasks to evaluate
    parser.add_argument("--task", type=str, 
                        choices=["classification", "localization", "segmentation", 
                                 "multitask", "all"],
                        default="all",
                        help="Which task(s) to evaluate")
    
    # Single image inference
    parser.add_argument("--image_path", type=str, default=None,
                        help="Path to single image for inference")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = Evaluator(args)
    
    # Single image inference
    if args.image_path:
        print("\nRunning inference on single image...")
        results = evaluator.predict_multitask(args.image_path)
        print("\nInference Results:")
        print(json.dumps(results, indent=2, default=str))
        return
    
    # Full evaluation
    if args.task in ["classification", "all"]:
        evaluator.evaluate_classification()
    
    if args.task in ["localization", "all"]:
        evaluator.evaluate_localization()
    
    if args.task in ["segmentation", "all"]:
        evaluator.evaluate_segmentation()
    
    if args.task in ["multitask", "all"]:
        evaluator.evaluate_multitask()
    
    print("\n" + "="*60)
    print("Evaluation completed!")
    print("="*60)


if __name__ == "__main__":
    main()
