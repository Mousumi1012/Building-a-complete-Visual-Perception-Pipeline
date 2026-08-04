"""Dataset utilities for Oxford-IIIT Pet."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.image as mpimg
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DEFAULT_IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _find_dataset_root(root_dir: str | Path) -> Path:
    """Resolve the actual dataset root containing `images/` and `annotations/`."""
    root_path = Path(root_dir).expanduser().resolve()
    candidates = [
        root_path,
        root_path / "oxford_iiit_pet",
        root_path / "oxford-iiit-pet",
    ]

    if root_path.parent != root_path:
        candidates.extend(
            [
                root_path.parent / "oxford_iiit_pet",
                root_path.parent / "oxford-iiit-pet",
            ]
        )

    for candidate in candidates:
        if (candidate / "images").exists() and (candidate / "annotations").exists():
            return candidate

    raise FileNotFoundError(
        f"Could not locate an Oxford-IIIT Pet dataset under {root_path}. "
        "Expected `images/` and `annotations/` directories."
    )


def _read_split_file(split_path: Path) -> List[Dict[str, int | str]]:
    """Parse Oxford-IIIT Pet split files."""
    samples: List[Dict[str, int | str]] = []
    with split_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            if len(tokens) < 2:
                continue
            image_id = tokens[0]
            label = int(tokens[1]) - 1  # Convert 1-37 labels to 0-36.
            species = int(tokens[2]) if len(tokens) > 2 else -1
            breed_id = int(tokens[3]) if len(tokens) > 3 else -1
            samples.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "species": species,
                    "breed_id": breed_id,
                }
            )
    return samples


def _train_val_split(
    samples: Sequence[Dict[str, int | str]],
    split: str,
    val_ratio: float,
    split_seed: int,
) -> List[Dict[str, int | str]]:
    """Create a deterministic stratified train/val split from trainval.txt."""
    if split == "test":
        return list(samples)

    rng = random.Random(split_seed)
    samples_by_label: Dict[int, List[Dict[str, int | str]]] = {}
    for sample in samples:
        label = int(sample["label"])
        samples_by_label.setdefault(label, []).append(sample)

    train_samples: List[Dict[str, int | str]] = []
    val_samples: List[Dict[str, int | str]] = []

    for label_samples in samples_by_label.values():
        label_samples = list(label_samples)
        rng.shuffle(label_samples)

        if len(label_samples) < 2:
            train_samples.extend(label_samples)
            continue

        val_count = max(1, int(round(len(label_samples) * val_ratio)))
        val_count = min(val_count, len(label_samples) - 1)

        val_samples.extend(label_samples[:val_count])
        train_samples.extend(label_samples[val_count:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    if split == "train":
        return train_samples
    if split == "val":
        return val_samples

    raise ValueError(f"Unsupported split: {split}")


def _parse_bbox(xml_path: Path) -> List[float]:
    """Load a VOC-style bounding box in Pascal VOC format."""
    tree = ET.parse(xml_path)
    bbox = tree.find(".//bndbox")
    if bbox is None:
        raise ValueError(f"Bounding box not found in {xml_path}")

    xmin = float(bbox.findtext("xmin"))
    ymin = float(bbox.findtext("ymin"))
    xmax = float(bbox.findtext("xmax"))
    ymax = float(bbox.findtext("ymax"))
    return [xmin, ymin, xmax, ymax]


def _bbox_from_trimap(mask: np.ndarray) -> List[float]:
   
    height, width = mask.shape[:2]
    values, counts = np.unique(mask, return_counts=True)
    if len(values) == 0:
        return [0.0, 0.0, float(width), float(height)]

    background_value = values[np.argmax(counts)]
    foreground = mask != background_value
    ys, xs = np.where(foreground)

    if len(xs) == 0 or len(ys) == 0:
        return [0.0, 0.0, float(width), float(height)]

    xmin = float(xs.min())
    ymin = float(ys.min())
    xmax = float(xs.max() + 1)
    ymax = float(ys.max() + 1)
    return [xmin, ymin, xmax, ymax]


def _read_image_array(image_path: Path) -> np.ndarray:

    image = mpimg.imread(str(image_path))
    image = np.asarray(image)

    if image.dtype.kind == "f":
        scale = 255.0 if image.max() <= 1.0 + 1e-6 else 1.0
        image = np.rint(image * scale)

    return image.astype(np.uint8, copy=False)


def _load_rgb_image(image_path: Path) -> np.ndarray:
    """Load an RGB image without directly importing Pillow."""
    image = _read_image_array(image_path)

    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]

    return image


def _load_mask_image(mask_path: Path) -> np.ndarray:
    """Load a single-channel segmentation mask."""
    mask = _read_image_array(mask_path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask


def _resize_image_array(image: np.ndarray, image_size: int) -> np.ndarray:
    """Resize an HWC RGB image using torch interpolation."""
    image_tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)).astype(np.float32))
    image_tensor = image_tensor.unsqueeze(0)
    resized = F.interpolate(
        image_tensor,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return resized.squeeze(0).permute(1, 2, 0).cpu().numpy()


def _resize_mask_array(mask: np.ndarray, image_size: int) -> np.ndarray:
    """Resize a segmentation mask using nearest-neighbor interpolation."""
    mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(mask_tensor, size=(image_size, image_size), mode="nearest")
    return resized.squeeze(0).squeeze(0).round().to(torch.int64).cpu().numpy()


def _resize_sample(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    bbox: Optional[Sequence[float]],
    image_size: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[float]]]:
    """Resize image, mask, and bbox consistently to a square target size."""
    original_h, original_w = image.shape[:2]
    if original_h <= 0 or original_w <= 0:
        raise ValueError("Invalid image with non-positive dimensions.")

    resized_image = _resize_image_array(image, image_size)

    resized_mask = None
    if mask is not None:
        resized_mask = _resize_mask_array(mask, image_size)

    resized_bbox = None
    if bbox is not None:
        scale_x = image_size / float(original_w)
        scale_y = image_size / float(original_h)
        xmin, ymin, xmax, ymax = bbox
        resized_bbox = [
            xmin * scale_x,
            ymin * scale_y,
            xmax * scale_x,
            ymax * scale_y,
        ]

    return resized_image, resized_mask, resized_bbox


def _normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an RGB image using ImageNet statistics."""
    image = image.astype(np.float32) / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def _image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert an HWC NumPy image to a CHW float tensor."""
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image.astype(np.float32))


def _trimap_to_class_ids(mask: np.ndarray) -> np.ndarray:
    """Convert Oxford trimap values 1/2/3 to 0/1/2 class ids."""
    mask = mask.astype(np.int64)
    mask = np.clip(mask, 1, 3) - 1
    return mask


def _pascal_voc_to_center_box(bbox: Sequence[float]) -> List[float]:
    """Convert [xmin, ymin, xmax, ymax] to [x_center, y_center, width, height]."""
    xmin, ymin, xmax, ymax = bbox
    width = max(0.0, xmax - xmin)
    height = max(0.0, ymax - ymin)
    x_center = xmin + width / 2.0
    y_center = ymin + height / 2.0
    return [x_center, y_center, width, height]


def load_image_tensor(image_path: str | Path, image_size: int = DEFAULT_IMAGE_SIZE) -> torch.Tensor:
    """Load and preprocess a single RGB image for inference."""
    image = _load_rgb_image(Path(image_path))
    image, _, _ = _resize_sample(image=image, mask=None, bbox=None, image_size=image_size)
    image = _normalize_image(image)
    return _image_to_tensor(image)


class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader."""

    def __init__(
        self,
        root_dir: str,
        task: str = "multitask",
        split: str = "train",
        transform: Optional[Callable] = None,
        image_size: int = DEFAULT_IMAGE_SIZE,
        val_ratio: float = 0.2,
        split_seed: int = 42,
    ):
        self.root_dir = _find_dataset_root(root_dir)
        self.task = task
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.val_ratio = val_ratio
        self.split_seed = split_seed

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        if task not in {"classification", "localization", "segmentation", "multitask"}:
            raise ValueError(f"Unsupported task: {task}")

        annotations_dir = self.root_dir / "annotations"
        split_file = annotations_dir / ("test.txt" if split == "test" else "trainval.txt")
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        parsed_samples = _read_split_file(split_file)
        self.samples = _train_val_split(
            parsed_samples,
            split=split,
            val_ratio=val_ratio,
            split_seed=split_seed,
        )

        self.images_dir = self.root_dir / "images"
        self.trimaps_dir = annotations_dir / "trimaps"
        self.xml_dir = annotations_dir / "xmls"

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_transform(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bbox: List[float],
    ) -> Tuple[np.ndarray, np.ndarray, List[float]]:
        """Apply an optional transform to image/mask/bbox triplets."""
        if self.transform is None:
            return _resize_sample(image, mask, bbox, self.image_size)

        if hasattr(self.transform, "processors"):
            transformed = self.transform(
                image=image,
                mask=mask,
                bboxes=[bbox],
                bbox_labels=[0],
            )
            transformed_bbox = transformed.get("bboxes", [bbox])
            if not transformed_bbox:
                raise ValueError("Transform dropped the only bounding box.")
            image = transformed["image"]
            mask = transformed["mask"]
            bbox = list(transformed_bbox[0])

            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().permute(1, 2, 0).numpy()
            if isinstance(mask, torch.Tensor):
                mask = mask.detach().cpu().numpy()
            return image, mask, bbox

        return self.transform(image, mask, bbox)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_id = str(sample["image_id"])

        image_path = self.images_dir / f"{image_id}.jpg"
        trimap_path = self.trimaps_dir / f"{image_id}.png"
        xml_path = self.xml_dir / f"{image_id}.xml"

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not trimap_path.exists():
            raise FileNotFoundError(f"Trimap not found: {trimap_path}")
        image = _load_rgb_image(image_path)
        trimap = _load_mask_image(trimap_path)
        if xml_path.exists():
            bbox = _parse_bbox(xml_path)
        else:
            bbox = _bbox_from_trimap(trimap)

        image, trimap, bbox = self._apply_transform(image, trimap, bbox)

        image = _normalize_image(image)
        trimap = _trimap_to_class_ids(trimap)
        bbox = _pascal_voc_to_center_box(bbox)

        image_tensor = _image_to_tensor(image)
        label_tensor = torch.tensor(int(sample["label"]), dtype=torch.long)
        bbox_tensor = torch.tensor(bbox, dtype=torch.float32)
        trimap_tensor = torch.tensor(trimap, dtype=torch.long)

        return image_tensor, label_tensor, bbox_tensor, trimap_tensor
