from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def load_segmentor(
    model_path: str = "models/segment_anything/model.pth",
    model_type: str = "vit_b",
    device: str | None = None,
) -> SamAutomaticMaskGenerator:
    checkpoint = Path(model_path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Segment Anything checkpoint not found: {checkpoint}")
    if model_type not in sam_model_registry:
        raise ValueError(f"Unsupported SAM model type: {model_type}")

    runtime_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=runtime_device)
    sam.eval()
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=24,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=256,
    )


def segment_image(
    generator: SamAutomaticMaskGenerator,
    image: Image.Image,
    *,
    min_area_ratio: float = 0.01,
    max_masks: int = 20,
) -> list[np.ndarray]:
    if not 0 < min_area_ratio < 1:
        raise ValueError("min_area_ratio must be between zero and one")
    if max_masks < 1:
        raise ValueError("max_masks must be positive")

    image_array = np.asarray(image.convert("RGB"))
    image_area = image_array.shape[0] * image_array.shape[1]
    annotations = generator.generate(image_array)
    accepted = [
        annotation
        for annotation in annotations
        if int(annotation.get("area", 0)) >= image_area * min_area_ratio
    ]
    accepted.sort(
        key=lambda annotation: (
            -float(annotation.get("predicted_iou", 0)),
            -float(annotation.get("stability_score", 0)),
            -int(annotation.get("area", 0)),
        )
    )

    masks: list[np.ndarray] = []
    for annotation in accepted:
        candidate = np.asarray(annotation["segmentation"], dtype=bool)
        if any(_intersection_over_union(candidate, existing) > 0.90 for existing in masks):
            continue
        masks.append(candidate)
        if len(masks) >= max_masks:
            break
    return masks


def _intersection_over_union(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    union = np.logical_or(first, second).sum()
    return float(intersection / union) if union else 0.0
