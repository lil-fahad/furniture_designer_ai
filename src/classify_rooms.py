from __future__ import annotations

from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_classifier(
    model_path: str = "models/efficientnet/model.pth",
    num_classes: int = 4,
) -> torch.nn.Module:
    checkpoint_path = Path(model_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Room classifier not found: {checkpoint_path}")

    model = timm.create_model("tf_efficientnet_b0", pretrained=False, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
    else:
        raise ValueError("Classifier checkpoint must contain a state dictionary")
    if not isinstance(state_dict, dict):
        raise ValueError("Classifier checkpoint does not contain a valid state dictionary")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def crop_to_mask(image: Image.Image, mask: np.ndarray, padding: int = 8) -> Image.Image:
    mask_array = np.squeeze(np.asarray(mask)).astype(bool)
    if mask_array.ndim != 2:
        raise ValueError(f"Expected a 2D mask, received shape {mask_array.shape}")
    rows, columns = np.where(mask_array)
    if rows.size == 0:
        raise ValueError("Room mask is empty")

    if mask_array.shape != (image.height, image.width):
        mask_image = Image.fromarray((mask_array * 255).astype(np.uint8))
        mask_image = mask_image.resize(image.size, resample=Image.Resampling.NEAREST)
        mask_array = np.asarray(mask_image) > 0
        rows, columns = np.where(mask_array)

    left = max(int(columns.min()) - padding, 0)
    top = max(int(rows.min()) - padding, 0)
    right = min(int(columns.max()) + padding + 1, image.width)
    bottom = min(int(rows.max()) + padding + 1, image.height)
    return image.convert("RGB").crop((left, top, right, bottom))


def classify(
    image: Image.Image,
    model: torch.nn.Module,
    mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    region = crop_to_mask(image, mask) if mask is not None else image.convert("RGB")
    tensor = _TRANSFORM(region).unsqueeze(0)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, prediction = probabilities.max(dim=1)
    return {
        "class_id": int(prediction.item()),
        "confidence": float(confidence.item()),
    }
