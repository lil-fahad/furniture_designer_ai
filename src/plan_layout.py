from __future__ import annotations

from math import isqrt
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LayoutPlanner(nn.Module):
    def __init__(self, state_dim: int = 100, action_dim: int = 10) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


def load_layout_model(
    path: str = "models/layout_planner/target_net.pth",
    state_dim: int = 100,
    action_dim: int = 10,
) -> nn.Module:
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Layout model not found: {checkpoint_path}")

    if checkpoint_path.suffix in {".ts", ".torchscript"}:
        model = torch.jit.load(str(checkpoint_path), map_location="cpu")
        model.eval()
        return model

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
        state_dim = int(checkpoint.get("state_dim", state_dim))
        action_dim = int(checkpoint.get("action_dim", action_dim))
    else:
        raise ValueError("Layout checkpoint must contain a state dictionary or be TorchScript")
    if not isinstance(state_dict, dict):
        raise ValueError("Layout checkpoint does not contain a valid state dictionary")

    model = LayoutPlanner(state_dim=state_dim, action_dim=action_dim)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def mask_to_state(mask: np.ndarray, state_dim: int = 100) -> torch.Tensor:
    array = np.asarray(mask)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D room mask, received shape {array.shape}")

    side = isqrt(state_dim)
    if side * side != state_dim:
        raise ValueError("state_dim must be a perfect square for spatial pooling")

    binary = torch.as_tensor(array > 0, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(binary, output_size=(side, side))
    return pooled.flatten(start_dim=1)


def plan_layout(mask: np.ndarray, model: nn.Module, state_dim: int = 100) -> dict[str, object]:
    state = mask_to_state(mask, state_dim=state_dim)
    with torch.inference_mode():
        logits = model(state)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
            raise ValueError("Layout model must return a [batch, actions] tensor")
        probabilities = torch.softmax(logits, dim=1)
        confidence, action = probabilities.max(dim=1)
    return {
        "layout_id": int(action.item()),
        "confidence": float(confidence.item()),
        "state_occupancy": float(state.mean().item()),
    }
