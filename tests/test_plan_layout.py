import numpy as np
import torch
from torch import nn

from src.plan_layout import mask_to_state, plan_layout


class DeterministicModel(nn.Module):
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        occupancy = state.mean(dim=1, keepdim=True)
        return torch.cat([1 - occupancy, occupancy], dim=1)


def test_mask_to_state_is_deterministic_and_spatial() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 1
    first = mask_to_state(mask)
    second = mask_to_state(mask)
    assert first.shape == (1, 100)
    assert torch.equal(first, second)
    assert 0 < float(first.mean()) < 1


def test_layout_prediction_depends_on_mask_occupancy() -> None:
    model = DeterministicModel()
    sparse = np.zeros((20, 20), dtype=np.uint8)
    sparse[0:2, 0:2] = 1
    dense = np.ones((20, 20), dtype=np.uint8)

    sparse_result = plan_layout(sparse, model)
    dense_result = plan_layout(dense, model)

    assert sparse_result["layout_id"] == 0
    assert dense_result["layout_id"] == 1
    assert sparse_result["state_occupancy"] < dense_result["state_occupancy"]
