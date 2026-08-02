from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image


def show_result(
    image: Image.Image,
    masks: Sequence[np.ndarray],
    room_results: Sequence[dict[str, object]],
) -> None:
    if len(masks) != len(room_results):
        raise ValueError("Each mask must have one room result")

    figure, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(image)
    color_map = plt.get_cmap("tab20")
    for index, (mask, result) in enumerate(zip(masks, room_results, strict=True)):
        mask_array = np.squeeze(np.asarray(mask)).astype(bool)
        color = color_map(index % color_map.N)
        axis.contour(mask_array, levels=[0.5], colors=[color], linewidths=2)
        rows, columns = np.where(mask_array)
        if rows.size:
            x = float(columns.mean())
            y = float(rows.mean())
        else:
            x, y = 20.0, 30.0 + index * 20.0
        label = (
            f"{result['room_name']} ({float(result['room_confidence']):.0%})\n"
            f"Layout {result['layout_id']} ({float(result['layout_confidence']):.0%})"
        )
        axis.text(
            x,
            y,
            label,
            color="white",
            ha="center",
            va="center",
            bbox={"facecolor": "black", "alpha": 0.72, "pad": 4},
        )
    axis.set_axis_off()
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
