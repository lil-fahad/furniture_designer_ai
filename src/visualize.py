
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

def show_result(image, masks, room_labels, layout_ids):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)
    for i, mask in enumerate(masks):
        color = np.random.rand(3,)
        ax.contour(mask[0], colors=[color])
        ax.text(20, 30 + i*20, f"Room {i}: {room_labels[i]}, Layout {layout_ids[i]}", color="white", backgroundcolor="black")
    st.pyplot(fig)
