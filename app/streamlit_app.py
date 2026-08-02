from __future__ import annotations

import streamlit as st

from src.classify_rooms import classify, load_classifier
from src.detect_rooms import load_segmentor, segment_image
from src.plan_layout import load_layout_model, plan_layout
from src.utils import load_image, save_uploaded_file
from src.visualize import show_result

ROOM_NAMES = ["Living Room", "Bedroom", "Kitchen", "Bathroom"]

st.set_page_config(page_title="Furniture AI Designer", page_icon="🪑", layout="wide")
st.title("🪑 Furniture AI Designer")
st.caption("Deterministic room segmentation, masked classification, and layout inference.")


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    return load_classifier(), load_segmentor(), load_layout_model()


uploaded = st.file_uploader("Upload Floor Plan", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image_path = save_uploaded_file(uploaded)
        image = load_image(image_path)
        classifier, segmentor, layout_model = load_models()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Model initialization failed: {exc}")
        st.stop()

    st.image(image, caption="Uploaded floor plan", use_container_width=True)
    with st.spinner("Segmenting and analyzing rooms..."):
        masks = segment_image(segmentor, image)
    if not masks:
        st.warning("No stable room masks were detected. Try a clearer, higher-contrast floor plan.")
        st.stop()

    room_results: list[dict[str, object]] = []
    progress = st.progress(0.0)
    for index, mask in enumerate(masks, start=1):
        room_prediction = classify(image, classifier, mask)
        layout_prediction = plan_layout(mask, layout_model)
        class_id = int(room_prediction["class_id"])
        room_name = ROOM_NAMES[class_id] if 0 <= class_id < len(ROOM_NAMES) else "Unknown"
        room_results.append(
            {
                "room_name": room_name,
                "room_confidence": float(room_prediction["confidence"]),
                "layout_id": int(layout_prediction["layout_id"]),
                "layout_confidence": float(layout_prediction["confidence"]),
                "occupancy": float(layout_prediction["state_occupancy"]),
            }
        )
        progress.progress(index / len(masks))
    progress.empty()

    show_result(image, masks, room_results)
    st.subheader("Structured results")
    st.dataframe(room_results, use_container_width=True)
