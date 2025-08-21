
import streamlit as st
from src.utils import save_uploaded_file, load_image
from src.classify_rooms import load_classifier, classify
from src.detect_rooms import load_segmentor, segment_image
from src.plan_layout import load_layout_model, plan_layout
from src.visualize import show_result

room_names = ["Living Room", "Bedroom", "Kitchen", "Bathroom"]

st.title("🪑 Furniture AI Designer")

uploaded = st.file_uploader("Upload Floor Plan", type=["jpg", "jpeg", "png"])
if uploaded:
    img_path = save_uploaded_file(uploaded)
    image = load_image(img_path)

    classifier = load_classifier()
    segmentor = load_segmentor()
    layout_model = load_layout_model()

    masks = segment_image(segmentor, image)

    room_labels = []
    layout_ids = []

    for mask in masks:
        room_type = classify(image, classifier)
        layout_id = plan_layout(mask, layout_model)
        room_labels.append(room_names[room_type])
        layout_ids.append(layout_id)

    show_result(image, masks, room_labels, layout_ids)
