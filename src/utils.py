
import os
from PIL import Image

def save_uploaded_file(uploaded_file, path="data/samples/uploaded.jpg"):
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path

def load_image(path):
    return Image.open(path).convert("RGB")
