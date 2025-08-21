
import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

def load_segmentor(model_path="models/segment_anything/model.pth"):
    sam = sam_model_registry["vit_b"](checkpoint=model_path)
    return SamPredictor(sam)

def segment_image(predictor, image):
    image_np = np.array(image)
    predictor.set_image(image_np)
    H, W = image_np.shape[:2]
    masks, _, _ = predictor.predict(
        point_coords=np.array([[W//2, H//2]]),
        point_labels=np.array([1]),
        multimask_output=True
    )
    return masks
