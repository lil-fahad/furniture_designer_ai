
import torch
import timm
from torchvision import transforms
from PIL import Image

def load_classifier(model_path="models/efficientnet/model.pth", num_classes=4):
    model = timm.create_model("tf_efficientnet_b0", pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def classify(image, model):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        pred = torch.argmax(model(x), dim=1).item()
    return pred
