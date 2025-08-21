
import torch

def load_layout_model(path="models/layout_planner/target_net.pth", state_dim=100, action_dim=10):
    model = torch.load(path, map_location="cpu")
    model.eval()
    return model

def plan_layout(mask, model):
    with torch.no_grad():
        state = torch.rand(1, 100)
        action = model(state).argmax(dim=1).item()
    return action
