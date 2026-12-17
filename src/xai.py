import os
from pathlib import Path
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = BASE_DIR / "models" / "best_model.pth"
HF_URL = "https://huggingface.co/vigocandra/lung-cancer-classification-models/resolve/main/resnet50_best_model.pt"

CLASSES = ["Adenocarcinoma", "Large cell carcinoma", "Normal", "Squamous cell carcinoma"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def infer_architecture(checkpoint):
    """Detect arch from checkpoint. Default to resnet50 for HF file."""
    if isinstance(checkpoint, dict):
        for key in ("arch", "architecture", "model_name", "model_arch"):
            if key in checkpoint and isinstance(checkpoint[key], str):
                return checkpoint[key].lower()
        # Pure state_dict -> check keys
        sd = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        if isinstance(sd, dict):
            keys = list(sd.keys())
            if any("layer4" in k for k in keys) and any("fc.weight" in k for k in keys):
                return "resnet50"
            if any("features." in k for k in keys):
                return "efficientnet_b0"
    return "resnet50"

def build_model(arch, num_classes=4):
    if "efficientnet" in arch:
        m = models.efficientnet_b0(weights=None)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
        target = m.features[-1]
        return m, target
    # default resnet50
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    target = m.layer4[-1]
    return m, target

def load_model(checkpoint_path=None, device=None):
    device = device or DEVICE
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_PATH

    # Download real model if not on Cloud
    if not checkpoint_path.exists():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model from {HF_URL} ...")
        urllib.request.urlretrieve(HF_URL, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # HF file is pure state_dict -> wrap it
    if isinstance(checkpoint, dict) and "state_dict" not in checkpoint and "model_state_dict" not in checkpoint:
        # If keys look like weights (conv1.weight etc), it's a state_dict
        if any("weight" in str(k) for k in list(checkpoint.keys())[:5]):
            checkpoint = {
                "state_dict": checkpoint,
                "classes": CLASSES,
                "arch": "resnet50",
                "architecture": "resnet50",
                "model_name": "resnet50",
            }

    if isinstance(checkpoint, dict):
        classes = list(checkpoint.get("classes", checkpoint.get("class_names", CLASSES)))
        state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        arch = infer_architecture(checkpoint)
    else:
        classes = CLASSES
        state = checkpoint
        arch = "resnet50"

    model, target_layer = build_model(arch, num_classes=len(classes))

    # Handle state_dict with/without "module." prefix
    if isinstance(state, dict):
        new_state = {}
        for k, v in state.items():
            nk = k.replace("module.", "")
            new_state[nk] = v
        state = new_state

    try:
        model.load_state_dict(state, strict=False)
    except Exception as e:
        print(f"load_state_dict warning: {e}")
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()
    return model, classes, target_layer, arch

def preprocess_image(image: Image.Image):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return tf(image.convert("RGB")).unsqueeze(0).to(DEVICE)

def predict(model, image: Image.Image, classes):
    x = preprocess_image(image)
    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx]), probs

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hook_handles = []
        self.hook_handles.append(target_layer.register_forward_hook(self._forward_hook))
        self.hook_handles.append(target_layer.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, image: Image.Image, class_idx=None):
        self.model.zero_grad()
        x = preprocess_image(image)
        out = self.model(x)
        if class_idx is None:
            class_idx = int(torch.argmax(out, dim=1).item())
        loss = out[0, class_idx]
        loss.backward()
        grads = self.gradients[0]
        acts = self.activations[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0).cpu().numpy()
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = cv2.resize(cam, (224, 224))
        return cam, class_idx

    def remove(self):
        for h in self.hook_handles:
            h.remove()

def overlay_gradcam(image: Image.Image, cam):
    img = np.array(image.convert("RGB").resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * img + 0.4 * heatmap)
    return Image.fromarray(overlay)
