import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# Page configuration
st.set_page_config(
    page_title="Lung Cancer CT & Grad-CAM",
    page_icon="🫁",
    layout="wide",
)

CLASSES: List[str] = ["Normal", "Benign", "Malignant"]
IMG_SIZE: int = 224

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_if_url(url: str, dest_path: Path) -> bool:
    """Download checkpoint if a valid URL is provided; return True if file exists and is non-empty."""
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return True
    if not url:
        return False
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as out:
            data = resp.read()
            if not data or len(data) < 1024:
                return False
            out.write(data)
        return True
    except Exception as exc:
        st.warning(f"Could not download weights from URL ({exc}). Using fallback weights.")
        return False


def extract_state_dict(checkpoint: object) -> Dict[str, torch.Tensor]:
    """Safely extract a model state_dict from raw state_dict or wrapped checkpoint dicts."""
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dictionary, got {type(checkpoint).__name__}")

    raw_sd = None
    for candidate_key in ("model_state_dict", "state_dict", "model", "weights"):
        if candidate_key in checkpoint and isinstance(checkpoint[candidate_key], dict):
            raw_sd = checkpoint[candidate_key]
            break

    if raw_sd is None:
        raw_sd = checkpoint

    cleaned_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not isinstance(k, str) or not torch.is_tensor(v):
            continue
        new_key = k.removeprefix("module.").removeprefix("model.")
        cleaned_sd[new_key] = v

    if not cleaned_sd:
        raise ValueError("No valid tensor weights found inside checkpoint.")

    return cleaned_sd


def build_architecture(arch_name: str, num_classes: int = len(CLASSES)) -> Tuple[nn.Module, nn.Module]:
    """Build ResNet50 or EfficientNet-B0 and return (model, target_conv_layer)."""
    if arch_name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]
    else:
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        target_layer = model.layer4[-1]

    return model, target_layer


def get_hf_url_for_arch(arch_name: str) -> str:
    """Read optional Hugging Face checkpoint URL from st.secrets or environment variables."""
    key_map = {
        "ResNet50": ("RESNET50_CKPT_URL", "resnet50_ckpt_url"),
        "EfficientNet-B0": ("EFFICIENTNET_CKPT_URL", "efficientnet_ckpt_url"),
    }
    env_key, secret_key = key_map.get(arch_name, ("", ""))

    if env_key and os.environ.get(env_key):
        return os.environ[env_key].strip()

    try:
        if secret_key and secret_key in st.secrets:
            return str(st.secrets[secret_key]).strip()
    except Exception:
        pass

    return ""


@st.cache_resource(show_spinner="Loading model weights...")
def load_classifier(arch_name: str) -> Tuple[nn.Module, nn.Module, str]:
    """Load model checkpoint safely without KeyError on pure state_dict files."""
    device = get_device()
    model, target_layer = build_architecture(arch_name, num_classes=len(CLASSES))

    filename = "efficientnet_lung.pth" if arch_name == "EfficientNet-B0" else "resnet50_lung.pth"
    ckpt_path = MODELS_DIR / filename
    hf_url = get_hf_url_for_arch(arch_name)

    has_file = download_if_url(hf_url, ckpt_path)
    status_note = f"Loaded fine-tuned checkpoint ({ckpt_path.name})"

    if has_file:
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = extract_state_dict(checkpoint)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing:
                status_note += f" — {len(missing)} keys initialized freshly"
        except Exception as exc:
            status_note = f"Checkpoint load fallback ({exc}); running untrained head"
    else:
        status_note = (
            f"No local checkpoint at models/{filename} and no URL configured; "
            "running with randomly initialized classification head."
        )

    model.to(device)
    model.eval()
    return model, target_layer, status_note


def preprocess_image(pil_img: Image.Image) -> Tuple[torch.Tensor, np.ndarray]:
    """Convert uploaded CT image to normalized tensor and RGB display array."""
    rgb_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    rgb_np = np.array(rgb_img, dtype=np.uint8)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = tf(rgb_img).unsqueeze(0)
    return tensor, rgb_np


def compute_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    rgb_np: np.ndarray,
) -> Tuple[str, float, List[float], np.ndarray]:
    """Run forward + backward pass and generate Grad-CAM heatmap overlay."""
    device = get_device()
    input_tensor = input_tensor.to(device).requires_grad_(True)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output)

    def backward_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0])

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

        score = logits[0, pred_idx]
        score.backward()

        if activations and gradients:
            act = activations[0].detach()
            grad = gradients[0].detach()
            weights = torch.mean(grad, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * act, dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy()
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max > cam_min:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np)
        else:
            cam_np = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        heatmap_uint8 = np.uint8(255 * cam_np)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb_np, 0.6, heatmap_rgb, 0.4, 0)

        return CLASSES[pred_idx], confidence, [float(p) for p in probs.detach().cpu()], overlay
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def main() -> None:
    st.title("🫁 Lung Cancer CT Classification & Grad-CAM")
    st.caption(
        "Academic & research prototype using CNNs and Grad-CAM explainability. "
        "Not for clinical diagnosis."
    )

    with st.sidebar:
        st.header("Model Settings")
        arch_choice = st.selectbox(
            "Select Backbone",
            options=["EfficientNet-B0", "ResNet50"],
            index=0,
        )
        st.markdown(
            "Optional: set `EFFICIENTNET_CKPT_URL` or `RESNET50_CKPT_URL` "
            "in Streamlit Cloud Secrets to download `.pth` weights automatically."
        )

    model, target_layer, status_note = load_classifier(arch_choice)
    st.info(status_note)

    uploaded_file = st.file_uploader(
        "Upload a Lung CT Scan (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is None:
        st.write("Upload a CT scan image above to view class probabilities and a Grad-CAM heatmap.")
        return

    pil_img = Image.open(uploaded_file)
    input_tensor, rgb_np = preprocess_image(pil_img)
    pred_label, confidence, class_probs, overlay_np = compute_gradcam(
        model=model,
        target_layer=target_layer,
        input_tensor=input_tensor,
        rgb_np=rgb_np,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original CT Scan")
        st.image(rgb_np, use_container_width=True)

    with col2:
        st.subheader("Grad-CAM Heatmap Overlay")
        st.image(overlay_np, use_container_width=True)

    st.subheader("Prediction Results")
    st.metric(
        label="Predicted Class",
        value=pred_label,
        delta=f"{confidence * 100:.2f}% confidence",
    )

    prob_cols = st.columns(len(CLASSES))
    for idx, cls_name in enumerate(CLASSES):
        with prob_cols[idx]:
            st.metric(label=cls_name, value=f"{class_probs[idx] * 100:.2f}%")


if __name__ == "__main__":
    main()
                          
