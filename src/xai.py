from __future__ import annotations

from pathlib import Path
import urllib.request

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


def infer_architecture(checkpoint: dict, checkpoint_path: Path | None = None) -> str:
    """Infer whether the checkpoint is ResNet50 or EfficientNet-B0."""
    arch = ""
    if isinstance(checkpoint, dict):
        arch = str(checkpoint.get("arch") or checkpoint.get("model_name") or "").lower()

    if "efficientnet" in arch:
        return "efficientnet_b0"
    if "resnet" in arch:
        return "resnet50"

    if checkpoint_path is not None:
        name = checkpoint_path.name.lower()
        if "efficientnet" in name:
            return "efficientnet_b0"
        if "resnet" in name:
            return "resnet50"

    state_dict = (
        checkpoint.get("model_state_dict")
        or checkpoint.get("state_dict")
        or (checkpoint if isinstance(checkpoint, dict) else {})
    )
    state_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []

    if any(str(key).startswith("layer4.") or ".layer4." in str(key) for key in state_keys):
        return "resnet50"
    if any(str(key).startswith("features.") or ".features." in str(key) for key in state_keys):
        return "efficientnet_b0"

    return "resnet50"


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], nn.Module, str]:
    """Load trained ResNet50 or EfficientNet-B0 checkpoint and return (model, classes, target_layer, arch)."""
    if not checkpoint_path.exists():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/vigocandra/Lung-cancer-classification-models/resolve/main/resnet50_best_model.pt"
        urllib.request.urlretrieve(url, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict):
        raw_classes = (
            checkpoint.get("classes")
            or checkpoint.get("class_names")
            or checkpoint.get("labels")
            or ["Benign cases", "Malignant cases", "Normal cases"]
        )
        classes: list[str] = list(raw_classes)
        num_classes = len(classes)
        arch = infer_architecture(checkpoint, checkpoint_path)
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("state_dict")
            or checkpoint
        )
    else:
        classes = ["Benign cases", "Malignant cases", "Normal cases"]
        num_classes = len(classes)
        arch = infer_architecture({}, checkpoint_path)
        state_dict = checkpoint

    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        target_layer: nn.Module = model.features[-1]
    else:
        arch = "resnet50"
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        target_layer = model.layer4[-1]

    if isinstance(state_dict, nn.Module):
        model = state_dict
    elif isinstance(state_dict, dict):
        cleaned_state = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(cleaned_state, strict=False)

    model.to(device)
    model.eval()

    return model, classes, target_layer, arch


def preprocess_image(image: Image.Image, img_size: int = 224) -> torch.Tensor:
    """Convert a PIL image to a normalized batch tensor (1, 3, H, W)."""
    rgb_image = image.convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return transform(rgb_image).unsqueeze(0)


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    class_idx: int | None = None,
    method: str = "gradcam",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate normalized CAM heatmap (H, W in [0, 1]), class probabilities, and predicted class index."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        activations.append(output.detach())

    def full_backward_hook(_module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(full_backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        tensor = input_tensor.clone().detach().requires_grad_(True)
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        pred_idx = int(np.argmax(probs)) if class_idx is None else int(class_idx)
        score = logits[:, pred_idx].sum()
        score.backward()

        act = activations[-1]
        grad = gradients[-1] if gradients else torch.zeros_like(act)

        mode = method.lower().strip()
        if mode == "gradcam++":
            grad_2 = grad ** 2
            grad_3 = grad ** 3
            spatial_sum = act.sum(dim=(2, 3), keepdim=True)
            denom = 2.0 * grad_2 + spatial_sum * grad_3 + 1e-8
            alpha = grad_2 / denom
            relu_grad = F.relu(grad)
            weights = (alpha * relu_grad).sum(dim=(2, 3), keepdim=True)
            cam = (weights * act).sum(dim=1, keepdim=False)
        elif mode == "scorecam":
            upsampled = F.interpolate(
                act,
                size=tensor.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            b, c, h, w = upsampled.shape
            flat = upsampled.view(c, -1)
            mins = flat.min(dim=1, keepdim=True)[0]
            maxs = flat.max(dim=1, keepdim=True)[0]
            norm_maps = ((flat - mins) / (maxs - mins + 1e-8)).view(1, c, h, w)

            # Evaluate top activations to keep runtime fast on CPU
            channel_scores = act.mean(dim=(2, 3)).squeeze(0)
            top_k = min(16, c)
            top_indices = torch.topk(channel_scores, k=top_k).indices

            cam_acc = torch.zeros((1, h, w), device=tensor.device, dtype=tensor.dtype)
            with torch.no_grad():
                for idx in top_indices:
                    masked_input = tensor * norm_maps[:, idx : idx + 1, :, :]
                    out_logits = model(masked_input)
                    score_weight = F.softmax(out_logits, dim=1)[0, pred_idx]
                    cam_acc = cam_acc + score_weight * norm_maps[0, idx]
            cam = cam_acc
        else:
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * act).sum(dim=1, keepdim=False)

        cam_np = F.relu(cam).squeeze(0).cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), probs.astype(np.float32), pred_idx
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def overlay_heatmap_on_image(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] heatmap onto a PIL image and return the RGB overlay."""
    rgb = np.array(image.convert("RGB"))
    h, w, _ = rgb.shape
    resized_map = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255 * np.clip(resized_map, 0.0, 1.0))
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = np.clip(
        (1.0 - alpha) * rgb.astype(np.float32) + alpha * colored_rgb.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(blended)
