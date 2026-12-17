"""Generate Grad-CAM, Grad-CAM++, and Score-CAM explanations for trained lung CT models."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = (224, 224)


def infer_architecture(checkpoint: dict, checkpoint_path: Path) -> str:
    """Infer model architecture ('resnet50' or 'efficientnet_b0') from checkpoint metadata or keys."""
    arch = checkpoint.get("arch")
    if arch in {"resnet50", "efficientnet_b0"}:
        return arch

    state_keys = checkpoint["model_state_dict"].keys()
    if any(key.startswith("layer4.") for key in state_keys):
        return "resnet50"
    if any(key.startswith("features.") for key in state_keys):
        return "efficientnet_b0"

    stem = checkpoint_path.stem.lower()
    if "resnet" in stem:
        return "resnet50"
    if "efficientnet" in stem:
        return "efficientnet_b0"
    raise ValueError(f"Could not infer supported architecture from checkpoint: {checkpoint_path}")
def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], nn.Module, str]:
    """Load trained ResNet50 or EfficientNet-B0 checkpoint and return (model, classes, target_layer, arch)."""
    import urllib.request

    if not checkpoint_path.exists():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/vigocandra/Lung-cancer-classification-models/resolve/main/resnet50_best_model.pt"
        urllib.request.urlretrieve(url, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    raw_classes = (
        checkpoint.get("classes")
        or checkpoint.get("class_names")
        or checkpoint.get("labels")
        or ["Benign cases", "Malignant cases", "Normal cases"]
    )
    classes: list[str] = list(raw_classes)
    num_classes = len(classes)
    arch = infer_architecture(checkpoint, checkpoint_path)

    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        target_layer: nn.Module = model.layer4[-1]
    else:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]

    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    return model, classes, target_layer, arch
def preprocess_pil_image(pil_img: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
    """Convert an RGB PIL image to (tensor [1, 3, 224, 224], original BGR uint8 array)."""
    rgb_img = pil_img.convert("RGB")
    orig_rgb = np.array(rgb_img)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)

    transform = transforms.Compose(
        [
            transforms.Resize(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    input_tensor = transform(rgb_img).unsqueeze(0)
    return input_tensor, orig_bgr


def preprocess_image(image_path: Path) -> tuple[torch.Tensor, np.ndarray]:
    """Load image and return (preprocessed tensor [1, 3, 224, 224], original BGR uint8 array)."""
    pil_img = Image.open(image_path).convert("RGB")
    return preprocess_pil_image(pil_img)


def predict(
    model: nn.Module,
    input_tensor: torch.Tensor,
    classes: list[str],
    device: torch.device,
) -> tuple[int, str, dict[str, float]]:
    """Predict class index, class label, and per-class confidence probabilities."""
    with torch.no_grad():
        logits = model(input_tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    pred_idx = int(np.argmax(probs))
    prob_map = {cls_name: float(prob) for cls_name, prob in zip(classes, probs)}
    return pred_idx, classes[pred_idx], prob_map


def normalize_cam(cam: torch.Tensor) -> np.ndarray:
    """Normalize a 2D CAM tensor to [0, 1] numpy float32 array."""
    cam_np = cam.detach().cpu().numpy().astype(np.float32)
    cam_min = float(cam_np.min())
    cam_max = float(cam_np.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam_np, dtype=np.float32)
    return (cam_np - cam_min) / (cam_max - cam_min)


def capture_activations_and_grads(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    class_idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward and backward pass for class_idx, returning (activations [C, H, W], grads [C, H, W])."""
    captured: dict[str, torch.Tensor] = {}

    def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        output.retain_grad()
        captured["activations"] = output

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor.to(device))
        score = logits[0, class_idx]
        score.backward()
        activations = captured["activations"].detach()[0]
        grads = captured["activations"].grad.detach()[0]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    return activations, grads


def compute_gradcam(activations: torch.Tensor, grads: torch.Tensor) -> np.ndarray:
    """Compute Grad-CAM heatmap from target layer activations and gradients."""
    weights = grads.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * activations).sum(dim=0))
    return normalize_cam(cam)


def compute_gradcam_pp(activations: torch.Tensor, grads: torch.Tensor) -> np.ndarray:
    """Compute Grad-CAM++ heatmap from target layer activations and gradients."""
    grads_2 = grads.pow(2)
    grads_3 = grads.pow(3)
    sum_acts_grads3 = (activations * grads_3).sum(dim=(1, 2), keepdim=True)
    denom = 2.0 * grads_2 + sum_acts_grads3
    denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
    alpha = grads_2 / (denom + 1e-8)
    weights = (alpha * F.relu(grads)).sum(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * activations).sum(dim=0))
    return normalize_cam(cam)


def compute_activation_energy_fallback(activations: torch.Tensor) -> np.ndarray:
    """Fast gradient-free activation energy map used as fallback if Score-CAM exceeds CPU budget."""
    cam = F.relu(activations.mean(dim=0))
    return normalize_cam(cam)


@torch.no_grad()
def compute_scorecam(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    class_idx: int,
    device: torch.device,
    max_channels: int | None = None,
    batch_size: int = 32,
    timeout_seconds: float = 20.0,
) -> tuple[np.ndarray, str]:
    """Compute Score-CAM with clean CPU channel-budget and timeout fallback.

    Returns (normalized_cam, method_label).
    """
    captured: dict[str, torch.Tensor] = {}

    def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["activations"] = output.detach()

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        x = input_tensor.to(device)
        base_logits = model(x)
        base_prob = float(torch.softmax(base_logits, dim=1)[0, class_idx].item())
        acts = captured["activations"][0]  # [C, h, w]
    finally:
        handle.remove()

    num_channels = acts.shape[0]
    effective_channels = max_channels
    if effective_channels is None and device.type == "cpu":
        effective_channels = min(64, num_channels)

    if effective_channels is not None and effective_channels <= 0:
        return compute_activation_energy_fallback(acts), "Score-CAM (CPU fallback)"

    # Rank channels by spatial activation energy so CPU budget targets the strongest features.
    channel_energies = acts.abs().mean(dim=(1, 2))
    if effective_channels is not None and effective_channels < num_channels:
        selected_indices = torch.topk(channel_energies, k=effective_channels).indices
        label = f"Score-CAM (top-{effective_channels} ch)"
    else:
        selected_indices = torch.arange(num_channels, device=acts.device)
        label = "Score-CAM"

    selected_acts = acts[selected_indices]
    upsampled = F.interpolate(
        selected_acts.unsqueeze(1),
        size=INPUT_SIZE,
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)  # [K, H, W]

    flat = upsampled.view(upsampled.shape[0], -1)
    mins = flat.min(dim=1, keepdim=True).values.view(-1, 1, 1)
    maxs = flat.max(dim=1, keepdim=True).values.view(-1, 1, 1)
    spans = maxs - mins
    valid_mask = spans.squeeze() > 1e-8
    if not bool(valid_mask.any()):
        return compute_activation_energy_fallback(acts), "Score-CAM (CPU fallback)"

    selected_acts = selected_acts[valid_mask]
    upsampled = upsampled[valid_mask]
    mins = mins[valid_mask]
    spans = spans[valid_mask]
    norm_masks = (upsampled - mins) / spans  # [K_valid, H, W]

    weights: list[torch.Tensor] = []
    processed_acts: list[torch.Tensor] = []
    t_start = time.perf_counter()
    timed_out = False

    for start in range(0, norm_masks.shape[0], batch_size):
        if device.type == "cpu" and (time.perf_counter() - t_start) > timeout_seconds:
            timed_out = True
            break

        mask_batch = norm_masks[start : start + batch_size].unsqueeze(1)  # [B, 1, H, W]
        masked_inputs = x * mask_batch  # broadcasts [1, 3, H, W] * [B, 1, H, W]
        logits = model(masked_inputs)
        probs = torch.softmax(logits, dim=1)[:, class_idx]
        scores = torch.clamp(probs - 0.0, min=0.0)
        weights.append(scores)
        processed_acts.append(selected_acts[start : start + batch_size])

    if not weights:
        return compute_activation_energy_fallback(acts), "Score-CAM (CPU fallback)"

    all_weights = torch.cat(weights, dim=0)
    used_acts = torch.cat(processed_acts, dim=0)
    if float(all_weights.sum().item()) <= 1e-8:
        all_weights = torch.full_like(all_weights, base_prob / len(all_weights))

    cam = F.relu((all_weights[:, None, None] * used_acts).sum(dim=0))
    if timed_out:
        label = f"Score-CAM (partial {len(all_weights)} ch fallback)"
    return normalize_cam(cam), label


def create_overlay_panel(
    orig_bgr: np.ndarray,
    cam: np.ndarray,
    title: str,
    panel_size: int = 320,
) -> np.ndarray:
    """Create a titled OpenCV heatmap overlay panel from an image and normalized [0, 1] CAM."""
    resized_bgr = cv2.resize(orig_bgr, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    resized_cam = cv2.resize(cam, (panel_size, panel_size), interpolation=cv2.INTER_CUBIC)
    resized_cam = np.clip(resized_cam, 0.0, 1.0)

    heatmap_uint8 = np.uint8(255 * resized_cam)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized_bgr, 0.55, heatmap_bgr, 0.45, 0)

    title_bar_h = 36
    panel = np.full((panel_size + title_bar_h, panel_size, 3), 24, dtype=np.uint8)
    panel[title_bar_h:, :] = overlay
    cv2.putText(
        panel,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return panel


def render_comparison_image(
    orig_bgr: np.ndarray,
    panels: list[tuple[str, np.ndarray]],
    pred_label: str,
    prob_map: dict[str, float],
    arch: str,
    image_name: str,
) -> np.ndarray:
    """Combine three heatmap overlay panels side-by-side with a prediction summary header."""
    rendered_panels = [create_overlay_panel(orig_bgr, cam, title) for title, cam in panels]
    gap = 12
    spacer = np.full((rendered_panels[0].shape[0], gap, 3), 16, dtype=np.uint8)

    row_parts: list[np.ndarray] = []
    for idx, panel in enumerate(rendered_panels):
        if idx > 0:
            row_parts.append(spacer)
        row_parts.append(panel)
    body = np.hstack(row_parts)

    header_h = 68
    canvas = np.full((header_h + body.shape[0] + 12, body.shape[1] + 24, 3), 16, dtype=np.uint8)
    canvas[header_h : header_h + body.shape[0], 12 : 12 + body.shape[1]] = body

    pred_conf = prob_map[pred_label] * 100.0
    probs_text = " | ".join(f"{cls}: {prob * 100:.1f}%" for cls, prob in prob_map.items())
    headline = f"Model: {arch} | Image: {image_name} | Pred: {pred_label} ({pred_conf:.2f}%)"

    cv2.putText(
        canvas,
        headline,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Probabilities: {probs_text}",
        (14, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def find_default_test_image(data_dir: Path) -> Path:
    """Pick a deterministic sample image from data/test."""
    test_dir = data_dir / "test"
    for preferred_class in ("Malignant", "Benign", "Normal"):
        class_dir = test_dir / preferred_class
        if class_dir.is_dir():
            files = sorted(p for p in class_dir.iterdir() if p.is_file())
            if files:
                return files[0]
    raise FileNotFoundError(f"No sample test images found under {test_dir}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run Grad-CAM, Grad-CAM++, and Score-CAM on a lung CT image."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_root / "models" / "efficientnet_lung.pth",
        help="Path to model checkpoint (.pth) (default: models/efficientnet_lung.pth).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to input image (default: first image in data/test/Malignant).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs" / "xai_sample.png",
        help="Output path for the side-by-side comparison PNG (default: outputs/xai_sample.png).",
    )
    parser.add_argument(
        "--scorecam-channels",
        type=int,
        default=None,
        help="Max Score-CAM channels to evaluate (default: 64 on CPU, all on CUDA; 0 triggers fallback).",
    )
    parser.add_argument(
        "--scorecam-timeout",
        type=float,
        default=20.0,
        help="Max seconds on CPU for Score-CAM before falling back (default: 20.0).",
    )
    return parser.parse_args()


def main() -> None:
    """Load checkpoint, predict class probabilities, generate XAI comparison, and save PNG."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    image_path = args.image if args.image is not None else find_default_test_image(project_root / "data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, target_layer, arch = load_model(args.checkpoint, device=device)
    input_tensor, orig_bgr = preprocess_image(image_path)

    pred_idx, pred_label, prob_map = predict(model, input_tensor, classes, device)
    activations, grads = capture_activations_and_grads(
        model=model,
        target_layer=target_layer,
        input_tensor=input_tensor,
        class_idx=pred_idx,
        device=device,
    )

    gradcam = compute_gradcam(activations, grads)
    gradcam_pp = compute_gradcam_pp(activations, grads)
    scorecam, scorecam_label = compute_scorecam(
        model=model,
        target_layer=target_layer,
        input_tensor=input_tensor,
        class_idx=pred_idx,
        device=device,
        max_channels=args.scorecam_channels,
        timeout_seconds=args.scorecam_timeout,
    )

    comparison = render_comparison_image(
        orig_bgr=orig_bgr,
        panels=[
            ("Grad-CAM", gradcam),
            ("Grad-CAM++", gradcam_pp),
            (scorecam_label, scorecam),
        ],
        pred_label=pred_label,
        prob_map=prob_map,
        arch=arch,
        image_name=image_path.name,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), comparison):
        raise RuntimeError(f"Failed to write output image to {args.output}")

    print(f"Checkpoint: {args.checkpoint} ({arch})", flush=True)
    print(f"Image: {image_path}", flush=True)
    print(f"Predicted class: {pred_label} ({prob_map[pred_label] * 100:.2f}%)", flush=True)
    print("Class probabilities:", flush=True)
    for cls_name, prob in prob_map.items():
        print(f"  {cls_name}: {prob * 100:.2f}%", flush=True)
    print(f"Score-CAM mode: {scorecam_label}", flush=True)
    print(f"Saved XAI comparison to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
