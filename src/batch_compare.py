"""Batch inference comparison between trained ResNet50 and EfficientNet-B0 models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

try:
    from xai import load_model, preprocess_image
except ImportError:
    from src.xai import load_model, preprocess_image


@torch.no_grad()
def run_batch_inference(
    model: nn.Module,
    classes: list[str],
    image_paths: Sequence[Path],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run batched inference over image_paths and return predictions, confidences, and timing."""
    tensors = [preprocess_image(path)[0].squeeze(0) for path in image_paths]
    all_preds: list[str] = []
    all_confs: list[float] = []
    total_infer_seconds = 0.0

    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size]).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        logits = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_seconds += time.perf_counter() - t_start

        probs = torch.softmax(logits, dim=1)
        confs, pred_indices = probs.max(dim=1)
        for idx, conf in zip(pred_indices.tolist(), confs.tolist()):
            all_preds.append(classes[idx])
            all_confs.append(float(conf))

    count = len(image_paths)
    avg_ms = (total_infer_seconds / count) * 1000.0 if count else 0.0
    avg_conf = sum(all_confs) / count if count else 0.0
    return {
        "predictions": all_preds,
        "confidences": all_confs,
        "avg_confidence": avg_conf,
        "avg_inference_ms": avg_ms,
        "total_inference_s": total_infer_seconds,
    }


def compare_models(
    image_paths: Sequence[Path | str],
    resnet_checkpoint: Path | str | None = None,
    efficientnet_checkpoint: Path | str | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Load ResNet50 and EfficientNet-B0 checkpoints and compare batch inference on image_paths."""
    project_root = Path(__file__).resolve().parent.parent
    resnet_ckpt = (
        Path(resnet_checkpoint)
        if resnet_checkpoint is not None
        else project_root / "models" / "resnet50_lung.pth"
    )
    eff_ckpt = (
        Path(efficientnet_checkpoint)
        if efficientnet_checkpoint is not None
        else project_root / "models" / "efficientnet_lung.pth"
    )
    resolved_paths = [Path(p) for p in image_paths]
    if not resolved_paths:
        raise ValueError("image_paths must contain at least one image path.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_model, resnet_classes, _, _ = load_model(resnet_ckpt, device=device)
    eff_model, eff_classes, _, _ = load_model(eff_ckpt, device=device)

    resnet_res = run_batch_inference(
        resnet_model, resnet_classes, resolved_paths, device=device, batch_size=batch_size
    )
    eff_res = run_batch_inference(
        eff_model, eff_classes, resolved_paths, device=device, batch_size=batch_size
    )

    per_image: list[dict[str, Any]] = []
    agreements = 0
    for idx, path in enumerate(resolved_paths):
        r_pred = resnet_res["predictions"][idx]
        e_pred = eff_res["predictions"][idx]
        agree = r_pred == e_pred
        if agree:
            agreements += 1
        per_image.append(
            {
                "image": path.name,
                "path": str(path),
                "resnet50_pred": r_pred,
                "resnet50_conf": resnet_res["confidences"][idx],
                "efficientnet_pred": e_pred,
                "efficientnet_conf": eff_res["confidences"][idx],
                "agree": agree,
            }
        )

    total = len(resolved_paths)
    return {
        "device": str(device),
        "total_images": total,
        "agreement_count": agreements,
        "agreement_rate": agreements / total,
        "resnet50": {
            "avg_confidence": resnet_res["avg_confidence"],
            "avg_inference_ms": resnet_res["avg_inference_ms"],
            "total_inference_s": resnet_res["total_inference_s"],
        },
        "efficientnet_b0": {
            "avg_confidence": eff_res["avg_confidence"],
            "avg_inference_ms": eff_res["avg_inference_ms"],
            "total_inference_s": eff_res["total_inference_s"],
        },
        "per_image": per_image,
    }


def print_comparison_summary(summary: dict[str, Any]) -> None:
    """Print a readable table comparing ResNet50 and EfficientNet-B0 batch predictions."""
    print(f"Batch comparison on {summary['total_images']} images (device: {summary['device']})\n")
    header = f"{'Image':<28} {'ResNet50':<18} {'EfficientNet-B0':<18} {'Agree'}"
    print(header)
    print("-" * len(header))
    for row in summary["per_image"]:
        r_str = f"{row['resnet50_pred']} ({row['resnet50_conf'] * 100:.1f}%)"
        e_str = f"{row['efficientnet_pred']} ({row['efficientnet_conf'] * 100:.1f}%)"
        agree_str = "Yes" if row["agree"] else "No"
        print(f"{row['image'][:27]:<28} {r_str:<18} {e_str:<18} {agree_str}")

    r_stats = summary["resnet50"]
    e_stats = summary["efficientnet_b0"]
    print("\nSummary:")
    print(
        f"  Model Agreement: {summary['agreement_count']}/{summary['total_images']} "
        f"({summary['agreement_rate'] * 100:.2f}%)"
    )
    print(
        f"  ResNet50        -> Avg Conf: {r_stats['avg_confidence'] * 100:.2f}%, "
        f"Avg Inference: {r_stats['avg_inference_ms']:.2f} ms/image "
        f"({r_stats['total_inference_s']:.3f}s total)"
    )
    print(
        f"  EfficientNet-B0 -> Avg Conf: {e_stats['avg_confidence'] * 100:.2f}%, "
        f"Avg Inference: {e_stats['avg_inference_ms']:.2f} ms/image "
        f"({e_stats['total_inference_s']:.3f}s total)"
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    sample_paths: list[Path] = []
    for cls_name in ("Benign", "Malignant", "Normal"):
        cls_dir = project_root / "data" / "test" / cls_name
        sample_paths.extend(sorted(cls_dir.glob("*.jpg"))[:2])

    assert sample_paths, "No sample images found under data/test"
    print("Running batch_compare.py self-test...")
    results = compare_models(sample_paths)
    assert results["total_images"] == len(sample_paths)
    print_comparison_summary(results)
    print("\nbatch_compare.py self-test passed!")
