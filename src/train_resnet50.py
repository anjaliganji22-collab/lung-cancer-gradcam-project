"""Train a pretrained ResNet50 classifier on the prepared IQ-OTH/NCCD lung CT dataset."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import ResNet50_Weights

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, DataLoader], list[str], dict[str, int]]:
    """Create train, val, and test DataLoaders from ImageFolder directories."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    split_transforms = {
        "train": train_transform,
        "val": eval_transform,
        "test": eval_transform,
    }

    image_datasets = {
        split: datasets.ImageFolder(root=data_dir / split, transform=transform)
        for split, transform in split_transforms.items()
    }

    classes = image_datasets["train"].classes
    class_to_idx = image_datasets["train"].class_to_idx
    for split in ("val", "test"):
        if image_datasets[split].classes != classes:
            raise ValueError(
                f"Class mismatch between train ({classes}) and {split} ({image_datasets[split].classes})."
            )

    pin_memory = torch.cuda.is_available()
    dataloaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for split, dataset in image_datasets.items()
    }
    return dataloaders, classes, class_to_idx


def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """Load pretrained ResNet50 and replace the classification head."""
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, list[int], list[int]]:
    """Evaluate model and return (loss, accuracy, per_class_correct, per_class_total)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        matches = preds == targets
        correct += matches.sum().item()
        total += batch_size

        for label, is_correct in zip(targets.tolist(), matches.tolist()):
            class_total[label] += 1
            if is_correct:
                class_correct[label] += 1

    return running_loss / total, correct / total, class_correct, class_total


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train pretrained ResNet50 on lung CT dataset.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for train/val/test loaders (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for AdamW optimizer (default: 1e-4).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data",
        help="Root directory containing train/val/test folders (default: <repo>/data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "models" / "resnet50_lung.pth",
        help="Path to save the best model checkpoint (default: <repo>/models/resnet50_lung.pth).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default: 0).",
    )
    return parser.parse_args()


def main() -> None:
    """Train ResNet50, save best validation checkpoint, and evaluate on test split."""
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, classes, class_to_idx = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    num_classes = len(classes)

    print(f"Using device: {device}", flush=True)
    print(f"Classes ({num_classes}): {classes}", flush=True)
    print(
        f"Dataset sizes - train: {len(dataloaders['train'].dataset)}, "
        f"val: {len(dataloaders['val'].dataset)}, "
        f"test: {len(dataloaders['test'].dataset)}",
        flush=True,
    )

    model = build_model(num_classes=num_classes, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=dataloaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc, _, _ = evaluate(
            model=model,
            loader=dataloaders["val"],
            criterion=criterion,
            device=device,
            num_classes=num_classes,
        )
        scheduler.step()
        elapsed = time.time() - start_time

        improved = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        saved_marker = ""
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "arch": "resnet50",
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                },
                args.output,
            )
            saved_marker = " [best saved]"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}%{saved_marker}",
            flush=True,
        )

    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, class_correct, class_total = evaluate(
        model=model,
        loader=dataloaders["test"],
        criterion=criterion,
        device=device,
        num_classes=num_classes,
    )

    print(f"\nBest checkpoint from epoch {best_epoch} (Val Acc: {best_val_acc * 100:.2f}%)", flush=True)
    print(f"Saved checkpoint: {args.output}", flush=True)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc * 100:.2f}%", flush=True)
    for idx, cls_name in enumerate(classes):
        cls_acc = (class_correct[idx] / class_total[idx] * 100) if class_total[idx] else 0.0
        print(
            f"  {cls_name}: {class_correct[idx]}/{class_total[idx]} ({cls_acc:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
