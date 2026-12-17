"""Prepare train/val/test splits for the IQ-OTH/NCCD lung cancer dataset."""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CLASS_FOLDER_ALIASES: dict[str, tuple[str, ...]] = {
    "Normal": ("Normal cases", "Normal"),
    "Benign": ("Bengin cases", "Benign cases", "Bengin", "Benign"),
    "Malignant": ("Malignant cases", "Malignant"),
}

SPLIT_RATIOS: tuple[tuple[str, float], ...] = (
    ("train", 0.70),
    ("val", 0.15),
    ("test", 0.15),
)


def default_downloads_dirs() -> list[Path]:
    """Return candidate Downloads directories for the current user."""
    home = Path.home()
    candidates = [
        home / "Downloads",
        home / "OneDrive" / "Downloads",
    ]
    return [path for path in candidates if path.is_dir()]


def match_class_dirs(parent: Path) -> dict[str, Path] | None:
    """Return mapping of canonical class name to subfolder if all classes exist."""
    try:
        if not parent.is_dir():
            return None
        subdirs = {entry.name.lower(): entry for entry in parent.iterdir() if entry.is_dir()}
    except OSError:
        return None
    matched: dict[str, Path] = {}
    for canonical, aliases in CLASS_FOLDER_ALIASES.items():
        found = next((subdirs[alias.lower()] for alias in aliases if alias.lower() in subdirs), None)
        if found is None:
            return None
        matched[canonical] = found
    return matched


def find_dataset_dirs(search_roots: list[Path], max_depth: int = 4) -> tuple[Path, dict[str, Path]]:
    """Locate the extracted IQ-OTH/NCCD class directories under search_roots."""
    for root in search_roots:
        direct = match_class_dirs(root)
        if direct is not None:
            return root, direct

        for current_root, dirnames, _ in os.walk(root):
            current_path = Path(current_root)
            depth = len(current_path.relative_to(root).parts)
            if depth >= max_depth:
                dirnames[:] = []
                continue

            matched = match_class_dirs(current_path)
            if matched is not None:
                return current_path, matched

    searched = ", ".join(str(p) for p in search_roots) or "(none found)"
    raise FileNotFoundError(
        f"Could not locate IQ-OTH/NCCD class folders (Normal cases, Bengin/Benign cases, "
        f"Malignant cases) under: {searched}"
    )


def collect_images(class_dir: Path) -> list[Path]:
    """Collect sorted image file paths from a class directory."""
    images = [
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.as_posix())


def split_items(items: list[Path], seed: int) -> dict[str, list[Path]]:
    """Deterministically shuffle and split items into 70% train / 15% val / 15% test."""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    n_train = round(total * SPLIT_RATIOS[0][1])
    n_val = round(total * SPLIT_RATIOS[1][1])
    n_train = min(n_train, total)
    n_val = min(n_val, total - n_train)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def copy_split_files(
    class_dirs: dict[str, Path],
    output_dir: Path,
    seed: int,
) -> dict[str, dict[str, int]]:
    """Copy images into data/{train,val,test}/{Normal,Benign,Malignant} without modifying originals."""
    counts: dict[str, dict[str, int]] = {
        split_name: {class_name: 0 for class_name in CLASS_FOLDER_ALIASES}
        for split_name, _ in SPLIT_RATIOS
    }

    for class_name, src_dir in class_dirs.items():
        images = collect_images(src_dir)
        if not images:
            raise ValueError(f"No image files found in source folder: {src_dir}")

        splits = split_items(images, seed=seed)
        for split_name, split_files in splits.items():
            target_dir = output_dir / split_name / class_name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

            for src_file in split_files:
                shutil.copy2(src_file, target_dir / src_file.name)

            counts[split_name][class_name] = len(split_files)

    return counts


def print_summary(source_root: Path, output_dir: Path, counts: dict[str, dict[str, int]]) -> None:
    """Print image counts per split and class."""
    classes = list(CLASS_FOLDER_ALIASES.keys())
    print(f"Source dataset: {source_root}")
    print(f"Output directory: {output_dir}\n")

    header = f"{'Split':<10}" + "".join(f"{cls:>12}" for cls in classes) + f"{'Total':>12}"
    print(header)
    print("-" * len(header))

    class_totals = {cls: 0 for cls in classes}
    grand_total = 0

    for split_name, _ in SPLIT_RATIOS:
        split_counts = counts[split_name]
        row_total = sum(split_counts.values())
        grand_total += row_total
        for cls in classes:
            class_totals[cls] += split_counts[cls]
        row = (
            f"{split_name:<10}"
            + "".join(f"{split_counts[cls]:>12}" for cls in classes)
            + f"{row_total:>12}"
        )
        print(row)

    print("-" * len(header))
    total_row = (
        f"{'Total':<10}"
        + "".join(f"{class_totals[cls]:>12}" for cls in classes)
        + f"{grand_total:>12}"
    )
    print(total_row)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Split extracted IQ-OTH/NCCD dataset from Downloads into data/train, val, test."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional explicit path to the extracted IQ-OTH/NCCD dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data",
        help="Destination root directory for train/val/test folders (default: <repo>/data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Run dataset discovery, splitting, copying, and summary reporting."""
    args = parse_args()
    search_roots = [args.source] if args.source is not None else default_downloads_dirs()
    source_root, class_dirs = find_dataset_dirs(search_roots)
    counts = copy_split_files(class_dirs=class_dirs, output_dir=args.output, seed=args.seed)
    print_summary(source_root=source_root, output_dir=args.output, counts=counts)


if __name__ == "__main__":
    main()
