"""Utilities for loading DICOM CT files/series with CT windowing and standard image fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pydicom
from PIL import Image

STANDARD_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def apply_ct_window(
    pixel_array: np.ndarray,
    window_center: float | None = -600.0,
    window_width: float | None = 1500.0,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    invert_monochrome1: bool = False,
) -> np.ndarray:
    """Apply Hounsfield Unit rescaling and CT windowing, returning a uint8 2D array [0, 255]."""
    hu = pixel_array.astype(np.float32) * float(rescale_slope) + float(rescale_intercept)

    if window_center is not None and window_width is not None and window_width > 0:
        low = float(window_center) - float(window_width) / 2.0
        high = float(window_center) + float(window_width) / 2.0
        windowed = np.clip(hu, low, high)
        normalized = (windowed - low) / (high - low)
    else:
        min_val = float(hu.min())
        max_val = float(hu.max())
        if max_val - min_val < 1e-8:
            normalized = np.zeros_like(hu, dtype=np.float32)
        else:
            normalized = (hu - min_val) / (max_val - min_val)

    if invert_monochrome1:
        normalized = 1.0 - normalized

    return np.clip(normalized * 255.0, 0, 255).astype(np.uint8)


def _extract_dicom_metadata(ds: pydicom.Dataset, source_path: Path) -> dict[str, Any]:
    """Extract common beginner-friendly metadata fields from a DICOM dataset."""
    return {
        "source_type": "dicom",
        "path": str(source_path),
        "filename": source_path.name,
        "modality": str(getattr(ds, "Modality", "Unknown")),
        "patient_id": str(getattr(ds, "PatientID", "Unknown")),
        "study_description": str(getattr(ds, "StudyDescription", "")),
        "series_description": str(getattr(ds, "SeriesDescription", "")),
        "instance_number": int(getattr(ds, "InstanceNumber", 0) or 0),
        "slice_location": (
            float(ds.SliceLocation) if getattr(ds, "SliceLocation", None) is not None else None
        ),
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "columns": int(getattr(ds, "Columns", 0) or 0),
    }


def _dicom_slice_to_rgb_pil(
    ds: pydicom.Dataset,
    frame_2d: np.ndarray,
    window_center: float | None,
    window_width: float | None,
) -> Image.Image:
    """Convert a 2D DICOM frame into an RGB PIL Image after CT windowing."""
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()

    if frame_2d.ndim == 3 and frame_2d.shape[-1] == 3:
        uint8_rgb = np.clip(frame_2d, 0, 255).astype(np.uint8)
        return Image.fromarray(uint8_rgb, mode="RGB")

    windowed_u8 = apply_ct_window(
        pixel_array=frame_2d,
        window_center=window_center,
        window_width=window_width,
        rescale_slope=slope,
        rescale_intercept=intercept,
        invert_monochrome1=(photometric == "MONOCHROME1"),
    )
    rgb = cv2.cvtColor(windowed_u8, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb, mode="RGB")


def load_dicom_file(
    dicom_path: Path | str,
    window_center: float | None = -600.0,
    window_width: float | None = 1500.0,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Read a single .dcm file (2D or multi-frame) and return (slice_images, metadata)."""
    path = Path(dicom_path)
    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array
    metadata = _extract_dicom_metadata(ds, path)

    if pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[-1] == 3):
        slices = [_dicom_slice_to_rgb_pil(ds, pixels, window_center, window_width)]
    elif pixels.ndim == 3:
        slices = [
            _dicom_slice_to_rgb_pil(ds, pixels[idx], window_center, window_width)
            for idx in range(pixels.shape[0])
        ]
    else:
        raise ValueError(f"Unsupported DICOM pixel array shape {pixels.shape} in {path}")

    metadata["num_slices"] = len(slices)
    return slices, metadata


def load_dicom_series(
    series_dir: Path | str,
    window_center: float | None = -600.0,
    window_width: float | None = 1500.0,
) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Read and sort all .dcm slices in a directory, returning (slice_images, metadata_list)."""
    directory = Path(series_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"DICOM series directory not found: {directory}")

    dcm_files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".dcm"
    )
    if not dcm_files:
        raise FileNotFoundError(f"No .dcm files found in {directory}")

    loaded: list[tuple[tuple[float, int, str], Image.Image, dict[str, Any]]] = []
    for dcm_path in dcm_files:
        slices, meta = load_dicom_file(
            dcm_path,
            window_center=window_center,
            window_width=window_width,
        )
        slice_loc = meta["slice_location"] if meta["slice_location"] is not None else 0.0
        sort_key = (float(slice_loc), int(meta["instance_number"]), dcm_path.name)
        for img in slices:
            loaded.append((sort_key, img, meta))

    loaded.sort(key=lambda item: item[0])
    images = [item[1] for item in loaded]
    metadata_list = [item[2] for item in loaded]
    return images, metadata_list


def load_image_or_dicom(
    input_path: Path | str,
    window_center: float | None = -600.0,
    window_width: float | None = 1500.0,
) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Load a DICOM file/series or fall back to standard .jpg/.png images."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if path.is_dir():
        return load_dicom_series(path, window_center=window_center, window_width=window_width)

    if path.suffix.lower() == ".dcm":
        slices, meta = load_dicom_file(
            path,
            window_center=window_center,
            window_width=window_width,
        )
        return slices, [meta] * len(slices)

    if path.suffix.lower() in STANDARD_IMAGE_EXTENSIONS:
        img = Image.open(path).convert("RGB")
        meta = {
            "source_type": "standard_image",
            "path": str(path),
            "filename": path.name,
            "width": img.width,
            "height": img.height,
            "num_slices": 1,
        }
        return [img], [meta]

    raise ValueError(f"Unsupported file type: {path}")


def _write_synthetic_dicom(path: Path, instance_number: int, slice_location: float) -> None:
    """Create a small synthetic CT DICOM file for self-testing."""
    file_meta = pydicom.dataset.FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = pydicom.dataset.FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientID = "SELF_TEST_001"
    ds.InstanceNumber = instance_number
    ds.SliceLocation = slice_location
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1024.0

    # Stored values centered around HU -600 (stored = 424) with a bright nodule (+100 HU -> 1124)
    arr = np.full((64, 64), 424, dtype=np.int16)
    arr[24:40, 24:40] = 1124
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), write_like_original=False)


if __name__ == "__main__":
    import tempfile

    print("Running dicom_utils.py self-test...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        dcm1 = tmp_path / "slice_2.dcm"
        dcm2 = tmp_path / "slice_1.dcm"
        _write_synthetic_dicom(dcm1, instance_number=2, slice_location=10.0)
        _write_synthetic_dicom(dcm2, instance_number=1, slice_location=5.0)

        single_imgs, single_meta = load_dicom_file(dcm1)
        assert len(single_imgs) == 1 and single_imgs[0].size == (64, 64)
        assert single_meta["modality"] == "CT"

        series_imgs, series_meta = load_dicom_series(tmp_path)
        assert len(series_imgs) == 2
        assert [m["instance_number"] for m in series_meta] == [1, 2]

        # Test fallback helper with a sample JPG from data/test if present, else temp PNG
        project_root = Path(__file__).resolve().parent.parent
        sample_jpgs = sorted((project_root / "data" / "test").rglob("*.jpg"))
        fallback_target = sample_jpgs[0] if sample_jpgs else (tmp_path / "fallback.png")
        if not fallback_target.exists():
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(fallback_target)

        fb_imgs, fb_meta = load_image_or_dicom(fallback_target)
        assert len(fb_imgs) == 1 and fb_meta[0]["source_type"] == "standard_image"

    print(
        f"  Single DICOM ok, multi-slice series ({len(series_imgs)} slices) sorted ok, "
        f"fallback image ({fb_meta[0]['filename']}) ok."
    )
    print("dicom_utils.py self-test passed!")
