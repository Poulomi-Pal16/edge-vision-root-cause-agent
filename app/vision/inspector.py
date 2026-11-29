"""Deterministic OpenCV surface defect inspector."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

BINARY_THRESHOLD = 127
MIN_CONTOUR_AREA_PX = 1.0
SCRATCH_MIN_LENGTH_PX = 40.0
SCRATCH_MIN_ASPECT_RATIO = 3.0
PINHOLE_ALERT_COUNT = 3


def _classify_contour(
    bounding_box: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    major_dim: float,
    minor_dim: float,
) -> str:
    """Classify a single defect contour into edge_tears, scratches, or pinholes."""
    bx, by, bw, bh = bounding_box
    img_height, img_width = image_shape

    touches_border = (
        bx <= 0
        or (bx + bw) >= img_width
        or by <= 0
        or (by + bh) >= img_height
    )
    if touches_border:
        return "edge_tears"

    aspect_ratio = major_dim / max(minor_dim, 1.0)
    if major_dim > SCRATCH_MIN_LENGTH_PX and aspect_ratio >= SCRATCH_MIN_ASPECT_RATIO:
        return "scratches"

    return "pinholes"


def _compute_severity(
    defect_count: int,
    max_defect_length_px: float,
    defect_types: set[str],
) -> str:
    """Determine frame severity flag from SOP-aligned thresholds."""
    if (
        "edge_tears" in defect_types
        or max_defect_length_px > SCRATCH_MIN_LENGTH_PX
        or defect_count > PINHOLE_ALERT_COUNT
    ):
        return "CRITICAL"
    if defect_count > 0:
        return "WARNING"
    return "NORMAL"


def inspect_frame(image_path: str) -> dict[str, object]:
    """Run deterministic OpenCV contour inspection on a single grayscale frame.

    Args:
        image_path: Path to the surface inspection image file.

    Returns:
        Dictionary with defect_count, total_defect_area_px, max_defect_length_px,
        defect_types_detected, severity_flag, and inference_latency_ms.
    """
    start_time = time.perf_counter()

    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to load grayscale image: {image_path}")

    img_height, img_width = image.shape[:2]

    _, binary_mask = cv2.threshold(image, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    defect_count = 0
    total_defect_area_px = 0.0
    max_defect_length_px = 0.0
    detected_types: set[str] = set()

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < MIN_CONTOUR_AREA_PX:
            continue

        bounding_box = cv2.boundingRect(contour)
        _, (rect_w, rect_h), _ = cv2.minAreaRect(contour)

        major_dim = max(float(rect_w), float(rect_h))
        if major_dim == 0.0:
            major_dim = float(max(bounding_box[2], bounding_box[3]))
        minor_dim = max(float(min(rect_w, rect_h)), 1.0)

        defect_type = _classify_contour(
            bounding_box=bounding_box,
            image_shape=(img_height, img_width),
            major_dim=major_dim,
            minor_dim=minor_dim,
        )

        defect_count += 1
        total_defect_area_px += area
        max_defect_length_px = max(max_defect_length_px, major_dim)
        detected_types.add(defect_type)

    severity_flag = _compute_severity(
        defect_count=defect_count,
        max_defect_length_px=max_defect_length_px,
        defect_types=detected_types,
    )
    inference_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    return {
        "defect_count": defect_count,
        "total_defect_area_px": round(total_defect_area_px, 2),
        "max_defect_length_px": round(max_defect_length_px, 2),
        "defect_types_detected": sorted(detected_types),
        "severity_flag": severity_flag,
        "inference_latency_ms": inference_latency_ms,
    }
