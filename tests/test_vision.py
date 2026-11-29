"""Unit tests for deterministic OpenCV vision inspection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.inspector import inspect_frame


def test_inspect_frame_known_rectangle_metrics(tmp_path: Path) -> None:
    """Verify deterministic defect count, area, and length on a 50x10 dark rectangle."""
    image = np.full((512, 512), 210, dtype=np.uint8)
    # Inclusive endpoints (100, 100) to (150, 110) produce an exact 50x10 contour boundary.
    cv2.rectangle(image, (100, 100), (150, 110), color=30, thickness=-1)

    image_path = tmp_path / "known_rect.png"
    assert cv2.imwrite(str(image_path), image)

    result = inspect_frame(str(image_path))

    assert result["defect_count"] == 1
    assert result["total_defect_area_px"] == pytest.approx(500.0, rel=0.05)
    assert result["max_defect_length_px"] == pytest.approx(50.0, rel=0.05)
    assert result["defect_types_detected"] == ["scratches"]
    assert result["severity_flag"] == "CRITICAL"
    assert isinstance(result["inference_latency_ms"], float)
    assert result["inference_latency_ms"] >= 0.0


def test_inspect_frame_clean_image(tmp_path: Path) -> None:
    """Verify a defect-free 512x512 frame reports NORMAL with zero defects."""
    image = np.full((512, 512), 210, dtype=np.uint8)
    image_path = tmp_path / "clean.png"
    assert cv2.imwrite(str(image_path), image)

    result = inspect_frame(str(image_path))

    assert result["defect_count"] == 0
    assert result["total_defect_area_px"] == 0.0
    assert result["max_defect_length_px"] == 0.0
    assert result["defect_types_detected"] == []
    assert result["severity_flag"] == "NORMAL"
