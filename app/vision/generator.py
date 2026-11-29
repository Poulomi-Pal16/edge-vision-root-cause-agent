"""Deterministic synthetic surface inspection image generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import settings

IMAGE_SIZE = 512
BACKGROUND_INTENSITY = 210
DEFECT_INTENSITY = 30
FRAMES_PER_BATCH = 10
RANDOM_SEED = 42


@dataclass(frozen=True)
class BatchSpec:
    """Configuration for a synthetic production batch."""

    batch_id: str
    defect_mode: str
    line_speed_mpm: float
    roller_temp_c: float


BATCH_SPECS: tuple[BatchSpec, ...] = (
    BatchSpec(batch_id="B01", defect_mode="clean", line_speed_mpm=50.0, roller_temp_c=65.0),
    BatchSpec(batch_id="B02", defect_mode="scratches", line_speed_mpm=72.0, roller_temp_c=66.0),
    BatchSpec(batch_id="B03", defect_mode="edge_tears", line_speed_mpm=52.0, roller_temp_c=65.5),
    BatchSpec(batch_id="B04", defect_mode="pinholes", line_speed_mpm=51.0, roller_temp_c=82.0),
)


def _create_base_canvas(rng: np.random.Generator) -> np.ndarray:
    """Create a 512x512 grayscale canvas around ~210 intensity with light sensor noise."""
    noise = rng.normal(loc=0.0, scale=2.5, size=(IMAGE_SIZE, IMAGE_SIZE))
    canvas = np.clip(BACKGROUND_INTENSITY + noise, 195, 225).astype(np.uint8)
    return canvas


def _draw_scratches(image: np.ndarray, rng: np.random.Generator) -> None:
    """Draw 1-2 non-overlapping elongated scratches (55-95 px long, 3-4 px wide)."""
    scratch_count = int(rng.integers(1, 3))
    # Partition y-axis into disjoint horizontal bands when placing 2 scratches
    y_bands = [(70, 210), (290, 440)] if scratch_count == 2 else [(90, 420)]

    for y_min, y_max in y_bands:
        length = float(rng.uniform(55.0, 95.0))
        width = int(rng.integers(3, 5))
        angle = float(rng.uniform(0.0, math.pi))

        half_dx = 0.5 * length * math.cos(angle)
        half_dy = 0.5 * length * math.sin(angle)

        margin = 65
        cx = float(rng.uniform(margin, IMAGE_SIZE - margin))
        cy = float(rng.uniform(y_min, y_max))

        pt1 = (int(round(cx - half_dx)), int(round(cy - half_dy)))
        pt2 = (int(round(cx + half_dx)), int(round(cy + half_dy)))
        cv2.line(image, pt1, pt2, color=DEFECT_INTENSITY, thickness=width, lineType=cv2.LINE_8)


def _draw_edge_tear(image: np.ndarray, rng: np.random.Generator) -> None:
    """Draw a jagged dark cutout anchored directly on x=0 or x=511."""
    side = str(rng.choice(["left", "right"]))
    border_x = 0 if side == "left" else IMAGE_SIZE - 1
    inward_sign = 1 if side == "left" else -1

    y_start = int(rng.integers(60, 360))
    tear_height = int(rng.integers(45, 90))
    y_end = min(IMAGE_SIZE - 30, y_start + tear_height)

    num_interior = int(rng.integers(4, 7))
    y_points = np.linspace(y_start, y_end, num=num_interior + 2, dtype=int)

    vertices: list[list[int]] = [[border_x, int(y_points[0])]]
    for y_val in y_points[1:-1]:
        depth = int(rng.integers(18, 52))
        vertices.append([border_x + inward_sign * depth, int(y_val)])
    vertices.append([border_x, int(y_points[-1])])

    polygon = np.array(vertices, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(image, [polygon], color=DEFECT_INTENSITY, lineType=cv2.LINE_8)


def _draw_pinholes(image: np.ndarray, rng: np.random.Generator) -> None:
    """Draw 5-7 non-overlapping circular pinholes (radius 3-5 px) away from borders."""
    pinhole_count = int(rng.integers(5, 8))
    centers: list[tuple[int, int]] = []
    min_center_distance = 22.0
    margin = 25

    attempts = 0
    while len(centers) < pinhole_count and attempts < 500:
        attempts += 1
        cx = int(rng.integers(margin, IMAGE_SIZE - margin))
        cy = int(rng.integers(margin, IMAGE_SIZE - margin))
        if all(math.hypot(cx - ox, cy - oy) >= min_center_distance for ox, oy in centers):
            centers.append((cx, cy))
            radius = int(rng.integers(3, 6))
            cv2.circle(
                image,
                (cx, cy),
                radius,
                color=DEFECT_INTENSITY,
                thickness=-1,
                lineType=cv2.LINE_8,
            )


def generate_synthetic_batches(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Generate 40 deterministic synthetic grayscale PNG frames across batches B01-B04.

    Args:
        data_dir: Root directory under which per-batch frame folders are written.
            Defaults to settings.DATA_DIR when omitted.

    Returns:
        List of metadata dicts containing frame_id, batch_id, image_path,
        line_speed_mpm, and roller_temp_c.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    root_dir = Path(data_dir) if data_dir is not None else Path(settings.DATA_DIR)
    frames_metadata: list[dict[str, Any]] = []

    for spec in BATCH_SPECS:
        batch_dir = root_dir / spec.batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)

        for frame_idx in range(1, FRAMES_PER_BATCH + 1):
            frame_id = f"{spec.batch_id}_F{frame_idx:02d}"
            image_path = batch_dir / f"{frame_id}.png"

            image = _create_base_canvas(rng)
            if spec.defect_mode == "scratches":
                _draw_scratches(image, rng)
            elif spec.defect_mode == "edge_tears":
                _draw_edge_tear(image, rng)
            elif spec.defect_mode == "pinholes":
                _draw_pinholes(image, rng)

            success = cv2.imwrite(str(image_path), image)
            if not success:
                raise OSError(f"Failed to write synthetic image to {image_path}")

            frames_metadata.append(
                {
                    "frame_id": frame_id,
                    "batch_id": spec.batch_id,
                    "image_path": str(image_path),
                    "line_speed_mpm": spec.line_speed_mpm,
                    "roller_temp_c": spec.roller_temp_c,
                }
            )

    return frames_metadata
