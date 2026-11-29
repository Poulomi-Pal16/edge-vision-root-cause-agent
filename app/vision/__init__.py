"""Deterministic synthetic image generation and OpenCV surface inspection."""

from __future__ import annotations

from typing import Any

from app.database import clear_and_insert_frames
from app.vision.generator import generate_synthetic_batches
from app.vision.inspector import inspect_frame


def run_batch_inspection_pipeline() -> dict[str, Any]:
    """Generate synthetic batches, run CV inspection on all frames, and persist to SQLite."""
    frames_metadata = generate_synthetic_batches()
    telemetry_records: list[dict[str, Any]] = []

    for meta in frames_metadata:
        inspection = inspect_frame(meta["image_path"])
        telemetry_records.append(
            {
                "frame_id": meta["frame_id"],
                "batch_id": meta["batch_id"],
                "image_path": meta["image_path"],
                "line_speed_mpm": meta["line_speed_mpm"],
                "roller_temp_c": meta["roller_temp_c"],
                "defect_count": inspection["defect_count"],
                "total_defect_area_px": inspection["total_defect_area_px"],
                "max_defect_length_px": inspection["max_defect_length_px"],
                "detected_types": inspection["defect_types_detected"],
                "severity_flag": inspection["severity_flag"],
                "inference_latency_ms": inspection["inference_latency_ms"],
            }
        )

    clear_and_insert_frames(telemetry_records)

    total_frames = len(telemetry_records)
    batches_processed = len({record["batch_id"] for record in telemetry_records})
    avg_latency_ms = (
        round(
            sum(float(r["inference_latency_ms"]) for r in telemetry_records) / total_frames,
            3,
        )
        if total_frames > 0
        else 0.0
    )

    return {
        "batches_processed": batches_processed,
        "total_frames": total_frames,
        "avg_inference_latency_ms": avg_latency_ms,
    }
