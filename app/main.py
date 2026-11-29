"""FastAPI application entrypoint and batch telemetry endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from app.database import clear_and_insert_frames, get_batch_frames, init_db
from app.schemas import BatchMetricsResponse, BatchRunResponse, FrameTelemetry
from app.vision.generator import IMAGE_SIZE, generate_synthetic_batches
from app.vision.inspector import inspect_frame

FRAME_PIXEL_AREA = IMAGE_SIZE * IMAGE_SIZE  # 512 * 512 = 262,144 px


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite telemetry storage on application startup."""
    init_db()
    yield


app = FastAPI(
    title="Edge Vision Telemetry & Autonomous Root-Cause Agent",
    version="0.2.0",
    lifespan=lifespan,
)


@app.post("/batches/run", response_model=BatchRunResponse)
def run_batches() -> BatchRunResponse:
    """Generate synthetic surface inspection batches, inspect all frames, and persist telemetry."""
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

    return BatchRunResponse(
        batches_processed=batches_processed,
        total_frames=total_frames,
        avg_inference_latency_ms=avg_latency_ms,
        message=f"Processed {total_frames} frames across {batches_processed} batches.",
    )


@app.get("/batches/{batch_id}/metrics", response_model=BatchMetricsResponse)
def get_batch_metrics(batch_id: str) -> BatchMetricsResponse:
    """Query persisted telemetry and return aggregated metrics for a production batch."""
    normalized_batch_id = batch_id.strip().upper()
    frames = get_batch_frames(normalized_batch_id)
    if not frames:
        raise HTTPException(
            status_code=404,
            detail=f"Batch '{normalized_batch_id}' not found.",
        )

    frame_count = len(frames)
    total_defects = sum(int(f["defect_count"]) for f in frames)
    affected_frames = sum(1 for f in frames if int(f["defect_count"]) > 0)
    total_defect_area_px = sum(float(f["total_defect_area_px"]) for f in frames)
    affected_area_pct = round(
        (total_defect_area_px / (frame_count * FRAME_PIXEL_AREA)) * 100.0,
        4,
    )
    avg_max_defect_length_px = round(
        sum(float(f["max_defect_length_px"]) for f in frames) / frame_count,
        2,
    )
    avg_line_speed_mpm = round(
        sum(float(f["line_speed_mpm"]) for f in frames) / frame_count,
        2,
    )
    avg_roller_temp_c = round(
        sum(float(f["roller_temp_c"]) for f in frames) / frame_count,
        2,
    )

    severity_breakdown: dict[str, int] = {"NORMAL": 0, "WARNING": 0, "CRITICAL": 0}
    for frame in frames:
        flag = str(frame["severity_flag"])
        severity_breakdown[flag] = severity_breakdown.get(flag, 0) + 1

    return BatchMetricsResponse(
        batch_id=normalized_batch_id,
        frame_count=frame_count,
        total_defects=total_defects,
        affected_frames=affected_frames,
        affected_area_pct=affected_area_pct,
        avg_max_defect_length_px=avg_max_defect_length_px,
        avg_line_speed_mpm=avg_line_speed_mpm,
        avg_roller_temp_c=avg_roller_temp_c,
        severity_breakdown=severity_breakdown,
        frames=[FrameTelemetry(**frame) for frame in frames],
    )
