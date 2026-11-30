"""Strict Pydantic v2 request and response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FrameTelemetry(BaseModel):
    """Per-frame vision telemetry record stored in SQLite."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str
    batch_id: str
    image_path: str
    line_speed_mpm: float
    roller_temp_c: float
    defect_count: int
    total_defect_area_px: float
    max_defect_length_px: float
    detected_types: list[str]
    severity_flag: str
    inference_latency_ms: float


class BatchRunResponse(BaseModel):
    """Response payload for POST /batches/run."""

    model_config = ConfigDict(extra="forbid")

    batches_processed: int
    total_frames: int
    avg_inference_latency_ms: float
    message: str


class BatchMetricsResponse(BaseModel):
    """Aggregated batch telemetry and per-frame metrics for GET /batches/{batch_id}/metrics."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    frame_count: int
    total_defects: int
    affected_frames: int
    affected_area_pct: float
    avg_max_defect_length_px: float
    avg_line_speed_mpm: float
    avg_roller_temp_c: float
    severity_breakdown: dict[str, int]
    frames: list[FrameTelemetry]


class InvestigateRequest(BaseModel):
    """Request payload for POST /investigate."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=3)


class ToolCallRecord(BaseModel):
    """Audit record of a single deterministic tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any]


class InvestigateResponse(BaseModel):
    """Structured, grounded response payload for POST /investigate."""

    model_config = ConfigDict(extra="forbid")

    final_answer: str
    tools_invoked: list[ToolCallRecord]
    supporting_metrics: dict[str, Any]
    recommended_action: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    confidence_rationale: str
