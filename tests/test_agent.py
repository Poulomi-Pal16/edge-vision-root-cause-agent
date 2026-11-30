"""Unit tests for the autonomous tool-calling root-cause agent."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from app.agent.workflow import run_investigation
from app.config import settings
from app.database import init_db
from app.vision import run_batch_inspection_pipeline


def test_agent_investigates_b03_edge_tear_spike(tmp_path: Path, monkeypatch) -> None:
    """Verify the agent selects deterministic tools and grounds B03 edge tear metrics."""
    test_db = tmp_path / "test_telemetry.db"
    test_frames = tmp_path / "frames"
    monkeypatch.setattr(settings, "DB_PATH", str(test_db))
    monkeypatch.setattr(settings, "DATA_DIR", str(test_frames))

    init_db()
    pipeline_summary = run_batch_inspection_pipeline()
    assert pipeline_summary["total_frames"] == 40

    mocked_turns = [
        SimpleNamespace(
            function_calls=[
                SimpleNamespace(name="get_batch_summary", args={"batch_id": "B03"}),
                SimpleNamespace(
                    name="compare_batches",
                    args={"batch_a": "B03", "batch_b": "B01"},
                ),
            ],
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
            text=None,
        ),
        SimpleNamespace(
            function_calls=[
                SimpleNamespace(
                    name="lookup_sop_manual",
                    args={"defect_type": "edge_tears"},
                ),
            ],
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
            text=None,
        ),
        SimpleNamespace(
            function_calls=None,
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))],
            text=(
                "Batch B03 exhibits edge_tears across all 10 frames (10 total defects). "
                "Per SOP, halt the line immediately, recalibrate edge-trim tension, and quarantine the batch."
            ),
        ),
    ]

    class MockGenAIClient:
        def __init__(self, **_kwargs) -> None:
            self.models = SimpleNamespace(
                generate_content=lambda **_kw: mocked_turns.pop(0)
            )

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "mock-test-key")
    with patch("app.agent.workflow.genai.Client", MockGenAIClient):
        response = run_investigation(
            "Batch B03 seems to have a spike in edge tears—what is happening and how should the operator adjust the line?"
        )

    invoked_names = [call.tool_name for call in response.tools_invoked]
    assert "get_batch_summary" in invoked_names
    assert "lookup_sop_manual" in invoked_names
    assert "get_batch_summary" in response.supporting_metrics
    assert response.supporting_metrics["get_batch_summary"]["batch_id"] == "B03"
    assert response.supporting_metrics["get_batch_summary"]["dominant_defect_type"] == "edge_tears"
    assert response.supporting_metrics["get_batch_summary"]["total_defect_count"] == 10
    assert "Halt line immediately" in response.recommended_action
    assert 0.0 <= response.confidence_score <= 1.0
    assert response.confidence_score == 1.0
    assert response.confidence_rationale.strip()
