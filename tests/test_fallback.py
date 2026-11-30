"""Unit tests for offline and invalid-key agent fallback behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.schemas import InvestigateResponse


def test_investigate_fallback_with_empty_api_key(tmp_path: Path, monkeypatch) -> None:
    """Empty GEMINI_API_KEY should fall back cleanly and return HTTP 200."""
    monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / "fallback_empty.db"))
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "frames_empty"))
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")

    with TestClient(app) as client:
        response = client.post(
            "/investigate",
            json={
                "query": "Batch B03 seems to have a spike in edge tears—what is happening and how should the operator adjust the line?"
            },
        )

    assert response.status_code == 200
    validated = InvestigateResponse.model_validate(response.json())
    assert validated.final_answer
    assert "fell back" in validated.final_answer.lower()
    assert len(validated.tools_invoked) >= 2
    assert validated.supporting_metrics["get_batch_summary"]["batch_id"] == "B03"
    assert "Halt line immediately" in validated.recommended_action
    assert 0.0 <= validated.confidence_score <= 1.0
    assert validated.confidence_score < 1.0
    assert validated.confidence_score == 0.85
    assert validated.confidence_rationale.strip()


def test_investigate_fallback_with_invalid_api_key(tmp_path: Path, monkeypatch) -> None:
    """Invalid GEMINI_API_KEY failures should be caught and return HTTP 200."""
    monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / "fallback_invalid.db"))
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "frames_invalid"))
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "INVALID_KEY_12345")

    class FailingGenAIClient:
        def __init__(self, **_kwargs) -> None:
            self.models = SimpleNamespace(generate_content=self._raise_auth_error)

        @staticmethod
        def _raise_auth_error(**_kwargs) -> None:
            raise RuntimeError("400 API_KEY_INVALID: API key not valid.")

    with patch("app.agent.workflow.genai.Client", FailingGenAIClient):
        with TestClient(app) as client:
            response = client.post(
                "/investigate",
                json={"query": "Why does batch B02 have long scratches?"},
            )

    assert response.status_code == 200
    validated = InvestigateResponse.model_validate(response.json())
    assert validated.final_answer
    assert "fell back" in validated.final_answer.lower()
    assert validated.supporting_metrics["get_batch_summary"]["batch_id"] == "B02"
    assert "Reduce line_speed_mpm by 15%" in validated.recommended_action
    assert 0.0 <= validated.confidence_score <= 1.0
    assert validated.confidence_score < 1.0
    assert validated.confidence_score == 0.85
    assert validated.confidence_rationale.strip()
