"""Deterministic investigation tools for the autonomous root-cause agent."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from app.config import settings
from app.database import get_batch_frames
from app.vision.generator import IMAGE_SIZE

FRAME_PIXEL_AREA = IMAGE_SIZE * IMAGE_SIZE

_DEFECT_TYPE_ALIASES: dict[str, str] = {
    "scratch": "scratches",
    "scratches": "scratches",
    "pinhole": "pinholes",
    "pinholes": "pinholes",
    "edge tear": "edge_tears",
    "edge tears": "edge_tears",
    "edge_tear": "edge_tears",
    "edge_tears": "edge_tears",
    "tear": "edge_tears",
    "tears": "edge_tears",
}


def _normalize_defect_key(defect_type: str) -> str:
    """Normalize user or model defect names into canonical keys (scratches, pinholes, edge_tears)."""
    cleaned = " ".join(defect_type.strip().lower().replace("-", " ").replace("_", " ").split())
    if cleaned in _DEFECT_TYPE_ALIASES:
        return _DEFECT_TYPE_ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    return _DEFECT_TYPE_ALIASES.get(underscored, underscored)


def _parse_sop_table(sop_path: Path) -> dict[str, dict[str, str]]:
    """Parse baseline defect rules from the Markdown table in sop_manual.md."""
    if not sop_path.exists():
        raise FileNotFoundError(f"SOP manual not found at {sop_path}")

    rules: dict[str, dict[str, str]] = {}
    for line in sop_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip().replace("`", "") for cell in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        category, trigger, action = cells[0], cells[1], cells[2]
        if category.lower() == "defect category" or set(category) <= {"-", " "}:
            continue
        key = _normalize_defect_key(category)
        rules[key] = {
            "defect_category": category,
            "trigger_condition": trigger,
            "approved_operator_action": action,
        }
    return rules


def get_batch_summary(batch_id: str) -> dict[str, Any]:
    """Query SQLite telemetry and return deterministic summary metrics for a production batch.

    Args:
        batch_id: Production batch identifier (e.g., "B01", "B02", "B03", "B04").

    Returns:
        Dictionary containing frame_count, total_defect_count, affected_frames_count,
        affected_area_pct, max_defect_length_px, dominant_defect_type,
        avg_line_speed_mpm, and avg_roller_temp_c.
    """
    normalized_id = batch_id.strip().upper()
    frames = get_batch_frames(normalized_id)
    if not frames:
        return {
            "found": False,
            "batch_id": normalized_id,
            "error": f"Batch '{normalized_id}' was not found in telemetry storage.",
        }

    frame_count = len(frames)
    total_defect_count = sum(int(f["defect_count"]) for f in frames)
    affected_frames_count = sum(1 for f in frames if int(f["defect_count"]) > 0)
    total_area_px = sum(float(f["total_defect_area_px"]) for f in frames)
    affected_area_pct = round((total_area_px / (frame_count * FRAME_PIXEL_AREA)) * 100.0, 4)
    max_defect_length_px = round(max(float(f["max_defect_length_px"]) for f in frames), 2)

    type_counts: Counter[str] = Counter()
    for frame in frames:
        for dtype in frame.get("detected_types", []):
            type_counts[str(dtype)] += 1

    if type_counts:
        # Deterministic tie-break: highest count first, then alphabetical name
        dominant_defect_type = sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    else:
        dominant_defect_type = "none"

    avg_line_speed_mpm = round(sum(float(f["line_speed_mpm"]) for f in frames) / frame_count, 2)
    avg_roller_temp_c = round(sum(float(f["roller_temp_c"]) for f in frames) / frame_count, 2)

    return {
        "found": True,
        "batch_id": normalized_id,
        "frame_count": frame_count,
        "total_defect_count": total_defect_count,
        "affected_frames_count": affected_frames_count,
        "affected_area_pct": affected_area_pct,
        "max_defect_length_px": max_defect_length_px,
        "dominant_defect_type": dominant_defect_type,
        "avg_line_speed_mpm": avg_line_speed_mpm,
        "avg_roller_temp_c": avg_roller_temp_c,
    }


def compare_batches(batch_a: str, batch_b: str) -> dict[str, Any]:
    """Compare a suspect batch (batch_a) against a baseline batch (batch_b) with exact deltas.

    Args:
        batch_a: Suspect or target production batch ID (e.g., "B03").
        batch_b: Baseline or reference production batch ID (e.g., "B01").

    Returns:
        Dictionary containing both batch summaries and exact quantitative deltas
        (batch_a minus batch_b): defect_count_delta, affected_area_pct_delta,
        max_length_delta, line_speed_delta_mpm, and roller_temp_delta_c.
    """
    summary_a = get_batch_summary(batch_a)
    summary_b = get_batch_summary(batch_b)

    if not summary_a.get("found") or not summary_b.get("found"):
        return {
            "found": False,
            "batch_a": summary_a,
            "batch_b": summary_b,
            "error": "One or both batches could not be found in telemetry storage.",
        }

    return {
        "found": True,
        "batch_a": summary_a,
        "batch_b": summary_b,
        "defect_count_delta": summary_a["total_defect_count"] - summary_b["total_defect_count"],
        "affected_area_pct_delta": round(
            summary_a["affected_area_pct"] - summary_b["affected_area_pct"], 4
        ),
        "max_length_delta": round(
            summary_a["max_defect_length_px"] - summary_b["max_defect_length_px"], 2
        ),
        "line_speed_delta_mpm": round(
            summary_a["avg_line_speed_mpm"] - summary_b["avg_line_speed_mpm"], 2
        ),
        "roller_temp_delta_c": round(
            summary_a["avg_roller_temp_c"] - summary_b["avg_roller_temp_c"], 2
        ),
    }


def lookup_sop_manual(defect_type: str) -> dict[str, Any]:
    """Search sop_manual.md for the approved machine parameter adjustment for a defect category.

    Args:
        defect_type: Defect category name (e.g., "scratches", "pinholes", "edge_tears").

    Returns:
        Dictionary with defect_category, trigger_condition, and approved_operator_action.
    """
    rules = _parse_sop_table(Path(settings.SOP_PATH))
    normalized_key = _normalize_defect_key(defect_type)

    if normalized_key not in rules:
        return {
            "found": False,
            "defect_type": defect_type,
            "available_categories": [rule["defect_category"] for rule in rules.values()],
            "error": f"No SOP rule found for defect type '{defect_type}'.",
        }

    rule = rules[normalized_key]
    return {
        "found": True,
        "defect_category": rule["defect_category"],
        "trigger_condition": rule["trigger_condition"],
        "approved_operator_action": rule["approved_operator_action"],
    }
