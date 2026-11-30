"""Autonomous tool-calling investigation workflow and deterministic offline fallback."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from google import genai
from google.genai import types

from app.agent.tools import compare_batches, get_batch_summary, lookup_sop_manual
from app.config import settings
from app.database import get_all_batch_ids
from app.schemas import InvestigateResponse, ToolCallRecord
from app.vision import run_batch_inspection_pipeline

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 5
GEMINI_TIMEOUT_MS = 20_000

SYSTEM_INSTRUCTION = (
    "You are an autonomous manufacturing root-cause investigation agent for surface inspection telemetry. "
    "Never guess metrics or corrective actions from memory. Always use the provided tools: "
    "1) Inspect the target production batch with get_batch_summary. "
    "2) When investigating an anomalous batch, compare it against baseline batch B01 with compare_batches. "
    "3) Look up the approved corrective action in sop_manual.md with lookup_sop_manual for the dominant defect type. "
    "Provide a clear, concise root-cause explanation grounded strictly in the tool outputs."
)

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_batch_summary": get_batch_summary,
    "compare_batches": compare_batches,
    "lookup_sop_manual": lookup_sop_manual,
}

_BATCH_ID_PATTERN = re.compile(r"\b(B\d{2})\b", re.IGNORECASE)
_DEFECT_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("edge tear", "edge_tears"),
    ("edge_tear", "edge_tears"),
    ("tear", "edge_tears"),
    ("scratch", "scratches"),
    ("pinhole", "pinholes"),
)


def _ensure_telemetry_populated() -> None:
    """Generate and inspect synthetic batches automatically if SQLite has zero records."""
    if not get_all_batch_ids():
        run_batch_inspection_pipeline()


def _extract_recommended_action(collected_tool_outputs: dict[str, Any]) -> str:
    """Derive recommended_action strictly from collected SOP or batch tool outputs."""
    sop_output = collected_tool_outputs.get("lookup_sop_manual")
    if isinstance(sop_output, dict) and sop_output.get("found"):
        return str(sop_output["approved_operator_action"])

    summary_output = collected_tool_outputs.get("get_batch_summary")
    if isinstance(summary_output, dict) and summary_output.get("found"):
        if int(summary_output.get("total_defect_count", 0)) == 0:
            return "No defects detected; maintain baseline line parameters."
        dominant_type = str(summary_output.get("dominant_defect_type", "none"))
        if dominant_type != "none":
            sop_lookup = lookup_sop_manual(dominant_type)
            if sop_lookup.get("found"):
                return str(sop_lookup["approved_operator_action"])

    return "Review batch telemetry and consult sop_manual.md for corrective line adjustments."


def _infer_defect_type_from_query(query: str) -> str | None:
    """Identify an explicit defect category mentioned in the natural-language query."""
    lowered = query.lower()
    for keyword, canonical in _DEFECT_KEYWORDS:
        if keyword in lowered:
            return canonical
    return None


def _format_reason_list(items: list[str]) -> str:
    """Format evidence phrases into a clean English list."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _compute_confidence(
    tools_invoked: list[ToolCallRecord],
    collected_tool_outputs: dict[str, Any],
    used_live_llm: bool,
) -> tuple[float, str]:
    """Compute deterministic evidence-based confidence score (0.0-1.0) and rationale."""
    invoked_names = {record.tool_name for record in tools_invoked}
    score = 0.0
    evidence: list[str] = []

    tool_weights: tuple[tuple[str, float, str], ...] = (
        ("get_batch_summary", 0.35, "batch telemetry"),
        ("compare_batches", 0.25, "baseline comparison"),
        ("lookup_sop_manual", 0.25, "SOP rule match"),
    )
    for tool_name, weight, label in tool_weights:
        output = collected_tool_outputs.get(tool_name)
        if tool_name in invoked_names and isinstance(output, dict) and output.get("found") is True:
            score += weight
            evidence.append(label)

    if used_live_llm:
        score += 0.15
        evidence.append("live LLM synthesis")

    confidence_score = round(min(score, 1.0), 2)

    if not evidence:
        rationale = "No verified telemetry, SOP match, or live LLM synthesis available."
    elif used_live_llm:
        rationale = f"Grounded in {_format_reason_list(evidence)}."
    else:
        rationale = (
            f"Grounded in {_format_reason_list(evidence)} "
            "(deterministic fallback without live LLM synthesis)."
        )

    return confidence_score, rationale


def _run_deterministic_fallback(query: str, reason: str) -> InvestigateResponse:
    """Execute deterministic local investigation when LLM access is unavailable or fails."""
    tools_invoked: list[ToolCallRecord] = []
    collected_tool_outputs: dict[str, Any] = {}

    batch_matches = list(dict.fromkeys(m.upper() for m in _BATCH_ID_PATTERN.findall(query)))
    target_batch = batch_matches[0] if batch_matches else None

    summary: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    sop_rule: dict[str, Any] | None = None

    if target_batch:
        summary = get_batch_summary(target_batch)
        tools_invoked.append(
            ToolCallRecord(tool_name="get_batch_summary", arguments={"batch_id": target_batch})
        )
        collected_tool_outputs["get_batch_summary"] = summary

        baseline_batch = batch_matches[1] if len(batch_matches) > 1 else ("B01" if target_batch != "B01" else None)
        if baseline_batch:
            comparison = compare_batches(target_batch, baseline_batch)
            tools_invoked.append(
                ToolCallRecord(
                    tool_name="compare_batches",
                    arguments={"batch_a": target_batch, "batch_b": baseline_batch},
                )
            )
            collected_tool_outputs["compare_batches"] = comparison

        defect_type = (
            str(summary["dominant_defect_type"])
            if summary.get("found") and summary.get("dominant_defect_type") not in (None, "none")
            else _infer_defect_type_from_query(query)
        )
        if defect_type:
            sop_rule = lookup_sop_manual(defect_type)
            tools_invoked.append(
                ToolCallRecord(tool_name="lookup_sop_manual", arguments={"defect_type": defect_type})
            )
            collected_tool_outputs["lookup_sop_manual"] = sop_rule
    else:
        inferred_defect = _infer_defect_type_from_query(query)
        if inferred_defect:
            sop_rule = lookup_sop_manual(inferred_defect)
            tools_invoked.append(
                ToolCallRecord(
                    tool_name="lookup_sop_manual", arguments={"defect_type": inferred_defect}
                )
            )
            collected_tool_outputs["lookup_sop_manual"] = sop_rule
        else:
            available_batches = get_all_batch_ids()
            fallback_batch = next((b for b in available_batches if b != "B01"), available_batches[0])
            summary = get_batch_summary(fallback_batch)
            tools_invoked.append(
                ToolCallRecord(
                    tool_name="get_batch_summary", arguments={"batch_id": fallback_batch}
                )
            )
            collected_tool_outputs["get_batch_summary"] = summary

    parts = [
        f"LLM synthesis fell back to deterministic telemetry lookup due to missing or unavailable API credentials ({reason})."
    ]
    if summary and summary.get("found"):
        parts.append(
            f"Batch {summary['batch_id']} recorded {summary['total_defect_count']} total defects across "
            f"{summary['affected_frames_count']}/{summary['frame_count']} frames "
            f"(affected area {summary['affected_area_pct']}%, max length {summary['max_defect_length_px']} px, "
            f"dominant type '{summary['dominant_defect_type']}', avg line speed {summary['avg_line_speed_mpm']} mpm, "
            f"avg roller temp {summary['avg_roller_temp_c']}°C)."
        )
    elif summary and not summary.get("found"):
        parts.append(str(summary.get("error", "Requested batch was not found.")))

    if comparison and comparison.get("found"):
        parts.append(
            f"Compared to {comparison['batch_b']['batch_id']}, {comparison['batch_a']['batch_id']} shows "
            f"defect_count_delta={comparison['defect_count_delta']:+d}, "
            f"affected_area_pct_delta={comparison['affected_area_pct_delta']:+.4f}%, "
            f"line_speed_delta={comparison['line_speed_delta_mpm']:+.2f} mpm, "
            f"roller_temp_delta={comparison['roller_temp_delta_c']:+.2f}°C."
        )

    if sop_rule and sop_rule.get("found"):
        parts.append(
            f"SOP ({sop_rule['defect_category']}, trigger '{sop_rule['trigger_condition']}'): "
            f"{sop_rule['approved_operator_action']}"
        )

    recommended_action = _extract_recommended_action(collected_tool_outputs)
    confidence_score, confidence_rationale = _compute_confidence(
        tools_invoked=tools_invoked,
        collected_tool_outputs=collected_tool_outputs,
        used_live_llm=False,
    )

    return InvestigateResponse(
        final_answer=" ".join(parts),
        tools_invoked=tools_invoked,
        supporting_metrics=collected_tool_outputs,
        recommended_action=recommended_action,
        confidence_score=confidence_score,
        confidence_rationale=confidence_rationale,
    )


def run_investigation(query: str) -> InvestigateResponse:
    """Investigate a natural-language anomaly query using Gemini tool calling with offline fallback."""
    _ensure_telemetry_populated()

    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        return _run_deterministic_fallback(query, reason="GEMINI_API_KEY is empty")

    tools_invoked: list[ToolCallRecord] = []
    collected_tool_outputs: dict[str, Any] = {}

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
        config_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_INSTRUCTION,
            "tools": [get_batch_summary, compare_batches, lookup_sop_manual],
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
            "temperature": 0.1,
        }
        if "lite" not in settings.MODEL_NAME.lower():
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        config = types.GenerateContentConfig(**config_kwargs)
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=query)])
        ]

        for _iteration in range(MAX_ITERATIONS):
            response = client.models.generate_content(
                model=settings.MODEL_NAME,
                contents=contents,
                config=config,
            )

            function_calls = response.function_calls
            if function_calls:
                if response.candidates and response.candidates[0].content:
                    contents.append(response.candidates[0].content)

                response_parts: list[types.Part] = []
                for call in function_calls:
                    tool_name = str(call.name)
                    arguments = dict(call.args or {})
                    tool_fn = TOOL_REGISTRY.get(tool_name)

                    if tool_fn is None:
                        tool_result: dict[str, Any] = {
                            "found": False,
                            "error": f"Unknown tool '{tool_name}'.",
                        }
                    else:
                        tool_result = tool_fn(**arguments)

                    tools_invoked.append(ToolCallRecord(tool_name=tool_name, arguments=arguments))
                    collected_tool_outputs[tool_name] = tool_result
                    response_parts.append(
                        types.Part.from_function_response(name=tool_name, response=tool_result)
                    )

                contents.append(types.Content(role="user", parts=response_parts))
                continue

            final_text = (response.text or "").strip()
            if not final_text:
                raise RuntimeError("LLM returned an empty response without tool calls.")

            confidence_score, confidence_rationale = _compute_confidence(
                tools_invoked=tools_invoked,
                collected_tool_outputs=collected_tool_outputs,
                used_live_llm=True,
            )

            return InvestigateResponse(
                final_answer=final_text,
                tools_invoked=tools_invoked,
                supporting_metrics=collected_tool_outputs,
                recommended_action=_extract_recommended_action(collected_tool_outputs),
                confidence_score=confidence_score,
                confidence_rationale=confidence_rationale,
            )

        raise RuntimeError(f"Agent exceeded max_iterations ({MAX_ITERATIONS}) without a final answer.")
    except Exception as exc:
        logger.warning("Gemini investigation failed (%s); falling back to deterministic tools.", exc)
        return _run_deterministic_fallback(query, reason=str(exc))
