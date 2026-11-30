# Edge Vision Telemetry & Autonomous Root-Cause Agent

Modular, containerised Python 3.11+ microservice that runs deterministic OpenCV surface-defect inspection across synthetic production batches, persists per-frame telemetry in SQLite, and exposes an autonomous tool-calling root-cause investigation agent backed by a Standard Operating Procedure manual ([`sop_manual.md`](sop_manual.md)).

---

## 1. Project Overview

- **Deterministic Edge Vision Pipeline (`app/vision/`):**
  - Generates 40 deterministic 512×512 grayscale PNG frames (`seed=42`) across 4 production batches (`B01` Baseline, `B02` Scratch Spike, `B03` Edge Tear Spike, `B04` Pinhole Spike).
  - Measures per-frame defect counts, contour areas, major-axis lengths (`cv2.minAreaRect` + `cv2.boundingRect`), defect classifications (`edge_tears`, `scratches`, `pinholes`), severity flags (`NORMAL`, `WARNING`, `CRITICAL`), and inference latency (`time.perf_counter()`).
- **SQLite Telemetry Persistence (`app/database.py`):**
  - Stores structured per-frame inspection results and simulated line parameters (`line_speed_mpm`, `roller_temp_c`) in `frame_telemetry`.
- **Autonomous Tool-Calling Root-Cause Agent (`app/agent/`):**
  - Uses `google-genai` (`gemini-3.8-flash` by default) in an explicit tool-calling loop (`max_iterations=5`) equipped with three deterministic tools (`get_batch_summary`, `compare_batches`, `lookup_sop_manual`).
  - Enforces strict anti-hallucination grounding and degrades gracefully to deterministic local lookup when `GEMINI_API_KEY` is missing, invalid, or unreachable.

---

## 2. System Architecture & Workflow

### Component Architecture

```text
+-----------------------------------------------------------------------------+
|                        FastAPI Service (app/main.py)                        |
|                                                                             |
|  POST /batches/run          GET /batches/{id}/metrics     POST /investigate |
+----------+-------------------------------+-------------------------+--------+
           |                               |                         |
           v                               v                         v
+---------------------+         +---------------------+    +------------------+
| Vision Pipeline     |         | SQLite Telemetry    |    | Root-Cause Agent |
| (app/vision/)       |-------->| (app/database.py)   |<---| (app/agent/)     |
| - generator.py      |         | frame_telemetry     |    | - workflow.py    |
| - inspector.py      |         +---------------------+    | - tools.py       |
+---------------------+                                    +--------+---------+
                                                                    |
                                                   +----------------+----------------+
                                                   |                                 |
                                                   v                                 v
                                        +--------------------+            +-------------------+
                                        | Gemini API         |            | sop_manual.md     |
                                        | (google-genai SDK) |            | Baseline SOP Rules|
                                        +--------------------+            +-------------------+
```

### Investigation Agent Workflow (`POST /investigate`)

```text
User Query ("Batch B03 seems to have a spike in edge tears...")
   |
   v
[1. Auto-Seed Telemetry Check] ---> If SQLite empty: run 40-frame vision pipeline
   |
   v
[2. GEMINI_API_KEY present?]
   |-- No / Error / Timeout --> [Deterministic Fallback Path]
   |                              -> Regex batch extraction + local tool calls
   |                              -> HTTP 200 InvestigateResponse (fallback noted)
   v
[3. Explicit Tool-Calling Loop (max_iterations = 5)]
   |-- Model emits FunctionCall(s)
   |     -> Execute deterministic Python tool
   |     -> Append ToolCallRecord to tools_invoked
   |     -> Store raw output in collected_tool_outputs[tool_name]
   |     -> Return FunctionResponse to model
   |-- Model emits Final Text
         -> Build InvestigateResponse:
            * supporting_metrics = collected_tool_outputs (verbatim)
            * recommended_action = SOP approved_operator_action
```

---

## 3. Quickstart (Local & Docker)

### Configuration

Copy `.env.example` to `.env` and optionally supply a Gemini API key (leave `GEMINI_API_KEY` empty to run in deterministic offline fallback mode):

```bash
cp .env.example .env
```

Environment variables (`app/config.py`):
- `GEMINI_API_KEY` (default `""`)
- `MODEL_NAME` (default `"gemini-3.8-flash"`)
- `DB_PATH` (default `"data/telemetry.db"`)
- `DATA_DIR` (default `"data/frames"`)
- `SOP_PATH` (default `"sop_manual.md"`)

### Local Development

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### Docker Setup

Build and run the containerised service:

```bash
docker build -t edge-vision-agent .
docker run --rm -p 8000:8000 --env-file .env.example edge-vision-agent
```

To run with your own Gemini API key in `.env`:

```bash
docker run --rm -p 8000:8000 --env-file .env edge-vision-agent
```

---

## 4. API Endpoint Examples

### 1. Run Synthetic Generation & Vision Inspection (`POST /batches/run`)

```bash
curl -X POST http://localhost:8000/batches/run
```

Example response:

```json
{
  "batches_processed": 4,
  "total_frames": 40,
  "avg_inference_latency_ms": 10.118,
  "message": "Processed 40 frames across 4 batches."
}
```

### 2. Retrieve Batch Metrics (`GET /batches/{batch_id}/metrics`)

`batch_id` lookup is case-insensitive (`b03` -> `B03`). Returns HTTP `404` if the batch does not exist.

```bash
curl http://localhost:8000/batches/B03/metrics
```

Example response (truncated `frames` array):

```json
{
  "batch_id": "B03",
  "frame_count": 10,
  "total_defects": 10,
  "affected_frames": 10,
  "affected_area_pct": 0.6778,
  "avg_max_defect_length_px": 64.1,
  "avg_line_speed_mpm": 52.0,
  "avg_roller_temp_c": 65.5,
  "severity_breakdown": {
    "NORMAL": 0,
    "WARNING": 0,
    "CRITICAL": 10
  },
  "frames": [
    {
      "frame_id": "B03_F01",
      "batch_id": "B03",
      "image_path": "data/frames/B03/B03_F01.png",
      "line_speed_mpm": 52.0,
      "roller_temp_c": 65.5,
      "defect_count": 1,
      "total_defect_area_px": 1771.0,
      "max_defect_length_px": 60.0,
      "detected_types": ["edge_tears"],
      "severity_flag": "CRITICAL",
      "inference_latency_ms": 9.583
    }
  ]
}
```

### 3. Autonomous Root-Cause Investigation (`POST /investigate`)

```bash
curl -X POST http://localhost:8000/investigate \
  -H "Content-Type: application/json" \
  -d '{"query": "Batch B03 seems to have a spike in edge tears—what is happening and how should the operator adjust the line?"}'
```

Example response (offline fallback / grounded structure):

```json
{
  "final_answer": "LLM synthesis fell back to deterministic telemetry lookup due to missing or unavailable API credentials (GEMINI_API_KEY is empty). Batch B03 recorded 10 total defects across 10/10 frames (affected area 0.6778%, max length 88.0 px, dominant type 'edge_tears', avg line speed 52.0 mpm, avg roller temp 65.5°C). Compared to B01, B03 shows defect_count_delta=+10, affected_area_pct_delta=+0.6778%, line_speed_delta=+2.00 mpm, roller_temp_delta=+0.50°C. SOP (Edge Tears, trigger 'Any occurrence (count >= 1)'): Halt line immediately, recalibrate edge-trim tension, and quarantine the batch.",
  "tools_invoked": [
    {"tool_name": "get_batch_summary", "arguments": {"batch_id": "B03"}},
    {"tool_name": "compare_batches", "arguments": {"batch_a": "B03", "batch_b": "B01"}},
    {"tool_name": "lookup_sop_manual", "arguments": {"defect_type": "edge_tears"}}
  ],
  "supporting_metrics": {
    "get_batch_summary": {
      "found": true,
      "batch_id": "B03",
      "frame_count": 10,
      "total_defect_count": 10,
      "affected_frames_count": 10,
      "affected_area_pct": 0.6778,
      "max_defect_length_px": 88.0,
      "dominant_defect_type": "edge_tears",
      "avg_line_speed_mpm": 52.0,
      "avg_roller_temp_c": 65.5
    },
    "compare_batches": {
      "found": true,
      "defect_count_delta": 10,
      "affected_area_pct_delta": 0.6778,
      "max_length_delta": 88.0,
      "line_speed_delta_mpm": 2.0,
      "roller_temp_delta_c": 0.5
    },
    "lookup_sop_manual": {
      "found": true,
      "defect_category": "Edge Tears",
      "trigger_condition": "Any occurrence (count >= 1)",
      "approved_operator_action": "Halt line immediately, recalibrate edge-trim tension, and quarantine the batch."
    }
  },
  "recommended_action": "Halt line immediately, recalibrate edge-trim tension, and quarantine the batch.",
  "confidence_score": 0.85,
  "confidence_rationale": "Grounded in batch telemetry, baseline comparison, and SOP rule match (deterministic fallback without live LLM synthesis)."
}
```

---

## 5. Agent Tooling & Anti-Hallucination Design

Rather than stuffing raw telemetry tables into a prompt, the agent receives only the user query and three typed Python tools (`app/agent/tools.py`):

| Tool | Responsibility |
| --- | --- |
| `get_batch_summary(batch_id)` | Queries SQLite for exact frame counts, defect counts, affected area %, max defect length, dominant defect type, and average line speed / roller temperature. |
| `compare_batches(batch_a, batch_b)` | Computes deterministic quantitative deltas (`defect_count_delta`, `affected_area_pct_delta`, `max_length_delta`, `line_speed_delta_mpm`, `roller_temp_delta_c`) between suspect and baseline batches. |
| `lookup_sop_manual(defect_type)` | Parses [`sop_manual.md`](sop_manual.md) dynamically (normalizing singular/plural/spaced inputs) for approved operator actions. |

**Anti-Hallucination & Resilience Guarantees (`app/agent/workflow.py`):**
1. **Disabled Automatic Function Calling:** An explicit `while` loop (`max_iterations = 5`) intercepts every `FunctionCall` emitted by Gemini, logs `ToolCallRecord(tool_name, arguments)` into `tools_invoked`, and stores raw Python tool outputs in `collected_tool_outputs`.
2. **Direct Metric Grounding:** `InvestigateResponse.supporting_metrics` is populated **directly from `collected_tool_outputs`**—never parsed from LLM prose.
3. **Graceful Offline & Error Fallback:** Empty `GEMINI_API_KEY`, invalid keys, network errors, and request timeouts (20s) are caught cleanly, routed through local regex batch extraction + deterministic tool calls, and returned as HTTP `200` `InvestigateResponse`.

---

## 6. Automated Verification (`pytest`)

Run the full test suite locally or inside Docker:

```bash
pytest -v
```

Test coverage across `tests/`:
- [`tests/test_vision.py`](tests/test_vision.py): Verifies deterministic contour area (`500.0 px` ±5%) and major length (`50.0 px` ±5%) on a synthetic 50×10 rectangle, plus clean-frame `NORMAL` classification.
- [`tests/test_agent.py`](tests/test_agent.py): Populates an isolated SQLite database and verifies tool selection (`get_batch_summary`, `lookup_sop_manual`) and grounded B03 edge tear metrics.
- [`tests/test_fallback.py`](tests/test_fallback.py): Verifies HTTP `200` Pydantic-validated `InvestigateResponse` output for both empty (`""`) and invalid (`"INVALID_KEY_12345"`) Gemini API keys via FastAPI `TestClient`.

---

## 7. Measured Per-Frame Inference Latency

Measured locally using `time.perf_counter()` inside `inspect_frame()` across all 40 deterministic 512×512 grayscale frames (`10` frames per batch):

| Batch | Scenario | Min Latency (ms) | Avg Latency (ms) | Max Latency (ms) | Dominant Defect |
| --- | --- | ---: | ---: | ---: | --- |
| `B01` | Clean Baseline | 8.168 | 11.309 | 29.183 | `none` |
| `B02` | Scratch Spike | 8.686 | 9.687 | 11.238 | `scratches` |
| `B03` | Edge Tear Spike | 8.105 | 9.583 | 12.748 | `edge_tears` |
| `B04` | Pinhole Spike | 7.699 | 9.894 | 11.861 | `pinholes` |
| **Overall** | **40 Frames Total** | **7.699** | **10.118** | **29.183** | — |
