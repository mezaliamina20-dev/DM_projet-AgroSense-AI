"""
LangGraph Orchestrator — DM_projet
====================================
Connects all 4 agents in a deterministic LangGraph pipeline and generates a
natural-language prescription using the Gemini LLM.

Data-flow
---------
  START
    → preprocess          (Agent 1 — validate & normalise env features)
    → disease_detection   (Agent 2 — ResNet9 CNN disease prediction)
    → yield_prediction    (Agent 3 — LSTM yield forecast)
    → treatment           (Agent 4 — Decision-tree prescription)
    → llm_summary         (Gemini — human-readable report)
    → output              (save JSON report to disk)
  END

Quick start
-----------
    from agents.orchestrator.orchestrator import run_pipeline

    result = run_pipeline(
        image_path   = "datasets/PlantVillage/Tomato_Late_blight/0001.JPG",
        crop         = "Tomato",
        temperature_celsius = 22.0,
        rainfall_mm         = 16.0,
        weather_condition   = "Rainy",
        soil_type           = "Loam",
        days_to_harvest     = 45,
        baseline_yield      = 6.8,
    )
    print(result["llm_summary"])
"""

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── Make sure the project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Orchestrator config & LLM client ─────────────────────────────────────────
from agents.orchestrator.config import (
    NODE_DISEASE,
    NODE_LLM_SUMMARY,
    NODE_OUTPUT,
    NODE_PREPROCESS,
    NODE_TREATMENT,
    NODE_YIELD,
    REPORTS_DIR,
)
from agents.orchestrator.llm_client import generate_summary

# ── LangGraph imports (optional — falls back to sequential calls) ─────────────
try:
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    print("[Orchestrator] langgraph not installed — running agents sequentially.")

# ══════════════════════════════════════════════════════════════════════════════
# State schema
# ══════════════════════════════════════════════════════════════════════════════

if _LANGGRAPH_AVAILABLE:
    class AgriculturePipelineState(TypedDict):
        # ── Raw inputs ───────────────────────────────────────────────────────
        image_path:          Optional[str]
        crop:                str
        temperature_celsius: float
        rainfall_mm:         float
        weather_condition:   str
        soil_type:           str
        days_to_harvest:     int
        baseline_yield:      float

        # ── Agent outputs ────────────────────────────────────────────────────
        env_context:             Optional[Dict[str, Any]]   # Agent 1
        disease_result:          Optional[Dict[str, Any]]   # Agent 2
        yield_context:           Optional[Dict[str, Any]]   # Agent 3
        treatment_prescription:  Optional[Dict[str, Any]]   # Agent 4

        # ── Orchestrator extras ──────────────────────────────────────────────
        llm_summary:     Optional[str]
        pipeline_status: str
        errors:          List[str]
else:
    # Minimal stub so the rest of the file still parses
    AgriculturePipelineState = dict   # type: ignore


# ══════════════════════════════════════════════════════════════════════════════
# Node 1 — Preprocessing (Agent 1)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_node(state: dict) -> dict:
    """
    Validate and normalise the environmental input features.
    Agent 1 is a Jupyter notebook pipeline; here we just validate the raw
    scalars and package them into an env_context dict for downstream agents.
    """
    print("\n[Node 1] Preprocessing environmental features …")
    errors = list(state.get("errors", []))
    try:
        rainfall = float(state["rainfall_mm"])
        temp     = float(state["temperature_celsius"])
        days     = int(state["days_to_harvest"])
        baseline = float(state["baseline_yield"])

        # Basic agronomic constraints
        if rainfall < 0:
            errors.append("rainfall_mm is negative — clamped to 0.")
            rainfall = 0.0
        if temp < -20 or temp > 60:
            errors.append(f"temperature_celsius {temp} looks unrealistic.")
        if days <= 0:
            raise ValueError("days_to_harvest must be positive.")
        if baseline < 0:
            errors.append("baseline_yield is negative — clamped to 0.")
            baseline = 0.0

        env_context = {
            "crop":                 state["crop"],
            "temperature_celsius":  temp,
            "rainfall_mm":          rainfall,
            "weather_condition":    state["weather_condition"],
            "soil_type":            state["soil_type"],
            "days_to_harvest":      days,
            "baseline_yield_t_ha":  baseline,
            "validated":            True,
        }
        print(f"  ✓ env_context ready — crop={env_context['crop']}, "
              f"T={temp}°C, rain={rainfall} mm")
        return {**state, "env_context": env_context, "errors": errors}

    except Exception as exc:
        msg = f"[preprocess_node] ERROR: {exc}"
        print(f"  ✗ {msg}")
        errors.append(msg)
        return {**state, "env_context": None,
                "pipeline_status": "FAILED", "errors": errors}


# ══════════════════════════════════════════════════════════════════════════════
# Node 2 — Disease Detection (Agent 2)
# ══════════════════════════════════════════════════════════════════════════════

def disease_detection_node(state: dict) -> dict:
    """
    Calls DiseaseAgent.predict(image_path) → disease_result dict.
    Falls back to the latest cached prediction if no image is provided.
    """
    print("\n[Node 2] Running disease detection …")
    errors = list(state.get("errors", []))
    try:
        from agents.disease_agent.agent import DiseaseAgent

        agent      = DiseaseAgent()
        image_path = state.get("image_path")

        if image_path:
            result = agent.predict(str(image_path))
        else:
            # No image — load the last cached prediction (saved by disease_agent)
            cached = _PROJECT_ROOT / "agents" / "disease_agent" / "outputs" / "predictions" / "latest_prediction.json"
            if cached.exists():
                with open(cached) as f:
                    result = json.load(f)
                print(f"  ⚠ No image provided — using cached prediction: {cached.name}")
            else:
                raise FileNotFoundError(
                    "No image_path given and no cached prediction found."
                )

        print(f"  ✓ disease_result — {result.get('plant')} / {result.get('condition')} "
              f"({result.get('confidence_pct', '?')} %)")
        return {**state, "disease_result": result, "errors": errors}

    except Exception as exc:
        msg = f"[disease_detection_node] ERROR: {exc}"
        print(f"  ✗ {msg}")
        errors.append(msg)
        # Soft failure: continue with a placeholder so downstream agents can still run
        placeholder = {
            "plant": state.get("crop", "Unknown"),
            "condition": "Unknown",
            "health_status": "Unknown",
            "is_healthy": True,
            "confidence_pct": 0.0,
            "top_predictions": [],
            "error": str(exc),
        }
        return {**state, "disease_result": placeholder, "errors": errors}


# ══════════════════════════════════════════════════════════════════════════════
# Node 3 — Yield Prediction (Agent 3)
# ══════════════════════════════════════════════════════════════════════════════

def yield_prediction_node(state: dict) -> dict:
    """
    Estimates yield using the trained LSTM model (Agent 3).

    Priority:
      1. Real single-sample LSTM inference using the trained weights +
         tabular_preprocessor.joblib + model_config.json
      2. Report-based heuristic estimate (baseline × health_factor)
    """
    print("\n[Node 3] Estimating crop yield …")
    errors  = list(state.get("errors", []))
    env_ctx = state.get("env_context") or {}
    baseline = float(env_ctx.get("baseline_yield_t_ha",
                                 state.get("baseline_yield", 5.0)))

    # ── Load evaluation metrics from report ──────────────────────────────────
    report_path = _PROJECT_ROOT / "agents" / "yield_agent" / "outputs" / "reports" / "yield_evaluation_report.json"
    r2, rmse, mae = 0.91, 0.51, 0.41   # defaults
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        metrics = report.get("metrics", report)
        r2   = metrics.get("test_r2",   metrics.get("r2_score", r2))
        rmse = metrics.get("test_rmse", metrics.get("rmse",     rmse))
        mae  = metrics.get("test_mae",  metrics.get("mae",      mae))
        print(f"  ✓ Loaded yield report — R²={r2}, RMSE={rmse}")
    else:
        errors.append("yield_evaluation_report.json not found — using defaults.")
        print(f"  ⚠ yield report not found — using default metrics.")

    # ── Attempt real LSTM inference ──────────────────────────────────────────
    predicted_yield = None
    try:
        import torch
        import joblib
        import pandas as pd
        from agents.yield_agent.agent import CropYieldLSTM
        from agents.yield_agent.config import (
            MODEL_WEIGHTS_PATH, MODEL_CONFIG_PATH, PREPROCESSOR_PATH,
        )

        # Load model config
        with open(MODEL_CONFIG_PATH) as f:
            cfg = json.load(f)
        input_dim  = cfg["input_dim"]
        hidden_dim = cfg.get("hidden_dim", 128)
        num_layers = cfg.get("num_layers", 2)
        dropout    = cfg.get("dropout", 0.2)
        feat_cols  = cfg.get("feature_cols", [
            "Region", "Soil_Type", "Crop", "Rainfall_mm",
            "Temperature_Celsius", "Fertilizer_Used", "Irrigation_Used",
            "Weather_Condition", "Days_to_Harvest",
        ])

        # Build a one-row DataFrame from env_context
        row = {
            "Region":             env_ctx.get("region", "Unknown"),
            "Soil_Type":          env_ctx.get("soil_type", state.get("soil_type", "Loam")),
            "Crop":               env_ctx.get("crop", state.get("crop", "Unknown")),
            "Rainfall_mm":        env_ctx.get("rainfall_mm", state.get("rainfall_mm", 0.0)),
            "Temperature_Celsius":env_ctx.get("temperature_celsius", state.get("temperature_celsius", 20.0)),
            "Fertilizer_Used":    env_ctx.get("fertilizer_used", 1),
            "Irrigation_Used":    env_ctx.get("irrigation_used", 1),
            "Weather_Condition":  env_ctx.get("weather_condition", state.get("weather_condition", "Sunny")),
            "Days_to_Harvest":    env_ctx.get("days_to_harvest", state.get("days_to_harvest", 60)),
        }
        df_input = pd.DataFrame([row])

        # Keep only columns the preprocessor knows about
        available = [c for c in feat_cols if c in df_input.columns]
        df_input  = df_input[available]

        preprocessor = joblib.load(PREPROCESSOR_PATH)
        X = preprocessor.transform(df_input)
        if hasattr(X, "toarray"):
            X = X.toarray()

        X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (1, seq=1, features)

        model = CropYieldLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        model.load_state_dict(
            torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        )
        model.eval()

        with torch.no_grad():
            pred = model(X_t).item()

        predicted_yield = max(0.0, round(pred, 4))
        print(f"  ✓ LSTM inference → {predicted_yield:.4f} t/ha")

    except Exception as exc:
        msg = f"LSTM inference skipped: {exc}"
        errors.append(msg)
        print(f"  ⚠ {msg}")

    # ── Fallback: heuristic estimate ─────────────────────────────────────────
    if predicted_yield is None:
        disease = state.get("disease_result") or {}
        health_factor = 1.0 if disease.get("is_healthy", True) else 0.80
        predicted_yield = round(baseline * health_factor, 4)
        print(f"  ⚠ Heuristic estimate = {predicted_yield:.2f} t/ha "
              f"(baseline {baseline} × health_factor {health_factor})")

    loss_pct = max(0.0, round((baseline - predicted_yield)
                              / max(baseline, 1e-6) * 100, 2))

    yield_context = {
        "predicted_yield_tons_per_ha": predicted_yield,
        "baseline_yield_tons_per_ha":  baseline,
        "yield_loss_risk_pct":         loss_pct,
        "r2_score":                    r2,
        "rmse":                        rmse,
        "mae":                         mae,
    }
    print(f"  ✓ yield_context — predicted={predicted_yield} t/ha, "
          f"loss_risk={loss_pct} %")
    return {**state, "yield_context": yield_context, "errors": errors}


# ══════════════════════════════════════════════════════════════════════════════
# Node 4 — Treatment (Agent 4)
# ══════════════════════════════════════════════════════════════════════════════

def treatment_node(state: dict) -> dict:
    """
    Calls TreatmentAgent.recommend() with the outputs of the previous agents.
    """
    print("\n[Node 4] Generating treatment prescription …")
    errors = list(state.get("errors", []))
    try:
        from agents.treatment_agent.agent import TreatmentAgent

        agent   = TreatmentAgent()
        disease = state.get("disease_result") or {}
        env_ctx = state.get("env_context")    or {}
        yld_ctx = state.get("yield_context")  or {}

        prescription = agent.recommend(
            disease_result        = disease,
            environmental_context = env_ctx,
            yield_context         = yld_ctx,
        )
        print(f"  ✓ treatment — {prescription.get('treatment_class', '?')}, "
              f"urgency={prescription.get('urgency', '?')}")
        return {**state, "treatment_prescription": prescription, "errors": errors}

    except Exception as exc:
        msg = f"[treatment_node] ERROR: {exc}"
        print(f"  ✗ {msg}")
        traceback.print_exc()
        errors.append(msg)
        return {**state,
                "treatment_prescription": {"treatment_class": "No_Treatment",
                                           "error": str(exc)},
                "errors": errors}


# ══════════════════════════════════════════════════════════════════════════════
# Node 5 — LLM Summary
# ══════════════════════════════════════════════════════════════════════════════

def llm_summary_node(state: dict) -> dict:
    """
    Calls the Gemini LLM (or fallback) to produce a human-readable prescription.
    """
    print("\n[Node 5] Generating LLM summary …")
    summary = generate_summary(state)
    print(f"  ✓ Summary generated ({len(summary)} chars)")
    return {**state, "llm_summary": summary}


# ══════════════════════════════════════════════════════════════════════════════
# Node 6 — Output (save report)
# ══════════════════════════════════════════════════════════════════════════════

def output_node(state: dict) -> dict:
    """
    Serialises the final pipeline state to a JSON report and prints the summary.
    """
    print("\n[Node 6] Saving final report …")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"pipeline_report_{timestamp}.json"

    # Build a clean, serialisable report
    report = {
        "timestamp":             timestamp,
        "pipeline_status":       state.get("pipeline_status", "COMPLETED"),
        "errors":                state.get("errors", []),
        "inputs": {
            "crop":                 state.get("crop"),
            "image_path":           str(state.get("image_path") or ""),
            "temperature_celsius":  state.get("temperature_celsius"),
            "rainfall_mm":          state.get("rainfall_mm"),
            "weather_condition":    state.get("weather_condition"),
            "soil_type":            state.get("soil_type"),
            "days_to_harvest":      state.get("days_to_harvest"),
            "baseline_yield":       state.get("baseline_yield"),
        },
        "env_context":            state.get("env_context"),
        "disease_result":         state.get("disease_result"),
        "yield_context":          state.get("yield_context"),
        "treatment_prescription": state.get("treatment_prescription"),
        "llm_summary":            state.get("llm_summary"),
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"  ✓ Report saved → {report_path}")
    print("\n" + "=" * 60)
    print("  FINAL PRESCRIPTION SUMMARY")
    print("=" * 60)
    print(state.get("llm_summary", "(no summary)"))
    print("=" * 60 + "\n")

    final_status = "FAILED" if state.get("errors") else "COMPLETED"
    return {**state, "pipeline_status": final_status}


# ══════════════════════════════════════════════════════════════════════════════
# Build the LangGraph pipeline
# ══════════════════════════════════════════════════════════════════════════════

def _build_langgraph_pipeline():
    """Compile and return a LangGraph StateGraph application."""
    graph = StateGraph(AgriculturePipelineState)

    # Register nodes
    graph.add_node(NODE_PREPROCESS,  preprocess_node)
    graph.add_node(NODE_DISEASE,     disease_detection_node)
    graph.add_node(NODE_YIELD,       yield_prediction_node)
    graph.add_node(NODE_TREATMENT,   treatment_node)
    graph.add_node(NODE_LLM_SUMMARY, llm_summary_node)
    graph.add_node(NODE_OUTPUT,      output_node)

    # Deterministic edges (no branching)
    graph.add_edge(START,            NODE_PREPROCESS)
    graph.add_edge(NODE_PREPROCESS,  NODE_DISEASE)
    graph.add_edge(NODE_DISEASE,     NODE_YIELD)
    graph.add_edge(NODE_YIELD,       NODE_TREATMENT)
    graph.add_edge(NODE_TREATMENT,   NODE_LLM_SUMMARY)
    graph.add_edge(NODE_LLM_SUMMARY, NODE_OUTPUT)
    graph.add_edge(NODE_OUTPUT,      END)

    return graph.compile()


def _run_sequential_pipeline(initial_state: dict) -> dict:
    """Fallback: run all nodes in sequence without LangGraph."""
    state = initial_state
    for fn in [
        preprocess_node,
        disease_detection_node,
        yield_prediction_node,
        treatment_node,
        llm_summary_node,
        output_node,
    ]:
        state = fn(state)
    return state


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    crop:                str,
    temperature_celsius: float,
    rainfall_mm:         float,
    weather_condition:   str,
    soil_type:           str,
    days_to_harvest:     int,
    baseline_yield:      float,
    image_path:          Optional[str] = None,
) -> dict:
    """
    Run the full DM_projet multi-agent pipeline.

    Parameters
    ----------
    crop                : Crop name (e.g. "Tomato", "Corn")
    temperature_celsius : Ambient temperature in °C
    rainfall_mm         : Recent rainfall in mm
    weather_condition   : e.g. "Sunny", "Rainy", "Cloudy"
    soil_type           : e.g. "Loam", "Clay", "Sandy"
    days_to_harvest     : Days remaining until harvest
    baseline_yield      : Expected yield in tons/ha under normal conditions
    image_path          : (Optional) path to a plant image for disease detection

    Returns
    -------
    dict
        Full pipeline state including all agent outputs and ``llm_summary``.
    """
    print("\n" + "=" * 60)
    print("  DM_projet — Multi-Agent Pipeline Starting")
    print("=" * 60)

    initial_state: dict = {
        # Inputs
        "image_path":          image_path,
        "crop":                crop,
        "temperature_celsius": temperature_celsius,
        "rainfall_mm":         rainfall_mm,
        "weather_condition":   weather_condition,
        "soil_type":           soil_type,
        "days_to_harvest":     days_to_harvest,
        "baseline_yield":      baseline_yield,
        # Agent outputs (None until each node runs)
        "env_context":            None,
        "disease_result":         None,
        "yield_context":          None,
        "treatment_prescription": None,
        "llm_summary":            None,
        # Pipeline bookkeeping
        "pipeline_status": "RUNNING",
        "errors":          [],
    }

    if _LANGGRAPH_AVAILABLE:
        print("[Orchestrator] Using LangGraph StateGraph pipeline.")
        app    = _build_langgraph_pipeline()
        result = app.invoke(initial_state)
    else:
        print("[Orchestrator] Using sequential fallback pipeline.")
        result = _run_sequential_pipeline(initial_state)

    return result


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry-point  (python -m agents.orchestrator.orchestrator)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Demo run — no real image needed; uses cached disease prediction
    result = run_pipeline(
        crop                = "Tomato",
        temperature_celsius = 22.0,
        rainfall_mm         = 16.0,
        weather_condition   = "Rainy",
        soil_type           = "Loam",
        days_to_harvest     = 45,
        baseline_yield      = 6.8,
        image_path          = None,   # will use cached latest_prediction.json
    )

    print("\nPipeline status :", result.get("pipeline_status"))
    print("Errors          :", result.get("errors") or "none")
