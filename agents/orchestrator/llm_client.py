"""
LLM Client — Multi-Agent Agronomic Orchestrator
==============================================
Client wrapper around Google GenAI (Gemini) that synthesizes and cross-checks
the structured outputs from:
  1. Disease Agent (ResNet9 CNN)
  2. Yield Agent (LSTM)
  3. Treatment Agent (Decision Tree)
  4. Environmental / Preprocessing Context

Provides:
  - generate_summary(state): Cross-agent agronomic synthesis and action plan
  - route_query(user_query, has_image): Intelligent agent routing (Level 2)
"""

import json
import textwrap

from agents.orchestrator.config import (
    GOOGLE_API_KEY,
    LLM_MODEL,
    FALLBACK_MODELS,
    LLM_TEMPERATURE,
)

# ── Import google-genai SDK ──────────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types as genai_types
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False


def _build_prompt(state: dict) -> str:
    """
    Build a cross-checking agronomic prompt from the multi-agent state.
    Instructs the LLM to validate model consistency and synthesize clear actions.
    """
    disease   = state.get("disease_result") or {}
    yield_ctx = state.get("yield_context") or {}
    treatment = state.get("treatment_prescription") or {}
    env       = state.get("env_context") or {}

    rec     = treatment.get("recommendation", {})
    env_adv = treatment.get("environmental_advisory", {})

    prompt = textwrap.dedent(f"""
        You are an expert Chief Agronomist AI acting as the central orchestrator for 3 specialized agricultural AI agents:

        === 1. VISION AGENT (ResNet9 CNN Disease Detection) ===
        - Crop Diagnosed     : {disease.get('plant', state.get('crop', 'Unknown'))}
        - Condition / Disease: {disease.get('condition', 'Unknown')}
        - Health Status      : {disease.get('health_status', 'Unknown')}
        - Model Confidence   : {disease.get('confidence_pct', '?')} %

        === 2. YIELD AGENT (PyTorch LSTM Harvest Forecast) ===
        - Forecasted Yield   : {yield_ctx.get('predicted_yield_tons_per_ha', '?')} tons/ha
        - Historical Baseline: {yield_ctx.get('baseline_yield_tons_per_ha', state.get('baseline_yield', '?'))} tons/ha
        - Yield Loss Risk    : {yield_ctx.get('yield_loss_risk_pct', '?')} %
        - Model R² Score     : {yield_ctx.get('r2_score', '?')}

        === 3. TREATMENT AGENT (Decision Tree Prescription) ===
        - Treatment Category : {rec.get('treatment_category', treatment.get('treatment_class', 'Unknown'))}
        - Active Substance   : {rec.get('active_substance', 'None')}
        - Recommended Dosage : {rec.get('recommended_dosage', 'Standard')}
        - Spray Safety Status: {env_adv.get('status', 'SAFE_TO_SPRAY')} ({env_adv.get('advisory', 'Normal conditions')})

        === 4. CURRENT WEATHER & SOIL ENVIRONMENT ===
        - Ambient Temperature: {env.get('temperature_celsius', state.get('temperature_celsius', '?'))} °C
        - Rainfall Level     : {env.get('rainfall_mm', state.get('rainfall_mm', '?'))} mm
        - Weather Condition  : {env.get('weather_condition', state.get('weather_condition', '?'))}
        - Soil Classification: {env.get('soil_type', state.get('soil_type', '?'))}
        - Days to Harvest    : {env.get('days_to_harvest', state.get('days_to_harvest', '?'))} days

        YOUR INSTRUCTIONS:
        Write a concise, scannable, high-impact executive brief for the grower.
        Do NOT write long walls of academic text. Keep it punchy, practical, and fast to read.
        Use this exact clean structure:

        **Farm Status & Yield Impact**
        - Summarize in 1-2 direct sentences: crop condition, diagnosis, and projected harvest impact with bold numbers.

        **Cross-Agent Risk Analysis**
        - Weather & Spray Check: (1 sentence on whether spraying is safe right now based on rain/temperature).
        - Biological Risk: (1 sentence on pathogen spread to adjacent susceptible crops or alternate hosts).

        **Priority Action Plan**
        1. **Immediate Step:** (e.g. spray hold or chemical application with exact dosage).
        2. **Field Management:** (e.g. pruning, drainage, or canopy airflow).
        3. **Host Isolation:** (e.g. scouting adjacent plots or crop rotation).

        RULES:
        - Maximum 120-140 words total.
        - Bold key numbers, substances, and critical warnings.
        - No filler or robotic phrases. Direct, professional agronomic tone.
    """).strip()

    return prompt


def _fallback_summary(state: dict) -> str:
    """
    Returns a structured agronomic summary when the Gemini API is unreachable.
    """
    disease   = state.get("disease_result") or {}
    yield_ctx = state.get("yield_context") or {}
    treatment = state.get("treatment_prescription") or {}
    env       = state.get("env_context") or {}

    rec     = treatment.get("recommendation", {})
    env_adv = treatment.get("environmental_advisory", {})
    action  = rec.get("treatment_category", treatment.get("treatment_class", "No_Treatment"))
    spray   = env_adv.get("status", "SAFE_TO_SPRAY")
    substance = rec.get("active_substance", "N/A")
    dosage  = rec.get("recommended_dosage", "N/A")

    lines = [
        "═══════════════════════════════════════════════════════════════",
        "         DM_projet — Multi-Agent Agronomic Report",
        "═══════════════════════════════════════════════════════════════",
        f"Crop Field      : {state.get('crop', 'Unknown')} | Soil: {env.get('soil_type', state.get('soil_type', '?'))}",
        f"Weather         : {env.get('weather_condition', '?')}, {env.get('temperature_celsius', '?')}°C, Rain: {env.get('rainfall_mm', '?')}mm",
        "",
        "── 1. Vision CNN Diagnosis ─────────────────────────────────────",
        f"  Plant Condition: {disease.get('plant', '?')} — {disease.get('condition', '?')}",
        f"  Health Status  : {disease.get('health_status', '?')} (Confidence: {disease.get('confidence_pct', '?')}%)",
        "",
        "── 2. LSTM Yield Forecast ──────────────────────────────────────",
        f"  Predicted Yield: {yield_ctx.get('predicted_yield_tons_per_ha', '?')} t/ha",
        f"  Yield Loss Risk: {yield_ctx.get('yield_loss_risk_pct', '?')}% (Baseline: {yield_ctx.get('baseline_yield_tons_per_ha', '?')} t/ha)",
        "",
        "── 3. Decision Tree Treatment & Spray Advisory ─────────────────",
        f"  Prescription   : {action}",
        f"  Substance / Dose: {substance} @ {dosage}",
        f"  Spray Advisory : {spray} — {env_adv.get('advisory', 'Normal conditions')}",
        "═══════════════════════════════════════════════════════════════",
    ]
    return "\n".join(lines)


def get_llm_client():
    """
    Returns a configured Google GenAI client, or None if unavailable.
    """
    if not _GENAI_AVAILABLE:
        print("[LLM] google-genai package not installed.")
        return None
    if not GOOGLE_API_KEY:
        print("[LLM] GOOGLE_API_KEY not found in environment or .env.")
        return None
    try:
        client = genai.Client(api_key=GOOGLE_API_KEY)
        return client
    except Exception as exc:
        print(f"[LLM] Failed to initialise Gemini client: {exc}")
        return None


def generate_summary(state: dict) -> str:
    """
    Generate a natural-language agronomic summary from the pipeline state
    using Gemini with automatic model failover.
    """
    client = get_llm_client()
    if client is None:
        return _fallback_summary(state)

    prompt = _build_prompt(state)
    candidate_models = [LLM_MODEL] + [m for m in FALLBACK_MODELS if m != LLM_MODEL]

    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai_types.GenerateContentConfig(temperature=LLM_TEMPERATURE),
            )
            if response and response.text:
                return response.text.strip()
        except Exception as exc:
            print(f"[LLM] Attempt with {model_name} failed: {exc}")
            continue

    print("[LLM] All Gemini candidate models failed — using structured fallback.")
    return _fallback_summary(state)


def get_crop_defaults(plant_name: str) -> dict:
    """
    Ask Gemini to supply realistic agronomic defaults for any crop the CNN detects.
    This means CROP_DEFAULTS in app.py never needs manual updates — the LLM acts
    as a live agronomic knowledge base for any plant species.

    Returns a dict with keys: baseline_yield, temp, rain, soil, icon
    Falls back to safe generic values if the API is unavailable.
    """
    GENERIC_FALLBACK = {
        "baseline_yield": 10.0,
        "temp": 20.0,
        "rain": 15.0,
        "soil": "Loam",
        "icon": "🌿",
    }

    client = get_llm_client()
    if client is None:
        return GENERIC_FALLBACK

    prompt = textwrap.dedent(f"""
        You are a precision agriculture expert.
        For the crop: "{plant_name}"

        Return ONLY a valid JSON object with these exact keys and realistic global average values:
        {{
            "baseline_yield": <float, typical yield in tons per hectare>,
            "temp": <float, optimal growing temperature in Celsius>,
            "rain": <float, typical weekly rainfall need in mm>,
            "soil": <string, one of: "Loam", "Sandy", "Clay", "Silty", "Peaty">,
            "icon": <string, a single relevant emoji for this crop>
        }}

        Rules:
        - Use globally recognized agronomic averages.
        - baseline_yield must be a realistic commercial yield (not theoretical max).
        - Return ONLY the JSON object, no markdown, no explanation.
    """).strip()

    try:
        resp = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        data = json.loads(resp.text.strip())
        # Validate required keys are present
        required = {"baseline_yield", "temp", "rain", "soil", "icon"}
        if required.issubset(data.keys()):
            return data
        return GENERIC_FALLBACK
    except Exception as exc:
        print(f"[LLM] get_crop_defaults failed for '{plant_name}': {exc}")
        return GENERIC_FALLBACK


def route_query(user_query: str, has_image: bool = False) -> dict:
    """
    Level 2 Router: The LLM analyzes the farmer's question and decides
    which specialized agents to invoke.
    """
    client = get_llm_client()
    if client is None:
        # Static fallback router
        q = user_query.lower()
        tools = []
        if has_image or any(w in q for w in ["leaf", "disease", "spot", "blight", "yellow", "diagnose"]):
            tools.append("disease_agent")
        if any(w in q for w in ["yield", "harvest", "tons", "production", "weather", "rain"]):
            tools.append("yield_agent")
        if any(w in q for w in ["treat", "spray", "cure", "fungicide", "pesticide", "action"]):
            tools.append("treatment_agent")
        if not tools:
            tools = ["disease_agent", "yield_agent", "treatment_agent"]
        return {"tools_to_call": tools, "reason": "Rule-based fallback routing"}

    router_prompt = textwrap.dedent(f"""
        You are an AI router for an autonomous precision agriculture system.
        Available tools:
        - "disease_agent": Diagnoses plant diseases and leaf health from image inputs.
        - "yield_agent": Predicts harvest tonnage and yield loss based on weather and soil data.
        - "treatment_agent": Recommends chemical/organic treatments and spray safety advisories.

        IMPORTANT SYSTEM LIMITS:
        The Disease Agent only recognises 38 disease classes across 14 crops:
        Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Bell Pepper,
        Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.
        If the user asks about a crop outside this list, do NOT call disease_agent —
        instead set reason to "Crop not supported by Disease Agent (outside 38 trained classes)."

        Farmer Question: "{user_query}"
        Has Leaf Image: {has_image}

        Respond ONLY with a JSON object in this format:
        {{
            "tools_to_call": ["disease_agent", "yield_agent", "treatment_agent"],
            "execution_mode": "parallel" or "sequential",
            "reason": "one sentence explanation"
        }}
    """).strip()

    try:
        resp = client.models.generate_content(
            model=LLM_MODEL,
            contents=router_prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        return json.loads(resp.text.strip())
    except Exception as exc:
        print(f"[Router] LLM routing failed ({exc}) — using fallback rules.")
        return {"tools_to_call": ["disease_agent", "yield_agent", "treatment_agent"], "reason": "Fallback full pipeline"}
