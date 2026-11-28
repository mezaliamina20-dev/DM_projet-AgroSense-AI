"""
Orchestrator Configuration
==========================
Central config for the LangGraph-based orchestrator.
Paths, LLM settings, and output directories.
"""

import os
from pathlib import Path

# ── Project paths ─────────────────────────────────────────────────────────────
AGENT_DIR    = Path(__file__).resolve().parent          # agents/orchestrator/
PROJECT_ROOT = AGENT_DIR.parent.parent                  # project root

# ── Sibling agent directories (read-only — do NOT modify those agents) ────────
DISEASE_AGENT_DIR    = PROJECT_ROOT / "agents" / "disease_agent"
YIELD_AGENT_DIR      = PROJECT_ROOT / "agents" / "yield_agent"
TREATMENT_AGENT_DIR  = PROJECT_ROOT / "agents" / "treatment_agent"
PREPROCESSING_DIR    = PROJECT_ROOT / "agents" / "data_preprocessing_agent"

# ── Shared outputs that agents have already produced ─────────────────────────
CLEANED_DATASETS_DIR = PROJECT_ROOT / "outputs" / "cleaned_datasets"
PREDICTIONS_DIR      = PROJECT_ROOT / "outputs" / "predictions"
REPORTS_DIR_GLOBAL   = PROJECT_ROOT / "outputs" / "reports"

# ── Orchestrator own outputs ──────────────────────────────────────────────────
OUTPUTS_DIR  = AGENT_DIR / "outputs"
REPORTS_DIR  = OUTPUTS_DIR / "reports"
LOGS_DIR     = OUTPUTS_DIR / "logs"

# Create output dirs at import time (safe to call multiple times)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ── Auto-load GOOGLE_API_KEY from .env if present ─────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if not GOOGLE_API_KEY and (PROJECT_ROOT / ".env").exists():
    try:
        with open(PROJECT_ROOT / ".env", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GOOGLE_API_KEY="):
                    GOOGLE_API_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
                    break
    except Exception:
        pass

# ── LLM configuration ─────────────────────────────────────────────────────────
LLM_MODEL       = "gemini-3.5-flash"   # Primary high-speed Gemini model
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
LLM_TEMPERATURE = 0.2                  # Deterministic with slight natural fluidity

# ── Treatment classes (must match Agent 4 label encoder) ─────────────────────
TREATMENT_CLASSES = [
    "No_Treatment",
    "Chemical_Fungicide",
    "Bio_Fungicide",
    "Bactericide",
    "Acaricide_Miticide",
    "Antiviral_Vector_Control",
]

# ── Pipeline node names (used as LangGraph node IDs) ─────────────────────────
NODE_PREPROCESS       = "preprocess"
NODE_DISEASE          = "disease_detection"
NODE_YIELD            = "yield_prediction"
NODE_TREATMENT        = "treatment"
NODE_LLM_SUMMARY      = "llm_summary"
NODE_OUTPUT           = "output"
