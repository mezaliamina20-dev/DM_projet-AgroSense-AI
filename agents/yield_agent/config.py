"""
Crop Yield Prediction Agent Configuration
Precision Agriculture Multi-Agent System
Matches Preprocessing Agent (Agent 1) outputs in Crop_Yield directory
"""

import os
from pathlib import Path

# Resolve Project Root dynamically
def find_project_root():
    curr = Path(__file__).resolve().parent
    for _ in range(5):
        if (curr / "datasets").exists() or (curr / "agents").exists():
            return curr
        if curr.parent == curr:
            break
        curr = curr.parent
    return Path.cwd().resolve()

PROJECT_ROOT = find_project_root()

# Agent Paths
AGENT_DIR = PROJECT_ROOT / "agents" / "yield_agent"
DATA_DIR = AGENT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = AGENT_DIR / "model"
OUTPUTS_DIR = AGENT_DIR / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Agent 1 (Data Preprocessing Agent) Outputs & Local Processed Split Paths
AGENT1_OUTPUT_DIR = PROJECT_ROOT / "agents" / "data_preprocessing_agent" / "outputs"
AGENT1_CROP_DIR = AGENT1_OUTPUT_DIR / "cleaned_datasets" / "Crop_Yield"
if not AGENT1_CROP_DIR.exists():
    AGENT1_CROP_DIR = AGENT1_OUTPUT_DIR / "cleaned_datasets"

def resolve_split_path(filename):
    for candidate_dir in [
        PROCESSED_DATA_DIR,
        AGENT1_CROP_DIR,
        AGENT1_OUTPUT_DIR / "cleaned_datasets",
        PROJECT_ROOT / "datasets" / "Crop_Yield"
    ]:
        p = candidate_dir / filename
        if p.exists():
            return p
    return AGENT1_CROP_DIR / filename

TRAIN_CSV = resolve_split_path("train_crop_yield.csv")
VAL_CSV = resolve_split_path("validation_crop_yield.csv")
TEST_CSV = resolve_split_path("test_crop_yield.csv")
CLEANED_CSV = resolve_split_path("cleaned_crop_yield.csv")

def resolve_preprocessor_path():
    for candidate in [
        AGENT1_OUTPUT_DIR / "metadata" / "tabular_preprocessor.joblib",
        MODEL_DIR / "tabular_preprocessor.joblib",
        PROCESSED_DATA_DIR / "tabular_preprocessor.joblib"
    ]:
        if candidate.exists():
            return candidate
    return AGENT1_OUTPUT_DIR / "metadata" / "tabular_preprocessor.joblib"

PREPROCESSOR_PATH = resolve_preprocessor_path()

# Ensure output directories exist
for d in [PROCESSED_DATA_DIR, MODEL_DIR, REPORTS_DIR, PREDICTIONS_DIR, VISUALIZATIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters
SEQ_LEN = 1
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 2048
EPOCHS = 20
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# Model Artifact Paths
MODEL_WEIGHTS_PATH = MODEL_DIR / "trained_model.pth"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"
REPORT_PATH = REPORTS_DIR / "yield_evaluation_report.json"

