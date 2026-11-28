"""
Disease Detection Agent Configuration
Precision Agriculture Multi-Agent System
Matches Preprocessing Agent (Agent 1) outputs for PlantVillage
"""

import os
from pathlib import Path

# Resolve Project Root dynamically
def find_project_root():
    curr = Path(__file__).resolve().parent
    for _ in range(5):
        if (curr / "datasets").exists() and (curr / "agents").exists():
            return curr
        if curr.parent == curr:
            break
        curr = curr.parent
    return Path.cwd().resolve()

PROJECT_ROOT = find_project_root()

# Agent Directories
AGENT_DIR = PROJECT_ROOT / "agents" / "disease_agent"
DATA_DIR = AGENT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = AGENT_DIR / "model"
OUTPUTS_DIR = AGENT_DIR / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Agent 1 (Data Preprocessing Agent) Vision Outputs
AGENT1_SPLITS_DIR = (
    PROJECT_ROOT
    / "agents"
    / "data_preprocessing_agent"
    / "outputs"
    / "cleaned_datasets"
    / "PlantVillage"
)

# Ensure output directories exist
for d in [PROCESSED_DATA_DIR, MODEL_DIR, REPORTS_DIR, PREDICTIONS_DIR, VISUALIZATIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Training Hyperparameters
IMG_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 for Windows compatibility
EPOCHS = 10
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 0.1
RANDOM_SEED = 42

# Model Artifact Paths
MODEL_WEIGHTS_PATH = MODEL_DIR / "trained_model.pth"
MODEL_COMPLETE_PATH = MODEL_DIR / "trained_model_complete.pth"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"
REPORT_PATH = REPORTS_DIR / "disease_evaluation_report.json"

