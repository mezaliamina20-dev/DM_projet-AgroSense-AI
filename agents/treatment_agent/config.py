"""
Treatment Recommendation Agent (Agent 4) Configuration
Precision Agriculture Multi-Agent System (DM_projet)
Loads and fuses the actual outputs directly from Agent 1, Agent 2, and Agent 3.
"""

from pathlib import Path

# Paths
AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AGENT_DIR.parent.parent

DATA_DIR = AGENT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = AGENT_DIR / "model"
MODEL_PATH = MODEL_DIR / "decision_tree_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
NOTEBOOK_PATH = MODEL_DIR / "decision_tree.ipynb"

OUTPUTS_DIR = AGENT_DIR / "outputs"
RECOMMENDATIONS_DIR = OUTPUTS_DIR / "recommendations"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Source output files from Agent 1 (Data Preprocessing Agent)
DATA_PREPROCESSING_OUTPUT = PROJECT_ROOT / "agents" / "data_preprocessing_agent" / "outputs"
CROP_YIELD_CSV = DATA_PREPROCESSING_OUTPUT / "cleaned_datasets" / "Crop_Yield" / "cleaned_crop_yield.csv"
PLANTVILLAGE_TEST_CSV = DATA_PREPROCESSING_OUTPUT / "cleaned_datasets" / "PlantVillage" / "test.csv"
PLANTVILLAGE_TRAIN_CSV = DATA_PREPROCESSING_OUTPUT / "cleaned_datasets" / "PlantVillage" / "train.csv"

# Source output files from Agent 2 (Disease Agent)
DISEASE_AGENT_DIR = PROJECT_ROOT / "agents" / "disease_agent"
LABEL_MAP_PATH = DISEASE_AGENT_DIR / "model" / "label_map.json"
DISEASE_PREDICTIONS_DIR = DISEASE_AGENT_DIR / "outputs" / "predictions"
DISEASE_PREDICTIONS_LOG = DISEASE_PREDICTIONS_DIR / "predictions_log.csv"
LATEST_PREDICTION_JSON = DISEASE_PREDICTIONS_DIR / "latest_prediction.json"

# Source output files from Agent 3 (Yield Agent)
YIELD_AGENT_DIR = PROJECT_ROOT / "agents" / "yield_agent"
YIELD_REPORT_PATH = YIELD_AGENT_DIR / "outputs" / "reports" / "yield_evaluation_report.json"

# Decision Tree Hyperparameters
DT_CONFIG = {
    "criterion": "gini",
    "max_depth": 5,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "random_state": 42
}

# Environmental Safety Thresholds for Spraying
SPRAY_CONSTRAINTS = {
    "max_safe_temperature": 35.0,     # °C - above this, high evaporation & risk of phytotoxicity
    "min_safe_temperature": 10.0,     # °C - below this, slow systemic uptake
    "max_safe_rainfall": 10.0,        # mm - above this, chemical wash-off
    "unfavorable_weather": ["Rainy", "Thunderstorm", "Heavy Rain"]
}

# Agronomic Knowledge Base for Treatments
TREATMENT_KNOWLEDGE_BASE = {
    "No_Treatment": {
        "active_substance": "None",
        "product_example": "None (Healthy plant)",
        "dosage": "0.0",
        "application_method": "Routine field scouting & optimal irrigation",
        "pre_harvest_interval_days": 0,
        "urgency": "Routine_Monitoring",
        "description": "Plant shows healthy foliage and vigorous development. Maintain standard cultural practices."
    },
    "Chemical_Fungicide": {
        "active_substance": "Mancozeb (75% WP) or Chlorothalonil",
        "product_example": "Dithane M-45 / Bravo 500",
        "dosage": "2.0 - 2.5 kg/ha (diluted in 500 L water/ha)",
        "application_method": "Foliar broadcast spray ensuring full canopy coverage",
        "pre_harvest_interval_days": 7,
        "urgency": "High",
        "description": "Broad-spectrum protective contact fungicide targeting early/late blights, rusts, and fungal leaf spots."
    },
    "Bio_Fungicide": {
        "active_substance": "Bacillus subtilis (QST 713 strain) / Trichoderma harzianum",
        "product_example": "Serenade ASO / RootShield",
        "dosage": "3.0 - 5.0 L/ha",
        "application_method": "Foliar spray or soil drench",
        "pre_harvest_interval_days": 0,
        "urgency": "Low",
        "description": "Biological antagonist and plant defense activator for mild to moderate fungal infections and organic farming."
    },
    "Bactericide": {
        "active_substance": "Copper Hydroxide (53.8%) + Streptomycin Sulfate (optional where allowed)",
        "product_example": "Kocide 3000 / Agrimycin",
        "dosage": "1.5 - 2.0 kg/ha",
        "application_method": "Foliar spray with low-pressure nozzle",
        "pre_harvest_interval_days": 3,
        "urgency": "Medium",
        "description": "Protective copper-based bactericide preventing bacterial multiplication and spread in tomato/pepper crops."
    },
    "Acaricide_Miticide": {
        "active_substance": "Abamectin (1.8% EC) / Spiromesifen",
        "product_example": "Vertimec / Oberon",
        "dosage": "0.5 - 0.75 L/ha",
        "application_method": "Under-leaf targeted mist spray",
        "pre_harvest_interval_days": 3,
        "urgency": "Medium",
        "description": "Selective miticide with translaminar activity controlling two-spotted spider mites and russet mites."
    },
    "Antiviral_Vector_Control": {
        "active_substance": "Imidacloprid (200 SL) or Acetamiprid + Rogueing",
        "product_example": "Confidor 200 SL / Actara",
        "dosage": "0.25 - 0.35 L/ha for vector suppression + Physical eradication of infected plants",
        "application_method": "Systemic foliar application & infected plant rogueing",
        "pre_harvest_interval_days": 14,
        "urgency": "Critical",
        "description": "Direct viral cure is not possible; eradicate symptomatic reservoir plants and control whitefly/aphid insect vectors."
    }
}
