"""
Treatment Recommendation Agent (Agent 4)
Precision Agriculture Multi-Agent System (DM_projet)

Inference & Serving Agent:
Directly consumes outputs from:
- Agent 1: Data Preprocessing Agent (Environmental context)
- Agent 2: Disease Detection Agent (Leaf disease diagnosis & pathogen classification)
- Agent 3: Crop Yield Agent (Yield potential & loss risk)

Uses the trained Decision Tree model to generate targeted, transparent,
and environmentally safe agricultural treatment recommendations.
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union

import numpy as np
import pandas as pd
import joblib

from .config import (
    MODEL_PATH,
    OUTPUTS_DIR,
    RECOMMENDATIONS_DIR,
    REPORTS_DIR,
    TREATMENT_KNOWLEDGE_BASE,
    SPRAY_CONSTRAINTS
)


class TreatmentAgent:
    """
    Agent 4: Precision Agricultural Treatment Recommendation Agent.
    Implements interpretable decision logic based on the trained Decision Tree model.
    """
    def __init__(self, model_path: Union[str, Path] = MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None
        self.feature_names = []
        self.label_encoders = {}
        self.target_classes = []
        self.knowledge_base = TREATMENT_KNOWLEDGE_BASE
        self.spray_constraints = SPRAY_CONSTRAINTS

        self._load_model()

    def _load_model(self):
        """Loads serialized Decision Tree model and preprocessing encoders."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"[TreatmentAgent] Trained model file not found at: {self.model_path}\n"
                f"Please run the decision_tree.ipynb notebook first to train and export the model."
            )

        package = joblib.load(self.model_path)
        self.model = package.get("model")
        self.feature_names = package.get("feature_names", [])
        self.label_encoders = package.get("label_encoders", {})
        self.target_classes = package.get("target_classes", [])
        print(f"[TreatmentAgent] Successfully loaded Decision Tree model from: {self.model_path.name}")
        print(f"  Target Classes: {self.target_classes}")

    def _classify_pathogen(self, condition: str, class_name: str = "") -> str:
        """Determines pathogen category from disease name if not explicitly provided."""
        text = f"{condition} {class_name}".lower()
        if "healthy" in text:
            return "Healthy"
        elif "bacterial" in text:
            return "Bacterial"
        elif "spider_mite" in text or "mite" in text:
            return "Pest_Mite"
        elif "virus" in text or "curl" in text:
            return "Viral"
        else:
            return "Fungal"

    def _evaluate_spray_safety(self, temperature: float, rainfall: float, weather: str) -> Dict[str, Any]:
        """
        Evaluates whether environmental conditions allow safe foliar spraying.
        Guards against chemical wash-off and leaf phytotoxicity.
        """
        reasons = []
        can_spray = True

        # 1. Rain wash-off check
        if weather in self.spray_constraints["unfavorable_weather"] or rainfall > self.spray_constraints["max_safe_rainfall"]:
            can_spray = False
            reasons.append(
                f"Rain wash-off risk: Rainfall is {rainfall} mm (max safe: {self.spray_constraints['max_safe_rainfall']} mm) "
                f"or weather is '{weather}'. Foliar chemical will wash off before absorption."
            )

        # 2. Extreme heat / phytotoxicity check
        if temperature >= self.spray_constraints["max_safe_temperature"]:
            can_spray = False
            reasons.append(
                f"Heat scorch / phytotoxicity risk: Temperature is {temperature}°C (max safe: {self.spray_constraints['max_safe_temperature']}°C). "
                f"Chemical application in high heat causes droplet evaporation and severe leaf burn."
            )
        elif temperature < self.spray_constraints["min_safe_temperature"]:
            reasons.append(
                f"Sub-optimal uptake: Temperature is {temperature}°C. Systemic absorption will be slowed."
            )

        if can_spray:
            advisory = "Environmental conditions are optimal for foliar/field application."
            status = "Optimal"
        else:
            advisory = "APPLICATION POSTPONED: " + " | ".join(reasons)
            status = "Postponed_Weather_Advisory"

        return {
            "can_spray_now": can_spray,
            "status": status,
            "advisory": advisory,
            "temperature_celsius": temperature,
            "rainfall_mm": rainfall,
            "weather_condition": weather
        }

    def recommend(
        self,
        disease_result: Dict[str, Any],
        environmental_context: Dict[str, Any],
        yield_context: Optional[Dict[str, Any]] = None,
        save: bool = True
    ) -> Dict[str, Any]:
        """
        Generates targeted treatment recommendations fusing outputs from:
        - Agent 2 (disease_result)
        - Agent 1 (environmental_context)
        - Agent 3 (yield_context)

        Returns a detailed prescription dictionary.
        """
        if yield_context is None:
            yield_context = {}

        # 1. Parse Disease Agent (Agent 2) Output
        plant = disease_result.get("plant", environmental_context.get("crop", "Crop"))
        condition = disease_result.get("condition", "Unknown")
        class_name = disease_result.get("class_name", "")
        health_status = disease_result.get("health_status", "Healthy" if disease_result.get("is_healthy", False) else "Diseased")
        
        pathogen_type = disease_result.get("pathogen_type") or self._classify_pathogen(condition, class_name)
        disease_severity = disease_result.get("disease_severity")
        if not disease_severity:
            disease_severity = "None" if health_status == "Healthy" else "Moderate"

        # 2. Parse Yield Agent (Agent 3) Output
        baseline_yield = float(yield_context.get("predicted_yield_tons_per_ha", yield_context.get("baseline_yield", 6.0)))
        yield_loss_risk_pct = float(yield_context.get("yield_loss_risk_pct", 0.0 if health_status == "Healthy" else 25.0))

        # 3. Parse Environmental Agent (Agent 1) Output
        temp = float(environmental_context.get("temperature_celsius", 24.0))
        rain = float(environmental_context.get("rainfall_mm", 0.0))
        weather = str(environmental_context.get("weather_condition", "Sunny"))
        days_to_harvest = int(environmental_context.get("days_to_harvest", 60))

        # 4. Encode Inputs for Decision Tree
        try:
            pathogen_enc = self.label_encoders["Pathogen_Type"].transform([pathogen_type])[0]
        except Exception:
            pathogen_enc = self.label_encoders["Pathogen_Type"].transform(["Healthy"])[0]

        try:
            health_enc = self.label_encoders["Health_Status"].transform([health_status])[0]
        except Exception:
            health_enc = self.label_encoders["Health_Status"].transform(["Healthy"])[0]

        try:
            severity_enc = self.label_encoders["Disease_Severity"].transform([disease_severity])[0]
        except Exception:
            severity_enc = self.label_encoders["Disease_Severity"].transform(["None"])[0]

        feature_vector = pd.DataFrame([{
            "Pathogen_Type": pathogen_enc,
            "Health_Status": health_enc,
            "Disease_Severity": severity_enc,
            "Yield_Loss_Risk_Pct": yield_loss_risk_pct,
            "Baseline_Yield_tons_per_ha": baseline_yield,
            "Temperature_Celsius": temp,
            "Rainfall_mm": rain,
            "Days_to_Harvest": days_to_harvest
        }])[self.feature_names]

        # 5. Predict Treatment Category via Decision Tree
        pred_idx = self.model.predict(feature_vector)[0]
        category = self.label_encoders["Treatment_Category"].inverse_transform([pred_idx])[0]

        # Get probabilities if available
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(feature_vector)[0]
            confidence_pct = round(float(np.max(probs)) * 100, 2)
        else:
            confidence_pct = 100.0

        # 6. Retrieve Agronomic Prescription Details
        prescription_info = self.knowledge_base.get(category, self.knowledge_base["No_Treatment"])
        urgency = prescription_info.get("urgency", "Routine_Monitoring")
        if health_status == "Diseased" and yield_loss_risk_pct > 40.0 and urgency != "Critical":
            urgency = "High"

        # 7. Evaluate Environmental Spray Safety
        spray_safety = self._evaluate_spray_safety(temp, rain, weather)

        # 8. Assemble Prescription Package
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        prescription = {
            "status": "success",
            "timestamp": timestamp,
            "crop": plant,
            "diagnosis": {
                "condition": condition,
                "class_name": class_name,
                "health_status": health_status,
                "pathogen_type": pathogen_type,
                "disease_severity": disease_severity,
                "diagnosis_confidence_pct": disease_result.get("confidence_pct", 95.0)
            },
            "yield_impact": {
                "baseline_yield_tons_per_ha": baseline_yield,
                "estimated_yield_loss_pct": yield_loss_risk_pct,
                "economic_urgency": urgency
            },
            "recommendation": {
                "treatment_category": category,
                "decision_tree_confidence_pct": confidence_pct,
                "active_substance": prescription_info.get("active_substance"),
                "product_example": prescription_info.get("product_example"),
                "recommended_dosage": prescription_info.get("dosage"),
                "application_method": prescription_info.get("application_method"),
                "pre_harvest_interval_days": prescription_info.get("pre_harvest_interval_days"),
                "agronomic_instructions": prescription_info.get("description")
            },
            "environmental_advisory": spray_safety
        }

        if save:
            self._save_recommendation(prescription)

        return prescription

    def _save_recommendation(self, prescription: Dict[str, Any]):
        """Persists recommendation to outputs/recommendations/ folder."""
        RECOMMENDATIONS_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Save latest JSON
        latest_file = RECOMMENDATIONS_DIR / "latest_recommendation.json"
        with open(latest_file, "w", encoding="utf-8") as f:
            json.dump(prescription, f, indent=2)

        # 2. Append to log CSV
        log_file = RECOMMENDATIONS_DIR / "recommendations_log.csv"
        flat_record = {
            "timestamp": prescription["timestamp"],
            "crop": prescription["crop"],
            "diagnosis": prescription["diagnosis"]["condition"],
            "health_status": prescription["diagnosis"]["health_status"],
            "pathogen_type": prescription["diagnosis"]["pathogen_type"],
            "treatment_category": prescription["recommendation"]["treatment_category"],
            "active_substance": prescription["recommendation"]["active_substance"],
            "dosage": prescription["recommendation"]["recommended_dosage"],
            "urgency": prescription["yield_impact"]["economic_urgency"],
            "can_spray_now": prescription["environmental_advisory"]["can_spray_now"]
        }
        log_df = pd.DataFrame([flat_record])
        if log_file.exists():
            log_df.to_csv(log_file, mode="a", header=False, index=False)
        else:
            log_df.to_csv(log_file, mode="w", header=True, index=False)


if __name__ == "__main__":
    print("Testing TreatmentAgent inference...")
    agent = TreatmentAgent()

    # Simulate multi-agent inputs
    mock_disease = {
        "plant": "Tomato",
        "condition": "Late Blight",
        "health_status": "Diseased",
        "pathogen_type": "Fungal",
        "disease_severity": "Severe",
        "confidence_pct": 98.4
    }
    mock_env = {
        "crop": "Tomato",
        "temperature_celsius": 22.0,
        "rainfall_mm": 16.0,
        "weather_condition": "Rainy",
        "days_to_harvest": 45
    }
    mock_yield = {
        "baseline_yield": 6.8,
        "yield_loss_risk_pct": 45.0
    }

    result = agent.recommend(mock_disease, mock_env, mock_yield)
    print("\nGenerated Prescription:")
    print(json.dumps(result, indent=2))

