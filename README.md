# 🌱 AgroSense AI — Precision Agriculture Multi-Agent System

> **Academic Data Mining Project** — Autonomous AI platform that combines Computer Vision, Deep Learning, and Large Language Models to deliver real-time disease diagnosis, harvest forecasting, and agronomic prescriptions for farmers.

---

## 🏗️ System Architecture

```
leaf image          ──► Agent 2: ResNet9 CNN      ──► disease + confidence
weather / soil      ──► Agent 3: LSTM             ──► predicted yield (t/ha)
farm features       ──► Agent 4: Decision Tree    ──► treatment prescription
                                    │
                        Agent 5: LangGraph Orchestrator
                                    │
                        Gemini 3.5 Flash LLM
                                    │
                        Executive Agronomic Advisory
```

The system follows a **5-node LangGraph state machine**:

```
Preprocess → Disease Detection → Yield Prediction → Treatment Rx → LLM Synthesis → Output
```

---

## 🤖 Agents

### Agent 1 — Data Preprocessing (`agents/data_preprocessing_agent/`)
Audits, cleans, and prepares both vision and tabular datasets before any model sees them.

| Pipeline | Input | Output |
|---|---|---|
| Vision | PlantVillage image dataset | Stratified train/val/test CSVs (8,143 test images) |
| Tabular | `crop_yield.csv` (999,769 rows) | Cleaned splits + fitted `tabular_preprocessor.joblib` |

**Notebooks:** `image_preprocessing.ipynb` · `tabular_preprocessing.ipynb`

---

### Agent 2 — Disease Detection (`agents/disease_agent/`)
Classifies **38 plant disease categories** from a leaf photograph using a custom ResNet9 CNN trained on PlantVillage.

| Property | Value |
|---|---|
| Architecture | ResNet9 (custom PyTorch) |
| Input | 256×256 RGB leaf image |
| Classes | 38 (14 crops × healthy + diseased variants) |
| Test Accuracy | **99.28%** |
| Training | Google Colab — 10 epochs, OneCycleLR, gradient clipping |
| Dataset | PlantVillage `color/` split (trained on color; grayscale + segmented auto-normalized at inference) |

**Artifacts:** `model/trained_model.pth` · `model/label_map.json`

> **Input Normalization:** The app auto-converts grayscale and segmented leaf images to RGB before inference, so all three PlantVillage dataset variants work without manual pre-conversion.

---

### Agent 3 — Yield Prediction (`agents/yield_agent/`)
Forecasts crop yield (t/ha) and computes yield-loss risk relative to regional baseline benchmarks.

| Property | Value |
|---|---|
| Architecture | CropYieldLSTM (2-layer, hidden_dim=128) |
| Training samples | 200,000 rows / 20 epochs / batch 2048 |
| Test R² | **0.91** |
| Test RMSE | **0.5085 t/ha** |
| Test MAE | 0.4058 t/ha |

**Artifacts:** `model/trained_model.pth` · `model/model_config.json`

---

### Agent 4 — Treatment Prescription (`agents/treatment_agent/`)
Recommends the correct agronomic treatment category and checks spray-safety rules based on current weather.

| Property | Value |
|---|---|
| Model | DecisionTreeClassifier (Scikit-learn, max_depth=5) |
| Features | Pathogen type, health status, disease severity, yield-loss %, temperature, rainfall, days to harvest |
| Output Classes | `No_Treatment`, `Chemical_Fungicide`, `Bio_Fungicide`, `Bactericide`, `Acaricide_Miticide`, `Antiviral_Vector_Control` |
| Test Accuracy | **100.0%** (5-fold CV: 100.0% ± 0.0%) |

**Artifacts:** `model/decision_tree_model.joblib`

---

### Agent 5 — LLM Orchestrator (`agents/orchestrator/`)
A **LangGraph state machine** wires all agents together and feeds their structured outputs into a single Gemini 3.5 Flash prompt. The LLM cross-checks outputs, catches inter-agent contradictions (e.g., late blight found + potato recommended), and delivers a punchy executive advisory.

**Features:**
- Model failover loop (`gemini-3.5-flash` → `gemini-3.5-flash-lite` → ...)
- Level 2 LLM Router: determines *which agents to call* from a free-text farmer question
- Pipeline reports auto-saved to `agents/orchestrator/outputs/reports/`

---

## 📂 Project Structure

```
DM_PROJET V2/
├── app.py                              # Streamlit frontend (AgriTech theme)
├── main.py                             # App launcher shortcut
├── requirements.txt
├── .env                                # GOOGLE_API_KEY (not committed)
│
├── agents/
│   ├── data_preprocessing_agent/
│   │   ├── agent.py
│   │   ├── image_preprocessing.ipynb
│   │   ├── tabular_preprocessing.ipynb
│   │   └── outputs/
│   │       ├── cleaned_datasets/PlantVillage/   # train/val/test.csv
│   │       ├── cleaned_datasets/Crop_Yield/
│   │       └── metadata/tabular_preprocessor.joblib
│   │
│   ├── disease_agent/
│   │   ├── agent.py
│   │   ├── config.py
│   │   └── model/
│   │       ├── disease_cnn.ipynb
│   │       ├── trained_model.pth         # ResNet9 weights (26 MB)
│   │       └── label_map.json            # 38-class index mapping
│   │
│   ├── yield_agent/
│   │   ├── agent.py
│   │   ├── config.py
│   │   └── model/
│   │       ├── yield_lstm.ipynb
│   │       ├── trained_model.pth
│   │       └── model_config.json
│   │
│   ├── treatment_agent/
│   │   ├── agent.py
│   │   ├── config.py
│   │   └── model/
│   │       ├── decision_tree.ipynb
│   │       └── decision_tree_model.joblib
│   │
│   └── orchestrator/
│       ├── orchestrator.py              # LangGraph state machine
│       ├── llm_client.py               # Gemini prompt builder + router
│       └── config.py                   # API key loader + model config
│
├── datasets/
│   ├── PlantVillage/
│   │   ├── color/                      # 38 class folders — used for training
│   │   ├── grayscale/                  # robustness benchmark variant
│   │   └── segmented/                  # background-removed variant
│   └── Crop_Yield/                     # Tabular yield dataset (999,769 rows)
│
└── shared/
    ├── schemas.py                       # Pydantic output schemas
    └── communication.py                 # Inter-agent message types
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Key
Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Launch the App
```bash
streamlit run app.py
# or
python main.py
```
Then open **http://localhost:8501** in your browser.

---

## 🖥️ App Interface

The Streamlit app has 3 tabs:

| Tab | Purpose |
|---|---|
| **🌾 Real-Time Multi-Agent Diagnosis** | Upload or select a leaf image → run the full 5-agent pipeline → view disease, yield, treatment, and LLM advisory |
| **📊 Model Performance & System Audit** | Benchmark metrics, training curves, and decision tree visualization |
| **💬 Ask Chief Agronomist (LLM Router)** | Free-text agronomic questions routed intelligently to the right agent(s) |

**Input modes:**
- **Upload Custom Leaf** — any JPG/PNG; color, grayscale, and segmented images all work
- **Select Preloaded Sample** — verified dataset images for instant demo

**Field settings** (sidebar): crop type, temperature, rainfall, weather condition, soil profile, days to harvest. The benchmark yield is computed automatically by the system from regional standards.

---

## 📊 Model Performance Summary

| Agent | Model | Key Metric |
|---|---|---|
| Disease Detection | ResNet9 CNN | **99.28% accuracy** — 38 classes, 8,143 test images |
| Yield Prediction | CropYieldLSTM | **R² = 0.91**, RMSE = 0.5085 t/ha |
| Treatment Rx | Decision Tree | **100% accuracy**, 5-fold CV 100% ± 0% |
| Orchestrator | Gemini 3.5 Flash | Cross-agent synthesis + contradiction detection |

---

## 🔬 Dataset Details

### PlantVillage (Vision)
- **38 classes** across 14 crop species
- **3 image variants:** color (training), grayscale (robustness), segmented (preprocessing pipeline demo)
- **Splits:** ~25k train / 8,143 val / 8,143 test (stratified by Agent 1)

### Crop Yield (Tabular)
- **999,769 rows** of environmental + crop records
- **Split:** 70% train / 15% val / 15% test
- Features: crop type, temperature, rainfall, soil type, region, historical yield

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Vision CNN | PyTorch — ResNet9 custom architecture |
| Yield LSTM | PyTorch — CropYieldLSTM |
| Treatment Model | Scikit-learn — DecisionTreeClassifier |
| Agent Orchestration | LangGraph (state machine) |
| LLM | Google Gemini 3.5 Flash |
| Frontend | Streamlit (AgriTech theme, Plus Jakarta Sans) |
| Data Processing | Pandas, NumPy, Joblib |
| Image Processing | Pillow, Torchvision |

---

## 👥 Authors

Data Mining Project — University Academic Submission



## 🖥️ Running the Interface

1. Install the dependencies: `pip install -r requirements.txt`
2. Create a `.env` file at the project root with `GOOGLE_API_KEY=your_key`
3. Make sure the model files are present (e.g. `agents/disease_agent/model/trained_model.pth`)
4. Launch the app: `streamlit run app.py`


## 👥 Team
| Member | Contribution |
|---|---|
| Mezali Amina | CNN disease agent, LangGraph orchestrator, shared protocol |
| Guennoun Hani | LSTM yield agent, Streamlit interface |
| Azazga Ahlam | Data preprocessing agent, Decision Tree treatment agent |
