"""
DM_projet — Autonomous Precision Agriculture System
===================================================
State-of-the-art Multi-Agent AI Platform featuring:
  • Agent 1: Data Preprocessing & Validation Pipeline
  • Agent 2: ResNet9 Vision CNN for 38-class Disease Detection
  • Agent 3: PyTorch LSTM for Harvest Yield & Economic Loss Forecasting
  • Agent 4: Decision Tree for Targeted Agronomic Prescriptions & Spray Safety
  • Chief Orchestrator: Gemini 3.5 Flash for Cross-Model Reasoning & Farmer Synthesis
"""

import os
import sys
import json
import tempfile
from pathlib import Path
from PIL import Image
import streamlit as st

# ── Ensure Project Root in sys.path ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.orchestrator.orchestrator import run_pipeline
from agents.orchestrator.llm_client import route_query, get_llm_client, get_crop_defaults
from agents.disease_agent.agent import DiseaseAgent


# ── Image Normalization: Accept Color, Grayscale, Segmented, RGBA ─────────────
def normalize_input_image(img: Image.Image) -> Image.Image:
    """
    Normalize any leaf image to clean 3-channel RGB so the ResNet9 CNN
    always receives a consistent input regardless of the source format:

      • color  (RGB / JPEG)   → pass through as-is
      • grayscale (mode 'L')  → duplicate the single channel → 3-channel RGB
      • segmented (RGBA/PNG)  → composite alpha channel onto black background
      • palette / other modes → convert to RGB via PIL's built-in converter

    This lets the app accept images from all three PlantVillage variants
    (color/, grayscale/, segmented/) without any manual pre-conversion.
    """
    if img.mode == "L":
        # Grayscale → replicate luminance across all 3 channels
        img = img.convert("RGB")
    elif img.mode == "RGBA":
        # Segmented images have transparent background → composite onto black
        background = Image.new("RGB", img.size, (0, 0, 0))
        background.paste(img, mask=img.split()[3])  # use alpha as mask
        img = background
    elif img.mode != "RGB":
        # Palette, CMYK, LAB, etc. → standard PIL conversion
        img = img.convert("RGB")
    return img

# ── Regional Baseline Benchmarks (t/ha) & Agronomic Presets ───────────────────
# Covers all 14 plant species present in the PlantVillage dataset.
# Keys must match the plant name extracted from CNN label_map (before '___').
CROP_DEFAULTS = {
    # ── Fruits & Orchards ──────────────────────────────────────────────────────
    "Apple":               {"baseline_yield": 18.0, "temp": 17.0, "rain": 15.0, "soil": "Loam",  "icon": "🍏"},
    "Cherry_(including_sour)": {"baseline_yield": 8.0,  "temp": 16.0, "rain": 12.0, "soil": "Loam",  "icon": "🍒"},
    "Peach":               {"baseline_yield": 12.0, "temp": 20.0, "rain": 14.0, "soil": "Sandy", "icon": "🍑"},
    "Grape":               {"baseline_yield": 10.0, "temp": 20.0, "rain": 12.0, "soil": "Sandy", "icon": "🍇"},
    "Orange":              {"baseline_yield": 20.0, "temp": 24.0, "rain": 18.0, "soil": "Loam",  "icon": "🍊"},
    "Blueberry":           {"baseline_yield": 5.0,  "temp": 18.0, "rain": 20.0, "soil": "Sandy", "icon": "🫐"},
    "Raspberry":           {"baseline_yield": 4.5,  "temp": 17.0, "rain": 18.0, "soil": "Loam",  "icon": "🍓"},
    "Strawberry":          {"baseline_yield": 7.0,  "temp": 18.0, "rain": 15.0, "soil": "Sandy", "icon": "🍓"},
    # ── Vegetables & Field Crops ───────────────────────────────────────────────
    "Tomato":              {"baseline_yield": 25.0, "temp": 22.0, "rain": 16.0, "soil": "Loam",  "icon": "🍅"},
    "Pepper,_bell":        {"baseline_yield": 5.5,  "temp": 23.0, "rain": 14.0, "soil": "Loam",  "icon": "🫑"},
    "Potato":              {"baseline_yield": 22.0, "temp": 18.0, "rain": 20.0, "soil": "Sandy", "icon": "🥔"},
    "Squash":              {"baseline_yield": 15.0, "temp": 22.0, "rain": 18.0, "soil": "Loam",  "icon": "🎃"},
    # ── Grains & Legumes ──────────────────────────────────────────────────────
    "Corn_(maize)":        {"baseline_yield": 8.5,  "temp": 24.0, "rain": 25.0, "soil": "Loam",  "icon": "🌽"},
    "Soybean":             {"baseline_yield": 2.8,  "temp": 22.0, "rain": 30.0, "soil": "Loam",  "icon": "🌱"},
}


# ── LLM-Powered Dynamic Crop Defaults ────────────────────────────────────────
# Cache so we only call the LLM once per session per unknown crop.
_llm_defaults_cache: dict = {}

def resolve_crop_defaults(crop_name: str) -> dict:
    """
    Returns agronomic defaults for any crop:
      1. Fast path  → hardcoded CROP_DEFAULTS (known PlantVillage species)
      2. LLM path   → ask Gemini for realistic values (any new/unknown crop)
      3. Fallback   → safe generic defaults if API is down

    This means the app works correctly for every plant the CNN can detect,
    without ever needing manual updates to CROP_DEFAULTS.
    """
    # 1. Check hardcoded table first (instant, no API call)
    if crop_name in CROP_DEFAULTS:
        return CROP_DEFAULTS[crop_name]

    # 2. Check in-session LLM cache
    if crop_name in _llm_defaults_cache:
        return _llm_defaults_cache[crop_name]

    # 3. Ask Gemini — it knows agronomy for any crop
    with st.spinner(f"🌿 Looking up agronomic profile for **{crop_name}**..."):
        result = get_crop_defaults(crop_name)
    _llm_defaults_cache[crop_name] = result
    return result

SAMPLE_LEAF_IMAGES = {
    "🍏 Apple — Apple Scab": r"datasets\PlantVillage\color\Apple___Apple_scab\00075aa8-d81a-4184-8541-b692b78d398a___FREC_Scab 3335.JPG",
    "🍅 Tomato — Late Blight": r"datasets\PlantVillage\color\Tomato___Late_blight\0003faa8-4b27-4c65-bf42-6d9e352ca1a5___RS_Late.B 4946.JPG",
    "🌽 Corn — Common Rust": r"datasets\PlantVillage\color\Corn_(maize)___Common_rust_\RS_Rust 1563.JPG",
    "🍏 Apple — Healthy Leaf": r"datasets\PlantVillage\color\Apple___healthy\0055dd26-23a7-4415-ac61-e0b44ebfaf80___RS_HL 5672.JPG",
}

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroSense AI — Precision Agriculture Multi-Agent Platform",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS: Theme & Aesthetics ───────────────────────────────────────────
st.markdown("""
<style>
    /* Global Font & Header Aesthetics */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Main Banner */
    .hero-banner {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 50%, #047857 100%);
        padding: 24px 32px;
        border-radius: 16px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.25);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-subtitle {
        font-size: 1.0rem;
        color: #a7f3d0;
        font-weight: 500;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    /* Pipeline breadcrumb pills */
    .pipeline-tracker {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 14px;
    }
    .step-pill {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(8px);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #ecfdf5;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Card Containers */
    .agent-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 4px 15px -2px rgba(0, 0, 0, 0.04);
        margin-bottom: 16px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .agent-card:hover {
        box-shadow: 0 8px 25px -4px rgba(0, 0, 0, 0.08);
    }
    
    .agent-header {
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        color: #0f172a;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 2px solid #f1f5f9;
    }

    /* Status Badges */
    .badge-healthy {
        background: #dcfce7;
        color: #15803d;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        display: inline-block;
        border: 1px solid #bbf7d0;
    }
    .badge-diseased {
        background: #fee2e2;
        color: #b91c1c;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        display: inline-block;
        border: 1px solid #fecaca;
    }
    .badge-pill {
        background: #e0f2fe;
        color: #0369a1;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.78rem;
    }

    /* Spray Advisory Alert Boxes */
    .spray-safe {
        background: #f0fdf4;
        border: 1px solid #86efac;
        border-radius: 10px;
        padding: 12px 16px;
        color: #166534;
        font-weight: 600;
        margin-top: 8px;
    }
    .spray-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 10px;
        padding: 12px 16px;
        color: #92400e;
        font-weight: 600;
        margin-top: 8px;
    }
    .spray-danger {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        border-radius: 10px;
        padding: 12px 16px;
        color: #991b1b;
        font-weight: 600;
        margin-top: 8px;
    }

    /* LLM Summary Card */
    .llm-report-box {
        background: #ffffff;
        border: 1.5px solid #10b981;
        border-radius: 14px;
        padding: 24px 28px;
        margin-top: 18px;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.08);
        font-size: 1.12rem;
        line-height: 1.75;
        color: #1e293b;
    }
    .llm-report-box p, .llm-report-box li {
        font-size: 1.12rem;
        line-height: 1.75;
    }
    .llm-report-box strong {
        color: #064e3b;
        font-weight: 700;
    }
    .llm-report-box ul, .llm-report-box ol {
        padding-left: 22px;
        margin-bottom: 14px;
    }
    .advisory-header {
        font-size: 1.3rem;
        font-weight: 800;
        color: #064e3b;
        letter-spacing: -0.3px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🌱 AgroSense — Precision Agriculture AI</div>
    <div class="hero-subtitle">Autonomous Multi-Agent System with Real-Time Vision, Yield Forecasting & Agronomic Reasoning</div>
    <div class="pipeline-tracker">
        <span class="step-pill">1. Preprocess & Validate</span>
        <span class="step-pill">➔ 2. Vision ResNet9 (99.28%)</span>
        <span class="step-pill">➔ 3. LSTM Harvest Predictor</span>
        <span class="step-pill">➔ 4. Decision Tree Rx (100%)</span>
        <span class="step-pill">➔ 5. Gemini 3.5 Orchestrator</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Session State Management ──────────────────────────────────────────────────
if "selected_crop" not in st.session_state:
    st.session_state["selected_crop"] = "Tomato"
if "current_img_path" not in st.session_state:
    st.session_state["current_img_path"] = None
if "vision_preview" not in st.session_state:
    st.session_state["vision_preview"] = None

# ── Sidebar: Data & Environmental Controls ────────────────────────────────────
with st.sidebar:
    st.markdown("### 📷 Leaf Diagnostic Input")
    
    input_mode = st.radio("Choose Input Method:", ["Upload Custom Leaf", "Select Preloaded Sample"], horizontal=True)
    
    if input_mode == "Upload Custom Leaf":
        uploaded_file = st.file_uploader(
            "Upload leaf photo (JPG, PNG, or grayscale/segmented variant)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file:
            # Normalize to RGB (handles color, grayscale, segmented/RGBA inputs)
            raw_img = Image.open(uploaded_file)
            norm_img = normalize_input_image(raw_img)

            suffix = ".png"  # always save as PNG after normalization
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                norm_img.save(tmp_file, format="PNG")
                st.session_state["current_img_path"] = tmp_file.name

            # Show what format was detected
            original_mode = raw_img.mode
            if original_mode == "L":
                st.sidebar.caption("🔄 Grayscale image detected — auto-converted to RGB for CNN.")
            elif original_mode == "RGBA":
                st.sidebar.caption("🔄 Segmented/transparent image detected — alpha composited on black background.")

            # Auto-detect plant species with quick ResNet9 inference
            if st.session_state.get("last_uploaded") != uploaded_file.name:
                st.session_state["last_uploaded"] = uploaded_file.name
                try:
                    agent = DiseaseAgent()
                    pred = agent.predict(st.session_state["current_img_path"], save=False)
                    st.session_state["vision_preview"] = pred
                    plant_name = pred.get("plant", "Tomato")
                    # Match CNN plant name (may contain underscores) to CROP_DEFAULTS key
                    for k in CROP_DEFAULTS.keys():
                        if k.lower().replace("_", " ") in plant_name.lower().replace("_", " "):
                            st.session_state["selected_crop"] = k
                            break
                except Exception:
                    pass
    else:
        sample_choice = st.selectbox("Choose a sample verified image:", list(SAMPLE_LEAF_IMAGES.keys()))
        sample_rel_path = SAMPLE_LEAF_IMAGES[sample_choice]
        full_sample_path = PROJECT_ROOT / sample_rel_path
        if full_sample_path.exists():
            # Normalize preloaded sample as well (consistent pipeline)
            norm_img = normalize_input_image(Image.open(full_sample_path))
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
                norm_img.save(tmp_file, format="PNG")
                st.session_state["current_img_path"] = tmp_file.name
            # Pre-select matching crop
            if "Tomato" in sample_choice: st.session_state["selected_crop"] = "Tomato"
            elif "Apple" in sample_choice: st.session_state["selected_crop"] = "Apple"
            elif "Corn" in sample_choice: st.session_state["selected_crop"] = "Corn_(maize)"

    # Display preview thumbnail — always show the normalized RGB version
    if st.session_state["current_img_path"] and Path(st.session_state["current_img_path"]).exists():
        img = Image.open(st.session_state["current_img_path"])  # already normalized RGB
        st.image(img, caption="Diagnostic Image Active (RGB-normalized)", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🌾 Field & Environment Settings")
    
    # Build crop list: hardcoded crops + any CNN-detected unknown crop this session
    _known_crops = list(CROP_DEFAULTS.keys())
    _detected = st.session_state.get("selected_crop", "Tomato")
    crop_names = _known_crops if _detected in _known_crops else [_detected] + _known_crops
    active_idx = crop_names.index(_detected) if _detected in crop_names else 0
    crop = st.selectbox("Target Crop Cultivar", crop_names, index=active_idx)
    st.session_state["selected_crop"] = crop
    
    defaults = resolve_crop_defaults(crop)

    c1, c2 = st.columns(2)
    with c1:
        temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=55.0, value=defaults["temp"], step=0.5)
    with c2:
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=defaults["rain"], step=1.0)

    c3, c4 = st.columns(2)
    with c3:
        weather = st.selectbox("Weather Condition", ["Rainy", "Sunny", "Cloudy", "Clear"], index=0 if rainfall > 20 else 1)
    with c4:
        soil = st.selectbox("Soil Profile", ["Loam", "Clay", "Sandy", "Silty", "Peaty"], index=0)

    days_to_harvest = st.number_input("Days to Harvest", min_value=1, max_value=250, value=45, help="Estimated days until harvest season.")
    # Benchmark yield is automatically calculated by the system based on regional crop standards
    baseline_yield = float(defaults["baseline_yield"])

    st.markdown("---")
    run_btn = st.button("🚀 Run Multi-Agent Pipeline", type="primary", use_container_width=True)

# ── Navigation Tabs ───────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🌾 Real-Time Multi-Agent Diagnosis",
    "📊 Model Performance & System Audit",
    "💬 Ask Chief Agronomist (LLM Router)"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: Live Multi-Agent Execution & Results
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if run_btn:
        with st.spinner("Coordinating LangGraph Pipeline: Preprocess ➔ Vision CNN ➔ LSTM ➔ Decision Tree ➔ Gemini Orchestrator..."):
            try:
                res = run_pipeline(
                    crop=crop,
                    temperature_celsius=float(temperature),
                    rainfall_mm=float(rainfall),
                    weather_condition=weather,
                    soil_type=soil,
                    days_to_harvest=int(days_to_harvest),
                    baseline_yield=float(baseline_yield),
                    image_path=st.session_state.get("current_img_path")
                )
                st.session_state["latest_result"] = res
            except Exception as e:
                st.error(f"Pipeline error: {e}")

    if "latest_result" in st.session_state:
        res = st.session_state["latest_result"]
        disease   = res.get("disease_result") or {}
        yield_ctx = res.get("yield_context") or {}
        treatment = res.get("treatment_prescription") or {}
        rec       = treatment.get("recommendation", {})
        env_adv   = treatment.get("environmental_advisory", {})
        llm_text  = res.get("llm_summary", "")

        st.success("✅ Multi-Agent Consensus Generated Successfully")

        # Top Metric Cards (3 Columns)
        col_c1, col_c2, col_c3 = st.columns(3)

        # Card 1: Vision CNN Diagnosis
        with col_c1:
            with st.container(border=True):
                st.markdown('<div class="agent-header">🔬 Vision Agent (ResNet9)</div>', unsafe_allow_html=True)
                is_healthy = disease.get("is_healthy", False)
                if is_healthy:
                    st.markdown('<span class="badge-healthy">🌿 HEALTHY CROP</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-diseased">⚠️ PATHOGEN DETECTED</span>', unsafe_allow_html=True)

                st.write(f"**Plant:** {disease.get('plant', 'N/A')}")
                st.write(f"**Condition:** `{disease.get('condition', 'N/A')}`")
                conf = float(disease.get("confidence_pct", 0.0))
                st.progress(min(1.0, conf / 100.0), text=f"Diagnostic Confidence: {conf:.1f}%")

                # Low-confidence warning — leaf may be outside the 38 trained classes
                low_conf_note = disease.get("low_confidence_note")
                if low_conf_note:
                    st.markdown(
                        f'<div class="spray-warn">⚠️ <strong>Uncertain Diagnosis</strong><br>{low_conf_note}</div>',
                        unsafe_allow_html=True
                    )

        # Card 2: LSTM Harvest Forecast
        with col_c2:
            with st.container(border=True):
                st.markdown('<div class="agent-header">📈 Harvest Agent (LSTM)</div>', unsafe_allow_html=True)
                pred_yield = yield_ctx.get("predicted_yield_tons_per_ha", 0.0)
                base_yield = yield_ctx.get("baseline_yield_tons_per_ha", baseline_yield)
                loss_pct   = yield_ctx.get("yield_loss_risk_pct", 0.0)

                m1, m2 = st.columns(2)
                m1.metric("Predicted Yield", f"{pred_yield:.2f} t/ha", delta=f"-{loss_pct:.1f}% loss", delta_color="inverse")
                m2.metric("Target Baseline", f"{base_yield:.2f} t/ha")
                st.caption(f"Validation Metric: LSTM $R^2 = {yield_ctx.get('r2_score', 0.91):.2f}$")

        # Card 3: Decision Tree Prescription
        with col_c3:
            with st.container(border=True):
                st.markdown('<div class="agent-header">💊 Treatment Rx (Decision Tree)</div>', unsafe_allow_html=True)
                t_cat = rec.get("treatment_category", treatment.get("treatment_class", "No_Treatment"))
                st.markdown(f'<span class="badge-pill">Category: {t_cat}</span>', unsafe_allow_html=True)
                st.write(f"**Active Remedy:** {rec.get('active_substance', 'None')}")
                st.write(f"**Application Dose:** {rec.get('recommended_dosage', 'Standard')}")

                # Spray Advisory Status Box
                spray_status = env_adv.get("status", "SAFE_TO_SPRAY")
                if "SAFE" in spray_status:
                    st.markdown(f'<div class="spray-safe">✅ Safe to Spray Now ({spray_status})</div>', unsafe_allow_html=True)
                elif "RAIN" in spray_status:
                    st.markdown(f'<div class="spray-danger">🚫 Rain Hazard: Do Not Spray ({spray_status})</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="spray-warn">⚠️ Weather Warning ({spray_status})</div>', unsafe_allow_html=True)

        # Bottom Full-Width Card: Executive Agronomic Advisory
        st.markdown('<div class="llm-report-box">', unsafe_allow_html=True)
        st.markdown('<div class="advisory-header">🌱 Executive Agronomic Advisory & Action Plan</div>', unsafe_allow_html=True)
        st.markdown(llm_text)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("🔍 View Raw LangGraph Pipeline State (JSON)"):
            st.json(res)
    else:
        st.info("👈 Select an input image on the sidebar and click **Run Multi-Agent Pipeline** to start.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: Model Performance & System Audit
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🏆 Multi-Agent Architecture & Benchmark Auditing")
    st.write("Validation metrics evaluated independently on held-out test datasets.")

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        with st.container(border=True):
            st.metric("ResNet9 Vision CNN Accuracy", "99.28%", "38 Classes | 8,143 test images")
            st.caption("Trained with OneCycleLR schedule & gradient clipping.")
    with m_col2:
        with st.container(border=True):
            st.metric("Crop Yield LSTM R² Score", "0.9100", "RMSE: 0.5085 t/ha")
            st.caption("Temporal sequence modelling on multi-feature environmental data.")
    with m_col3:
        with st.container(border=True):
            st.metric("Decision Tree Prescription", "100.0%", "5-Fold CV: 100.0%")
            st.caption("Deterministic, transparent agronomic split rules.")

    st.markdown("---")
    st.markdown("### 📈 Visual Proof & Model Artifacts")

    tab_v1, tab_v2 = st.tabs(["Vision Agent Curves", "Decision Tree Architecture"])
    with tab_v1:
        v_col1, v_col2 = st.columns(2)
        acc_plot = PROJECT_ROOT / "agents" / "disease_agent" / "outputs" / "visualizations" / "accuracy_curve.png"
        loss_plot = PROJECT_ROOT / "agents" / "disease_agent" / "outputs" / "visualizations" / "loss_curve.png"
        if acc_plot.exists():
            v_col1.image(str(acc_plot), caption="ResNet9 Validation Accuracy Progression (10 Epochs)", use_container_width=True)
        if loss_plot.exists():
            v_col2.image(str(loss_plot), caption="Training vs. Validation Loss (OneCycleLR)", use_container_width=True)

    with tab_v2:
        dt_plot = PROJECT_ROOT / "agents" / "treatment_agent" / "outputs" / "visualizations" / "decision_tree_visualization.png"
        feat_plot = PROJECT_ROOT / "agents" / "treatment_agent" / "outputs" / "visualizations" / "feature_importance.png"
        if dt_plot.exists():
            st.image(str(dt_plot), caption="Auditable Agronomic Decision Tree Split Hierarchy", use_container_width=True)
        if feat_plot.exists():
            st.image(str(feat_plot), caption="Feature Importance in Prescribing Agricultural Actions", use_container_width=True)

    # ── 38-Class Coverage Table ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗂️ ResNet9 — Full 38-Class Disease Coverage")
    st.caption("Every class the CNN was trained on. Leaves from other species will trigger a low-confidence warning.")

    label_map_path = PROJECT_ROOT / "agents" / "disease_agent" / "model" / "label_map.json"
    if label_map_path.exists():
        import json as _json
        with open(label_map_path) as _f:
            _lm = _json.load(_f)
        _idx_to_label = {int(k): v for k, v in _lm.get("idx_to_label", {}).items()}
        _rows = []
        for idx in sorted(_idx_to_label):
            raw = _idx_to_label[idx]
            if "___" in raw:
                _plant, _cond = raw.split("___", 1)
            else:
                _plant, _cond = raw, "—"
            _healthy = "healthy" in _cond.lower()
            _rows.append({
                "Class ID": idx,
                "Plant Species": _plant.replace("_", " "),
                "Condition / Disease": _cond.replace("_", " "),
                "Status": "🟢 Healthy" if _healthy else "🔴 Diseased",
            })
        import pandas as _pd
        st.dataframe(
            _pd.DataFrame(_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Class ID": st.column_config.NumberColumn(width="small"),
                "Status": st.column_config.TextColumn(width="small"),
            }
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: Natural Language Query Router
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 💬 Ask Chief Agronomist AI")
    st.write("The LLM evaluates your question and dynamically routes it to the necessary agent tools.")

    # ── Build dynamic questions from the current CNN prediction ───────────────
    _vision = st.session_state.get("vision_preview") or (
        st.session_state.get("latest_result", {}).get("disease_result")
    )
    if _vision and _vision.get("condition") and _vision.get("plant"):
        _disease  = _vision["condition"].replace("_", " ")
        _plant    = _vision["plant"].replace("_", " ")
        _conf     = _vision.get("confidence_pct", 0)
        sample_queries = [
            f"How do I treat {_disease} on {_plant}?",
            f"Can {_disease} spread to neighboring crops?",
            f"What is the yield loss risk if {_disease} on {_plant} is left untreated?",
            f"Is it safe to spray fungicide on {_plant} when it's raining?",
            f"What are the early warning signs of {_disease}?",
        ]
        st.info(f"💡 Questions below are tailored to your CNN diagnosis: **{_plant} — {_disease}** ({_conf:.1f}% confidence)")
    else:
        # Generic fallback when no image has been analyzed yet
        sample_queries = [
            "What fungicide should I apply when it's raining heavily?",
            "How much yield do I lose if Late Blight is left untreated?",
            "What crops are resistant to Powdery Mildew?",
            "When is the best time to spray after a rain event?",
            "What are common signs of bacterial infection in tomatoes?",
        ]

    selected_sample = st.selectbox("Or choose a suggested agronomic question:", [""] + sample_queries)
    user_query = st.text_input("Enter your farm question:", value=selected_sample)
    ask_btn = st.button("Submit Question to AI Router", type="primary")

    if ask_btn and user_query:
        with st.spinner("Routing question with Gemini 3.5 Flash..."):
            route = route_query(user_query, has_image=(st.session_state.get("current_img_path") is not None))

            c_r1, c_r2 = st.columns([1, 2])
            with c_r1:
                with st.container(border=True):
                    st.markdown("#### 🎯 Intelligent Router Decision")
                    st.write(f"**Tools to Call:** `{', '.join(route.get('tools_to_call', []))}`")
                    st.write(f"**Execution:** `{route.get('execution_mode', 'sequential')}`")
                    st.caption(f"Reason: {route.get('reason', '')}")

            with c_r2:
                with st.container(border=True):
                    st.markdown("#### 🌿 Agronomic Response")
                    client = get_llm_client()
                    if client:
                        # Build context-aware prompt using current CNN result if available
                        _ctx = ""
                        if _vision and _vision.get("condition"):
                            _ctx = (
                                f"\n\nCurrent diagnosis from Vision Agent: "
                                f"{_vision.get('plant','?')} — {_vision.get('condition','?')} "
                                f"({_vision.get('confidence_pct',0):.1f}% confidence). "
                                f"The Disease Agent only recognises 38 disease classes across 14 crops "
                                f"(Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, "
                                f"Raspberry, Soybean, Squash, Strawberry, Tomato). "
                                f"If the question asks about another crop, state clearly it is unsupported."
                            )
                        resp = client.models.generate_content(
                            model="gemini-3.5-flash",
                            contents=(
                                f"You are an expert precision agronomist for the AgroSense AI platform.{_ctx}\n\n"
                                f"Answer this farmer question in 2-3 clear, authoritative, practical sentences: {user_query}"
                            )
                        )
                        st.markdown(resp.text)
                    else:
                        st.info("API key needed for live chat responses.")
