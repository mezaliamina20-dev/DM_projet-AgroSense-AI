# ============================================================
# DATA PREPROCESSING AGENT
# Unified Multi-Modal Preprocessing Engine
# 1. Vision Pipeline: PlantVillage Image Audit & Preparation
# 2. Tabular Pipeline: Crop Yield Audit, Cleaning & Preprocessing
# ============================================================

import os
import json
import random
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Resolve Project Root dynamically
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Datasets
PLANTVILLAGE_PATH = PROJECT_ROOT / "datasets" / "PlantVillage"
CROP_YIELD_PATH = PROJECT_ROOT / "datasets" / "Crop_Yield" / "crop_yield.csv"

# Agent Paths
AGENT_PATH = PROJECT_ROOT / "agents" / "data_preprocessing_agent"
OUTPUT_PATH = AGENT_PATH / "outputs"

CLEANED_PATH = OUTPUT_PATH / "cleaned_datasets"
REPORT_PATH = OUTPUT_PATH / "reports"
VISUALIZATION_PATH = OUTPUT_PATH / "visualizations"
METADATA_PATH = OUTPUT_PATH / "metadata"

# Downstream Agent Destinations
DISEASE_DATA_PATH = PROJECT_ROOT / "agents" / "disease_agent" / "data" / "processed"
YIELD_DATA_PATH = PROJECT_ROOT / "agents" / "yield_agent" / "data" / "processed"

# Vision Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
AUTOTUNE = None

for folder in [CLEANED_PATH, REPORT_PATH, VISUALIZATION_PATH, METADATA_PATH, YIELD_DATA_PATH]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# PART 1: TABULAR PREPROCESSING PIPELINE (CROP YIELD)
# ============================================================

def run_tabular_preprocessing():
    print("\n" + "=" * 50)
    print(" [1/2] RUNNING TABULAR PREPROCESSING (CROP YIELD)")
    print("=" * 50)

    if not CROP_YIELD_PATH.exists():
        print(f"Crop yield dataset not found at {CROP_YIELD_PATH}")
        return None

    df = pd.read_csv(CROP_YIELD_PATH)
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns.")

    # 1. Missing Values
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        for c in ['Region', 'Soil_Type', 'Crop', 'Weather_Condition']:
            df[c] = df[c].fillna(df[c].mode()[0])

    # 2. Duplicate Removal
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        print(f"Removed {duplicates} duplicate rows.")

    # 2b. Clean Invalid Values (Remove Negative Yields)
    neg_yields = int((df['Yield_tons_per_hectare'] < 0).sum())
    if neg_yields > 0:
        df = df[df['Yield_tons_per_hectare'] >= 0].copy()
        print(f"Removed {neg_yields} rows with invalid negative yield.")

    # 3. Standardize Binary Types
    df['Fertilizer_Used'] = df['Fertilizer_Used'].astype(int)
    df['Irrigation_Used'] = df['Irrigation_Used'].astype(int)

    # 4. Feature Preprocessing Pipeline
    X = df.drop('Yield_tons_per_hectare', axis=1)
    y = df['Yield_tons_per_hectare']

    cat_cols = ['Region', 'Soil_Type', 'Crop', 'Weather_Condition']
    num_cols = ['Rainfall_mm', 'Temperature_Celsius', 'Fertilizer_Used', 'Irrigation_Used', 'Days_to_Harvest']

    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)
    ])
    preprocessor.fit(X)

    preprocessor_file = METADATA_PATH / "tabular_preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_file)

    # 5. Splits & Export (70% Train / 15% Validation / 15% Test)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)

    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    crop_cleaned_dir = CLEANED_PATH / "Crop_Yield"
    crop_cleaned_dir.mkdir(parents=True, exist_ok=True)

    cleaned_csv = crop_cleaned_dir / "cleaned_crop_yield.csv"
    train_csv = crop_cleaned_dir / "train_crop_yield.csv"
    val_csv = crop_cleaned_dir / "validation_crop_yield.csv"
    test_csv = crop_cleaned_dir / "test_crop_yield.csv"

    df.to_csv(cleaned_csv, index=False)
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    # Deliver all splits to Yield Agent
    YIELD_DATA_PATH.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cleaned_csv, YIELD_DATA_PATH / "cleaned_crop_yield.csv")
    shutil.copy2(train_csv, YIELD_DATA_PATH / "train_crop_yield.csv")
    shutil.copy2(val_csv, YIELD_DATA_PATH / "validation_crop_yield.csv")
    shutil.copy2(test_csv, YIELD_DATA_PATH / "test_crop_yield.csv")

    # Report
    tabular_report = {
        "status": "success",
        "dataset": "Crop_Yield",
        "total_rows": len(df),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "duplicates_removed": int(duplicates),
        "invalid_negative_yields_removed": neg_yields,
        "artifacts": {
            "cleaned_csv": str(cleaned_csv),
            "train_csv": str(train_csv),
            "validation_csv": str(val_csv),
            "test_csv": str(test_csv),
            "preprocessor": str(preprocessor_file),
            "delivered_to_yield_agent": str(YIELD_DATA_PATH)
        }
    }
    with open(REPORT_PATH / "crop_yield_preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(tabular_report, f, indent=4)

    print("Tabular preprocessing completed successfully.")
    return tabular_report


# ============================================================
# PART 2: VISION PREPROCESSING PIPELINE (PLANTVILLAGE)
# ============================================================

def calculate_image_hash(image_path):
    sha256 = hashlib.sha256()
    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def resolve_plantvillage_dir(base_path: Path, subfolder: str = "color") -> Path:
    """
    Resolves the PlantVillage images directory.
    If subfolders like 'color', 'grayscale', 'segmented' exist, defaults to 'color'.
    Otherwise uses base_path directly.
    """
    if (base_path / subfolder).exists() and (base_path / subfolder).is_dir():
        return base_path / subfolder
    for cand in ["color", "Color", "segmented", "grayscale"]:
        if (base_path / cand).exists() and (base_path / cand).is_dir():
            return base_path / cand
    return base_path

def run_vision_preprocessing(subfolder: str = "color"):
    print("\n" + "=" * 50)
    print(" [2/2] RUNNING VISION PREPROCESSING (PLANTVILLAGE)")
    print("=" * 50)

    if not PLANTVILLAGE_PATH.exists():
        print(f"PlantVillage dataset not found at {PLANTVILLAGE_PATH}")
        return None

    resolved_path = resolve_plantvillage_dir(PLANTVILLAGE_PATH, subfolder)
    print(f"Using PlantVillage image source: {resolved_path}")

    class_names = sorted([d for d in os.listdir(resolved_path) if (resolved_path / d).is_dir()])
    image_records = []

    for c in class_names:
        c_path = resolved_path / c
        for fname in os.listdir(c_path):
            ipath = c_path / fname
            if ipath.suffix.lower() in IMAGE_EXTENSIONS:
                image_records.append({"image_path": str(ipath), "label": c, "filename": fname})

    df = pd.DataFrame(image_records)
    print(f"Discovered {len(class_names)} classes with {len(df):,} total images.")

    # Image Quality / Corrupted Checks (sample audit)
    corrupted_images = []
    for c in class_names:
        c_path = resolved_path / c
        files = [f for f in os.listdir(c_path) if f.lower().endswith(IMAGE_EXTENSIONS)]
        for fname in files[:30]:
            fpath = c_path / fname
            try:
                with Image.open(fpath) as img:
                    img.verify()
            except Exception:
                corrupted_images.append(str(fpath))

    # Duplicate check on sample
    duplicates = []
    hashes = {}
    for ipath in df["image_path"].iloc[:1000]:
        try:
            h = calculate_image_hash(ipath)
            if h in hashes:
                duplicates.append(ipath)
            else:
                hashes[h] = ipath
        except Exception:
            pass

    # Stratified Splits
    clean_df = df[~df["image_path"].isin(set(corrupted_images) | set(duplicates))].copy()
    train_df, temp_df = train_test_split(clean_df, test_size=1 - TRAIN_RATIO, stratify=clean_df["label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=TEST_RATIO / (VALIDATION_RATIO + TEST_RATIO), stratify=temp_df["label"], random_state=SEED)

    splits_dir = CLEANED_PATH / "PlantVillage"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "validation.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    # Save dataset inventory, class distribution and split distribution reports
    df.to_csv(REPORT_PATH / "dataset_inventory.csv", index=False)
    class_df = df["label"].value_counts().reset_index()
    class_df.columns = ["Class", "Image_Count"]
    class_df.to_csv(REPORT_PATH / "class_distribution.csv", index=False)

    split_summary = pd.DataFrame([
        {"Split": "Train", "Count": len(train_df), "Percentage": round(len(train_df) / len(df) * 100, 2)},
        {"Split": "Validation", "Count": len(val_df), "Percentage": round(len(val_df) / len(df) * 100, 2)},
        {"Split": "Test", "Count": len(test_df), "Percentage": round(len(test_df) / len(df) * 100, 2)},
        {"Split": "Total", "Count": len(df), "Percentage": 100.0}
    ])
    split_summary.to_csv(REPORT_PATH / "split_distribution.csv", index=False)

    # Deliver to Disease Agent
    DISEASE_DATA_PATH.mkdir(parents=True, exist_ok=True)
    for f in ["train.csv", "validation.csv", "test.csv"]:
        shutil.copy2(splits_dir / f, DISEASE_DATA_PATH / f)

    vision_report = {
        "status": "success",
        "dataset": "PlantVillage",
        "total_classes": len(class_names),
        "total_images": len(df),
        "clean_images": len(clean_df),
        "train_images": len(train_df),
        "validation_images": len(val_df),
        "test_images": len(test_df),
        "splits_csv": str(splits_dir)
    }
    with open(REPORT_PATH / "vision_preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(vision_report, f, indent=4)

    print("Vision preprocessing completed successfully.")
    return vision_report


# ============================================================
# MAIN ORCHESTRATION
# ============================================================

def run_all_preprocessing():
    print("\n============================================================")
    print(" DATA PREPROCESSING AGENT - FULL EXECUTION")
    print("============================================================")
    tab_res = run_tabular_preprocessing()
    vis_res = run_vision_preprocessing()
    print("\n============================================================")
    print(" ALL PREPROCESSING TASKS COMPLETED")
    print("============================================================")
    return {"tabular": tab_res, "vision": vis_res}

if __name__ == "__main__":
    run_all_preprocessing()
