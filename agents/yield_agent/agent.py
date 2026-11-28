"""
Crop Yield Prediction Agent (Agent 3)
Precision Agriculture Multi-Agent System
Trains and evaluates a PyTorch LSTM model using outputs from Agent 1 (Crop_Yield folder)
"""

import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .config import (
    PROJECT_ROOT,
    TRAIN_CSV,
    VAL_CSV,
    TEST_CSV,
    PREPROCESSOR_PATH,
    MODEL_DIR,
    REPORTS_DIR,
    MODEL_WEIGHTS_PATH,
    MODEL_CONFIG_PATH,
    REPORT_PATH,
    HIDDEN_DIM,
    NUM_LAYERS,
    DROPOUT,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED
)


class CropYieldLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        return self.head(last_step).squeeze(-1)


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_yield_model(subsample=200000, epochs=EPOCHS):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not TRAIN_CSV.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Agent 1 outputs missing.\nTrain CSV: {TRAIN_CSV} ({TRAIN_CSV.exists()})\nPreprocessor: {PREPROCESSOR_PATH} ({PREPROCESSOR_PATH.exists()})"
        )

    print(f"Loading training data from: {TRAIN_CSV}")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    val_df = pd.read_csv(VAL_CSV) if VAL_CSV.exists() else test_df

    total_samples = len(train_df) + len(val_df) + len(test_df)
    print("\n========== YIELD DATASET 3-WAY SPLIT ==========")
    print(f"Train split      : {len(train_df):,} rows ({len(train_df)/total_samples*100:.1f}%)")
    print(f"Validation split : {len(val_df):,} rows ({len(val_df)/total_samples*100:.1f}%)")
    print(f"Test split       : {len(test_df):,} rows ({len(test_df)/total_samples*100:.1f}%)")
    print(f"Total rows       : {total_samples:,}")

    if subsample and len(train_df) > subsample:
        train_df = train_df.sample(subsample, random_state=RANDOM_SEED).reset_index(drop=True)

    target_col = "Yield_tons_per_hectare"
    feature_cols = [c for c in train_df.columns if c != target_col]

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_train_proc = preprocessor.transform(train_df[feature_cols])
    X_val_proc = preprocessor.transform(val_df[feature_cols])
    X_test_proc = preprocessor.transform(test_df[feature_cols])

    if hasattr(X_train_proc, "toarray"):
        X_train_proc = X_train_proc.toarray()
        X_val_proc = X_val_proc.toarray()
        X_test_proc = X_test_proc.toarray()

    y_train = train_df[target_col].values.astype(np.float32)
    y_val = val_df[target_col].values.astype(np.float32)
    y_test = test_df[target_col].values.astype(np.float32)

    X_train_t = torch.tensor(X_train_proc, dtype=torch.float32).unsqueeze(1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_proc, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_proc, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE, shuffle=False)

    input_dim = X_train_proc.shape[1]
    model = CropYieldLSTM(input_dim=input_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training CropYieldLSTM ({input_dim} inputs) for {epochs} epochs...")
    best_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds = model(X_b)
                val_loss += criterion(preds, y_b).item()

        avg_val = val_loss / len(val_loader)
        if avg_val < best_loss:
            best_loss = avg_val
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:02d} | Train MSE: {avg_train:.4f} | Val MSE: {avg_val:.4f}")

    if best_weights:
        model.load_state_dict(best_weights)

    # Evaluation
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            preds = model(X_b.to(device)).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(y_b.numpy())

    y_pred = np.array(all_preds)
    y_true = np.array(all_true)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\nFinal Test RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")

    # Save artifacts
    torch.save(model.state_dict(), MODEL_WEIGHTS_PATH)
    config = {
        "model": "CropYieldLSTM",
        "input_dim": input_dim,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "preprocessor": str(PREPROCESSOR_PATH)
    }
    with open(MODEL_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    report = {
        "status": "success",
        "model": "CropYieldLSTM",
        "dataset_split": {
            "train_samples": int(len(train_df)),
            "validation_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "total_samples": int(total_samples),
            "split_ratio": "70% / 15% / 15%"
        },
        "metrics": {"mse": float(mse), "rmse": float(rmse), "mae": float(mae), "r2": float(r2)},
        "artifacts": {"weights": str(MODEL_WEIGHTS_PATH), "config": str(MODEL_CONFIG_PATH)}
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    return report


if __name__ == "__main__":
    train_yield_model(subsample=10000, epochs=2)

