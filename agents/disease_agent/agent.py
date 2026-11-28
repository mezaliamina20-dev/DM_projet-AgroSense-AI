"""
Disease Detection Agent (Agent 2)
Precision Agriculture Multi-Agent System
Inference & Serving Agent: Uses the ResNet9 model trained in disease_cnn.ipynb
"""

import os
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.transforms as transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

from .config import (
    PROJECT_ROOT,
    MODEL_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    PREDICTIONS_DIR,
    MODEL_WEIGHTS_PATH,
    MODEL_COMPLETE_PATH,
    LABEL_MAP_PATH,
    IMG_SIZE,
)


# ============================================================
# 1. RESNET9 MODEL ARCHITECTURE 
# ============================================================

def ConvBlock(in_channels, out_channels, pool=False):
    """Convolution block: Conv → BatchNorm → ReLU [→ MaxPool2d(4)]."""
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)


class ImageClassificationBase(nn.Module):
    """Mixin that matches the notebook's training/validation step interface."""
    def training_step(self, batch):
        images, labels = batch
        out = self(images)
        return F.cross_entropy(out, labels)

    def validation_step(self, batch):
        images, labels = batch
        out = self(images)
        loss = F.cross_entropy(out, labels)
        _, preds = torch.max(out, dim=1)
        acc = torch.tensor(torch.sum(preds == labels).item() / len(preds))
        return {'val_loss': loss.detach(), 'val_accuracy': acc}

    def validation_epoch_end(self, outputs):
        batch_losses = [x['val_loss'] for x in outputs]
        batch_acc    = [x['val_accuracy'] for x in outputs]
        return {
            'val_loss':     torch.stack(batch_losses).mean(),
            'val_accuracy': torch.stack(batch_acc).mean(),
        }

    def epoch_end(self, epoch, result):
        print(
            f"Epoch [{epoch}]  lr: {result['lrs'][-1]:.5f}  "
            f"train_loss: {result['train_loss']:.4f}  "
            f"val_loss: {result['val_loss']:.4f}  "
            f"val_acc: {result['val_accuracy']:.4f}"
        )


class ResNet9(ImageClassificationBase):
    """
    ResNet9 architecture — EXACTLY matches disease_cnn.ipynb Cell 18.
    Constructor param is `num_diseases` to stay in sync with notebook.
    """
    def __init__(self, in_channels: int = 3, num_diseases: int = 38):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True)
        self.res1  = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))

        self.conv3 = ConvBlock(128, 256, pool=True)
        self.conv4 = ConvBlock(256, 512, pool=True)
        self.res2  = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))

        self.classifier = nn.Sequential(
            nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(512, num_diseases),
        )

    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)


# ============================================================
# 2. IMAGE PREPROCESSING FOR INFERENCE
# ============================================================

def preprocess_image(image_input, img_size: int = IMG_SIZE):
    """
    Preprocess image tensor for ResNet9 inference.
    Accepts a filepath (str/Path) or a PIL Image.
    """
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    if HAS_TORCHVISION:
        # Must match notebook base_transform exactly:
        # Resize → ToTensor (no Normalize, notebook also has no Normalize on base_transform)
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        tensor = transform(img)
    else:
        img_resized = img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

    return tensor.unsqueeze(0)  # Shape: (1, 3, 256, 256)


# ============================================================
# 3. DISEASE DETECTION AGENT (SERVING & INFERENCE)
# ============================================================

class DiseaseAgent:
    """
    Agent 2: Disease Detection Agent.
    Loads pre-trained ResNet9 weights from disease_cnn.ipynb.
    Does not retrain — provides instant diagnosis and orchestrator integration.
    """
    def __init__(self, weights_path: Path = MODEL_WEIGHTS_PATH, label_map_path: Path = LABEL_MAP_PATH, device=None):
        self.weights_path = Path(weights_path)
        self.label_map_path = Path(label_map_path)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 1. Load class labels FIRST so num_classes is known
        self.classes = []
        self.idx_to_label = {}
        self.label_to_idx = {}
        self._load_label_map()

        # 2. Initialize model — default to 38 (current dataset) unless label map says otherwise
        self.num_classes = len(self.classes) if self.classes else 38
        self.model = ResNet9(in_channels=3, num_diseases=self.num_classes).to(self.device)
        self._load_trained_weights()
        self.model.eval()

    def _load_label_map(self):
        """
        Load label_map.json written by disease_cnn.ipynb Cell 34.
        Notebook saves: { "label_to_idx": {...}, "idx_to_label": {"0": "...", ...} }
        The local label_map.json also has a top-level "classes" list.
        """
        if self.label_map_path.exists():
            try:
                with open(self.label_map_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.label_to_idx = data.get("label_to_idx", {})
                self.idx_to_label = {int(k): v for k, v in data.get("idx_to_label", {}).items()}
                # Rebuild classes list from idx_to_label (sorted by index), fallback to label_to_idx keys
                if self.idx_to_label:
                    self.classes = [self.idx_to_label[i] for i in sorted(self.idx_to_label)]
                elif "classes" in data:
                    self.classes = data["classes"]
                    # Rebuild idx_to_label from classes if missing
                    if not self.idx_to_label:
                        self.idx_to_label = {i: c for i, c in enumerate(self.classes)}
                        self.label_to_idx = {c: i for i, c in enumerate(self.classes)}
                print(f"[DiseaseAgent] Label map loaded: {len(self.classes)} classes")
            except Exception as e:
                print(f"[DiseaseAgent] Warning loading label map: {e}")
        else:
            print(f"[DiseaseAgent] label_map.json not found at {self.label_map_path}")

    def _load_trained_weights(self):
        """
        Load model weights. Priority:
          1. trained_model.pth      (state_dict — preferred)
          2. trained_model_complete.pth  (full pickled model)
        Auto-detects num_diseases from the checkpoint's classifier layer.
        """
        # Look for weights in order of priority:
        candidate_paths = [
            self.weights_path,
            MODEL_COMPLETE_PATH,
            MODEL_DIR / "trained_model.pth",
            MODEL_DIR / "trained_model_complete.pth",
        ]
        loaded = False
        for p in candidate_paths:
            if p.exists() and p.stat().st_size > 1024:  # Non-empty weight file
                try:
                    if str(p).endswith("_complete.pth"):
                        loaded_model = torch.load(p, map_location=self.device, weights_only=False)
                        if isinstance(loaded_model, nn.Module):
                            self.model = loaded_model.to(self.device)
                        else:
                            self.model.load_state_dict(loaded_model)
                    else:
                        state_dict = torch.load(p, map_location=self.device, weights_only=True)
                        # Auto-detect num_diseases from the saved classifier weight shape
                        if "classifier.2.weight" in state_dict:
                            ckpt_classes = state_dict["classifier.2.weight"].shape[0]
                            if ckpt_classes != self.num_classes:
                                print(f"[DiseaseAgent] Checkpoint has {ckpt_classes} classes; rebuilding model.")
                                self.num_classes = ckpt_classes
                                self.model = ResNet9(in_channels=3, num_diseases=ckpt_classes).to(self.device)
                                # Also reload label map if a versioned file exists
                                self._load_label_map()
                        self.model.load_state_dict(state_dict)
                    print(f"[DiseaseAgent] Loaded trained weights from: {p.name} ({self.num_classes} classes)")
                    loaded = True
                    break
                except Exception as e:
                    print(f"[DiseaseAgent] Error loading {p}: {e}")

        if not loaded:
            print("[DiseaseAgent] Note: Pre-trained weights file is currently empty or pending download.")
            print("  If trained on Google Colab, copy 'trained_model.pth' to agents/disease_agent/model/.")

    def predict(self, image_input, save: bool = True):
        """
        Runs inference on an image and returns diagnosis details.
        Automatically logs predictions to outputs/predictions/ folder.
        """
        tensor = preprocess_image(image_input, IMG_SIZE).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)
            top_prob, top_idx = torch.topk(probs, k=min(3, self.num_classes))

        idx = top_idx[0][0].item()
        confidence = float(top_prob[0][0].item()) * 100
        class_name = self.idx_to_label.get(idx, f"Class_{idx}")

        # Parse plant species and condition
        if "___" in class_name:
            plant, condition = class_name.split("___", 1)
        elif "_" in class_name:
            parts = class_name.split("_", 1)
            plant, condition = parts[0], parts[1]
        else:
            plant, condition = class_name, "Unknown"

        is_healthy = "healthy" in condition.lower() or "healthy" in plant.lower()
        status = "Healthy" if is_healthy else "Diseased"

        top3 = []
        for i in range(len(top_idx[0])):
            c_idx = top_idx[0][i].item()
            c_name = self.idx_to_label.get(c_idx, f"Class_{c_idx}")
            c_prob = float(top_prob[0][i].item()) * 100
            top3.append({"class": c_name, "confidence_pct": round(c_prob, 2)})

        img_name = Path(image_input).name if isinstance(image_input, (str, Path)) else "in_memory_image"
        # ── Confidence threshold: flag leaves that may be outside the 38 trained classes ──
        LOW_CONFIDENCE_THRESHOLD = 70.0   # below this → model is uncertain
        low_confidence_note = None
        if confidence < LOW_CONFIDENCE_THRESHOLD:
            low_confidence_note = (
                f"Low confidence ({confidence:.1f}% < {LOW_CONFIDENCE_THRESHOLD}%): "
                f"this leaf may be outside the 38 trained classes. "
                f"Diagnosis should be treated as indicative only."
            )

        result = {
            "status": "success",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image": img_name,
            "class_name": class_name,
            "plant": plant.replace("_", " "),
            "condition": condition.replace("_", " "),
            "health_status": status,
            "confidence_pct": round(confidence, 2),
            "is_healthy": is_healthy,
            "top_predictions": top3,
            "low_confidence_note": low_confidence_note,   # None when confidence ≥ 70%
        }

        if save:
            self._save_prediction(result)

        return result

    def _save_prediction(self, result: dict):
        """
        Saves individual prediction JSON and appends to predictions history log CSV.
        """
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        # 1. Save latest prediction JSON
        latest_file = PREDICTIONS_DIR / "latest_prediction.json"
        with open(latest_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        # 2. Append to predictions history log CSV
        log_file = PREDICTIONS_DIR / "predictions_log.csv"
        log_entry = pd.DataFrame([{
            "timestamp": result.get("timestamp"),
            "image": result.get("image"),
            "plant": result.get("plant"),
            "condition": result.get("condition"),
            "health_status": result.get("health_status"),
            "confidence_pct": result.get("confidence_pct"),
            "is_healthy": result.get("is_healthy"),
        }])
        if log_file.exists():
            log_entry.to_csv(log_file, mode="a", header=False, index=False)
        else:
            log_entry.to_csv(log_file, mode="w", header=True, index=False)

    def process(self, request_payload: dict):
        """
        Standard agent interface called by the Orchestrator.
        Expects payload with 'image_path'.
        """
        image_path = request_payload.get("image_path")
        if not image_path:
            return {"status": "error", "message": "Missing 'image_path' in request"}

        return self.predict(image_path)


# ============================================================
# 4. STANDALONE TESTING / DEMO RUN
# ============================================================

def main():
    import sys
    print("=" * 60)
    print(" DISEASE DETECTION AGENT (AGENT 2) — INFERENCE MODE")
    print("=" * 60)

    agent = DiseaseAgent()

    # If an image argument is provided
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        img_path = sys.argv[1]
        print(f"\nAnalyzing image: {img_path}")
        result = agent.predict(img_path)
    else:
        # Default demo: test on a sample image from Agent 1 test split
        test_csv = PROJECT_ROOT / "agents" / "data_preprocessing_agent" / "outputs" / "cleaned_datasets" / "PlantVillage" / "test.csv"
        if test_csv.exists():
            df = pd.read_csv(test_csv, nrows=1)
            img_path = df["image_path"].iloc[0]
            actual = df["label"].iloc[0]
            print(f"\nRunning demo inference on sample test image:")
            print(f"Image  : {Path(img_path).name}")
            print(f"Actual : {actual}")
            result = agent.predict(img_path)
        else:
            print("No test image found. Usage: python -m agents.disease_agent.agent <path_to_leaf.jpg>")
            return

    print("\n========== DIAGNOSIS RESULT ==========")
    print(f"Plant         : {result['plant']}")
    print(f"Condition     : {result['condition']}")
    print(f"Health Status : {result['health_status']}")
    print(f"Confidence    : {result['confidence_pct']}%")
    print("\nTop Candidates:")
    for c in result.get("top_predictions", []):
        print(f" - {c['class']}: {c['confidence_pct']}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
