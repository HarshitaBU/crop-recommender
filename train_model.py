"""
One-time script to train the crop recommendation model
and save it to models/crop_model.pkl
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Paths
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "crop_recommendation.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODELS_DIR / "crop_model.pkl"

print("Using data file:", DATA_PATH)
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

# Load data
df = pd.read_csv(DATA_PATH)
print("Loaded data shape:", df.shape)

X = df.drop("label", axis=1)
y = df["label"]

# Train/val split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# Evaluate quickly
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Validation accuracy: {acc:.4f}")

# Save model
joblib.dump(rf, MODEL_PATH)
print("Model saved to:", MODEL_PATH)
