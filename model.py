"""
model.py — ML Model Training, Saving, Loading, and Prediction.

Handles:
  - Synthetic dataset generation (drunk vs sober feature distributions)
  - Random Forest model training and evaluation
  - Model persistence (save/load via joblib)
  - Real-time prediction with confidence scores
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "drunk_detector_model.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")

# Feature names used for training and prediction (must match detector.py output)
FEATURE_NAMES = [
    "ear_left",
    "ear_right",
    "ear_avg",
    "mar",
    "blink_rate",
    "head_yaw",
    "head_pitch",
    "head_roll",
    "head_stability",
    "eye_closure_ratio",
]


# ──────────────────────────────────────────────
#  Synthetic Dataset Generation
# ──────────────────────────────────────────────

def generate_synthetic_dataset(n_samples=2000, save_path=None):
    """
    Generate a synthetic labeled dataset for training.
    
    Since real drunk/sober datasets aren't publicly available, we simulate
    realistic feature distributions based on known behavioral differences:
    
    SOBER person:
      - EAR: ~0.28 (eyes open)
      - MAR: ~0.15 (mouth closed)
      - Blink rate: 15-20 per minute (normal)
      - Head angles: small, stable
      - Head stability: low (steady)
      - Eye closure: very low
    
    DRUNK person:
      - EAR: ~0.18 (drowsy, half-closed eyes)
      - MAR: ~0.35 (yawning)
      - Blink rate: variable (too slow or irregular)
      - Head angles: larger, erratic
      - Head stability: high (shaky head)
      - Eye closure: higher
    
    Args:
        n_samples: int, total number of samples (split 50/50)
        save_path: str, optional path to save CSV
    
    Returns:
        pd.DataFrame with features and 'label' column (0=Sober, 1=Drunk)
    """
    np.random.seed(42)
    half = n_samples // 2
    
    # ── Sober samples ──
    sober = {
        "ear_left":          np.random.normal(0.29, 0.04, half),
        "ear_right":         np.random.normal(0.29, 0.04, half),
        "ear_avg":           np.random.normal(0.29, 0.03, half),
        "mar":               np.random.normal(0.15, 0.05, half),
        "blink_rate":        np.random.normal(17.0, 4.0, half),
        "head_yaw":          np.abs(np.random.normal(2.0, 3.0, half)),
        "head_pitch":        np.abs(np.random.normal(3.0, 3.0, half)),
        "head_roll":         np.abs(np.random.normal(1.5, 2.0, half)),
        "head_stability":    np.abs(np.random.normal(1.5, 1.0, half)),
        "eye_closure_ratio": np.clip(np.random.normal(0.05, 0.03, half), 0, 1),
        "label":             np.zeros(half, dtype=int),
    }
    
    # ── Drunk samples ──
    drunk = {
        "ear_left":          np.random.normal(0.19, 0.05, half),
        "ear_right":         np.random.normal(0.19, 0.05, half),
        "ear_avg":           np.random.normal(0.19, 0.04, half),
        "mar":               np.random.normal(0.35, 0.10, half),
        "blink_rate":        np.random.normal(8.0, 5.0, half),
        "head_yaw":          np.abs(np.random.normal(12.0, 6.0, half)),
        "head_pitch":        np.abs(np.random.normal(10.0, 5.0, half)),
        "head_roll":         np.abs(np.random.normal(8.0, 4.0, half)),
        "head_stability":    np.abs(np.random.normal(6.0, 3.0, half)),
        "eye_closure_ratio": np.clip(np.random.normal(0.35, 0.15, half), 0, 1),
        "label":             np.ones(half, dtype=int),
    }
    
    # Combine into DataFrame
    sober_df = pd.DataFrame(sober)
    drunk_df = pd.DataFrame(drunk)
    df = pd.concat([sober_df, drunk_df], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Clip EAR/MAR to realistic ranges
    for col in ["ear_left", "ear_right", "ear_avg"]:
        df[col] = df[col].clip(0.05, 0.50)
    df["mar"] = df["mar"].clip(0.0, 0.80)
    df["blink_rate"] = df["blink_rate"].clip(0, 40)
    
    # Save to CSV if requested
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"[OK] Dataset saved to: {save_path}")
        print(f"   Total samples: {len(df)}")
        print(f"   Sober: {(df['label']==0).sum()}, Drunk: {(df['label']==1).sum()}")
    
    return df


# ──────────────────────────────────────────────
#  Model Training
# ──────────────────────────────────────────────

def train_model(dataset_path=None):
    """
    Train a Random Forest classifier on the drunk detection dataset.
    
    If no dataset exists, generates synthetic data first.
    Saves the trained model to models/drunk_detector_model.pkl.
    
    Args:
        dataset_path: str, path to CSV dataset. If None, uses default.
    
    Returns:
        trained model object
    """
    # Load or generate dataset
    if dataset_path and os.path.exists(dataset_path):
        print(f"[DATA] Loading dataset from: {dataset_path}")
        df = pd.read_csv(dataset_path)
    elif os.path.exists(DATASET_PATH):
        print(f"[DATA] Loading dataset from: {DATASET_PATH}")
        df = pd.read_csv(DATASET_PATH)
    else:
        print("[DATA] No dataset found. Generating synthetic dataset...")
        df = generate_synthetic_dataset(n_samples=2000, save_path=DATASET_PATH)
    
    # Separate features and labels
    X = df[FEATURE_NAMES].values
    y = df["label"].values
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n[TRAIN] Training Random Forest model...")
    print(f"   Train samples: {len(X_train)}")
    print(f"   Test samples:  {len(X_test)}")
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,  # Use all CPU cores
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n[RESULTS] Model Evaluation:")
    print(f"   Accuracy: {accuracy:.2%}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Sober', 'Drunk'])}")
    
    # Feature importance
    importances = model.feature_importances_
    print("[INFO] Feature Importances:")
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        bar = "#" * int(imp * 50)
        print(f"   {name:>20s}: {imp:.4f} {bar}")
    
    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\n[SAVED] Model saved to: {MODEL_PATH}")
    
    return model


# ──────────────────────────────────────────────
#  Model Loading
# ──────────────────────────────────────────────

def load_model():
    """
    Load the trained model from disk.
    
    Returns:
        model object, or None if no saved model found
    """
    if not os.path.exists(MODEL_PATH):
        print("[!] No trained model found. Train one first with: python model.py")
        return None
    
    model = joblib.load(MODEL_PATH)
    print(f"[OK] Model loaded from: {MODEL_PATH}")
    return model


# ──────────────────────────────────────────────
#  Prediction
# ──────────────────────────────────────────────

def predict(model, features_dict):
    """
    Predict drunk vs sober from extracted features.
    
    Args:
        model: trained sklearn model
        features_dict: dict with keys matching FEATURE_NAMES
    
    Returns:
        tuple: (label_str, confidence)
            label_str: "Drunk" or "Sober"
            confidence: float between 0 and 1
    """
    # Convert feature dict to array in correct order
    feature_values = [features_dict.get(name, 0.0) for name in FEATURE_NAMES]
    X = np.array(feature_values).reshape(1, -1)
    
    # Predict with probability
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    label = "Drunk" if prediction == 1 else "Sober"
    confidence = probabilities[prediction]  # confidence for predicted class
    
    return label, confidence


# ──────────────────────────────────────────────
#  Calibrated Real-Time Prediction
# ──────────────────────────────────────────────

def predict_realtime(features, baseline):
    """
    Rule-based prediction comparing current behavior to a calibrated sober baseline.
    More accurate for continuous live-video than a static synthetic dataset.
    
    Args:
        features: dict of current frame features
        baseline: dict of baseline (sober) measurements
    
    Returns:
        tuple: (label_str, confidence_float)
    """
    if not baseline:
        return "Sober", 1.0
        
    score = 0.0
    
    # 1. Drooping eyes (EAR significantly lower than baseline)
    ear_drop = baseline['ear_avg'] - features['ear_avg']
    if ear_drop > 0.04:
        score += min(ear_drop * 10, 0.4) # Max 0.4 from eyes
        
    # 2. Yawning / slacked jaw (MAR significantly higher)
    mar_inc = features['mar'] - baseline['mar']
    if mar_inc > 0.1:
        score += min(mar_inc * 3, 0.3) # Max 0.3 from mouth
        
    # 3. Head shakiness (High stability score = shaky)
    if features['head_stability'] > 1.5:
        score += min((features['head_stability'] - 1.5) * 0.1, 0.3)
        
    # 4. Blink rate abnormalities (too slow or too fast compared to normal ~15)
    # E.g. Drunk individuals often blink slower.
    if features['blink_rate'] < 10:
        score += 0.1
        
    # 5. Eye closure ratio
    if features['eye_closure_ratio'] > 0.15:
        score += min(features['eye_closure_ratio'], 0.4)
        
    # Normalize score
    confidence = min(score, 1.0)
    
    if confidence >= 0.5:
        return "Drunk", confidence
    else:
        # Sober confidence is inverse of anomaly score
        return "Sober", 1.0 - confidence

# ──────────────────────────────────────────────
#  Static Image Prediction (No Movement Required)
# ──────────────────────────────────────────────

def predict_static_image(features):
    """
    Predicts intoxication from a single static photo using absolute biological 
    thresholds and facial asymmetry, entirely ignoring movement.
    
    Checks for: Moderate/severe ptosis (drooping eyes), slacked jaw, and 
    eyelid asymmetry (drunk people often struggle to keep both eyes equally open).
    """
    score = 0.0
    
    # 1. Absolute Drooping Eyes (EAR)
    # Normal EAR is ~0.25 to 0.35. Below 0.20 indicates heavy drooping.
    if features['ear_avg'] < 0.18:
        score += 0.5  # Heavy droop
    elif features['ear_avg'] < 0.22:
        score += 0.3  # Moderate droop
        
    # 2. Slacked Jaw (MAR)
    # Normal closed mouth is ~0 to 0.1. Above 0.3 indicates slacked jaw/yawning
    if features['mar'] > 0.35:
        score += 0.4
    elif features['mar'] > 0.25:
        score += 0.2
        
    # 3. Facial Asymmetry (Eye drooping on one side)
    # Sober people normally blink/open symmetrically. 
    asymmetry = abs(features['ear_left'] - features['ear_right'])
    if asymmetry > 0.04:
        score += 0.3
        
    confidence = min(score, 1.0)
    
    if confidence >= 0.5:
        return "Drunk", confidence
    else:
        # If score is very low, we are confident they are sober.
        sober_conf = max(1.0 - confidence, 0.5)
        return "Sober", sober_conf


# ──────────────────────────────────────────────
#  Run as standalone script to train model
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Drunk Detection System -- Model Training")
    print("=" * 60)
    train_model()
