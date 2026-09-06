"""
ML triage service using multilingual sentence
embeddings + LinearSVC classifiers.
Handles both Indonesian (villager) and
English (tourist) ticket text.
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (
    train_test_split, cross_val_score
)
from sklearn.metrics import (
    classification_report, accuracy_score
)

# Safety net in case this module is ever imported without going through
# main.py first (e.g. running train_model() directly) — main.py already
# sets this before importing this module in the normal app startup path.
os.environ.setdefault('HF_HUB_OFFLINE', '1')

MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
MODEL_PATH = Path("models/triage_model.joblib")
ENCODER_PATH = Path("models/label_encoders.joblib")
DATA_PATH = Path("data/training_data.csv")

# Singleton — loaded once, reused per request
_embedder = None
_model = None
_encoders = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def get_text_embedding(text: str) -> np.ndarray:
    """Generate embedding for a single text."""
    embedder = get_embedder()
    return embedder.encode([text])[0]


def get_batch_embeddings(texts: list) -> np.ndarray:
    """Generate embeddings for multiple texts."""
    embedder = get_embedder()
    return embedder.encode(texts,
                           show_progress_bar=True,
                           batch_size=32)


def train_model():
    """
    Train three LinearSVC classifiers:
    - Category classifier (18 classes)
    - Priority classifier (4 classes)
    - PIC classifier (4 classes)

    Saves trained models to models/ directory.
    """
    print("Loading training data...")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset: {len(df)} rows")

    # Generate embeddings for all training texts
    print("Generating embeddings...")
    print("(This takes 2-5 minutes on first run)")
    X = get_batch_embeddings(df['text'].tolist())
    print(f"Embeddings shape: {X.shape}")

    # Encode labels
    encoders = {}
    y_category = df['category'].values
    y_priority = df['priority'].values
    y_pic = df['pic'].values

    # Train/test split — 80/20
    (X_train, X_test,
     yc_train, yc_test,
     yp_train, yp_test,
     ypic_train, ypic_test) = train_test_split(
        X, y_category, y_priority, y_pic,
        test_size=0.2,
        random_state=42,
        stratify=y_category
    )

    results = {}

    # Train category classifier
    print("\nTraining category classifier...")
    cat_clf = LinearSVC(
        max_iter=2000,
        C=1.0,
        random_state=42
    )
    cat_clf.fit(X_train, yc_train)
    cat_pred = cat_clf.predict(X_test)
    cat_acc = accuracy_score(yc_test, cat_pred)
    results['category'] = cat_acc
    print(f"Category accuracy: {cat_acc:.4f}")
    print(classification_report(
        yc_test, cat_pred, zero_division=0
    ))

    # Train priority classifier
    print("\nTraining priority classifier...")
    pri_clf = LinearSVC(
        max_iter=2000,
        C=1.0,
        random_state=42
    )
    pri_clf.fit(X_train, yp_train)
    pri_pred = pri_clf.predict(X_test)
    pri_acc = accuracy_score(yp_test, pri_pred)
    results['priority'] = pri_acc
    print(f"Priority accuracy: {pri_acc:.4f}")
    print(classification_report(
        yp_test, pri_pred, zero_division=0
    ))

    # Train PIC classifier
    print("\nTraining PIC classifier...")
    pic_clf = LinearSVC(
        max_iter=2000,
        C=1.0,
        random_state=42
    )
    pic_clf.fit(X_train, ypic_train)
    pic_pred = pic_clf.predict(X_test)
    pic_acc = accuracy_score(ypic_test, pic_pred)
    results['pic'] = pic_acc
    print(f"PIC accuracy: {pic_acc:.4f}")
    print(classification_report(
        ypic_test, pic_pred, zero_division=0
    ))

    # Save models
    Path("models").mkdir(exist_ok=True)
    model_bundle = {
        'category_clf': cat_clf,
        'priority_clf': pri_clf,
        'pic_clf':      pic_clf,
        'model_name':   MODEL_NAME,
        'training_rows': len(df),
    }
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"\nFinal results:")
    for task, acc in results.items():
        status = "PASS" if acc >= 0.70 else "WARN"
        print(f"  {task:<12} {acc:.4f}  {status}")

    return results


def load_model():
    """Load trained model bundle from disk."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run train_model() first."
            )
        _model = joblib.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    return _model


def predict(text: str) -> dict:
    """
    Predict category, priority, and PIC
    for a ticket text.

    Returns dict with predictions and
    confidence scores (decision function
    distance from boundary — higher =
    more confident).
    """
    model = load_model()
    embedding = get_text_embedding(text)
    X = embedding.reshape(1, -1)

    # Predictions
    category = model['category_clf'].predict(X)[0]
    priority = model['priority_clf'].predict(X)[0]
    pic      = model['pic_clf'].predict(X)[0]

    # Confidence scores via decision function
    # Normalise to 0-1 range using sigmoid
    def sigmoid(x):
        return float(1 / (1 + np.exp(-abs(x))))

    cat_conf = sigmoid(
        model['category_clf']
            .decision_function(X).max()
    )
    pri_conf = sigmoid(
        model['priority_clf']
            .decision_function(X).max()
    )

    return {
        "predicted_category":   category,
        "predicted_priority":   priority,
        "predicted_pic":        pic,
        "confidence_category":  round(cat_conf, 4),
        "confidence_priority":  round(pri_conf, 4),
    }


if __name__ == "__main__":
    train_model()
