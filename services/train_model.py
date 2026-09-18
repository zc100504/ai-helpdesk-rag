"""
Production ML training pipeline for
Desa Punggul ticket triage.

Architecture:
  IndoBERT (indobenchmark/indobert-base-p1)
  Frozen feature extractor → 768-dim embeddings
  3 x LinearSVC classifiers
  (category, priority, PIC)

Tracking:
  MLflow — experiment registry + model versioning
  W&B — visualisation dashboard
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import wandb
from pathlib import Path
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

load_dotenv()
# Note: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are intentionally left as
# whatever .env / the environment already set (default: online). This
# script needs to download IndoBERT on first run, unlike the FastAPI
# server (main.py), which forces offline mode because its models are
# already cached locally.

# MLflow 3.x puts the plain filesystem tracking store ("./mlruns") into
# maintenance mode and raises unless this is set. Kept as a flat
# directory (rather than migrating to a DB backend) so `mlflow ui
# --backend-store-uri mlruns` in the ops docs keeps working unchanged.
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')

# ── Paths ──────────────────────────────
DATA_PATH   = Path("data/training_data.csv")
MODEL_DIR   = Path("models")
MODEL_PATH  = MODEL_DIR / "triage_model.joblib"
MLFLOW_DIR  = Path("mlruns")
PLOT_DIR    = MODEL_DIR / "plots"

# ── Config ─────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
TEST_SIZE      = 0.2
VAL_SIZE       = 0.1
RANDOM_STATE   = 42
CV_FOLDS       = 5
WANDB_PROJECT  = "desa-punggul-triage"

TARGETS = ['category', 'priority', 'pic']


def load_indobert():
    """Load IndoBERT tokenizer and model (frozen)."""
    print("Loading IndoBERT...")
    from transformers import AutoTokenizer, AutoModel
    import torch

    tokenizer = AutoTokenizer.from_pretrained(
        INDOBERT_MODEL)
    model = AutoModel.from_pretrained(
        INDOBERT_MODEL)
    model.eval()

    print(f"IndoBERT loaded: {INDOBERT_MODEL}")
    return tokenizer, model


def get_indobert_embedding(
    texts: list,
    tokenizer,
    model,
    batch_size: int = 32
) -> np.ndarray:
    """
    Generate mean-pooled CLS embeddings
    from IndoBERT for a list of texts.
    Frozen — no gradient computation.
    """
    import torch
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  Embedding batch "
              f"{i//batch_size + 1}/"
              f"{len(texts)//batch_size + 1}...")

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )

        with torch.no_grad():
            output = model(**encoded)

        # Mean pooling over token embeddings
        attention_mask = encoded['attention_mask']
        token_embeddings = output.last_hidden_state
        mask_expanded = attention_mask \
            .unsqueeze(-1) \
            .expand(token_embeddings.size()) \
            .float()
        sum_embeddings = torch.sum(
            token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(
            mask_expanded.sum(1), min=1e-9)
        embeddings = (sum_embeddings / sum_mask) \
            .numpy()

        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)


def plot_confusion_matrix(
    y_true, y_pred, labels,
    title, filename
):
    """Save confusion matrix plot."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred,
                          labels=labels)
    fig, ax = plt.subplots(
        figsize=(max(8, len(labels)//2),
                 max(6, len(labels)//2)))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45,
              cmap='Blues', values_format='d')
    ax.set_title(title)
    plt.tight_layout()
    path = PLOT_DIR / filename
    plt.savefig(path, dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return str(path)


def train_classifier(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    target_name: str,
    run
):
    """
    Train one LinearSVC with:
    - GridSearchCV hyperparameter tuning
    - Stratified 5-fold cross-validation
    - Probability calibration
    - Full metrics logging
    """
    print(f"\n── Training {target_name} ──")

    # GridSearchCV over C values
    param_grid = {'estimator__C': [0.1, 0.5, 1.0, 5.0, 10.0]}
    base_clf = CalibratedClassifierCV(
        LinearSVC(
            max_iter=3000,
            class_weight='balanced',
            random_state=RANDOM_STATE
        )
    )

    grid = GridSearchCV(
        base_clf,
        param_grid,
        cv=StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE
        ),
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=0
    )
    grid.fit(X_train, y_train)
    best_clf = grid.best_estimator_
    best_C = grid.best_params_['estimator__C']
    print(f"  Best C: {best_C}")

    # Cross-validation on full training set
    cv_scores = cross_val_score(
        best_clf, X_train, y_train,
        cv=CV_FOLDS,
        scoring='f1_weighted'
    )
    cv_mean = cv_scores.mean()
    cv_std  = cv_scores.std()
    print(f"  CV F1:  {cv_mean:.4f} ± {cv_std:.4f}")

    # Test set evaluation
    y_pred = best_clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred,
                      average='weighted',
                      zero_division=0)
    print(f"  Test Acc: {acc:.4f} | F1: {f1:.4f}")
    print(classification_report(
        y_test, y_pred, zero_division=0))

    # Validation set evaluation
    val_pred = best_clf.predict(X_val)
    val_f1 = f1_score(
        y_val, val_pred,
        average='weighted',
        zero_division=0)
    print(f"Val F1: {val_f1:.4f}")

    mlflow.log_metric(
        f"{target_name}_val_f1", val_f1)
    wandb.log({
        f"{target_name}/val_f1": val_f1
    })

    # Log to MLflow
    mlflow.log_params({
        f"{target_name}_best_C": best_C,
        f"{target_name}_cv_folds": CV_FOLDS,
    })
    mlflow.log_metrics({
        f"{target_name}_cv_f1_mean": cv_mean,
        f"{target_name}_cv_f1_std":  cv_std,
        f"{target_name}_test_acc":   acc,
        f"{target_name}_test_f1":    f1,
    })

    # Log to W&B
    wandb.log({
        f"{target_name}/best_C":    best_C,
        f"{target_name}/cv_f1":     cv_mean,
        f"{target_name}/cv_f1_std": cv_std,
        f"{target_name}/test_acc":  acc,
        f"{target_name}/test_f1":   f1,
    })

    # Confusion matrix
    labels = sorted(list(set(y_test)))
    cm_path = plot_confusion_matrix(
        y_test, y_pred, labels,
        f"{target_name.title()} Confusion Matrix",
        f"cm_{target_name}.png"
    )
    mlflow.log_artifact(cm_path)
    wandb.log({
        f"{target_name}_confusion_matrix":
            wandb.Image(cm_path)
    })

    return best_clf, {
        'best_C':    best_C,
        'cv_f1':     cv_mean,
        'cv_f1_std': cv_std,
        'test_acc':  acc,
        'test_f1':   f1,
    }


def train():
    """Main training pipeline."""
    MODEL_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)

    # ── Load data ──────────────────────
    print(f"Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset: {len(df)} rows, "
          f"{df['category'].nunique()} categories")

    texts = df['text'].tolist()

    # ── Load IndoBERT ──────────────────
    tokenizer, model = load_indobert()

    # ── Generate embeddings ────────────
    print("\nGenerating IndoBERT embeddings...")
    t0 = time.time()
    X = get_indobert_embedding(
        texts, tokenizer, model)
    embed_time = time.time() - t0
    print(f"Embeddings: {X.shape} "
          f"in {embed_time:.1f}s")

    # ── Train/val/test split ───────────
    # First split: separate test set
    (X_temp, X_test,
     y_cat_temp,  y_cat_test,
     y_pri_temp,  y_pri_test,
     y_pic_temp,  y_pic_test) = train_test_split(
        X,
        df['category'].values,
        df['priority'].values,
        df['pic'].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df['category'].values
    )

    # Second split: separate validation from train
    (X_train, X_val,
     y_cat_train,  y_cat_val,
     y_pri_train,  y_pri_val,
     y_pic_train,  y_pic_val) = train_test_split(
        X_temp,
        y_cat_temp,
        y_pri_temp,
        y_pic_temp,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_cat_temp
    )

    print(f"Train: {len(X_train)} | "
          f"Val: {len(X_val)} | "
          f"Test: {len(X_test)}")

    # ── MLflow experiment ──────────────
    mlflow.set_tracking_uri(str("sqlite:///mlflow.db"))
    mlflow.set_experiment("desa-punggul-triage")

    # ── W&B run ────────────────────────
    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        name=f"indobert-linearsvc-"
             f"{time.strftime('%Y%m%d-%H%M')}",
        config={
            "model":        INDOBERT_MODEL,
            "embedding_dim": X.shape[1],
            "train_size":   len(X_train),
            "val_size":     len(X_val),
            "test_size":    len(X_test),
            "cv_folds":     CV_FOLDS,
            "random_state": RANDOM_STATE,
            "dataset_rows": len(df),
        }
    )

    results = {}
    classifiers = {}

    with mlflow.start_run(
        run_name=f"indobert-"
                 f"{time.strftime('%Y%m%d-%H%M')}"
    ) as run:
        # Log shared params
        mlflow.log_params({
            "model":         INDOBERT_MODEL,
            "embedding_dim": X.shape[1],
            "train_size":    len(X_train),
            "val_size":      len(X_val),
            "test_size":     len(X_test),
            "dataset_rows":  len(df),
            "cv_folds":      CV_FOLDS,
        })

        # Train 3 classifiers
        for target, y_train, y_val, y_test in [
            ('category', y_cat_train, y_cat_val, y_cat_test),
            ('priority', y_pri_train, y_pri_val, y_pri_test),
            ('pic',      y_pic_train, y_pic_val, y_pic_test),
        ]:
            clf, metrics = train_classifier(
                X_train, y_train,
                X_val,   y_val,
                X_test,  y_test,
                target,  run
            )
            classifiers[target] = clf
            results[target]     = metrics

        # ── Save model bundle ──────────
        bundle = {
            'category_clf':  classifiers['category'],
            'priority_clf':  classifiers['priority'],
            'pic_clf':       classifiers['pic'],
            'model_name':    INDOBERT_MODEL,
            'embedding_dim': X.shape[1],
            'training_rows': len(df),
            'trained_at':    time.strftime(
                '%Y-%m-%d %H:%M:%S'),
            'metrics':       results,
        }
        joblib.dump(bundle, MODEL_PATH)
        print(f"\nModel saved: {MODEL_PATH}")

        # Log model to MLflow. Pickle serialization (not the newer
        # default "skops" format) because skops' security audit refuses
        # to trust CalibratedClassifierCV's internal calibration types
        # — this is our own freshly-trained model, not an untrusted
        # file, so that check adds no safety here.
        mlflow.sklearn.log_model(
            classifiers['category'],
            "category_model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE
        )

        # ── Champion/challenger check ──
        prev_path = MODEL_DIR / "triage_model_prev.joblib"
        if prev_path.exists():
            prev = joblib.load(prev_path)
            prev_f1 = prev.get('metrics', {}) \
                .get('category', {}) \
                .get('test_f1', 0)
            new_f1 = results['category']['test_f1']
            if new_f1 > prev_f1:
                print(f"New model BETTER "
                      f"({new_f1:.4f} > {prev_f1:.4f})"
                      f" — deployed")
                mlflow.log_metric(
                    "champion_f1", new_f1)
            else:
                print(f"New model WORSE "
                      f"({new_f1:.4f} < {prev_f1:.4f})"
                      f" — keeping previous")
                joblib.dump(
                    joblib.load(prev_path),
                    MODEL_PATH
                )

        # ── Print final summary ────────
        print("\n" + "="*50)
        print("TRAINING COMPLETE — FINAL RESULTS")
        print("="*50)
        for target, m in results.items():
            status = "PASS" if m['test_f1'] >= 0.70 \
                     else "WARN"
            print(f"{target:<12} "
                  f"CV F1: {m['cv_f1']:.4f}"
                  f"±{m['cv_f1_std']:.4f}  "
                  f"Test F1: {m['test_f1']:.4f}  "
                  f"[{status}]")

        print(f"\nMLflow run ID: {run.info.run_id}")
        print(f"W&B run: {wandb_run.url}")

    wandb_run.finish()
    return results


if __name__ == "__main__":
    results = train()
