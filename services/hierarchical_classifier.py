"""
Hierarchical classification for Desa Punggul
ticket triage.

Architecture:
  Step 1: Predict PIC department (4 classes)
  Step 2: Predict category WITHIN that department
          (max 5 classes instead of 10)

Why this works:
  Flat: choose from 10 categories simultaneously
  Hierarchical: choose department (easy, 4 classes)
                then choose within dept (3-5 classes)

  Prevents cross-department confusion e.g.
  Infrastruktur absorbing Kelembagaan tickets
  (different departments, separated at Step 1)

PIC → Categories mapping:
  Kasi Pelayanan (5 categories):
    Infrastruktur dan Jalan
    Air Bersih dan Sanitasi
    Energi dan Penerangan
    Kawasan Pemukiman
    Lingkungan Hidup

  Kasi Kesejahteraan (1 category):
    Kesehatan dan Kesejahteraan

  Kasi Pemerintahan (1 category):
    Tata Kelola dan Keadilan

  Sekretaris Desa (3 categories):
    Ekonomi dan Koperasi
    Pendidikan dan Pemberdayaan
    Kelembagaan Desa
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import wandb
import torch
from pathlib import Path
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    f1_score, classification_report,
    accuracy_score
)
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

load_dotenv()
os.environ.setdefault('HF_HUB_OFFLINE', '1')

# ── Config ─────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
DATA_PATH      = Path("data/training_data.csv")
MODEL_DIR      = Path("models/hierarchical")
PLOT_DIR       = MODEL_DIR / "plots"
WANDB_PROJECT  = "desa-punggul-triage"
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
VAL_SIZE       = 0.1

# ── PIC → consolidated category mapping ──
PIC_CATEGORIES = {
    "Kasi Pelayanan": [
        "Infrastruktur dan Jalan",
        "Air Bersih dan Sanitasi",
        "Energi dan Penerangan",
        "Kawasan Pemukiman",
        "Lingkungan Hidup",
    ],
    "Kasi Kesejahteraan": [
        "Kesehatan dan Kesejahteraan",
    ],
    "Kasi Pemerintahan": [
        "Tata Kelola dan Keadilan",
    ],
    "Sekretaris Desa": [
        "Ekonomi dan Koperasi",
        "Pendidikan dan Pemberdayaan",
        "Kelembagaan Desa",
    ],
}

# Champion fine-tuning config
CHAMPION_CONFIG = {
    "lr": 3e-5,
    "epochs": 10,
    "batch_size": 8,
}


def get_indobert_embeddings(
    texts, tokenizer, model,
    batch_size=32, device=None
):
    """Generate mean-pooled IndoBERT embeddings."""
    if device is None:
        device = torch.device(
            'cuda' if torch.cuda.is_available()
            else 'cpu')

    model.to(device)
    model.eval()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        encoded = tokenizer(
            batch, padding=True,
            truncation=True, max_length=128,
            return_tensors='pt'
        )
        encoded = {
            k: v.to(device)
            for k, v in encoded.items()
        }
        with torch.no_grad():
            output = model(**encoded)

        mask = encoded['attention_mask'] \
            .unsqueeze(-1) \
            .expand(output.last_hidden_state.size()) \
            .float()
        embeddings = (
            torch.sum(
                output.last_hidden_state * mask, 1) /
            torch.clamp(mask.sum(1), min=1e-9)
        ).cpu().numpy()
        all_embeddings.append(embeddings)

        if (i // batch_size + 1) % 10 == 0:
            print(f"  Embedded {i+len(batch)}"
                  f"/{len(texts)} texts...")

    return np.vstack(all_embeddings)


def train_pic_classifier(
    X_train, y_pic_train,
    X_val,   y_pic_val,
    X_test,  y_pic_test
):
    """
    Train PIC department classifier (Step 1).
    4 classes — easiest problem.
    """
    print("\n── Training PIC classifier (Step 1) ──")

    clf = CalibratedClassifierCV(
        LinearSVC(
            max_iter=3000,
            class_weight='balanced',
            C=1.0,
            random_state=RANDOM_STATE
        )
    )
    clf.fit(X_train, y_pic_train)

    val_f1  = f1_score(y_pic_val,
                       clf.predict(X_val),
                       average='weighted',
                       zero_division=0)
    test_f1 = f1_score(y_pic_test,
                       clf.predict(X_test),
                       average='weighted',
                       zero_division=0)

    print(f"  Val F1:  {val_f1:.4f}")
    print(f"  Test F1: {test_f1:.4f}")
    print(classification_report(
        y_pic_test,
        clf.predict(X_test),
        zero_division=0))

    return clf, test_f1


def train_dept_category_classifier(
    dept_name, categories,
    X_train, y_cat_train,
    X_val,   y_cat_val,
    X_test,  y_cat_test
):
    """
    Train category classifier for one department.
    Filters data to only this department's categories.
    """
    print(f"\n── {dept_name} category classifier ──")
    print(f"   Categories: {categories}")

    # If only 1 category in dept — no classifier needed
    if len(categories) == 1:
        print(f"   Single category — no classifier needed")
        return None, 1.0

    # Filter to this department's categories
    train_mask = np.isin(y_cat_train, categories)
    val_mask   = np.isin(y_cat_val,   categories)
    test_mask  = np.isin(y_cat_test,  categories)

    X_tr = X_train[train_mask]
    y_tr = y_cat_train[train_mask]
    X_v  = X_val[val_mask]
    y_v  = y_cat_val[val_mask]
    X_te = X_test[test_mask]
    y_te = y_cat_test[test_mask]

    print(f"   Train: {len(X_tr)} | "
          f"Val: {len(X_v)} | "
          f"Test: {len(X_te)}")

    if len(X_tr) == 0:
        print(f"   No training data — skipping")
        return None, 0.0

    clf = CalibratedClassifierCV(
        LinearSVC(
            max_iter=3000,
            class_weight='balanced',
            C=1.0,
            random_state=RANDOM_STATE
        )
    )
    clf.fit(X_tr, y_tr)

    if len(X_te) > 0:
        test_f1 = f1_score(
            y_te, clf.predict(X_te),
            average='weighted',
            zero_division=0)
        print(f"   Test F1: {test_f1:.4f}")
        print(classification_report(
            y_te, clf.predict(X_te),
            zero_division=0))
    else:
        test_f1 = 0.0

    return clf, test_f1


def evaluate_hierarchical(
    X_test,
    y_cat_test, y_pic_test,
    pic_clf, dept_clfs,
    le_cat, le_pic
):
    """
    Evaluate full hierarchical pipeline:
    Step 1: predict PIC
    Step 2: predict category within predicted PIC
    """
    print("\n── Hierarchical pipeline evaluation ──")

    # Step 1: predict PIC
    pic_preds_encoded = pic_clf.predict(X_test)
    pic_preds = le_pic.inverse_transform(
        pic_preds_encoded)

    # Step 2: predict category within predicted PIC
    cat_preds = []
    for i, pic in enumerate(pic_preds):
        dept_clf = dept_clfs.get(pic)
        if dept_clf is None:
            # Single category dept — use the only category
            cats = PIC_CATEGORIES[pic]
            cat_preds.append(cats[0])
        else:
            pred_encoded = dept_clf.predict(
                X_test[i:i+1])[0]
            cat_preds.append(pred_encoded)

    cat_preds = np.array(cat_preds)

    # Evaluate
    cat_f1 = f1_score(
        y_cat_test, cat_preds,
        average='weighted',
        zero_division=0)
    cat_acc = accuracy_score(y_cat_test, cat_preds)

    print(f"Category F1 (hierarchical): {cat_f1:.4f}")
    print(f"Category Acc:               {cat_acc:.4f}")
    print("\nPer-class breakdown:")
    print(classification_report(
        y_cat_test, cat_preds,
        zero_division=0))

    return cat_f1


def train_hierarchical():
    """Main hierarchical training pipeline."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────
    # Works for `python -m services.hierarchical_classifier`
    # and `python services/hierarchical_classifier.py`
    try:
        from services.category_mapping import apply_mapping
    except ModuleNotFoundError:
        from category_mapping import apply_mapping

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = apply_mapping(df)
    print(f"Dataset: {len(df)} rows, "
          f"{df['category'].nunique()} categories")

    texts    = df['text'].tolist()
    y_cat    = df['category'].values
    y_pic    = df['pic'].values

    # ── Encode labels ──────────────────
    le_cat = LabelEncoder()
    le_pic = LabelEncoder()
    y_cat_enc = le_cat.fit_transform(y_cat)
    y_pic_enc = le_pic.fit_transform(y_pic)

    print(f"Categories: {list(le_cat.classes_)}")
    print(f"PICs: {list(le_pic.classes_)}")

    # ── Split data ─────────────────────
    (X_temp, X_test,
     y_cat_temp, y_cat_test,
     y_pic_temp, y_pic_test) = train_test_split(
        texts, y_cat_enc, y_pic_enc,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cat_enc
    )
    (X_train, X_val,
     y_cat_train, y_cat_val,
     y_pic_train, y_pic_val) = train_test_split(
        X_temp, y_cat_temp, y_pic_temp,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_cat_temp
    )
    print(f"Train: {len(X_train)} | "
          f"Val: {len(X_val)} | "
          f"Test: {len(X_test)}")

    # ── Generate IndoBERT embeddings ───
    print("\nLoading IndoBERT...")
    from transformers import AutoModel
    tokenizer = AutoTokenizer.from_pretrained(
        INDOBERT_MODEL)
    bert_model = AutoModel.from_pretrained(
        INDOBERT_MODEL)

    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'cpu')
    print(f"Device: {device}")

    print("Generating embeddings...")
    all_texts = X_train + X_val + list(X_test)
    all_embeddings = get_indobert_embeddings(
        all_texts, tokenizer, bert_model,
        batch_size=32, device=device)

    n_train = len(X_train)
    n_val   = len(X_val)
    X_train_emb = all_embeddings[:n_train]
    X_val_emb   = all_embeddings[n_train:n_train+n_val]
    X_test_emb  = all_embeddings[n_train+n_val:]

    # Convert test labels back to strings
    y_cat_test_str = le_cat.inverse_transform(
        y_cat_test)
    y_pic_test_str = le_pic.inverse_transform(
        y_pic_test)

    # ── MLflow + W&B ───────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("desa-punggul-hierarchical")

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        name=f"hierarchical-"
             f"{time.strftime('%Y%m%d-%H%M')}",
        config={
            "model": INDOBERT_MODEL,
            "architecture": "hierarchical",
            "train_size": len(X_train),
            "test_size": len(X_test),
        }
    )

    with mlflow.start_run(
        run_name="hierarchical-classifier"
    ):
        # ── Step 1: PIC classifier ─────
        # y_pic_train is aligned with X_train_emb
        # (same shuffled split) — do NOT index df
        pic_clf, pic_f1 = train_pic_classifier(
            X_train_emb, y_pic_train,
            X_val_emb,   y_pic_val,
            X_test_emb,  y_pic_test
        )

        mlflow.log_metric("pic_test_f1", pic_f1)
        wandb.log({"pic_test_f1": pic_f1})

        # ── Step 2: per-dept classifiers ──
        dept_clfs   = {}
        dept_f1s    = {}
        cat_test_str = le_cat.inverse_transform(
            y_cat_test)
        cat_train_str = le_cat.inverse_transform(
            y_cat_train)
        cat_val_str   = le_cat.inverse_transform(
            y_cat_val)

        for dept, categories in \
                PIC_CATEGORIES.items():
            clf, f1 = \
                train_dept_category_classifier(
                    dept, categories,
                    X_train_emb, cat_train_str,
                    X_val_emb,   cat_val_str,
                    X_test_emb,  cat_test_str
                )
            dept_clfs[dept] = clf
            dept_f1s[dept]  = f1
            mlflow.log_metric(
                f"dept_{dept.replace(' ','_')}_f1",
                f1)
            wandb.log({f"dept/{dept}": f1})

        # ── Full pipeline evaluation ───
        hier_cat_f1 = evaluate_hierarchical(
            X_test_emb,
            cat_test_str, y_pic_test_str,
            pic_clf, dept_clfs,
            le_cat, le_pic
        )

        mlflow.log_metric(
            "hierarchical_category_f1", hier_cat_f1)
        wandb.log({
            "hierarchical_category_f1": hier_cat_f1
        })

        # ── Save model bundle ──────────
        bundle = {
            'architecture':  'hierarchical',
            'pic_clf':        pic_clf,
            'dept_clfs':      dept_clfs,
            'le_cat':         le_cat,
            'le_pic':         le_pic,
            'pic_categories': PIC_CATEGORIES,
            'model_name':     INDOBERT_MODEL,
            'trained_at':     time.strftime(
                '%Y-%m-%d %H:%M:%S'),
            'pic_f1':         pic_f1,
            'hierarchical_category_f1': hier_cat_f1,
        }
        model_path = MODEL_DIR / \
            "hierarchical_model.joblib"
        joblib.dump(bundle, model_path)
        print(f"\nSaved: {model_path}")

        # ── Compare with flat baseline ─
        print("\n" + "="*50)
        print("COMPARISON")
        print("="*50)
        print(f"Flat baseline (frozen):    0.6038")
        print(f"Flat fine-tuned champion:  0.7483")
        print(f"Hierarchical (frozen):     "
              f"{hier_cat_f1:.4f}")

        mlflow.log_metrics({
            "flat_baseline_f1":  0.6038,
            "flat_finetune_f1":  0.7483,
            "hierarchical_f1":   hier_cat_f1,
        })

    wandb_run.finish()
    return hier_cat_f1, bundle


if __name__ == "__main__":
    result_f1, bundle = train_hierarchical()
    print(f"\nFinal hierarchical F1: {result_f1:.4f}")
