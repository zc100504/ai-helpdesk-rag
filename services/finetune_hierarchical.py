"""
Fine-tuned Hierarchical Classification
for Desa Punggul ticket triage.

Architecture:
  Model 1: Fine-tuned IndoBERT for PIC (4 classes)
  Model 2: Fine-tuned IndoBERT for Kasi Pelayanan
           categories (5 classes)
  Model 3: Fine-tuned IndoBERT for Sekretaris Desa
           categories (3 classes)
  
  Kasi Kesejahteraan and Kasi Pemerintahan
  each have only 1 category after consolidation
  so no classifier needed — direct assignment.

Why fine-tuned hierarchical beats alternatives:
  - Fine-tuning: better embeddings than frozen
  - Hierarchical: smaller per-step class count
  - Combined: addresses both root causes
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import wandb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, classification_report,
    accuracy_score, confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

load_dotenv()

# ── Config ─────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
DATA_PATH      = Path("data/training_data.csv")
MODEL_DIR      = Path("models/finetune_hierarchical")
PLOT_DIR       = MODEL_DIR / "plots"
WANDB_PROJECT  = "desa-punggul-triage"
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
VAL_SIZE       = 0.1
PATIENCE       = 2
MAX_EPOCHS     = 10
LR             = 3e-5   # champion config
BATCH_SIZE     = 8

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

# Departments needing a classifier
# (more than 1 category)
NEEDS_CLASSIFIER = {
    dept for dept, cats in PIC_CATEGORIES.items()
    if len(cats) > 1
}


class TicketDataset(Dataset):
    def __init__(self, texts, labels,
                 tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = torch.tensor(
            labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx]
                for k, v in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item


def finetune_one_model(
    run_name,
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    label_names,
    tokenizer,
    device,
    lr=LR,
    batch_size=BATCH_SIZE,
    max_epochs=MAX_EPOCHS,
    patience=PATIENCE,
):
    """
    Fine-tune one IndoBERT classifier.
    Reuses champion config from flat fine-tuning.
    Returns (model, label_encoder, test_f1)
    """
    num_labels = len(label_names)
    le = LabelEncoder()
    le.classes_ = np.array(label_names)

    print(f"\n{'='*45}")
    print(f"Fine-tuning: {run_name}")
    print(f"Classes ({num_labels}): {label_names}")
    print(f"Train: {len(X_train)} | "
          f"Val: {len(X_val)} | "
          f"Test: {len(X_test)}")
    print(f"{'='*45}")

    # Encode labels
    y_train_enc = le.transform(y_train)
    y_val_enc   = le.transform(y_val)
    y_test_enc  = le.transform(y_test)

    # Datasets
    train_ds = TicketDataset(
        X_train, y_train_enc, tokenizer)
    val_ds   = TicketDataset(
        X_val,   y_val_enc,   tokenizer)
    test_ds  = TicketDataset(
        X_test,  y_test_enc,  tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True)
    val_loader   = DataLoader(
        val_ds, batch_size=batch_size)
    test_loader  = DataLoader(
        test_ds, batch_size=batch_size)

    # Model with dropout
    model = AutoModelForSequenceClassification\
        .from_pretrained(
            INDOBERT_MODEL,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
            hidden_dropout_prob=0.3,
            attention_probs_dropout_prob=0.2,
        )
    model.to(device)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr, weight_decay=0.01)
    total_steps  = len(train_loader) * max_epochs
    warmup_steps = min(100, total_steps // 10)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)

    # Training loop with early stopping
    best_val_f1      = 0
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        # Train
        model.train()
        epoch_loss = 0
        for batch in train_loader:
            batch = {k: v.to(device)
                     for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / \
                         len(train_loader)

        # Validate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device)
                         for k, v in batch.items()}
                outputs = model(**batch)
                preds = outputs.logits\
                    .argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(
                    batch['labels'].cpu().numpy())

        val_f1 = f1_score(
            all_labels, all_preds,
            average='weighted', zero_division=0)

        print(f"  Epoch {epoch+1}/{max_epochs} "
              f"Loss: {avg_train_loss:.4f} "
              f"Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
            print(f"  New best val F1: {best_val_f1:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at "
                      f"epoch {epoch+1}")
                break

    # Test evaluation with best model
    model.load_state_dict(best_model_state)
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device)
                     for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits\
                .argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(
                batch['labels'].cpu().numpy())

    test_f1 = f1_score(
        all_labels, all_preds,
        average='weighted', zero_division=0)
    test_acc = accuracy_score(
        all_labels, all_preds)

    print(f"\n  Test F1:  {test_f1:.4f}")
    print(f"  Test Acc: {test_acc:.4f}")
    print(classification_report(
        all_labels, all_preds,
        labels=list(range(num_labels)),
        target_names=label_names,
        zero_division=0))

    # Save confusion matrix
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(
        max(6, num_labels),
        max(5, num_labels)))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names
    ).plot(ax=ax, xticks_rotation=45,
           cmap='Blues', values_format='d')
    ax.set_title(f"{run_name} F1={test_f1:.4f}")
    plt.tight_layout()
    cm_path = PLOT_DIR / f"{run_name}_cm.png"
    plt.savefig(cm_path, dpi=150,
                bbox_inches='tight')
    plt.close()

    return model, le, test_f1, best_val_f1, \
           str(cm_path)


def predict_hierarchical(
    texts, tokenizer, device,
    pic_model, pic_le,
    dept_models,
    max_length=128
):
    """
    Run full hierarchical prediction pipeline.
    Used for final evaluation on test set.
    """
    pic_model.eval()

    # Step 1: predict PIC
    encoded = tokenizer(
        list(texts), padding=True,
        truncation=True, max_length=max_length,
        return_tensors='pt')
    encoded = {k: v.to(device)
               for k, v in encoded.items()}

    with torch.no_grad():
        logits = pic_model(**encoded).logits
    pic_preds_enc = logits.argmax(dim=-1)\
        .cpu().numpy()
    pic_preds = pic_le.inverse_transform(
        pic_preds_enc)

    # Step 2: predict category within PIC
    cat_preds = []
    for i, pic in enumerate(pic_preds):
        cats = PIC_CATEGORIES[pic]
        if len(cats) == 1:
            cat_preds.append(cats[0])
            continue

        dept_model, dept_le = dept_models[pic]
        dept_model.eval()
        enc = tokenizer(
            [texts[i]], padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt')
        enc = {k: v.to(device)
               for k, v in enc.items()}
        with torch.no_grad():
            logits = dept_model(**enc).logits
        pred_enc = logits.argmax(dim=-1)\
            .cpu().numpy()[0]
        cat_preds.append(
            dept_le.inverse_transform([pred_enc])[0])

    return np.array(cat_preds), pic_preds


def train_finetune_hierarchical():
    """Main training pipeline."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from category_mapping import apply_mapping
    except ImportError:
        from services.category_mapping \
            import apply_mapping

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = apply_mapping(df)
    print(f"Dataset: {len(df)} rows")
    print(df['category'].value_counts())

    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'cpu')
    print(f"\nDevice: {device}")

    # ── Load tokenizer ─────────────────
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        INDOBERT_MODEL)

    # ── Split data ─────────────────────
    texts    = df['text'].values
    y_cat    = df['category'].values
    y_pic    = df['pic'].values

    le_cat_full = LabelEncoder()
    le_cat_full.fit(y_cat)

    (texts_temp, texts_test,
     y_cat_temp, y_cat_test,
     y_pic_temp, y_pic_test) = train_test_split(
        texts, y_cat, y_pic,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cat
    )
    (texts_train, texts_val,
     y_cat_train, y_cat_val,
     y_pic_train, y_pic_val) = train_test_split(
        texts_temp, y_cat_temp, y_pic_temp,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_cat_temp
    )

    print(f"Train: {len(texts_train)} | "
          f"Val: {len(texts_val)} | "
          f"Test: {len(texts_test)}")

    # ── MLflow + W&B ───────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(
        "desa-punggul-hierarchical-finetune")

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        name=f"finetune-hierarchical-"
             f"{time.strftime('%Y%m%d-%H%M')}",
        config={
            "model":      INDOBERT_MODEL,
            "lr":         LR,
            "batch_size": BATCH_SIZE,
            "patience":   PATIENCE,
            "architecture": "finetune_hierarchical",
            "train_size": len(texts_train),
            "test_size":  len(texts_test),
        }
    )

    all_metrics = {}

    with mlflow.start_run(
        run_name="finetune-hierarchical"
    ):
        mlflow.log_params({
            "model":        INDOBERT_MODEL,
            "lr":           LR,
            "batch_size":   BATCH_SIZE,
            "patience":     PATIENCE,
            "architecture": "finetune_hierarchical",
        })

        # ────────────────────────────────
        # MODEL 1: Fine-tune for PIC (4 classes)
        # ────────────────────────────────
        pic_labels = sorted(
            list(set(y_pic)))
        pic_model, pic_le, pic_f1, \
            pic_val_f1, pic_cm = \
            finetune_one_model(
                run_name="pic_classifier",
                X_train=texts_train,
                y_train=y_pic_train,
                X_val=texts_val,
                y_val=y_pic_val,
                X_test=texts_test,
                y_test=y_pic_test,
                label_names=pic_labels,
                tokenizer=tokenizer,
                device=device,
            )

        mlflow.log_metrics({
            "pic_val_f1":  pic_val_f1,
            "pic_test_f1": pic_f1,
        })
        mlflow.log_artifact(pic_cm)
        wandb.log({
            "pic_test_f1": pic_f1,
            "pic_cm": wandb.Image(pic_cm),
        })
        all_metrics['pic_f1'] = pic_f1

        # Clear GPU cache
        torch.cuda.empty_cache()

        # ────────────────────────────────
        # MODEL 2+: Fine-tune per department
        # ────────────────────────────────
        dept_models = {}

        for dept, categories in \
                PIC_CATEGORIES.items():
            if len(categories) == 1:
                print(f"\n{dept}: single category "
                      f"— skipping")
                continue

            # Filter to this department only
            train_mask = np.isin(
                y_cat_train, categories)
            val_mask   = np.isin(
                y_cat_val,   categories)
            test_mask  = np.isin(
                y_cat_test,  categories)

            dept_model, dept_le, dept_f1, \
                dept_val_f1, dept_cm = \
                finetune_one_model(
                    run_name=f"dept_{dept.replace(' ','_')}",
                    X_train=texts_train[train_mask],
                    y_train=y_cat_train[train_mask],
                    X_val=texts_val[val_mask],
                    y_val=y_cat_val[val_mask],
                    X_test=texts_test[test_mask],
                    y_test=y_cat_test[test_mask],
                    label_names=categories,
                    tokenizer=tokenizer,
                    device=device,
                )

            dept_models[dept] = (
                dept_model, dept_le)
            all_metrics[f'dept_{dept}_f1'] = \
                dept_f1

            mlflow.log_metrics({
                f"dept_{dept}_val_f1":  dept_val_f1,
                f"dept_{dept}_test_f1": dept_f1,
            })
            mlflow.log_artifact(dept_cm)
            wandb.log({
                f"dept/{dept}/f1": dept_f1,
                f"dept/{dept}/cm":
                    wandb.Image(dept_cm),
            })

            torch.cuda.empty_cache()

        # ────────────────────────────────
        # FULL PIPELINE EVALUATION
        # ────────────────────────────────
        print("\n" + "="*50)
        print("FULL HIERARCHICAL PIPELINE EVALUATION")
        print("="*50)

        cat_preds, pic_preds_eval = \
            predict_hierarchical(
                texts_test, tokenizer, device,
                pic_model, pic_le,
                dept_models,
            )

        final_cat_f1 = f1_score(
            y_cat_test, cat_preds,
            average='weighted', zero_division=0)
        final_cat_acc = accuracy_score(
            y_cat_test, cat_preds)

        print(f"\nFinal Category F1: {final_cat_f1:.4f}")
        print(f"Final Category Acc: {final_cat_acc:.4f}")
        print("\nPer-class breakdown:")
        print(classification_report(
            y_cat_test, cat_preds,
            zero_division=0))

        # ── Complete comparison ────────
        print("\n" + "="*50)
        print("COMPLETE COMPARISON — ALL APPROACHES")
        print("="*50)
        results = {
            "Flat frozen (18cls, 5100 imbal)":  0.52,
            "Flat frozen (10cls, 5100 imbal)":  0.60,
            "Flat fine-tuned (5100 imbal)":     0.7394,
            "Flat frozen (10cls, 10k balanced)": 0.6038,
            "Flat fine-tuned (10k balanced)":   0.7483,
            "Hierarchical frozen (10k balanced)": 0.6528,
            "Hierarchical fine-tuned (10k balanced)":
                final_cat_f1,
        }
        for approach, f1 in results.items():
            marker = " ← CHAMPION" \
                if f1 == max(results.values()) \
                else ""
            print(f"  {approach:<45} "
                  f"F1: {f1:.4f}{marker}")

        # Log everything
        mlflow.log_metrics({
            "final_category_f1":  final_cat_f1,
            "final_category_acc": final_cat_acc,
        })
        wandb.log({
            "final_category_f1":  final_cat_f1,
            "final_category_acc": final_cat_acc,
        })

        # ── Save complete bundle ───────
        bundle = {
            "architecture":   "finetune_hierarchical",
            "pic_model_state": {
                k: v.cpu()
                for k, v in
                pic_model.state_dict().items()
            },
            "pic_le":         pic_le,
            "dept_models": {
                dept: {
                    "model_state": {
                        k: v.cpu()
                        for k, v in m.state_dict().items()
                    },
                    "le": le,
                }
                for dept, (m, le)
                in dept_models.items()
            },
            "pic_categories":  PIC_CATEGORIES,
            "indobert_model":  INDOBERT_MODEL,
            "trained_at":      time.strftime(
                "%Y-%m-%d %H:%M:%S"),
            "metrics": {
                "pic_f1":          pic_f1,
                "final_cat_f1":    final_cat_f1,
                "final_cat_acc":   final_cat_acc,
                **all_metrics,
            }
        }

        bundle_path = MODEL_DIR / \
            "finetune_hierarchical_bundle.pt"
        torch.save(bundle, bundle_path)
        print(f"\nSaved bundle: {bundle_path}")

    wandb_run.finish()
    return final_cat_f1, results


if __name__ == "__main__":
    final_f1, all_results = \
        train_finetune_hierarchical()
    print(f"\nFinal F1: {final_f1:.4f}")
    target = 0.85
    if final_f1 >= target:
        print(f"TARGET {target} REACHED")
    else:
        gap = target - final_f1
        print(f"Gap to target: {gap:.4f}")