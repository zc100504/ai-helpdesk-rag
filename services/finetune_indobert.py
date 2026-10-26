"""
IndoBERT fine-tuning for Desa Punggul
ticket triage with hyperparameter comparison.

Runs 5 configurations, tracks all in MLflow
and W&B, selects champion model by best F1.
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.pytorch
import wandb
import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset, DataLoader
)
from pathlib import Path
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

load_dotenv()
# MLflow 3.x puts the plain filesystem tracking store into maintenance
# mode; this script uses the sqlite backend (also set via
# MLFLOW_TRACKING_URI in .env) so that isn't an issue here, but keep
# the opt-out set defensively in case set_tracking_uri below is ever
# pointed back at a flat directory.
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')

# ── Config ─────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
DATA_PATH      = Path("data/training_data.csv")
MODEL_DIR      = Path("models")
PLOT_DIR       = MODEL_DIR / "finetune_plots"
WANDB_PROJECT  = "desa-punggul-triage"
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
VAL_SIZE       = 0.1  # 10% of train for validation

# ── Hyperparameter configurations ──────
# New round: runs 1-8 (frozen-split, no dropout/early stopping) are
# already completed and recorded in models/finetune_all_results.json.
# This round adds dropout + early stopping (see PATIENCE/MAX_EPOCHS in
# train_one_config) and the larger 5000-row dataset, so "epochs" here
# is a ceiling — early stopping will typically halt runs well before
# it, which is why every config below can afford epochs=10.
HYPERPARAMETER_CONFIGS = [
    {"lr": 2e-5, "epochs": 10,
     "batch_size": 8, "name": "ft_run1_lr2e5"},
    {"lr": 3e-5, "epochs": 10,
     "batch_size": 8, "name": "ft_run2_lr3e5"},
    {"lr": 5e-5, "epochs": 10,
     "batch_size": 8, "name": "ft_run3_lr5e5"},
    {"lr": 2e-5, "epochs": 10,
     "batch_size": 16, "name": "ft_run4_lr2e5_b16"},
    {"lr": 3e-5, "epochs": 10,
     "batch_size": 16, "name": "ft_run5_lr3e5_b16"},
]

# All 5 configs above are new this round — merged with the persisted
# run1-8 history (by run_name) for champion selection across everything.
NEW_CONFIGS = HYPERPARAMETER_CONFIGS

ALL_RESULTS_PATH = MODEL_DIR / "finetune_all_results.json"

# Target: category classification only
# (most challenging, 10 classes after merging)
TARGET = "category"


class TicketDataset(Dataset):
    """PyTorch dataset for ticket text."""
    def __init__(self, texts, labels,
                 tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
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
        item = {
            k: v[idx]
            for k, v in self.encodings.items()
        }
        item['labels'] = self.labels[idx]
        return item


def plot_training_curves(
    train_losses, val_losses,
    val_f1s, run_name
):
    """Save training curve plots."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2,
                                    figsize=(12, 4))

    ax1.plot(train_losses, label='Train Loss',
             color='#1D9E75')
    ax1.plot(val_losses, label='Val Loss',
             color='#EA4335')
    ax1.set_title(f'Loss — {run_name}')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(val_f1s, label='Val F1',
             color='#4285F4', marker='o')
    ax2.set_title(f'Validation F1 — {run_name}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylim(0, 1)
    ax2.legend()

    plt.tight_layout()
    path = PLOT_DIR / f"{run_name}_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def train_one_config(
    config,
    X_train_texts, y_train,
    X_val_texts,   y_val,
    X_test_texts,  y_test,
    tokenizer, num_labels,
    label_encoder
):
    """Train one hyperparameter configuration."""
    PATIENCE = 2  # stop if no improvement for 2 epochs
    MAX_EPOCHS = 10  # hard ceiling

    run_name = config['name']
    lr         = config['lr']
    epochs     = config['epochs']
    batch_size = config['batch_size']

    print(f"\n{'='*50}")
    print(f"Training: {run_name}")
    print(f"lr={lr} | epochs={epochs} | "
          f"batch={batch_size}")
    print(f"{'='*50}")

    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'cpu')
    print(f"Device: {device}")

    # ── Datasets ──────────────────────
    train_dataset = TicketDataset(
        X_train_texts, y_train,
        tokenizer)
    val_dataset = TicketDataset(
        X_val_texts, y_val,
        tokenizer)
    test_dataset = TicketDataset(
        X_test_texts, y_test,
        tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size)

    # ── Model ─────────────────────────
    model = AutoModelForSequenceClassification \
        .from_pretrained(
            INDOBERT_MODEL,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
            hidden_dropout_prob=0.3,
            attention_probs_dropout_prob=0.2,
        )
    model.to(device)

    # ── Optimizer + Scheduler ─────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01
    )
    total_steps = len(train_loader) * epochs
    warmup_steps = min(100, total_steps // 10)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # ── MLflow + W&B ──────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(
        "desa-punggul-finetune")

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        config={
            "model":      INDOBERT_MODEL,
            "lr":         lr,
            "epochs":     epochs,
            "batch_size": batch_size,
            "num_labels": num_labels,
            "warmup_steps": warmup_steps,
            "device":     str(device),
        },
        reinit=True
    )

    train_losses = []
    val_losses   = []
    val_f1s      = []
    best_val_f1  = 0
    best_model_state = None
    epochs_no_improve = 0

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "lr":         lr,
            "epochs":     epochs,
            "batch_size": batch_size,
            "num_labels": num_labels,
            "model":      INDOBERT_MODEL,
        })

        # ── Training loop ──────────────
        for epoch in range(config.get('epochs', MAX_EPOCHS)):
            # Train
            model.train()
            epoch_loss = 0
            for batch in train_loader:
                batch = {
                    k: v.to(device)
                    for k, v in batch.items()
                }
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
            train_losses.append(avg_train_loss)

            # Validate
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: v.to(device)
                        for k, v in batch.items()
                    }
                    outputs = model(**batch)
                    val_loss += outputs.loss.item()
                    preds = outputs.logits \
                        .argmax(dim=-1) \
                        .cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(
                        batch['labels']
                        .cpu().numpy())

            avg_val_loss = val_loss / \
                           len(val_loader)
            val_losses.append(avg_val_loss)
            val_f1 = f1_score(
                all_labels, all_preds,
                average='weighted',
                zero_division=0)
            val_f1s.append(val_f1)

            print(f"  Epoch {epoch+1}/{epochs} — "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"Val F1: {val_f1:.4f}")

            # Log per epoch
            mlflow.log_metrics({
                "train_loss": avg_train_loss,
                "val_loss":   avg_val_loss,
                "val_f1":     val_f1,
            }, step=epoch)
            wandb.log({
                "train_loss": avg_train_loss,
                "val_loss":   avg_val_loss,
                "val_f1":     val_f1,
                "epoch":      epoch + 1,
            })

            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = {
                    k: v.cpu().clone()
                    for k, v in
                    model.state_dict().items()
                }
                epochs_no_improve = 0
                print(f"  New best val F1: "
                      f"{best_val_f1:.4f}")
            else:
                epochs_no_improve += 1
                print(f"  No improvement "
                      f"({epochs_no_improve}/{PATIENCE})")
                if epochs_no_improve >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        actual_epochs = epoch + 1
        mlflow.log_metric("actual_epochs", actual_epochs)
        wandb.log({"actual_epochs": actual_epochs})
        print(f"  Stopped at epoch {actual_epochs}")

        # ── Test evaluation ────────────
        # Load best model state
        model.load_state_dict(best_model_state)
        model.to(device)
        model.eval()

        all_preds  = []
        all_labels = []
        with torch.no_grad():
            for batch in test_loader:
                batch = {
                    k: v.to(device)
                    for k, v in batch.items()
                }
                outputs = model(**batch)
                preds = outputs.logits \
                    .argmax(dim=-1) \
                    .cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(
                    batch['labels']
                    .cpu().numpy())

        test_f1  = f1_score(
            all_labels, all_preds,
            average='weighted',
            zero_division=0)
        test_acc = np.mean(
            np.array(all_preds) ==
            np.array(all_labels))

        print(f"\n  Test F1:  {test_f1:.4f}")
        print(f"  Test Acc: {test_acc:.4f}")
        print(classification_report(
            all_labels, all_preds,
            labels=list(range(num_labels)),
            target_names=label_encoder.classes_,
            zero_division=0))

        # Log final metrics
        mlflow.log_metrics({
            "test_f1":       test_f1,
            "test_acc":      test_acc,
            "best_val_f1":   best_val_f1,
        })
        wandb.log({
            "test_f1":     test_f1,
            "test_acc":    test_acc,
            "best_val_f1": best_val_f1,
        })

        # ── Confusion matrix ───────────
        cm_path = PLOT_DIR / \
            f"{run_name}_cm.png"
        labels_decoded = label_encoder \
            .inverse_transform(
                sorted(set(all_labels)))
        cm = confusion_matrix(
            all_labels, all_preds)
        fig, ax = plt.subplots(
            figsize=(12, 10))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels_decoded)
        disp.plot(ax=ax,
                  xticks_rotation=45,
                  cmap='Blues',
                  values_format='d')
        ax.set_title(
            f"Confusion Matrix — {run_name}\n"
            f"Test F1: {test_f1:.4f}")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=150,
                    bbox_inches='tight')
        plt.close()
        mlflow.log_artifact(str(cm_path))
        wandb.log({
            "confusion_matrix":
                wandb.Image(str(cm_path))
        })

        # ── Training curves ────────────
        curve_path = plot_training_curves(
            train_losses, val_losses,
            val_f1s, run_name)
        mlflow.log_artifact(curve_path)
        wandb.log({
            "training_curves":
                wandb.Image(curve_path)
        })

        mlflow.log_artifact(
            str(DATA_PATH))

    wandb_run.finish()

    # Save model for this run
    run_model_path = MODEL_DIR / \
        f"indobert_{run_name}.pt"
    torch.save({
        'model_state_dict': best_model_state,
        'label_encoder':    label_encoder,
        'num_labels':       num_labels,
        'config':           config,
        'test_f1':          test_f1,
        'best_val_f1':      best_val_f1,
    }, run_model_path)
    print(f"  Saved: {run_model_path}")

    return {
        'run_name':    run_name,
        'config':      config,
        'test_f1':     test_f1,
        'best_val_f1': best_val_f1,
        'model_path':  str(run_model_path),
    }


def run_all_configs(configs_to_run=None):
    """
    Train each config in `configs_to_run` (default: every config in
    HYPERPARAMETER_CONFIGS) and select a champion across those results
    plus any prior results already recorded in ALL_RESULTS_PATH — so
    re-running with a subset of new configs still compares against
    runs from earlier sessions instead of only the ones just trained.
    """
    if configs_to_run is None:
        configs_to_run = HYPERPARAMETER_CONFIGS

    MODEL_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)

    # ── Load and prepare data ──────────
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Apply category consolidation
    from category_mapping import apply_mapping
    df = apply_mapping(df)
    print(f"Categories after merging: "
          f"{df['category'].nunique()}")
    print(df['category'].value_counts())

    # Encode labels
    le = LabelEncoder()
    df['label'] = le.fit_transform(
        df['category'])
    num_labels = len(le.classes_)
    print(f"\nNum classes: {num_labels}")
    print(f"Classes: {list(le.classes_)}")

    # Split: 70% train, 10% val, 20% test
    X_temp, X_test, y_temp, y_test = \
        train_test_split(
            df['text'].tolist(),
            df['label'].values,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df['label'].values
        )
    X_train, X_val, y_train, y_val = \
        train_test_split(
            X_temp, y_temp,
            test_size=VAL_SIZE / (1 - TEST_SIZE),
            random_state=RANDOM_STATE,
            stratify=y_temp
        )
    print(f"\nTrain: {len(X_train)} | "
          f"Val: {len(X_val)} | "
          f"Test: {len(X_test)}")

    # Load tokenizer once (shared)
    print(f"\nLoading tokenizer: {INDOBERT_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(
        INDOBERT_MODEL)

    # ── Run configs ────────────────────
    new_results = []
    for config in configs_to_run:
        result = train_one_config(
            config,
            X_train, y_train,
            X_val,   y_val,
            X_test,  y_test,
            tokenizer, num_labels, le
        )
        new_results.append(result)

        # Clear GPU cache between runs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Merge with prior results ───────
    # Runs from earlier invocations of this script are persisted in
    # ALL_RESULTS_PATH so a later call with a smaller configs_to_run
    # (e.g. just 3 new configs) still selects a champion across every
    # run that's been done to date, not only the ones just trained.
    prior_results = []
    if ALL_RESULTS_PATH.exists():
        with open(ALL_RESULTS_PATH) as f:
            prior_results = json.load(f)

    new_run_names = {r['run_name'] for r in new_results}
    all_results = [
        r for r in prior_results
        if r['run_name'] not in new_run_names
    ] + new_results

    with open(ALL_RESULTS_PATH, 'w') as f:
        json.dump(all_results, f, indent=2)

    # ── Champion selection ─────────────
    print("\n" + "="*50)
    print("ALL RUNS COMPLETE — CHAMPION SELECTION")
    print("="*50)

    champion = max(all_results,
                   key=lambda x: x['test_f1'])

    print(f"\nAll results ({len(all_results)} runs total):")
    for r in sorted(all_results,
                    key=lambda x: x['test_f1'],
                    reverse=True):
        marker = " <- CHAMPION" \
            if r == champion else ""
        print(f"  {r['run_name']:<30} "
              f"Val F1: {r['best_val_f1']:.4f} | "
              f"Test F1: {r['test_f1']:.4f}"
              f"{marker}")

    # Save champion info
    champion_path = MODEL_DIR / \
        "champion_finetune.json"
    with open(champion_path, 'w') as f:
        json.dump(champion, f, indent=2)
    print(f"\nChampion: {champion['run_name']}")
    print(f"Test F1:  {champion['test_f1']:.4f}")
    print(f"Model:    {champion['model_path']}")

    return champion, all_results


if __name__ == "__main__":
    champion, all_results = run_all_configs(
        configs_to_run=NEW_CONFIGS)
