"""
Retraining pipeline for Desa Punggul ML triage.

Exports human-validated tickets from Supabase, combines them with the
synthetic dataset, retrains the category and priority classifiers with
the champion config, and promotes the challenger only if it beats the
current champion on the SAME held-out test set.

Uses BOTH approved and overridden tickets:
  approved:   predicted_* values are confirmed correct labels
  overridden: admin_* values are the corrected labels

Evaluation design (why it is fair):
  - The synthetic test split is rebuilt exactly as finetune_indobert.py /
    finetune_priority.py built it (same CSV, mapping, stratify, seed), so
    the current champion never saw those rows during training.
  - Real tickets are split into train/val/test BEFORE the 3x weighting,
    so no real ticket appears in both train and test.
  - Challenger and champion are both scored on synthetic_test + real_test.

Deployment never overwrites a model file: new checkpoints live in
models/retrain_history/, and promotion rewrites the champion JSON (after
backing it up) which ml_service reads on its next load.
"""

import json
import shutil
import time
import threading
import traceback
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from services import ml_service
from services.category_mapping import (
    CATEGORY_MAPPING,
    CONSOLIDATED_PIC_MAPPING,
)

load_dotenv()

# ── Config ─────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
SYNTHETIC_PATH = Path("data/training_data.csv")
RETRAIN_DIR    = Path("models/retrain_history")
RETRAIN_LOG    = RETRAIN_DIR / "retrain_log.json"

CHAMPION_JSONS = {
    'category': ml_service.CATEGORY_CHAMPION_JSON,
    'priority': ml_service.PRIORITY_CHAMPION_JSON,
}

# Champion config (ft_run1_lr2e5 / pri_run1_lr2e5_b8 — both lr=2e-5, b=8)
CHAMPION_LR         = 2e-5
CHAMPION_BATCH      = 8
CHAMPION_MAX_EPOCHS = 10
CHAMPION_PATIENCE   = 2
MIN_REAL_TICKETS    = 50  # minimum before retraining

# Must match the fine-tuning scripts so the synthetic split is identical
RANDOM_STATE = 42
TEST_SIZE    = 0.2
VAL_SIZE     = 0.1
MAX_LENGTH   = 128

# Real training rows are duplicated this many times (train split only)
REAL_DATA_WEIGHT = 3

CONSOLIDATED_CATEGORIES = set(CONSOLIDATED_PIC_MAPPING)
VALID_PRIORITIES = {'darurat', 'tinggi', 'sedang', 'rendah'}

# Only one retrain at a time — two would fight over the GPU
_retrain_lock = threading.Lock()


class TicketDataset(Dataset):
    """Same pre-tokenised dataset as the fine-tuning scripts."""
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item


# ── Data ───────────────────────────────

def to_consolidated(category):
    """
    Map a stored category to one of the 9 consolidated names.
    Old 18-category names (tickets labelled before consolidation) go
    through CATEGORY_MAPPING; names that are already consolidated pass
    through unchanged. category_mapping.apply_mapping can't be used
    here because it only knows the old names and would drop every
    ticket labelled by the current model or the new admin dropdown.
    """
    if category in CONSOLIDATED_CATEGORIES:
        return category
    return CATEGORY_MAPPING.get(category)


# Text is subject + ' ' + description because that is exactly what
# Laravel's TicketController sends to /predict.
_LABELLED_TICKETS_SQL = """
    SELECT
        CONCAT_WS(' ', t.subject, t.description) AS text,
        CASE WHEN mp.status = 'overridden'
             THEN COALESCE(mp.admin_category, mp.predicted_category)
             ELSE mp.predicted_category
        END AS category,
        CASE WHEN mp.status = 'overridden'
             THEN COALESCE(mp.admin_priority, mp.predicted_priority)
             ELSE mp.predicted_priority
        END AS priority,
        mp.status
    FROM tickets t
    JOIN ml_predictions mp ON mp.ticket_id = t.id
    WHERE mp.status IN ('approved', 'overridden')
      AND t.description IS NOT NULL
      AND LENGTH(t.description) >= 10
    ORDER BY mp.updated_at DESC
"""


def _engine(db_url: str):
    import sqlalchemy as sa
    return sa.create_engine(db_url, pool_pre_ping=True)


def count_labelled_tickets(db_url: str) -> dict:
    """Cheap count for /retrain/status — no training data pulled."""
    import sqlalchemy as sa
    with _engine(db_url).connect() as conn:
        rows = conn.execute(sa.text("""
            SELECT status, COUNT(*) FROM ml_predictions
            WHERE status IN ('approved', 'overridden')
            GROUP BY status
        """)).fetchall()
    counts = {status: n for status, n in rows}
    return {
        'approved':   counts.get('approved', 0),
        'overridden': counts.get('overridden', 0),
        'total':      sum(counts.values()),
    }


def export_real_tickets(db_url: str) -> pd.DataFrame:
    """Export human-validated tickets, labels mapped to the 9 categories."""
    with _engine(db_url).connect() as conn:
        df = pd.read_sql(_LABELLED_TICKETS_SQL, conn)

    print(f"[Retrain] Exported {len(df)} real tickets "
          f"(approved={int((df['status'] == 'approved').sum())}, "
          f"overridden={int((df['status'] == 'overridden').sum())})")

    df['category'] = df['category'].map(to_consolidated)
    df.loc[~df['priority'].isin(VALID_PRIORITIES), 'priority'] = None

    dropped = df['category'].isna() | df['priority'].isna()
    if dropped.any():
        print(f"[Retrain] Dropped {int(dropped.sum())} tickets with "
              "unknown/missing category or priority")
    df = df[~dropped][['text', 'category', 'priority']] \
        .reset_index(drop=True)

    print(f"[Retrain] Usable real tickets: {len(df)}")
    print(f"  Categories: {df['category'].value_counts().to_dict()}")
    return df


def synthetic_splits(target_col: str):
    """
    Rebuild the synthetic train/val/test split exactly as the
    fine-tuning scripts did for this target, so the champion's test
    rows are the same rows here.
    """
    df = pd.read_csv(SYNTHETIC_PATH)
    df['category'] = df['category'].map(to_consolidated)
    df = df.dropna(subset=[target_col])[['text', 'category', 'priority']]

    temp, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=df[target_col])
    train, val = train_test_split(
        temp, test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE, stratify=temp[target_col])
    return train, val, test


def real_splits(real_df: pd.DataFrame, target_col: str):
    """
    Split real tickets 70/10/20 before any weighting. Stratify when
    every class has enough rows; small or skewed real data falls back
    to a plain random split.
    """
    def split(df, size):
        try:
            return train_test_split(
                df, test_size=size, random_state=RANDOM_STATE,
                stratify=df[target_col])
        except ValueError:
            return train_test_split(
                df, test_size=size, random_state=RANDOM_STATE)

    temp, test = split(real_df, TEST_SIZE)
    train, val = split(temp, VAL_SIZE / (1 - TEST_SIZE))
    return train, val, test


def build_datasets(real_df: pd.DataFrame, target_col: str) -> dict:
    """Combine synthetic + real splits; weight real rows in train only."""
    syn_train, syn_val, syn_test = synthetic_splits(target_col)
    real_train, real_val, real_test = real_splits(real_df, target_col)

    train = pd.concat(
        [syn_train] + [real_train] * REAL_DATA_WEIGHT,
        ignore_index=True,
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    val  = pd.concat([syn_val, real_val], ignore_index=True)
    test = pd.concat([syn_test, real_test], ignore_index=True)

    print(f"[Retrain] {target_col} split: "
          f"train={len(train)} (real {len(real_train)} x{REAL_DATA_WEIGHT}) "
          f"val={len(val)} (real {len(real_val)}) "
          f"test={len(test)} (real {len(real_test)})")
    return {'train': train, 'val': val, 'test': test,
            'real_test': real_test}


# ── Training / evaluation ──────────────

def predict_labels(model, label_encoder, texts, tokenizer,
                   device, batch_size=32) -> list:
    """Batch inference returning string labels."""
    model.eval()
    preds = []
    texts = list(texts)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[i:i + batch_size],
                padding=True, truncation=True,
                max_length=MAX_LENGTH, return_tensors='pt')
            encoded = {k: v.to(device) for k, v in encoded.items()}
            preds.extend(
                model(**encoded).logits.argmax(-1).cpu().numpy())
    return list(label_encoder.inverse_transform(preds))


def weighted_f1(y_true, y_pred) -> float:
    return float(f1_score(
        y_true, y_pred, average='weighted', zero_division=0))


def finetune_model(data: dict, target_col: str, run_name: str) -> dict:
    """
    Fine-tune IndoBERT with the champion config (same model setup,
    optimiser, scheduler and early stopping as finetune_indobert.py).
    Saves the best checkpoint to RETRAIN_DIR in the same bundle format.
    """
    device = ml_service.device
    tokenizer = ml_service.get_tokenizer()

    le = LabelEncoder()
    le.fit(pd.concat([data['train'], data['val'], data['test']])[target_col])
    num_labels = len(le.classes_)
    print(f"[Retrain] Training {target_col} on {device} — "
          f"{num_labels} classes: {list(le.classes_)}")

    train_loader = DataLoader(
        TicketDataset(data['train']['text'],
                      le.transform(data['train'][target_col]), tokenizer),
        batch_size=CHAMPION_BATCH, shuffle=True)
    val_loader = DataLoader(
        TicketDataset(data['val']['text'],
                      le.transform(data['val'][target_col]), tokenizer),
        batch_size=CHAMPION_BATCH)

    model = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT_MODEL,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        hidden_dropout_prob=0.3,
        attention_probs_dropout_prob=0.2,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CHAMPION_LR, weight_decay=0.01)
    total_steps = len(train_loader) * CHAMPION_MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(100, total_steps // 10),
        num_training_steps=total_steps)

    best_val_f1 = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(CHAMPION_MAX_EPOCHS):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                preds.extend(
                    model(**batch).logits.argmax(-1).cpu().numpy())
                labels.extend(batch['labels'].cpu().numpy())
        val_f1 = weighted_f1(labels, preds)
        print(f"  Epoch {epoch + 1}/{CHAMPION_MAX_EPOCHS} "
              f"Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= CHAMPION_PATIENCE:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    test_pred = predict_labels(
        model, le, data['test']['text'], tokenizer, device)
    test_f1 = weighted_f1(data['test'][target_col], test_pred)
    real_test_f1 = None
    if len(data['real_test']):
        n_real = len(data['real_test'])
        real_test_f1 = weighted_f1(
            data['test'][target_col].iloc[-n_real:], test_pred[-n_real:])
    print(f"[Retrain] {target_col} challenger test F1: {test_f1:.4f}")

    RETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = RETRAIN_DIR / f"{run_name}_{timestamp}.pt"
    config = {'lr': CHAMPION_LR, 'batch_size': CHAMPION_BATCH,
              'epochs': CHAMPION_MAX_EPOCHS, 'patience': CHAMPION_PATIENCE,
              'real_data_weight': REAL_DATA_WEIGHT}
    torch.save({
        'model_state_dict': best_state,
        'label_encoder':    le,
        'num_labels':       num_labels,
        'config':           config,
        'test_f1':          test_f1,
        'best_val_f1':      best_val_f1,
        'trained_at':       timestamp,
        'target_col':       target_col,
    }, model_path)
    print(f"[Retrain] Saved {model_path}")

    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'run_name':     f"{run_name}_{timestamp}",
        'model_path':   model_path.as_posix(),
        'test_f1':      test_f1,
        'real_test_f1': real_test_f1,
        'best_val_f1':  best_val_f1,
        'timestamp':    timestamp,
        'num_labels':   num_labels,
        'config':       config,
    }


def evaluate_champion(target_col: str, data: dict) -> dict:
    """Score the current champion on the challenger's test set."""
    champion = ml_service.read_champion(CHAMPION_JSONS[target_col])
    model, le = ml_service._load_finetuned(
        champion['model_path'], f"Current {target_col} champion")
    test_pred = predict_labels(
        model, le, data['test']['text'],
        ml_service.get_tokenizer(), ml_service.device)
    test_f1 = weighted_f1(data['test'][target_col], test_pred)
    print(f"[Retrain] {target_col} champion test F1 "
          f"(same test set): {test_f1:.4f}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'run_name': champion.get('run_name'),
            'model_path': champion['model_path'].as_posix(),
            'test_f1': test_f1}


def champion_challenger(target_col: str, challenger: dict,
                        champion: dict) -> dict:
    """
    Promote the challenger if it beats the champion on the same test
    set. Promotion backs up the champion JSON and rewrites it to point
    at the challenger's checkpoint; no model file is overwritten.
    """
    improved = challenger['test_f1'] > champion['test_f1']
    print(f"[Retrain] {target_col}: champion {champion['test_f1']:.4f} "
          f"vs challenger {challenger['test_f1']:.4f} → "
          f"{'DEPLOY NEW' if improved else 'KEEP CURRENT'}")

    if improved:
        json_path = CHAMPION_JSONS[target_col]
        backup = RETRAIN_DIR / \
            f"{json_path.stem}_before_{challenger['timestamp']}.json"
        shutil.copy2(json_path, backup)

        with open(json_path, 'w') as f:
            json.dump({
                'run_name':     challenger['run_name'],
                'config':       challenger['config'],
                'test_f1':      challenger['test_f1'],
                'best_val_f1':  challenger['best_val_f1'],
                'real_test_f1': challenger['real_test_f1'],
                'model_path':   challenger['model_path'],
                'trained_at':   challenger['timestamp'],
                'evaluated_on': 'synthetic_test + real_test',
                'previous':     champion,
            }, f, indent=2)
        print(f"[Retrain] New {target_col} champion: "
              f"{challenger['model_path']} (backup: {backup.name})")

    return {
        'improved':          improved,
        'deployed':          improved,
        'champion_f1':       round(champion['test_f1'], 4),
        'challenger_f1':     round(challenger['test_f1'], 4),
        'challenger_real_f1': (round(challenger['real_test_f1'], 4)
                               if challenger['real_test_f1'] is not None
                               else None),
        'challenger_model':  challenger['model_path'],
        'active_model':      (challenger['model_path'] if improved
                              else champion['model_path']),
    }


def get_history(limit: int = 10) -> list:
    """Most recent completed retrains, newest first."""
    if not RETRAIN_LOG.exists():
        return []
    with open(RETRAIN_LOG) as f:
        return json.load(f)[::-1][:limit]


def _append_log(entry: dict):
    """Keep a running history for the admin ML settings page."""
    history = []
    if RETRAIN_LOG.exists():
        with open(RETRAIN_LOG) as f:
            history = json.load(f)
    history.append(entry)
    with open(RETRAIN_LOG, 'w') as f:
        json.dump(history, f, indent=2)


# ── Pipeline ───────────────────────────

def is_running() -> bool:
    return _retrain_lock.locked()


def run_retraining(db_url: str, progress=None) -> dict:
    """
    Full retraining pipeline. Blocking and long-running (tens of
    minutes on GPU) — main.py runs it in a background thread.
    `progress(stage)` is called as the pipeline moves between stages.
    """
    if not _retrain_lock.acquire(blocking=False):
        return {'status': 'already_running'}

    progress = progress or (lambda stage: None)
    start = time.time()
    try:
        progress('exporting')
        real_df = export_real_tickets(db_url)
        if len(real_df) < MIN_REAL_TICKETS:
            return {
                'status': 'skipped',
                'reason': f'Only {len(real_df)} usable labelled tickets. '
                          f'Minimum is {MIN_REAL_TICKETS}.',
                'real_tickets': len(real_df),
            }

        # Free the serving models' GPU memory for training; /predict
        # reloads them lazily if called meanwhile.
        ml_service.reset_models()

        results = {}
        for target_col in ('category', 'priority'):
            progress(f'training_{target_col}')
            data = build_datasets(real_df, target_col)
            challenger = finetune_model(
                data, target_col, f"retrain_{target_col}")

            progress(f'evaluating_{target_col}')
            champion = evaluate_champion(target_col, data)
            results[target_col] = champion_challenger(
                target_col, challenger, champion)

        ml_service.reset_models()

        results.update({
            'status':            'complete',
            'real_tickets_used': len(real_df),
            'elapsed_seconds':   round(time.time() - start, 1),
            'timestamp':         datetime.now().isoformat(),
        })
        _append_log(results)
        print(f"[Retrain] Complete in {results['elapsed_seconds']}s")
        return results

    except Exception as e:
        traceback.print_exc()
        return {'status': 'error', 'error': str(e)}
    finally:
        _retrain_lock.release()
