"""
ML triage inference service for Desa Punggul ticket triage.

Architecture:
  Category: fine-tuned IndoBERT   (models/champion_finetune.json)
  Priority: fine-tuned IndoBERT   (models/champion_priority_finetune.json)
  PIC:      frozen IndoBERT + calibrated LinearSVC
                                  (services/train_model.py, F1=0.8024)

Training lives entirely in those scripts (and services/retrain_service.py)
— this module only loads the saved checkpoints to answer prediction
requests. All models are loaded lazily on first request and reused as
singletons.

The category and priority checkpoints are resolved from the champion
JSON files, so a retrain that promotes a new champion only has to
rewrite the JSON and call reset_models() — no model file is ever
overwritten in place.

predict() keeps the existing return keys, so Laravel is unaffected
(confidence_pic is new and simply ignored by Laravel for now).
"""

import os
import json
import threading
import joblib
import numpy as np
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModel,
)

# Safety net in case this module is ever imported without going through
# main.py first — main.py already sets this before importing this module
# in the normal app startup path.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

# ── Model paths ────────────────────────────────
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"

CATEGORY_CHAMPION_JSON = Path("models/champion_finetune.json")
PRIORITY_CHAMPION_JSON = Path("models/champion_priority_finetune.json")
PIC_MODEL_PATH         = Path("models/triage_model.joblib")
PIC_F1                 = 0.8024  # triage_model.joblib metrics['pic']['test_f1']

# Must match max_length used by TicketDataset in the training scripts
MAX_LENGTH = 128

# ── Singletons — loaded once, reused per request ──
_tokenizer      = None
_category_model = None
_category_le    = None
_priority_model = None
_priority_le    = None
_pic_bundle     = None
_frozen_bert    = None

# FastAPI runs sync endpoints in a threadpool, so guard EVERY lazy load
# (and reset_models) against concurrent requests loading twice — including
# the start-up warm-up (main.py), which can overlap the first request.
# Re-entrant, so one loader may call another while holding it.
_load_lock = threading.RLock()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def read_champion(json_path: Path) -> dict:
    """
    Read a champion JSON written by the fine-tuning / retrain scripts.
    model_path may have been written on Windows with backslashes, so
    normalise it to work on Linux (AWS) too.
    """
    with open(json_path) as f:
        champion = json.load(f)
    champion['model_path'] = Path(
        champion['model_path'].replace('\\', '/'))
    return champion


def get_tokenizer():
    global _tokenizer
    with _load_lock:
        if _tokenizer is None:
            _tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL)
        return _tokenizer


def _load_finetuned(path: Path, name: str):
    """
    Load a fine-tuned IndoBERT checkpoint saved by
    finetune_indobert.py / finetune_priority.py. Those scripts save a
    dict with model_state_dict, label_encoder and num_labels (plus
    config / test_f1 metadata). weights_only=False is required because
    the bundle pickles a sklearn LabelEncoder.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{name} model not found at {path}. "
            "Run the matching fine-tuning script first."
        )

    bundle = torch.load(path, map_location=device, weights_only=False)
    num_labels = bundle['num_labels']

    model = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT_MODEL,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    model.load_state_dict(bundle['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"[ML] {name} model loaded from {path.name} "
          f"({num_labels} classes, device={device})")
    return model, bundle['label_encoder']


def load_category_model():
    """Load the current champion category classifier."""
    global _category_model, _category_le
    with _load_lock:
        if _category_model is None:
            path = read_champion(CATEGORY_CHAMPION_JSON)['model_path']
            _category_model, _category_le = _load_finetuned(
                path, "Category")
        return _category_model, _category_le


def load_priority_model():
    """Load the current champion priority classifier."""
    global _priority_model, _priority_le
    with _load_lock:
        if _priority_model is None:
            path = read_champion(PRIORITY_CHAMPION_JSON)['model_path']
            _priority_model, _priority_le = _load_finetuned(
                path, "Priority")
        return _priority_model, _priority_le


def reset_models():
    """
    Drop the fine-tuned singletons so the next request reloads them
    from the champion JSONs, and free their GPU memory. Requests
    already mid-predict keep their own reference and finish normally.
    """
    global _category_model, _category_le
    global _priority_model, _priority_le
    with _load_lock:
        _category_model = _category_le = None
        _priority_model = _priority_le = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[ML] Fine-tuned models reset — will reload on next request")


def load_pic_model():
    """Load frozen IndoBERT + LinearSVC bundle (only pic_clf is used)."""
    global _pic_bundle
    with _load_lock:
        if _pic_bundle is None:
            if not PIC_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"PIC model not found at {PIC_MODEL_PATH}. "
                    "Run services/train_model.py first."
                )
            _pic_bundle = joblib.load(PIC_MODEL_PATH)
            print(f"[ML] PIC model loaded from {PIC_MODEL_PATH.name} "
                  "(frozen baseline)")
        return _pic_bundle


def get_frozen_bert():
    """Load frozen IndoBERT encoder for PIC embeddings."""
    global _frozen_bert
    with _load_lock:
        if _frozen_bert is None:
            _frozen_bert = AutoModel.from_pretrained(INDOBERT_MODEL)
            _frozen_bert.to(device)
            _frozen_bert.eval()
            print("[ML] Frozen IndoBERT loaded for PIC")
        return _frozen_bert


def get_text_embedding(text: str) -> np.ndarray:
    """
    Mean-pooled IndoBERT embedding for a single text, shape (1, 768).
    Must match the pooling strategy used in
    services/train_model.py::get_indobert_embedding exactly, since the
    PIC classifier was fit on embeddings produced that way.
    """
    tokenizer = get_tokenizer()
    bert      = get_frozen_bert()

    encoded = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt',
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        output = bert(**encoded)

    token_embeddings = output.last_hidden_state
    mask_expanded = encoded['attention_mask'] \
        .unsqueeze(-1) \
        .expand(token_embeddings.size()) \
        .float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
    return (sum_embeddings / sum_mask).cpu().numpy()


def predict_with_finetuned(
    text: str,
    model,
    label_encoder,
) -> tuple[str, float]:
    """
    Run inference with a fine-tuned IndoBERT model.
    Returns (predicted_label, softmax confidence).
    """
    tokenizer = get_tokenizer()

    encoded = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt',
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits

    probs      = torch.softmax(logits, dim=-1)
    pred_idx   = probs.argmax(dim=-1).item()
    confidence = probs[0, pred_idx].item()
    label      = label_encoder.inverse_transform([pred_idx])[0]

    return str(label), float(confidence)


def predict(text: str) -> dict:
    """
    Predict category, priority, and PIC for a ticket text.

    Category and priority confidences are softmax probabilities from
    the fine-tuned models; PIC confidence is the max calibrated
    probability from the CalibratedClassifierCV-wrapped LinearSVC.
    """
    # ── Category (fine-tuned) ──────────────────
    cat_model, cat_le = load_category_model()
    category, cat_conf = predict_with_finetuned(text, cat_model, cat_le)

    # ── Priority (fine-tuned) ──────────────────
    pri_model, pri_le = load_priority_model()
    priority, pri_conf = predict_with_finetuned(text, pri_model, pri_le)

    # ── PIC (frozen baseline) ──────────────────
    pic_clf  = load_pic_model()['pic_clf']
    X        = get_text_embedding(text)
    pic      = pic_clf.predict(X)[0]
    pic_conf = float(pic_clf.predict_proba(X).max())

    return {
        "predicted_category":  category,
        "predicted_priority":  priority,
        "predicted_pic":       str(pic),
        "confidence_category": round(cat_conf, 4),
        "confidence_priority": round(pri_conf, 4),
        "confidence_pic":      round(pic_conf, 4),
    }


def get_model_info() -> dict:
    """
    Current model versions for the health check / admin dashboard,
    read from the champion JSONs (no models are loaded). The *_path
    entries are Path objects for callers that need to check existence.
    """
    category = read_champion(CATEGORY_CHAMPION_JSON)
    priority = read_champion(PRIORITY_CHAMPION_JSON)
    return {
        "category_model": category['model_path'].name,
        "priority_model": priority['model_path'].name,
        "pic_model":      PIC_MODEL_PATH.name,
        "category_path":  category['model_path'],
        "priority_path":  priority['model_path'],
        "pic_path":       PIC_MODEL_PATH,
        "category_f1":    round(category['test_f1'], 4),
        "priority_f1":    round(priority['test_f1'], 4),
        "pic_f1":         PIC_F1,
        "device":         str(device),
    }


if __name__ == "__main__":
    print("Training lives in the training scripts — run one of these instead:")
    print("  python services/finetune_indobert.py   (category)")
    print("  python services/finetune_priority.py   (priority)")
    print("  python services/train_model.py         (PIC baseline)")
    print("  POST /retrain                          (retrain on real tickets)")
