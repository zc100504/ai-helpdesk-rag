"""Macro-F1 and per-class F1 for the saved triage models (report §4.3.9).

The training scripts only recorded WEIGHTED F1. This script rebuilds each
model's test split exactly as its training script did (same CSV,
LabelEncoder, stratified 70/10/20 split, random_state=42), runs the SAVED
model on it, and reports accuracy, weighted F1, macro F1 and per-class
precision / recall / F1 / support. It first checks that its weighted F1
matches the value stored at training time, so the split is proven
identical.

Models evaluated
  category  fine-tuned IndoBERT, 9 merged classes  (models/champion_finetune.json)
  priority  fine-tuned IndoBERT, 4 classes         (models/champion_priority_finetune.json)
  pic       frozen IndoBERT + calibrated LinearSVC (models/triage_model.joblib, pic_clf)
  baseline  the same bundle's category_clf (18 raw classes) and priority_clf —
            the frozen baselines the fine-tuned models replaced

Run from the repo root (GPU used if present, ~1–3 min):
    venv\\Scripts\\python.exe evaluate\\per_class_f1.py
Writes docs/testing/per-class-f1-<date>.txt and .json.
"""
import json
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402
from transformers import (AutoModel, AutoModelForSequenceClassification,  # noqa: E402
                          AutoTokenizer)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services"))
from category_mapping import CATEGORY_MAPPING, apply_mapping  # noqa: E402

INDOBERT = "indobenchmark/indobert-base-p1"
DATA = Path("data/training_data.csv")
SEED, TEST_SIZE = 42, 0.2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(INDOBERT)


def metrics(name, y_true, y_pred, classes, stored_weighted=None):
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True,
                                zero_division=0)
    res = {
        "model": name,
        "test_rows": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, labels=classes, average="weighted",
                                zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro",
                             zero_division=0),
        "stored_weighted_f1": stored_weighted,
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                      for c in classes},
        "confusion_matrix": {"labels": list(classes),
                             "rows_true_cols_pred": confusion_matrix(
                                 y_true, y_pred, labels=classes).tolist()},
    }
    if stored_weighted is not None:
        res["split_reproduced"] = abs(res["weighted_f1"] - stored_weighted) < 0.002
    return res


def finetuned(champion_json, df, label_col):
    champ = json.loads(Path(champion_json).read_text())
    ck = torch.load(champ["model_path"].replace("\\", "/"), map_location="cpu",
                    weights_only=False)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    assert list(le.classes_) == list(ck["label_encoder"].classes_), "label order differs"
    _, X_test, _, y_test = train_test_split(df["text"].tolist(), y, test_size=TEST_SIZE,
                                            random_state=SEED, stratify=y)
    model = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT, num_labels=ck["num_labels"], ignore_mismatched_sizes=True)
    model.load_state_dict(ck["model_state_dict"])
    model.to(DEVICE).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), 32):
            enc = tok(X_test[i:i + 32], padding=True, truncation=True, max_length=128,
                      return_tensors="pt").to(DEVICE)
            preds.extend(model(**enc).logits.argmax(-1).cpu().numpy())
    names = list(le.classes_)
    return (le.inverse_transform(y_test).tolist(), le.inverse_transform(preds).tolist(),
            names, champ["test_f1"], champ["run_name"])


def embed(texts, model):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=128,
                      return_tensors="pt").to(DEVICE)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
    return np.vstack(out)


def main():
    raw = pd.read_csv(DATA)
    results = []

    # ── fine-tuned category (9 merged classes) + priority ─────────────────
    t, p, c, stored, run = finetuned("models/champion_finetune.json", apply_mapping(raw),
                                     "category")
    results.append(metrics(f"Category — fine-tuned IndoBERT ({run}, 9 classes)", t, p, c,
                           stored))
    t, p, c, stored, run = finetuned("models/champion_priority_finetune.json", raw,
                                     "priority")
    results.append(metrics(f"Priority — fine-tuned IndoBERT ({run}, 4 classes)", t, p, c,
                           stored))

    # ── frozen IndoBERT + LinearSVC bundle (PIC + the baselines) ──────────
    bundle = joblib.load("models/triage_model.joblib")
    idx = np.arange(len(raw))
    _, idx_test = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED,
                                   stratify=raw["category"].values)
    test = raw.iloc[idx_test]
    enc_model = AutoModel.from_pretrained(INDOBERT).to(DEVICE).eval()
    X = embed(test["text"].tolist(), enc_model)
    m = bundle["metrics"]

    pic_pred = bundle["pic_clf"].predict(X)
    results.append(metrics("PIC — frozen IndoBERT + LinearSVC (production)",
                           test["pic"].tolist(), pic_pred.tolist(),
                           sorted(raw["pic"].unique()), m["pic"]["test_f1"]))
    cat_pred = bundle["category_clf"].predict(X)
    results.append(metrics("Category baseline — frozen IndoBERT + LinearSVC (18 raw classes)",
                           test["category"].tolist(), cat_pred.tolist(),
                           sorted(raw["category"].unique()), m["category"]["test_f1"]))
    # The same baseline predictions scored on the 9 merged classes (its own test
    # split — not the fine-tuned model's split, so compare with care)
    to9 = lambda s: [CATEGORY_MAPPING[x] for x in s]
    results.append(metrics("Category baseline scored on the 9 merged classes (same split)",
                           to9(test["category"]), to9(cat_pred),
                           sorted(set(CATEGORY_MAPPING.values()))))
    pri_pred = bundle["priority_clf"].predict(X)
    results.append(metrics("Priority baseline — frozen IndoBERT + LinearSVC (4 classes)",
                           test["priority"].tolist(), pri_pred.tolist(),
                           sorted(raw["priority"].unique()), m["priority"]["test_f1"]))

    # ── write ──────────────────────────────────────────────────────────────
    out = Path("docs/testing")
    stem = out / f"per-class-f1-{date.today()}"
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2, default=float),
                                         encoding="utf-8")
    lines = [f"Per-class evaluation of the saved triage models — {date.today()}",
             f"script: evaluate/per_class_f1.py · data: {DATA} ({len(raw)} rows) · "
             f"split: stratified 70/10/20, random_state={SEED} · device: {DEVICE}", ""]
    for r in results:
        lines += [r["model"], "-" * len(r["model"]),
                  f"test rows {r['test_rows']} · accuracy {r['accuracy']:.4f} · "
                  f"weighted F1 {r['weighted_f1']:.4f} · MACRO F1 {r['macro_f1']:.4f}"]
        if r["stored_weighted_f1"] is not None:
            lines.append(f"stored weighted F1 at training {r['stored_weighted_f1']:.4f} → "
                         f"split reproduced: {'YES' if r['split_reproduced'] else 'NO'}")
        lines.append(f"  {'class':<46} {'prec':>6} {'recall':>6} {'F1':>6} {'n':>5}")
        for cls, v in sorted(r["per_class"].items(), key=lambda kv: -kv[1]["f1-score"]):
            lines.append(f"  {cls:<46} {v['precision']:6.3f} {v['recall']:6.3f} "
                         f"{v['f1-score']:6.3f} {int(v['support']):5d}")
        lines.append("")
    stem.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
