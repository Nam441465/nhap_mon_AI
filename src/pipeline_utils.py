#!/usr/bin/env python3
"""
pipeline_utils.py
Shared constants, memory helpers, clean 10-class data loaders, and evaluation helpers
for the standalone NF-UNSW-NB15-v3 Multiclass IDS Benchmark.
"""

from __future__ import annotations

import ctypes
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
FULL_DEDUP_DIR = PROCESSED_ROOT / "full_dedup"

RESULTS_MODELS_DIR = PROJECT_ROOT / "results" / "models"
RESULTS_MULTICLASS_XGB_DIR = RESULTS_MODELS_DIR / "xgboost"
RESULTS_COMPARISON_DIR = PROJECT_ROOT / "results" / "comparison"

TARGET_ATTACKS = ["DoS", "Exploits", "Backdoor", "Analysis", "Reconnaissance"]

MULTICLASS_NAMES = [
    "Benign",
    "Exploits",
    "Fuzzers",
    "Reconnaissance",
    "Generic",
    "DoS",
    "Backdoor",
    "Shellcode",
    "Analysis",
    "Worms",
]
MULTICLASS_TO_ID = {name: i for i, name in enumerate(MULTICLASS_NAMES)}
RANDOM_STATE = 10
FINE_THRESHOLDS = np.round(np.arange(0.005, 0.996, 0.005), 3)


def trim_memory() -> None:
    """Release Python GC and glibc malloc arenas cleanly on WSL2."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def json_serializer(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_split_metadata(data_dir: Path = FULL_DEDUP_DIR) -> dict:
    p = data_dir / "split_metadata.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Ensure full_dedup parquet files are prepared.")
    return json.loads(p.read_text(encoding="utf-8"))


def load_multiclass_splits(
    data_dir: Path = FULL_DEDUP_DIR,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load Train / Val / Held-out Test splits for 10-class IDS from `full_dedup/`."""
    meta = load_split_metadata(data_dir)
    feature_cols: list[str] = list(meta["feature_columns"])
    cols = feature_cols + ["Attack"]

    out = []
    for fname in ("train.parquet", "val.parquet", "heldout_test.parquet"):
        df = pd.read_parquet(data_dir / fname, columns=cols)
        X = df[feature_cols].to_numpy(dtype=dtype, copy=True)
        y = df["Attack"].map(MULTICLASS_TO_ID).fillna(-1).to_numpy(dtype=np.int8)
        assert (y >= 0).all(), f"Unknown attack classes found in {data_dir / fname}"
        out.append((X, y))
        del df
    gc.collect()

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = out
    return X_tr, y_tr, X_val, y_val, X_te, y_te, feature_cols, list(MULTICLASS_NAMES)


def vectorized_threshold_sweep_full(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = FINE_THRESHOLDS,
) -> tuple[float, float, pd.DataFrame]:
    y_t = np.asarray(y_true, dtype=np.int8)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = len(y_t)
    n_pos = int(y_t.sum())
    n_neg = n - n_pos

    order = np.argsort(y_p, kind="mergesort")
    sorted_p = y_p[order]
    sorted_y = y_t[order]
    cum_pos_right = np.cumsum(sorted_y[::-1])[::-1]

    idxs = np.searchsorted(sorted_p, thresholds, side="left")
    best_f1 = -1.0
    best_t = float(thresholds[0])
    rows = []

    for t, idx in zip(thresholds, idxs):
        idx_i = int(idx)
        if idx_i >= n:
            tp = 0
            pred_pos = 0
        else:
            tp = int(cum_pos_right[idx_i])
            pred_pos = n - idx_i
        fp = pred_pos - tp
        fn = n_pos - tp
        tn = n_neg - fp
        prec = (tp / pred_pos) if pred_pos > 0 else 0.0
        rec = (tp / n_pos) if n_pos > 0 else 0.0
        denom = pred_pos + n_pos
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        acc = (tp + tn) / n if n > 0 else 0.0

        rows.append({
            "threshold": round(float(t), 3),
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    return best_t, float(best_f1), pd.DataFrame(rows)


def evaluate_binary_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }
