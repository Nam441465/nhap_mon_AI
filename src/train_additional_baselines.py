#!/usr/bin/env python3
"""
train_additional_baselines.py
Trains and evaluates 3 additional 10-class baselines strictly on `data/processed/full_dedup/`
(47 clean behavioral features; 1,455,832 train / 205,077 val / 478,513 held-out test):
  1. Gaussian Naive Bayes (`gaussian_nb`)
  2. Single Decision Tree (`decision_tree`)
  3. Multi-Layer Perceptron Neural Network (`mlp`)

And `--compare` aggregates ALL 6 standalone models into unified benchmark tables,
charts, and `results/comparison/report_benchmark_6models.md`:
  - Non-ensemble baselines: GaussianNB, DecisionTree, LogisticRegression, MLP
  - Tree-ensemble models: RandomForest (10-class), XGBoost (10-class)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import (  # noqa: E402
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    RANDOM_STATE,
    RESULTS_COMPARISON_DIR,
    RESULTS_MODELS_DIR,
    json_serializer,
    load_multiclass_splits,
    trim_memory,
)
from train_multiclass_xgb import (  # noqa: E402
    compute_sample_weights,
    evaluate_derived_binary,
    evaluate_multiclass_predictions,
    tune_class_multipliers_on_val,
)

MODEL_ORDER = [
    ("gaussian_nb", "Gaussian Naive Bayes", "Probabilistic Baseline"),
    ("decision_tree", "Decision Tree (Single)", "Single-Tree Baseline"),
    ("logreg", "Logistic Regression", "Linear Baseline"),
    ("mlp", "MLP Neural Network", "Neural Tabular Baseline"),
    ("rf", "Random Forest (150 trees)", "Bagging Ensemble"),
    ("xgboost", "XGBoost (10-Class)", "Gradient Boosting (Main)"),
]


def _save_model_outputs(
    model_key: str,
    model_title: str,
    model_obj: Any,
    best_params: dict[str, Any],
    df_cands: pd.DataFrame,
    y_val: np.ndarray,
    proba_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    multipliers: np.ndarray,
    proba_test: np.ndarray,
    test_pred_ms: float,
    scale_time_sec: float,
    best_fit_sec: float,
    total_search_sec: float,
    total_sec: float,
    n_features: int,
    out_dir: Path,
) -> dict[str, Any]:
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_cands.to_csv(tables_dir / "val_candidates.csv", index=False)

    val_sum_def, _, _ = evaluate_multiclass_predictions(y_val, proba_val, class_names=MULTICLASS_NAMES)
    val_sum_tun, _, _ = evaluate_multiclass_predictions(
        y_val, proba_val, class_names=MULTICLASS_NAMES, multipliers=multipliers
    )
    test_sum_def, df_rep_def, cm_def = evaluate_multiclass_predictions(
        y_test, proba_test, class_names=MULTICLASS_NAMES
    )
    test_sum_tun, df_rep_tun, cm_tun = evaluate_multiclass_predictions(
        y_test, proba_test, class_names=MULTICLASS_NAMES, multipliers=multipliers
    )
    derived_bin = evaluate_derived_binary(y_val, proba_val, y_test, proba_test)

    model_path = out_dir / "model.joblib"
    joblib.dump(model_obj, model_path, compress=3)
    model_size_kb = round(model_path.stat().st_size / 1024.0, 2)

    df_rep_def.to_csv(tables_dir / "classification_report_test_default.csv", index=False)
    df_rep_tun.to_csv(tables_dir / "classification_report_test_tuned.csv", index=False)
    pd.DataFrame(cm_def, index=MULTICLASS_NAMES, columns=MULTICLASS_NAMES).to_csv(
        tables_dir / "confusion_matrix_10x10_default_counts.csv"
    )
    pd.DataFrame(cm_tun, index=MULTICLASS_NAMES, columns=MULTICLASS_NAMES).to_csv(
        tables_dir / "confusion_matrix_10x10_counts.csv"
    )
    cm_pct = np.round(cm_tun / np.maximum(cm_tun.sum(axis=1, keepdims=True), 1) * 100.0, 2)
    pd.DataFrame(cm_pct, index=MULTICLASS_NAMES, columns=MULTICLASS_NAMES).to_csv(
        tables_dir / "confusion_matrix_10x10_pct.csv"
    )

    test_throughput = len(X_test) / max(test_pred_ms / 1000.0, 1e-9)
    payload: dict[str, Any] = {
        "model": model_title,
        "model_key": model_key,
        "dataset": "NF-UNSW-NB15-v3_full_dedup",
        "n_classes": len(MULTICLASS_NAMES),
        "class_names": list(MULTICLASS_NAMES),
        "n_features": int(n_features),
        "best_params": best_params,
        "val_multipliers": [round(float(x), 3) for x in multipliers],
        "val_summary_default": val_sum_def,
        "val_summary_tuned": val_sum_tun,
        "test_summary_default": test_sum_def,
        "test_summary_tuned": test_sum_tun,
        "derived_binary_benign_vs_attack": derived_bin,
        "timing": {
            "scale_time_sec": round(scale_time_sec, 3),
            "best_fit_time_sec": round(best_fit_sec, 3),
            "total_search_time_sec": round(total_search_sec, 3),
            "test_predict_time_ms": round(test_pred_ms, 2),
            "test_throughput_flows_per_sec": round(test_throughput, 1),
            "total_script_time_sec": round(total_sec, 3),
        },
        "model_size_kb": model_size_kb,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=json_serializer),
        encoding="utf-8",
    )
    print(
        f"[{model_key.upper()}] DONE -> Test Default MacroF1={test_sum_def['macro_f1_10class']:.4f} | "
        f"Tuned MacroF1={test_sum_tun['macro_f1_10class']:.4f} | "
        f"BenignFPR={test_sum_tun['benign_fpr_pct']:.4f}% ({test_sum_tun['benign_false_alarms']} FP) | "
        f"Size={model_size_kb:.1f}KB",
        flush=True,
    )
    return payload


def run_gaussian_nb(
    X_tr_scaled: np.ndarray,
    y_train: np.ndarray,
    X_va_scaled: np.ndarray,
    y_val: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
    scale_sec: float,
    out_dir: Path,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    labels_all = list(range(len(MULTICLASS_NAMES)))
    cands = [1e-9, 1e-6, 1e-3, 1e-1]

    rows = []
    best_clf: GaussianNB | None = None
    best_cfg: dict[str, Any] | None = None
    best_proba_val: np.ndarray | None = None
    best_key: tuple[float, float, float, int] | None = None

    for idx, vs in enumerate(cands):
        t0 = time.perf_counter()
        clf = GaussianNB(var_smoothing=float(vs))
        clf.fit(X_tr_scaled, y_train)
        fit_sec = time.perf_counter() - t0
        proba_va = clf.predict_proba(X_va_scaled).astype(np.float32, copy=False)
        val_sum, _, _ = evaluate_multiclass_predictions(y_val, proba_va, class_names=MULTICLASS_NAMES)
        val_mloss = float(log_loss(y_val, proba_va, labels=labels_all))
        row = {
            "candidate_idx": idx,
            "var_smoothing": float(vs),
            "val_macro_f1": round(val_sum["macro_f1_10class"], 6),
            "val_weighted_f1": round(val_sum["weighted_f1_10class"], 6),
            "val_ovr_pr_auc": round(val_sum["macro_ovr_pr_auc"], 6),
            "val_benign_fpr_pct": val_sum["benign_fpr_pct"],
            "val_mlogloss": round(val_mloss, 6),
            "fit_time_sec": round(fit_sec, 3),
        }
        rows.append(row)
        print(
            f"  [GNB {idx:02d}/{len(cands)-1:02d}] var_smoothing={vs:.0e} | "
            f"macro_f1={row['val_macro_f1']:.4f} pr_auc={row['val_ovr_pr_auc']:.4f} ({fit_sec:.1f}s)",
            flush=True,
        )
        key = (val_sum["macro_f1_10class"], val_sum["weighted_f1_10class"], -val_mloss, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_clf = clf
            best_cfg = row
            best_proba_val = proba_va

    assert best_clf is not None and best_cfg is not None and best_proba_val is not None
    df_cands = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df_cands.insert(0, "rank", np.arange(1, len(df_cands) + 1))

    pipe = Pipeline([("scaler", scaler), ("clf", best_clf)])
    multipliers, _, _ = tune_class_multipliers_on_val(y_val, best_proba_val)

    t_inf = time.perf_counter()
    proba_test = pipe.predict_proba(X_test_raw.astype(np.float64, copy=False)).astype(np.float32, copy=False)
    test_pred_ms = (time.perf_counter() - t_inf) * 1000.0

    return _save_model_outputs(
        model_key="gaussian_nb",
        model_title="GaussianNB_10Class",
        model_obj=pipe,
        best_params={"var_smoothing": best_cfg["var_smoothing"], "scaler": "StandardScaler(fit on train only)"},
        df_cands=df_cands,
        y_val=y_val,
        proba_val=best_proba_val,
        X_test=X_test_raw,
        y_test=y_test,
        multipliers=multipliers,
        proba_test=proba_test,
        test_pred_ms=test_pred_ms,
        scale_time_sec=scale_sec,
        best_fit_sec=float(best_cfg["fit_time_sec"]),
        total_search_sec=sum(float(r["fit_time_sec"]) for r in rows),
        total_sec=time.perf_counter() - t_total,
        n_features=X_test_raw.shape[1],
        out_dir=out_dir,
    )


def run_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    labels_all = list(range(len(MULTICLASS_NAMES)))
    cands = [
        {"max_depth": 14, "min_samples_leaf": 3, "weight_mode": "none"},
        {"max_depth": 14, "min_samples_leaf": 3, "weight_mode": "sqrt_balanced"},
        {"max_depth": 22, "min_samples_leaf": 3, "weight_mode": "none"},
        {"max_depth": 22, "min_samples_leaf": 3, "weight_mode": "sqrt_balanced"},
        {"max_depth": None, "min_samples_leaf": 5, "weight_mode": "none"},
        {"max_depth": None, "min_samples_leaf": 5, "weight_mode": "sqrt_balanced"},
    ]
    w_cache = {wm: compute_sample_weights(y_train, wm, num_classes=len(MULTICLASS_NAMES)) for wm in ("none", "sqrt_balanced")}

    rows = []
    best_clf: DecisionTreeClassifier | None = None
    best_cfg: dict[str, Any] | None = None
    best_proba_val: np.ndarray | None = None
    best_key: tuple[float, float, float, int] | None = None

    for idx, cfg in enumerate(cands):
        t0 = time.perf_counter()
        clf = DecisionTreeClassifier(
            max_depth=cfg["max_depth"],
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train, sample_weight=w_cache[cfg["weight_mode"]])
        fit_sec = time.perf_counter() - t0
        proba_va = clf.predict_proba(X_val).astype(np.float32, copy=False)
        val_sum, _, _ = evaluate_multiclass_predictions(y_val, proba_va, class_names=MULTICLASS_NAMES)
        val_mloss = float(log_loss(y_val, proba_va, labels=labels_all))
        row = {
            "candidate_idx": idx,
            "max_depth": "None" if cfg["max_depth"] is None else int(cfg["max_depth"]),
            "min_samples_leaf": int(cfg["min_samples_leaf"]),
            "weight_mode": str(cfg["weight_mode"]),
            "val_macro_f1": round(val_sum["macro_f1_10class"], 6),
            "val_weighted_f1": round(val_sum["weighted_f1_10class"], 6),
            "val_ovr_pr_auc": round(val_sum["macro_ovr_pr_auc"], 6),
            "val_benign_fpr_pct": val_sum["benign_fpr_pct"],
            "val_mlogloss": round(val_mloss, 6),
            "fit_time_sec": round(fit_sec, 3),
        }
        rows.append(row)
        print(
            f"  [DT {idx:02d}/{len(cands)-1:02d}] depth={str(row['max_depth']):>4s} msl={row['min_samples_leaf']} "
            f"w={row['weight_mode']:13s} | macro_f1={row['val_macro_f1']:.4f} pr_auc={row['val_ovr_pr_auc']:.4f} ({fit_sec:.1f}s)",
            flush=True,
        )
        key = (val_sum["macro_f1_10class"], val_sum["weighted_f1_10class"], -val_mloss, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_clf = clf
            best_cfg = row
            best_proba_val = proba_va
        else:
            del clf, proba_va
        trim_memory()

    assert best_clf is not None and best_cfg is not None and best_proba_val is not None
    df_cands = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df_cands.insert(0, "rank", np.arange(1, len(df_cands) + 1))

    multipliers, _, _ = tune_class_multipliers_on_val(y_val, best_proba_val)

    t_inf = time.perf_counter()
    proba_test = best_clf.predict_proba(X_test).astype(np.float32, copy=False)
    test_pred_ms = (time.perf_counter() - t_inf) * 1000.0

    return _save_model_outputs(
        model_key="decision_tree",
        model_title="DecisionTree_10Class",
        model_obj=best_clf,
        best_params={
            "max_depth": best_cfg["max_depth"],
            "min_samples_leaf": best_cfg["min_samples_leaf"],
            "weight_mode": best_cfg["weight_mode"],
        },
        df_cands=df_cands,
        y_val=y_val,
        proba_val=best_proba_val,
        X_test=X_test,
        y_test=y_test,
        multipliers=multipliers,
        proba_test=proba_test,
        test_pred_ms=test_pred_ms,
        scale_time_sec=0.0,
        best_fit_sec=float(best_cfg["fit_time_sec"]),
        total_search_sec=sum(float(r["fit_time_sec"]) for r in rows),
        total_sec=time.perf_counter() - t_total,
        n_features=X_test.shape[1],
        out_dir=out_dir,
    )


def run_mlp(
    X_tr_scaled: np.ndarray,
    y_train: np.ndarray,
    X_va_scaled: np.ndarray,
    y_val: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
    scale_sec: float,
    out_dir: Path,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    labels_all = list(range(len(MULTICLASS_NAMES)))
    cands = [
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-4},
        {"hidden_layer_sizes": (128, 64), "alpha": 1e-3},
        {"hidden_layer_sizes": (256, 128), "alpha": 1e-4},
    ]

    # Use float32 scaled inputs for fast BLAS matmul inside MLPClassifier
    X_tr_f32 = X_tr_scaled.astype(np.float32, copy=False)
    X_va_f32 = X_va_scaled.astype(np.float32, copy=False)

    rows = []
    best_clf: MLPClassifier | None = None
    best_cfg: dict[str, Any] | None = None
    best_proba_val: np.ndarray | None = None
    best_key: tuple[float, float, float, int] | None = None

    for idx, cfg in enumerate(cands):
        t0 = time.perf_counter()
        clf = MLPClassifier(
            hidden_layer_sizes=cfg["hidden_layer_sizes"],
            activation="relu",
            solver="adam",
            alpha=float(cfg["alpha"]),
            batch_size=2048,
            learning_rate_init=1e-3,
            max_iter=30,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr_f32, y_train)
        fit_sec = time.perf_counter() - t0
        proba_va = clf.predict_proba(X_va_f32).astype(np.float32, copy=False)
        val_sum, _, _ = evaluate_multiclass_predictions(y_val, proba_va, class_names=MULTICLASS_NAMES)
        val_mloss = float(log_loss(y_val, proba_va, labels=labels_all))
        row = {
            "candidate_idx": idx,
            "hidden_layers": str(cfg["hidden_layer_sizes"]),
            "alpha": float(cfg["alpha"]),
            "n_iter_": int(clf.n_iter_),
            "val_macro_f1": round(val_sum["macro_f1_10class"], 6),
            "val_weighted_f1": round(val_sum["weighted_f1_10class"], 6),
            "val_ovr_pr_auc": round(val_sum["macro_ovr_pr_auc"], 6),
            "val_benign_fpr_pct": val_sum["benign_fpr_pct"],
            "val_mlogloss": round(val_mloss, 6),
            "fit_time_sec": round(fit_sec, 3),
        }
        rows.append(row)
        print(
            f"  [MLP {idx:02d}/{len(cands)-1:02d}] layers={row['hidden_layers']} alpha={row['alpha']:.0e} "
            f"epochs={row['n_iter_']} | macro_f1={row['val_macro_f1']:.4f} pr_auc={row['val_ovr_pr_auc']:.4f} ({fit_sec:.1f}s)",
            flush=True,
        )
        key = (val_sum["macro_f1_10class"], val_sum["weighted_f1_10class"], -val_mloss, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_clf = clf
            best_cfg = row
            best_proba_val = proba_va
        else:
            del clf, proba_va
        trim_memory()

    assert best_clf is not None and best_cfg is not None and best_proba_val is not None
    df_cands = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df_cands.insert(0, "rank", np.arange(1, len(df_cands) + 1))

    pipe = Pipeline([("scaler", scaler), ("clf", best_clf)])
    multipliers, _, _ = tune_class_multipliers_on_val(y_val, best_proba_val)

    t_inf = time.perf_counter()
    proba_test = pipe.predict_proba(X_test_raw.astype(np.float64, copy=False)).astype(np.float32, copy=False)
    test_pred_ms = (time.perf_counter() - t_inf) * 1000.0

    return _save_model_outputs(
        model_key="mlp",
        model_title="MLP_10Class",
        model_obj=pipe,
        best_params={
            "hidden_layers": best_cfg["hidden_layers"],
            "alpha": best_cfg["alpha"],
            "epochs_run": best_cfg["n_iter_"],
            "batch_size": 2048,
            "early_stopping": True,
            "note": "sklearn MLPClassifier does not support per-sample weights",
            "scaler": "StandardScaler(fit on train only)",
        },
        df_cands=df_cands,
        y_val=y_val,
        proba_val=best_proba_val,
        X_test=X_test_raw,
        y_test=y_test,
        multipliers=multipliers,
        proba_test=proba_test,
        test_pred_ms=test_pred_ms,
        scale_time_sec=scale_sec,
        best_fit_sec=float(best_cfg["fit_time_sec"]),
        total_search_sec=sum(float(r["fit_time_sec"]) for r in rows),
        total_sec=time.perf_counter() - t_total,
        n_features=X_test_raw.shape[1],
        out_dir=out_dir,
    )


def build_benchmark_comparison(
    models_dir: Path = RESULTS_MODELS_DIR,
    out_dir: Path = RESULTS_COMPARISON_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    per_class_f1: dict[str, dict[str, float]] = {}
    supports: dict[str, int] = {}

    for mkey, mlabel, mfamily in MODEL_ORDER:
        m_path = models_dir / mkey / "metrics.json"
        r_path = models_dir / mkey / "tables" / "classification_report_test_tuned.csv"
        if not m_path.exists() or not r_path.exists():
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        td = m["test_summary_default"]
        tt = m["test_summary_tuned"]
        db = m["derived_binary_benign_vs_attack"]["val_tuned"]
        tm = m["timing"]
        summary_rows.append({
            "Model_Key": mkey,
            "Model": mlabel,
            "Family": mfamily,
            "Accuracy": round(tt["accuracy"], 4),
            "Default_Macro_F1": round(td["macro_f1_10class"], 4),
            "Tuned_Macro_F1": round(tt["macro_f1_10class"], 4),
            "Default_5Target_F1": round(td["macro_f1_5targets"], 4),
            "Tuned_5Target_F1": round(tt["macro_f1_5targets"], 4),
            "Weighted_F1": round(tt["weighted_f1_10class"], 4),
            "Macro_OvR_PR_AUC": round(tt["macro_ovr_pr_auc"], 4),
            "Benign_FPR_Pct": round(tt["benign_fpr_pct"], 4),
            "Benign_False_Alarms": int(tt["benign_false_alarms"]),
            "Derived_Binary_F1": round(db["f1"], 4),
            "Test_Pred_ms": round(float(tm["test_predict_time_ms"]), 1),
            "Throughput_Flows_s": round(float(tm["test_throughput_flows_per_sec"]), 1),
            "Model_Size_KB": round(float(m["model_size_kb"]), 2),
        })
        df_rep = pd.read_csv(r_path)
        per_class_f1[mlabel] = {str(r["Class"]): round(float(r["F1"]), 4) for _, r in df_rep.iterrows()}
        if not supports:
            supports = {str(r["Class"]): int(r["Support"]) for _, r in df_rep.iterrows()}

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "table_benchmark_summary.csv", index=False)

    cls_rows = []
    for cname in MULTICLASS_NAMES:
        row: dict[str, Any] = {"Class": cname, "Support": supports.get(cname, 0)}
        for _, mlabel, _ in MODEL_ORDER:
            if mlabel in per_class_f1:
                row[mlabel] = per_class_f1[mlabel].get(cname, 0.0)
        cls_rows.append(row)
    df_cls = pd.DataFrame(cls_rows)
    df_cls.to_csv(out_dir / "table_per_class_f1_6models.csv", index=False)

    # Figure 1: 3-panel Macro F1 vs Benign False Alarms vs Model Size
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    labels_short = [r["Model"].replace(" (", "\n(") for _, r in df_sum.iterrows()]
    x = np.arange(len(df_sum))
    colors = ["#718096", "#a0aec0", "#4299e1", "#805ad5", "#dd6b20", "#2f855a"][: len(df_sum)]

    # Panel A: 10-Class Macro F1 (Tuned)
    b1 = axes[0].bar(x, df_sum["Tuned_Macro_F1"], color=colors, edgecolor="white")
    for b, v in zip(b1, df_sum["Tuned_Macro_F1"]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, 0.82)
    axes[0].set_title("10-Class Macro F1 (Val-Tuned)", fontweight="bold")
    axes[0].set_ylabel("Held-out Test Macro F1")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Benign False Alarms (lower is better)
    b2 = axes[1].bar(x, df_sum["Benign_False_Alarms"], color=colors, edgecolor="white")
    axes[1].set_yscale("log")
    for b, v in zip(b2, df_sum["Benign_False_Alarms"]):
        axes[1].text(b.get_x() + b.get_width() / 2, max(v, 1) * 1.18, f"{int(v):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(1, max(df_sum["Benign_False_Alarms"].max() * 3.5, 100))
    axes[1].set_title("Benign False Alarms (452,801 Clean Flows, Log)", fontweight="bold")
    axes[1].set_ylabel("False Alarms Count (Lower is Better)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Model Size MB
    sizes_mb = df_sum["Model_Size_KB"] / 1024.0
    b3 = axes[2].bar(x, sizes_mb, color=colors, edgecolor="white")
    for b, v in zip(b3, sizes_mb):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f} MB", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[2].set_ylim(0, max(sizes_mb.max() * 1.2, 15))
    axes[2].set_title("Serialized Model Size (MB)", fontweight="bold")
    axes[2].set_ylabel("Disk Footprint (MB)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels_short, rotation=22, ha="right", fontsize=8.2)

    fig.suptitle("NF-UNSW-NB15-v3 Standalone 10-Class Benchmark: Baselines vs XGBoost", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_benchmark_6models_overview.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Figure 2: 10x6 Per-class F1 heatmap
    model_cols = [r["Model"] for _, r in df_sum.iterrows()]
    mat = df_cls[model_cols].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=200)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(model_cols)))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in model_cols], rotation=18, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(MULTICLASS_NAMES)))
    ax.set_yticklabels([f"{c} ({supports.get(c, 0):,})" for c in MULTICLASS_NAMES], fontsize=9.5, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if val >= 0.58 else "#1a202c", fontweight="bold" if val >= 0.7 else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Held-out Test F1-Score (Val-Tuned)", fontsize=9.5)
    ax.set_title("Per-Class F1-Score Across 6 Standalone Models (478,513 Clean Test Flows)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_per_class_f1_heatmap_6models.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Summary Markdown
    md = [
        "# Benchmark Độc lập Đa lớp 10 Lớp trên NF-UNSW-NB15-v3 (Không dùng mô hình bài báo)",
        "",
        "- **Tập dữ liệu sạch (`full_dedup`):** `2,139,422` luồng × `47` đặc trưng hành vi thuần túy (`0%` trùng lặp vector giữa các tập; loại bỏ 2 IP, 2 Timestamp, `MIN_TTL`/`MAX_TTL`, sửa `122,493` luồng `dur=0`).",
        "- **Phân chia:** Train `1,455,832` (68.05%) | Val `205,077` (9.59%) | Held-out Test `478,513` (22.37%).",
        "",
        "## 1. Bảng tổng hợp 6 mô hình trên Held-out Test (478,513 luồng)",
        "",
        "| Mô hình | Nhóm | Accuracy | Macro F1 (Def → Tuned) | OvR PR-AUC | Benign FPR (Số báo giả) | Nhị phân suy ra F1 | Suy luận (ms) | Dung lượng |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_sum.iterrows():
        md.append(
            f"| **{r['Model']}** | {r['Family']} | {r['Accuracy']:.4f} | "
            f"{r['Default_Macro_F1']:.4f} → **{r['Tuned_Macro_F1']:.4f}** | {r['Macro_OvR_PR_AUC']:.4f} | "
            f"{r['Benign_FPR_Pct']:.4f}% ({int(r['Benign_False_Alarms']):,}) | {r['Derived_Binary_F1']:.4f} | "
            f"{r['Test_Pred_ms']:.1f} | {r['Model_Size_KB']/1024:.2f} MB |"
        )
    md.extend([
        "",
        "## 2. F1 từng lớp trên Held-out Test (Val-Tuned)",
        "",
        "| Lớp | Support | " + " | ".join(model_cols) + " |",
        "|---|---:|" + "---:|" * len(model_cols),
    ])
    for _, r in df_cls.iterrows():
        vals = " | ".join(f"{r[c]:.4f}" for c in model_cols)
        md.append(f"| `{r['Class']}` | {int(r['Support']):,} | {vals} |")

    (out_dir / "report_benchmark_6models.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[COMPARE] Wrote 6-model benchmark summary & plots -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Train GaussianNB, DecisionTree, MLP and build 6-model comparison.")
    p.add_argument("--models", nargs="+", default=["gnb", "dt", "mlp"], choices=["gnb", "dt", "mlp"])
    p.add_argument("--compare-only", action="store_true")
    args = p.parse_args()

    if not args.compare_only:
        X_train, y_train, X_val, y_val, X_test, y_test, feat_cols, _ = load_multiclass_splits(
            data_dir=FULL_DEDUP_DIR, dtype=np.float32
        )
        print(
            f"[BENCHMARK] Loaded full_dedup: feats={len(feat_cols)} | "
            f"train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}",
            flush=True,
        )

        if "dt" in args.models:
            run_decision_tree(X_train, y_train, X_val, y_val, X_test, y_test, RESULTS_MODELS_DIR / "decision_tree")

        if "gnb" in args.models or "mlp" in args.models:
            t_sc = time.perf_counter()
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_train.astype(np.float64, copy=False))
            X_va_sc = scaler.transform(X_val.astype(np.float64, copy=False))
            sc_sec = time.perf_counter() - t_sc
            del X_train
            trim_memory()

            if "gnb" in args.models:
                run_gaussian_nb(X_tr_sc, y_train, X_va_sc, y_val, X_test, y_test, scaler, sc_sec, RESULTS_MODELS_DIR / "gaussian_nb")
            if "mlp" in args.models:
                run_mlp(X_tr_sc, y_train, X_va_sc, y_val, X_test, y_test, scaler, sc_sec, RESULTS_MODELS_DIR / "mlp")

    build_benchmark_comparison()


if __name__ == "__main__":
    main()
