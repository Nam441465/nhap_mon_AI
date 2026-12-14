#!/usr/bin/env python3
"""
train_multiclass_rf.py
10-Class Random Forest baseline on 100% of `data/processed/full_dedup/`
(1,455,832 train / 205,077 val / 478,513 held-out test; 47 clean behavioral features;
0.00% exact-vector overlap).

Strictly isolated under `results/models/rf/` — NEVER modifies existing
XGBoost or Logistic Regression artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import (  # noqa: E402
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_MULTICLASS_XGB_DIR,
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

RESULTS_RF_MC_DIR = PROJECT_ROOT / "results" / "models" / "rf"
RESULTS_LOGREG_DIR = PROJECT_ROOT / "results" / "models" / "logreg"

RF_MC_CANDIDATES = [
    {"max_depth": 20, "min_samples_leaf": 2, "weight_mode": "none"},
    {"max_depth": 20, "min_samples_leaf": 2, "weight_mode": "sqrt_balanced"},
    {"max_depth": 28, "min_samples_leaf": 2, "weight_mode": "none"},
    {"max_depth": 28, "min_samples_leaf": 2, "weight_mode": "sqrt_balanced"},
    {"max_depth": None, "min_samples_leaf": 3, "weight_mode": "none"},
    {"max_depth": None, "min_samples_leaf": 3, "weight_mode": "sqrt_balanced"},
]


def run_multiclass_rf(
    data_dir: Path = FULL_DEDUP_DIR,
    out_dir: Path = RESULTS_RF_MC_DIR,
    n_estimators: int = 150,
    n_jobs: int = 12,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, class_names = load_multiclass_splits(
        data_dir=data_dir, dtype=np.float32
    )
    num_classes = len(class_names)
    labels_all = list(range(num_classes))
    print(
        f"[MC-RF] 10-Class Dataset: feats={len(feature_cols)} | "
        f"train={len(X_train):,} | val={len(X_val):,} | heldout_test={len(X_test):,} | "
        f"n_estimators={n_estimators} | n_jobs={n_jobs}",
        flush=True,
    )

    weights_cache = {
        wm: compute_sample_weights(y_train, wm, num_classes=num_classes)
        for wm in ("none", "sqrt_balanced")
    }

    cand_rows: list[dict[str, Any]] = []
    best_model: RandomForestClassifier | None = None
    best_cfg: dict[str, Any] | None = None
    best_proba_val: np.ndarray | None = None
    best_key: tuple[float, float, float, float, int] | None = None

    for idx, cfg in enumerate(RF_MC_CANDIDATES):
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=cfg["max_depth"],
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features="sqrt",
            n_jobs=int(n_jobs),
            random_state=int(random_state),
        )
        clf.fit(X_train, y_train, sample_weight=weights_cache[cfg["weight_mode"]])
        fit_sec = round(time.perf_counter() - t0, 3)

        proba_va = clf.predict_proba(X_val).astype(np.float32, copy=False)
        val_sum, _, _ = evaluate_multiclass_predictions(y_val, proba_va, class_names=class_names)
        val_mloss = float(log_loss(y_val, proba_va, labels=labels_all))

        row = {
            "candidate_idx": idx,
            "n_estimators": int(n_estimators),
            "max_depth": "None" if cfg["max_depth"] is None else int(cfg["max_depth"]),
            "min_samples_leaf": int(cfg["min_samples_leaf"]),
            "weight_mode": str(cfg["weight_mode"]),
            "val_macro_f1": round(val_sum["macro_f1_10class"], 6),
            "val_target5_f1": round(val_sum["macro_f1_5targets"], 6),
            "val_weighted_f1": round(val_sum["weighted_f1_10class"], 6),
            "val_ovr_pr_auc": round(val_sum["macro_ovr_pr_auc"], 6),
            "val_benign_fpr_pct": val_sum["benign_fpr_pct"],
            "val_mlogloss": round(val_mloss, 6),
            "fit_time_sec": fit_sec,
        }
        cand_rows.append(row)
        print(
            f"  [Val cand {idx:02d}/{len(RF_MC_CANDIDATES)-1:02d}] depth={str(row['max_depth']):>4s} "
            f"msl={row['min_samples_leaf']} w={row['weight_mode']:13s} | "
            f"macro_f1={row['val_macro_f1']:.4f} target5={row['val_target5_f1']:.4f} "
            f"pr_auc={row['val_ovr_pr_auc']:.4f} benign_fpr={row['val_benign_fpr_pct']:.4f}% ({fit_sec:.1f}s)",
            flush=True,
        )

        key = (
            val_sum["macro_f1_10class"],
            val_sum["macro_f1_5targets"],
            val_sum["weighted_f1_10class"],
            -val_mloss,
            -idx,
        )
        if best_key is None or key > best_key:
            if best_model is not None:
                del best_model
            best_key = key
            best_model = clf
            best_cfg = dict(row)
            best_proba_val = proba_va
        else:
            del clf, proba_va
        trim_memory()

    assert best_model is not None and best_cfg is not None and best_proba_val is not None

    df_cands = pd.DataFrame(cand_rows).sort_values(
        ["val_macro_f1", "val_target5_f1", "val_weighted_f1", "candidate_idx"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    df_cands.insert(0, "rank", np.arange(1, len(df_cands) + 1))
    df_cands.to_csv(tables_dir / "val_candidates.csv", index=False)

    del X_train, weights_cache
    trim_memory()

    # Val-tuned multipliers (identical protocol to M3 XGBoost & LogReg)
    multipliers, val_def_f1, val_tun_f1 = tune_class_multipliers_on_val(y_val, best_proba_val)
    val_sum_def, _, _ = evaluate_multiclass_predictions(y_val, best_proba_val, class_names=class_names)
    val_sum_tun, _, _ = evaluate_multiclass_predictions(
        y_val, best_proba_val, class_names=class_names, multipliers=multipliers
    )
    print(
        f"[MC-RF] Best: depth={best_cfg['max_depth']}, msl={best_cfg['min_samples_leaf']}, "
        f"weight={best_cfg['weight_mode']} | Val Macro F1: default={val_def_f1:.4f} -> tuned={val_tun_f1:.4f} | "
        f"multipliers={[round(float(x), 2) for x in multipliers]}",
        flush=True,
    )

    # Single Held-out Test evaluation
    t_inf = time.perf_counter()
    proba_test = best_model.predict_proba(X_test).astype(np.float32, copy=False)
    test_pred_ms = (time.perf_counter() - t_inf) * 1000.0
    test_throughput = len(X_test) / max(test_pred_ms / 1000.0, 1e-9)

    test_sum_def, df_rep_def, cm_def = evaluate_multiclass_predictions(
        y_test, proba_test, class_names=class_names
    )
    test_sum_tun, df_rep_tun, cm_tun = evaluate_multiclass_predictions(
        y_test, proba_test, class_names=class_names, multipliers=multipliers
    )
    derived_bin = evaluate_derived_binary(y_val, best_proba_val, y_test, proba_test)

    # Feature importance
    fi_rows = []
    for i, col in enumerate(feature_cols):
        fi_rows.append({
            "feature_idx": i,
            "feature": col,
            "importance_pct": round(float(best_model.feature_importances_[i]) * 100.0, 4),
        })
    df_fi = pd.DataFrame(fi_rows).sort_values("importance_pct", ascending=False).reset_index(drop=True)
    df_fi.insert(0, "rank", np.arange(1, len(df_fi) + 1))
    df_fi.to_csv(tables_dir / "feature_importance_47features.csv", index=False)

    model_path = out_dir / "model.joblib"
    joblib.dump(best_model, model_path, compress=3)
    model_size_kb = round(model_path.stat().st_size / 1024.0, 2)

    df_rep_def.to_csv(tables_dir / "classification_report_test_default.csv", index=False)
    df_rep_tun.to_csv(tables_dir / "classification_report_test_tuned.csv", index=False)
    pd.DataFrame(cm_def, index=class_names, columns=class_names).to_csv(
        tables_dir / "confusion_matrix_10x10_default_counts.csv"
    )
    pd.DataFrame(cm_tun, index=class_names, columns=class_names).to_csv(
        tables_dir / "confusion_matrix_10x10_counts.csv"
    )
    cm_pct = np.round(cm_tun / np.maximum(cm_tun.sum(axis=1, keepdims=True), 1) * 100.0, 2)
    pd.DataFrame(cm_pct, index=class_names, columns=class_names).to_csv(
        tables_dir / "confusion_matrix_10x10_pct.csv"
    )

    total_sec = round(time.perf_counter() - t_total, 3)
    metrics_payload: dict[str, Any] = {
        "model": "RandomForest_10Class",
        "dataset": "NF-UNSW-NB15-v3_full_dedup",
        "n_classes": num_classes,
        "class_names": list(class_names),
        "n_features": len(feature_cols),
        "best_params": {
            "n_estimators": int(n_estimators),
            "max_depth": best_cfg["max_depth"],
            "min_samples_leaf": best_cfg["min_samples_leaf"],
            "max_features": "sqrt",
            "weight_mode": best_cfg["weight_mode"],
            "n_jobs": int(n_jobs),
        },
        "val_multipliers": [round(float(x), 3) for x in multipliers],
        "val_summary_default": val_sum_def,
        "val_summary_tuned": val_sum_tun,
        "test_summary_default": test_sum_def,
        "test_summary_tuned": test_sum_tun,
        "derived_binary_benign_vs_attack": derived_bin,
        "timing": {
            "best_fit_time_sec": best_cfg["fit_time_sec"],
            "total_search_time_sec": round(sum(r["fit_time_sec"] for r in cand_rows), 3),
            "test_predict_time_ms": round(test_pred_ms, 2),
            "test_throughput_flows_per_sec": round(test_throughput, 1),
            "total_script_time_sec": total_sec,
        },
        "model_size_kb": model_size_kb,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, allow_nan=False, default=json_serializer),
        encoding="utf-8",
    )

    # Read-only comparison markdown against LogReg & M3 XGBoost
    xgb_m_path = RESULTS_MULTICLASS_XGB_DIR / "metrics.json"
    xgb_rep_path = RESULTS_MULTICLASS_XGB_DIR / "tables" / "classification_report_test_tuned.csv"
    lr_m_path = RESULTS_LOGREG_DIR / "metrics.json"
    lr_rep_path = RESULTS_LOGREG_DIR / "tables" / "classification_report_test_tuned.csv"

    lines = [
        "# Baseline Đa lớp 10 Lớp: Random Forest vs Logistic Regression vs M3 XGBoost (NF-UNSW-NB15-v3 Full-Dedup)",
        "",
        f"- **Cấu hình RF thắng (chọn trên Val):** `n_estimators={n_estimators}`, `max_depth={best_cfg['max_depth']}`, `min_samples_leaf={best_cfg['min_samples_leaf']}`, `max_features='sqrt'`, `weight_mode={best_cfg['weight_mode']}` (`fit={best_cfg['fit_time_sec']:.1f}s`).",
        f"- **Held-out Test (`478,513` luồng):**",
        f"  - Default argmax: `Macro F1 = {test_sum_def['macro_f1_10class']:.4f}`, `5-Target F1 = {test_sum_def['macro_f1_5targets']:.4f}`, `Accuracy = {test_sum_def['accuracy']:.4f}`, `OvR PR-AUC = {test_sum_def['macro_ovr_pr_auc']:.4f}`, `Benign FPR = {test_sum_def['benign_fpr_pct']:.4f}%` ({test_sum_def['benign_false_alarms']} FP).",
        f"  - Val-Tuned Multipliers: `Macro F1 = {test_sum_tun['macro_f1_10class']:.4f}`, `5-Target F1 = {test_sum_tun['macro_f1_5targets']:.4f}`, `Accuracy = {test_sum_tun['accuracy']:.4f}`, `Benign FPR = {test_sum_tun['benign_fpr_pct']:.4f}%` ({test_sum_tun['benign_false_alarms']} FP).",
        f"  - Nhị phân suy ra (`1 - P(Benign)`): `F1(0.50) = {derived_bin['default_05']['f1']:.4f}`, `F1(Val th={derived_bin['val_tuned']['val_threshold']}) = {derived_bin['val_tuned']['f1']:.4f}` (`PR-AUC = {derived_bin['val_tuned']['pr_auc']:.4f}`).",
        f"  - Vận hành: `test_pred = {test_pred_ms:.1f} ms` (`{test_throughput:,.1f}` luồng/s), `model.joblib = {model_size_kb:.2f} KB` (`{model_size_kb/1024:.2f} MB`).",
    ]

    if xgb_m_path.exists() and lr_m_path.exists():
        xm = json.loads(xgb_m_path.read_text(encoding="utf-8"))
        lm = json.loads(lr_m_path.read_text(encoding="utf-8"))
        xt = xm["test_summary_tuned"]
        lt = lm["test_summary_tuned"]
        xb = xm["derived_binary_benign_vs_attack"]["val_tuned"]
        lb = lm["derived_binary_benign_vs_attack"]["val_tuned"]

        lines.extend([
            "",
            "## Đối sánh 3 mô hình 10 lớp trên Held-out Test (Val-Tuned)",
            "",
            "| Chỉ số | Logistic Regression | Random Forest (10 lớp) | M3 XGBoost (10 lớp) | Δ (XGB − RF) |",
            "|---|---:|---:|---:|---:|",
            f"| Accuracy (10 lớp) | {lt['accuracy']:.4f} | {test_sum_tun['accuracy']:.4f} | {xt['accuracy']:.4f} | {xt['accuracy'] - test_sum_tun['accuracy']:+.4f} |",
            f"| **Macro F1 (10 lớp)** | {lt['macro_f1_10class']:.4f} | {test_sum_tun['macro_f1_10class']:.4f} | **{xt['macro_f1_10class']:.4f}** | **{xt['macro_f1_10class'] - test_sum_tun['macro_f1_10class']:+.4f}** |",
            f"| **5-Target Macro F1** | {lt['macro_f1_5targets']:.4f} | {test_sum_tun['macro_f1_5targets']:.4f} | **{xt['macro_f1_5targets']:.4f}** | **{xt['macro_f1_5targets'] - test_sum_tun['macro_f1_5targets']:+.4f}** |",
            f"| Weighted F1 | {lt['weighted_f1_10class']:.4f} | {test_sum_tun['weighted_f1_10class']:.4f} | {xt['weighted_f1_10class']:.4f} | {xt['weighted_f1_10class'] - test_sum_tun['weighted_f1_10class']:+.4f} |",
            f"| Macro OvR PR-AUC | {lt['macro_ovr_pr_auc']:.4f} | {test_sum_tun['macro_ovr_pr_auc']:.4f} | {xt['macro_ovr_pr_auc']:.4f} | {xt['macro_ovr_pr_auc'] - test_sum_tun['macro_ovr_pr_auc']:+.4f} |",
            f"| Benign FPR (%) | {lt['benign_fpr_pct']:.4f}% ({lt['benign_false_alarms']}) | {test_sum_tun['benign_fpr_pct']:.4f}% ({test_sum_tun['benign_false_alarms']}) | {xt['benign_fpr_pct']:.4f}% ({xt['benign_false_alarms']}) | {xt['benign_fpr_pct'] - test_sum_tun['benign_fpr_pct']:+.4f}% |",
            f"| Nhị phân suy ra (F1) | {lb['f1']:.4f} | {derived_bin['val_tuned']['f1']:.4f} | {xb['f1']:.4f} | {xb['f1'] - derived_bin['val_tuned']['f1']:+.4f} |",
            f"| Suy luận 478k (ms) | {lm['timing']['test_predict_time_ms']:.1f} | {test_pred_ms:.1f} | {xm['timing']['test_predict_time_ms']:.1f} | — |",
            f"| Dung lượng (KB) | {lm['model_size_kb']:.1f} | {model_size_kb:.1f} | {xm['model_size_kb']:.1f} | — |",
        ])

        if xgb_rep_path.exists() and lr_rep_path.exists():
            xdf = pd.read_csv(xgb_rep_path).set_index("Class")
            ldf = pd.read_csv(lr_rep_path).set_index("Class")
            lines.extend([
                "",
                "## F1 từng lớp trên Held-out Test (Val-Tuned)",
                "",
                "| Lớp | Support | LogReg | RF 10 lớp | M3 XGBoost | Δ (XGB − RF) |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for _, r in df_rep_tun.iterrows():
                cn = r["Class"]
                rf_f1 = float(r["F1"])
                lr_f1 = float(ldf.loc[cn, "F1"])
                xgb_f1 = float(xdf.loc[cn, "F1"])
                lines.append(f"| `{cn}` | {int(r['Support']):,} | {lr_f1:.4f} | {rf_f1:.4f} | **{xgb_f1:.4f}** | {xgb_f1 - rf_f1:+.4f} |")

    (out_dir / "report_rf_vs_xgb.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[MC-RF] DONE in {total_sec:.1f}s -> {out_dir}", flush=True)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10-Class Random Forest baseline on full_dedup.")
    p.add_argument("--data-dir", type=Path, default=FULL_DEDUP_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULTS_RF_MC_DIR)
    p.add_argument("--n-estimators", type=int, default=150)
    p.add_argument("--n-jobs", type=int, default=12)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_multiclass_rf(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
    )
