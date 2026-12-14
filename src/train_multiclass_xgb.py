#!/usr/bin/env python3
"""
train_multiclass_xgb.py
10-Class Multi-class XGBoost IDS trained on 100% of `data/processed/full_dedup/`
(1,455,832 train / 205,077 val / 478,513 held-out test; 47 clean behavioral features;
0.00% data leakage).

Key design features:
  1. Objective: `multi:softprob` (num_class=10, eval_metric='mlogloss', tree_method='hist').
  2. Imbalance handling via 3-fold Stratified CV on `train` ONLY comparing:
       - weight_mode='none' (uniform weights = 1.0)
       - weight_mode='sqrt_balanced' (w_c ~ sqrt(N / (10 * N_c)), normalized to mean 1.0)
     across a transparent 12-candidate grid (max_depth in [6, 8, 10] x min_child_weight in [1, 5] x 2).
     Every candidate checkpoints immediately under `cv_checkpoints/cand_XX.json`.
  3. Refits winning config on 100% of `train` (`1,455,832` rows).
  4. Evaluates BOTH:
       - Default `argmax P(c | x)` (uncalibrated decision)
       - Val-tuned constrained class multipliers `argmax (m_c * P(c | x))` (m_0 = 1.0,
         m_c in [0.4, 2.5], tuned strictly on `val` with Benign FPR guardrail).
  5. Reports full 10-class metrics, 10x10 confusion matrix, derived binary IDS metrics
     (Benign vs Any Attack), and v3 IAT feature gain contribution.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import (  # noqa: E402
    FINE_THRESHOLDS,
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    MULTICLASS_TO_ID,
    RANDOM_STATE,
    RESULTS_MULTICLASS_XGB_DIR,
    TARGET_ATTACKS,
    evaluate_binary_predictions,
    json_serializer,
    load_multiclass_splits,
    trim_memory,
    vectorized_threshold_sweep_full,
)

IAT_FEATURES = {
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
}

TARGET_ATTACK_IDS = [MULTICLASS_TO_ID[a] for a in TARGET_ATTACKS]

XGB_MC_MAX_DEPTH_GRID = [6, 8, 10]
XGB_MC_MIN_CHILD_WEIGHT_GRID = [1, 5]
XGB_MC_WEIGHT_MODES = ["none", "sqrt_balanced"]
XGB_MC_LEARNING_RATE = 0.08
XGB_MC_MAX_ESTIMATORS = 800
XGB_MC_EARLY_STOPPING_ROUNDS = 40
XGB_MC_SUBSAMPLE = 0.8
XGB_MC_COLSAMPLE_BYTREE = 0.8
XGB_MC_REG_LAMBDA = 1.0


def compute_sample_weights(
    y: np.ndarray,
    weight_mode: str,
    num_classes: int = 10,
) -> np.ndarray:
    """Compute per-sample weights for 10-class XGBoost training."""
    y_arr = np.asarray(y, dtype=np.int64)
    if weight_mode == "none":
        return np.ones(len(y_arr), dtype=np.float32)
    if weight_mode == "sqrt_balanced":
        counts = np.bincount(y_arr, minlength=num_classes).astype(np.float64)
        cls_w = np.sqrt(len(y_arr) / np.maximum(num_classes * counts, 1.0))
        w = cls_w[y_arr]
        w = w / np.mean(w)
        return w.astype(np.float32)
    raise ValueError(f"Unsupported weight_mode: {weight_mode!r}. Expected 'none' or 'sqrt_balanced'.")


def build_multiclass_param_grid(
    max_depths: list[int] = XGB_MC_MAX_DEPTH_GRID,
    min_child_weights: list[int] = XGB_MC_MIN_CHILD_WEIGHT_GRID,
    weight_modes: list[str] = XGB_MC_WEIGHT_MODES,
) -> list[dict[str, Any]]:
    """Build transparent 12-candidate hyperparameter grid (3 depths x 2 mcw x 2 weight modes)."""
    grid: list[dict[str, Any]] = []
    for idx, (depth, mcw, wm) in enumerate(
        itertools.product(max_depths, min_child_weights, weight_modes)
    ):
        grid.append({
            "candidate_idx": idx,
            "max_depth": int(depth),
            "min_child_weight": int(mcw),
            "weight_mode": str(wm),
        })
    return grid


def _make_mc_xgb_classifier(
    max_depth: int,
    min_child_weight: int,
    n_estimators: int,
    num_classes: int = 10,
    early_stopping_rounds: int | None = None,
    learning_rate: float = XGB_MC_LEARNING_RATE,
    n_jobs: int = 12,
    device: str = "cpu",
    random_state: int = RANDOM_STATE,
) -> XGBClassifier:
    kwargs: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "min_child_weight": int(min_child_weight),
        "subsample": XGB_MC_SUBSAMPLE,
        "colsample_bytree": XGB_MC_COLSAMPLE_BYTREE,
        "reg_lambda": XGB_MC_REG_LAMBDA,
        "tree_method": "hist",
        "device": device,
        "objective": "multi:softprob",
        "num_class": int(num_classes),
        "eval_metric": "mlogloss",
        "random_state": int(random_state),
        "n_jobs": int(n_jobs),
    }
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    return XGBClassifier(**kwargs)


def run_multiclass_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: list[dict[str, Any]],
    out_dir: Path,
    num_classes: int = 10,
    cv: int = 3,
    max_estimators: int = XGB_MC_MAX_ESTIMATORS,
    early_stopping_rounds: int = XGB_MC_EARLY_STOPPING_ROUNDS,
    learning_rate: float = XGB_MC_LEARNING_RATE,
    n_jobs: int = 12,
    device: str = "cpu",
    random_state: int = RANDOM_STATE,
    force: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    3-fold Stratified K-Fold CV strictly on `train`, with per-candidate checkpointing
    under `out_dir/cv_checkpoints/`. Ranks candidates by mean 10-class Macro F1.
    """
    ckpt_dir = out_dir / "cv_checkpoints"
    tables_dir = out_dir / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    folds = list(skf.split(X_train, y_train))
    labels_all = list(range(num_classes))

    rows: list[dict[str, Any]] = []
    for cfg in param_grid:
        cidx = int(cfg["candidate_idx"])
        ckpt_path = ckpt_dir / f"cand_{cidx:02d}.json"
        if not force and ckpt_path.exists():
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                int(cached.get("max_depth", -1)) == int(cfg["max_depth"])
                and int(cached.get("min_child_weight", -1)) == int(cfg["min_child_weight"])
                and str(cached.get("weight_mode", "")) == str(cfg["weight_mode"])
                and int(cached.get("cv_folds", -1)) == int(cv)
            ):
                rows.append(cached)
                print(
                    f"  [CV:SKIP cand {cidx:02d}] depth={cfg['max_depth']} mcw={cfg['min_child_weight']} "
                    f"w={cfg['weight_mode']} | macro_f1={cached['mean_cv_macro_f1']:.4f}",
                    flush=True,
                )
                continue

        t0 = time.perf_counter()
        fold_macro_f1s: list[float] = []
        fold_weighted_f1s: list[float] = []
        fold_target5_f1s: list[float] = []
        fold_mlogloss: list[float] = []
        fold_best_iters: list[int] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            w_tr = compute_sample_weights(y_train[tr_idx], cfg["weight_mode"], num_classes=num_classes)
            clf = _make_mc_xgb_classifier(
                max_depth=cfg["max_depth"],
                min_child_weight=cfg["min_child_weight"],
                n_estimators=max_estimators,
                num_classes=num_classes,
                early_stopping_rounds=early_stopping_rounds,
                learning_rate=learning_rate,
                n_jobs=n_jobs,
                device=device,
                random_state=random_state + fold_idx,
            )
            clf.fit(
                X_train[tr_idx],
                y_train[tr_idx],
                sample_weight=w_tr,
                eval_set=[(X_train[va_idx], y_train[va_idx])],
                verbose=False,
            )
            best_iter = int(getattr(clf, "best_iteration", max_estimators - 1)) + 1
            prob_va = clf.predict_proba(X_train[va_idx])
            y_pred_va = np.argmax(prob_va, axis=1)

            per_cls_f1 = f1_score(y_train[va_idx], y_pred_va, labels=labels_all, average=None, zero_division=0)
            macro_f1 = float(np.mean(per_cls_f1))
            weighted_f1 = float(f1_score(y_train[va_idx], y_pred_va, average="weighted", zero_division=0))
            target5_f1 = float(np.mean([per_cls_f1[tid] for tid in TARGET_ATTACK_IDS]))
            mloss = float(log_loss(y_train[va_idx], prob_va, labels=labels_all))

            fold_macro_f1s.append(macro_f1)
            fold_weighted_f1s.append(weighted_f1)
            fold_target5_f1s.append(target5_f1)
            fold_mlogloss.append(mloss)
            fold_best_iters.append(best_iter)

            del clf, prob_va, y_pred_va, w_tr
            trim_memory()

        mean_best_iter = int(max(10, min(max_estimators, round(float(np.mean(fold_best_iters))))))
        row: dict[str, Any] = {
            "candidate_idx": cidx,
            "max_depth": int(cfg["max_depth"]),
            "min_child_weight": int(cfg["min_child_weight"]),
            "weight_mode": str(cfg["weight_mode"]),
            "cv_folds": int(cv),
            "mean_cv_macro_f1": round(float(np.mean(fold_macro_f1s)), 6),
            "std_cv_macro_f1": round(float(np.std(fold_macro_f1s)), 6),
            "mean_cv_target5_f1": round(float(np.mean(fold_target5_f1s)), 6),
            "mean_cv_weighted_f1": round(float(np.mean(fold_weighted_f1s)), 6),
            "mean_cv_mlogloss": round(float(np.mean(fold_mlogloss)), 6),
            "mean_best_iter": mean_best_iter,
            "cv_fit_time_sec": round(time.perf_counter() - t0, 3),
        }
        for fi in range(cv):
            row[f"split{fi}_macro_f1"] = round(fold_macro_f1s[fi], 6)
            row[f"split{fi}_target5_f1"] = round(fold_target5_f1s[fi], 6)
            row[f"split{fi}_mlogloss"] = round(fold_mlogloss[fi], 6)
            row[f"split{fi}_best_iter"] = int(fold_best_iters[fi])

        ckpt_path.write_text(
            json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False, default=json_serializer),
            encoding="utf-8",
        )
        rows.append(row)
        print(
            f"  [CV cand {cidx:02d}/{len(param_grid)-1:02d}] depth={cfg['max_depth']:2d} "
            f"mcw={cfg['min_child_weight']} w={cfg['weight_mode']:13s} | "
            f"macro_f1={row['mean_cv_macro_f1']:.4f} target5_f1={row['mean_cv_target5_f1']:.4f} "
            f"mlogloss={row['mean_cv_mlogloss']:.4f} iter={mean_best_iter} ({row['cv_fit_time_sec']:.1f}s)",
            flush=True,
        )

    df_cv = pd.DataFrame(rows).sort_values(
        ["mean_cv_macro_f1", "mean_cv_target5_f1", "mean_cv_weighted_f1", "candidate_idx"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    df_cv.insert(0, "rank", np.arange(1, len(df_cv) + 1))
    df_cv.to_csv(tables_dir / "cv_all_candidates.csv", index=False)

    best_row = df_cv.iloc[0].to_dict()
    return best_row, df_cv


def tune_class_multipliers_on_val(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    min_mult: float = 0.4,
    max_mult: float = 2.5,
    step: float = 0.05,
    n_rounds: int = 3,
    max_benign_fpr: float = 0.005,
) -> tuple[np.ndarray, float, float]:
    """
    Coordinate-ascent post-processing on `val` probabilities:
      y_pred = argmax_c (m_c * P(c | x)), with m_0 = 1.0 anchored for Benign.
    Maximizes 10-class Macro F1 on `val` subject to keeping Benign FPR bounded.
    """
    num_classes = proba_val.shape[1]
    labels_all = list(range(num_classes))
    benign_mask = y_val == 0
    n_benign = int(benign_mask.sum())

    m = np.ones(num_classes, dtype=np.float64)
    base_pred = np.argmax(proba_val, axis=1)
    base_macro_f1 = float(f1_score(y_val, base_pred, labels=labels_all, average="macro", zero_division=0))
    base_fpr = float((base_pred[benign_mask] != 0).sum() / max(n_benign, 1))
    fpr_cap = max(float(max_benign_fpr), base_fpr + 0.0005)

    best_score = base_macro_f1
    grid = np.round(np.arange(min_mult, max_mult + 1e-9, step), 3)

    for _ in range(n_rounds):
        improved = False
        for c in range(1, num_classes):
            cur_val = m[c]
            best_c = cur_val
            # Precompute max score across all classes != c so each candidate only checks class c!
            scaled = proba_val * m[None, :]
            other_cols = [j for j in range(num_classes) if j != c]
            other_best_idx = np.argmax(scaled[:, other_cols], axis=1)
            other_best_class = np.asarray(other_cols, dtype=np.int64)[other_best_idx]
            other_best_score = scaled[np.arange(len(y_val)), other_best_class]
            p_c = proba_val[:, c]

            for cand in grid:
                pred = np.where(p_c * cand > other_best_score, c, other_best_class)
                if n_benign > 0:
                    fpr = float((pred[benign_mask] != 0).sum() / n_benign)
                    if fpr > fpr_cap:
                        continue
                sc = float(f1_score(y_val, pred, labels=labels_all, average="macro", zero_division=0))
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_c = float(cand)
                    improved = True
            m[c] = best_c
        if not improved:
            break

    return m, base_macro_f1, best_score


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str] = MULTICLASS_NAMES,
    multipliers: np.ndarray | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    """Compute complete 10-class metrics, per-class report DataFrame, and 10x10 confusion matrix."""
    num_classes = len(class_names)
    labels_all = list(range(num_classes))
    scores = proba if multipliers is None else proba * np.asarray(multipliers, dtype=np.float64)[None, :]
    y_pred = np.argmax(scores, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=labels_all)
    per_prec = precision_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=labels_all, average=None, zero_division=0)

    rows = []
    ovr_prs = []
    for cid, cname in enumerate(class_names):
        sup = int((y_true == cid).sum())
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        if sup > 0:
            pr_auc = float(average_precision_score((y_true == cid).astype(np.int8), proba[:, cid]))
        else:
            pr_auc = 0.0
        ovr_prs.append(pr_auc)
        rows.append({
            "Class_ID": cid,
            "Class": cname,
            "Is_Paper_Target": cname in TARGET_ATTACKS,
            "Support": sup,
            "Precision": round(float(per_prec[cid]), 4),
            "Recall": round(float(per_rec[cid]), 4),
            "F1": round(float(per_f1[cid]), 4),
            "OvR_PR_AUC": round(pr_auc, 4),
            "TP": tp,
            "FP": fp,
            "FN": fn,
        })

    df_rep = pd.DataFrame(rows)
    n_ben = int((y_true == 0).sum())
    ben_fp = int((y_pred[y_true == 0] != 0).sum()) if n_ben > 0 else 0

    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1_10class": float(np.mean(per_f1)),
        "weighted_f1_10class": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1_5targets": float(np.mean([per_f1[tid] for tid in TARGET_ATTACK_IDS])),
        "macro_precision_10class": float(np.mean(per_prec)),
        "macro_recall_10class": float(np.mean(per_rec)),
        "macro_ovr_pr_auc": float(np.mean(ovr_prs)),
        "benign_fpr_pct": round(100.0 * ben_fp / max(n_ben, 1), 4),
        "benign_false_alarms": ben_fp,
    }
    return summary, df_rep, cm


def evaluate_derived_binary(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    y_test: np.ndarray,
    proba_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate derived Stage-1 binary detection (Benign=0 vs Any Attack=1, p_atk = 1 - P(Benign))."""
    yv_bin = (y_val != 0).astype(np.int8)
    yt_bin = (y_test != 0).astype(np.int8)
    pv_atk = 1.0 - proba_val[:, 0].astype(np.float64)
    pt_atk = 1.0 - proba_test[:, 0].astype(np.float64)

    _, _, df_sw = vectorized_threshold_sweep_full(yv_bin, pv_atk, thresholds=FINE_THRESHOLDS)
    max_f1 = float(df_sw["f1"].max())
    tied = df_sw.loc[np.isclose(df_sw["f1"].to_numpy(), max_f1, atol=1e-12), "threshold"].to_numpy()
    best_t = float(tied[len(tied) // 2])

    m_def = evaluate_binary_predictions(yt_bin, (pt_atk >= 0.50).astype(np.int8))
    m_def["pr_auc"] = float(average_precision_score(yt_bin, pt_atk))
    m_tuned = evaluate_binary_predictions(yt_bin, (pt_atk >= best_t).astype(np.int8))
    m_tuned["pr_auc"] = m_def["pr_auc"]
    m_tuned["val_threshold"] = round(best_t, 3)

    return {"default_05": m_def, "val_tuned": m_tuned}


def _extract_feature_importance(model: XGBClassifier, feature_cols: list[str]) -> pd.DataFrame:
    booster = model.get_booster()
    gain_map = booster.get_score(importance_type="gain")
    weight_map = booster.get_score(importance_type="weight")
    total_gain = sum(gain_map.values()) or 1.0

    rows = []
    for i, col in enumerate(feature_cols):
        fkey = f"f{i}"
        gain = float(gain_map.get(fkey, 0.0))
        weight = float(weight_map.get(fkey, 0.0))
        rows.append({
            "feature_idx": i,
            "feature": col,
            "is_v3_iat": col in IAT_FEATURES,
            "gain": round(gain, 6),
            "gain_pct": round(100.0 * gain / total_gain, 4),
            "weight": int(weight),
        })
    df_imp = pd.DataFrame(rows).sort_values(["gain", "weight"], ascending=[False, False]).reset_index(drop=True)
    df_imp.insert(0, "rank", np.arange(1, len(df_imp) + 1))
    return df_imp


def _debug_stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    limit: int,
    min_per_class: int = 8,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified subsample strictly for pytest dry-run, preserving ALL 10 classes."""
    if len(y) <= limit:
        return X, y
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    n_tot = len(y)
    for cid in np.unique(y):
        c_idx = np.flatnonzero(y == cid)
        target_n = min(len(c_idx), max(min_per_class, int(round(limit * len(c_idx) / n_tot))))
        chosen.append(rng.choice(c_idx, size=target_n, replace=False))
    idx = np.concatenate(chosen)
    rng.shuffle(idx)
    return np.ascontiguousarray(X[idx], dtype=np.float32), y[idx].astype(np.int8)


def run_multiclass_xgb(
    data_dir: Path = FULL_DEDUP_DIR,
    out_dir: Path = RESULTS_MULTICLASS_XGB_DIR,
    stress_test_dir: Path | None = None,
    cv: int = 3,
    max_depths: list[int] = XGB_MC_MAX_DEPTH_GRID,
    min_child_weights: list[int] = XGB_MC_MIN_CHILD_WEIGHT_GRID,
    weight_modes: list[str] = XGB_MC_WEIGHT_MODES,
    max_estimators: int = XGB_MC_MAX_ESTIMATORS,
    early_stopping_rounds: int = XGB_MC_EARLY_STOPPING_ROUNDS,
    learning_rate: float = XGB_MC_LEARNING_RATE,
    n_jobs: int = 12,
    device: str = "cpu",
    force: bool = False,
    max_rows_debug: int | None = None,
) -> dict[str, Any]:
    """Run full 10-class XGBoost training & evaluation on 100% of `full_dedup/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    if not force and metrics_path.exists() and (out_dir / "model.joblib").exists():
        print(f"[SKIP] Multiclass XGBoost already archived at {out_dir}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    X_tr, y_tr, X_val, y_val, X_te, y_te, feature_cols, class_names = load_multiclass_splits(
        data_dir=data_dir, dtype=np.float32
    )
    if max_rows_debug is not None:
        X_tr, y_tr = _debug_stratified_subsample(X_tr, y_tr, max_rows_debug, min_per_class=max(6, cv * 3))
        X_val, y_val = _debug_stratified_subsample(X_val, y_val, max(400, max_rows_debug // 4), min_per_class=4)
        X_te, y_te = _debug_stratified_subsample(X_te, y_te, max(600, max_rows_debug // 2), min_per_class=4)

    num_classes = len(class_names)
    print(
        f"[MC-XGB] 10-Class Dataset: feats={len(feature_cols)} | "
        f"train={len(y_tr):,} | val={len(y_val):,} | heldout_test={len(y_te):,}",
        flush=True,
    )

    # 1. 3-Fold Stratified CV strictly on `train`
    param_grid = build_multiclass_param_grid(
        max_depths=max_depths,
        min_child_weights=min_child_weights,
        weight_modes=weight_modes,
    )
    t_cv = time.perf_counter()
    best_cfg, df_cv = run_multiclass_cv(
        X_tr,
        y_tr,
        param_grid=param_grid,
        out_dir=out_dir,
        num_classes=num_classes,
        cv=cv,
        max_estimators=max_estimators,
        early_stopping_rounds=early_stopping_rounds,
        learning_rate=learning_rate,
        n_jobs=n_jobs,
        device=device,
        random_state=RANDOM_STATE,
        force=force,
    )
    cv_time_sec = round(time.perf_counter() - t_cv, 3)

    best_params = {
        "max_depth": int(best_cfg["max_depth"]),
        "min_child_weight": int(best_cfg["min_child_weight"]),
        "weight_mode": str(best_cfg["weight_mode"]),
        "n_estimators": int(best_cfg["mean_best_iter"]),
        "learning_rate": float(learning_rate),
        "subsample": XGB_MC_SUBSAMPLE,
        "colsample_bytree": XGB_MC_COLSAMPLE_BYTREE,
        "reg_lambda": XGB_MC_REG_LAMBDA,
        "tree_method": "hist",
        "device": device,
        "objective": "multi:softprob",
        "num_class": num_classes,
    }
    print(
        f"[MC-XGB] CV finished in {cv_time_sec:.1f}s | Winner: depth={best_params['max_depth']}, "
        f"mcw={best_params['min_child_weight']}, weight={best_params['weight_mode']}, "
        f"n_estimators={best_params['n_estimators']} | CV Macro F1={best_cfg['mean_cv_macro_f1']:.4f}",
        flush=True,
    )

    # 2. Refit final model on 100% of `train`
    t_fit = time.perf_counter()
    w_full_tr = compute_sample_weights(y_tr, best_params["weight_mode"], num_classes=num_classes)
    final_model = _make_mc_xgb_classifier(
        max_depth=best_params["max_depth"],
        min_child_weight=best_params["min_child_weight"],
        n_estimators=best_params["n_estimators"],
        num_classes=num_classes,
        early_stopping_rounds=None,
        learning_rate=learning_rate,
        n_jobs=n_jobs,
        device=device,
        random_state=RANDOM_STATE,
    )
    final_model.fit(X_tr, y_tr, sample_weight=w_full_tr, verbose=False)
    train_time_sec = round(time.perf_counter() - t_fit, 3)
    del X_tr, y_tr, w_full_tr
    trim_memory()

    model_path = out_dir / "model.joblib"
    joblib.dump(final_model, model_path, compress=3)
    model_size_kb = round(model_path.stat().st_size / 1024.0, 2)

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_imp = _extract_feature_importance(final_model, feature_cols)
    df_imp.to_csv(tables_dir / "feature_importance_47features.csv", index=False)
    iat_gain_pct = round(float(df_imp.loc[df_imp["is_v3_iat"], "gain_pct"].sum()), 4)

    # 3. Validation probabilities & constrained multiplier tuning
    t_vp = time.perf_counter()
    proba_val = final_model.predict_proba(X_val).astype(np.float32)
    val_pred_ms = round((time.perf_counter() - t_vp) * 1000.0, 2)
    np.save(out_dir / "proba_val.npy", proba_val)

    multipliers, val_def_f1, val_tuned_f1 = tune_class_multipliers_on_val(y_val, proba_val)
    val_sum_def, _, _ = evaluate_multiclass_predictions(y_val, proba_val, class_names, multipliers=None)
    val_sum_tuned, _, _ = evaluate_multiclass_predictions(y_val, proba_val, class_names, multipliers=multipliers)
    print(
        f"[MC-XGB] Val 10-Class Macro F1: default={val_def_f1:.4f} -> val-tuned={val_tuned_f1:.4f} "
        f"(multipliers={np.round(multipliers, 2).tolist()})",
        flush=True,
    )

    # 4. Held-out Test evaluation (100% mixed 478,513 rows)
    t_tp = time.perf_counter()
    proba_test = final_model.predict_proba(X_te).astype(np.float32)
    test_pred_sec = time.perf_counter() - t_tp
    test_pred_ms = round(test_pred_sec * 1000.0, 2)
    flows_per_sec = round(len(y_te) / max(test_pred_sec, 1e-9), 1)
    np.save(out_dir / "proba_test.npy", proba_test)

    te_sum_def, df_rep_def, cm_def = evaluate_multiclass_predictions(y_te, proba_test, class_names, multipliers=None)
    te_sum_tuned, df_rep_tuned, cm_tuned = evaluate_multiclass_predictions(
        y_te, proba_test, class_names, multipliers=multipliers
    )
    derived_bin = evaluate_derived_binary(y_val, proba_val, y_te, proba_test)

    df_rep_def.to_csv(tables_dir / "classification_report_test_default.csv", index=False)
    df_rep_tuned.to_csv(tables_dir / "classification_report_test_tuned.csv", index=False)

    df_cm_counts = pd.DataFrame(cm_tuned, index=class_names, columns=class_names)
    df_cm_counts.index.name = "True \\ Pred"
    df_cm_counts.to_csv(tables_dir / "confusion_matrix_10x10_counts.csv")

    cm_row_sum = np.maximum(cm_tuned.sum(axis=1, keepdims=True), 1)
    df_cm_pct = pd.DataFrame(np.round(cm_tuned / cm_row_sum * 100.0, 2), index=class_names, columns=class_names)
    df_cm_pct.index.name = "True \\ Pred (%)"
    df_cm_pct.to_csv(tables_dir / "confusion_matrix_10x10_pct.csv")

    df_cm_def_counts = pd.DataFrame(cm_def, index=class_names, columns=class_names)
    df_cm_def_counts.index.name = "True \\ Pred"
    df_cm_def_counts.to_csv(tables_dir / "confusion_matrix_10x10_default_counts.csv")

    total_time_sec = round(time.perf_counter() - t_start, 3)

    metrics_obj: dict[str, Any] = {
        "model": "XGBoost_10Class",
        "dataset": "NF-UNSW-NB15-v3_full_dedup",
        "n_classes": num_classes,
        "class_names": class_names,
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "v3_iat_gain_pct": iat_gain_pct,
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_te)),
        "n_cv_candidates": len(df_cv),
        "cv_folds": cv,
        "best_cv_macro_f1": float(best_cfg["mean_cv_macro_f1"]),
        "best_cv_target5_f1": float(best_cfg["mean_cv_target5_f1"]),
        "best_params": best_params,
        "val_multipliers": [round(float(x), 3) for x in multipliers],
        "val_summary_default": val_sum_def,
        "val_summary_tuned": val_sum_tuned,
        "test_summary_default": te_sum_def,
        "test_summary_tuned": te_sum_tuned,
        "derived_binary_benign_vs_attack": derived_bin,
        "timing": {
            "cv_time_sec": cv_time_sec,
            "train_time_sec": train_time_sec,
            "val_predict_time_ms": val_pred_ms,
            "test_predict_time_ms": test_pred_ms,
            "test_throughput_flows_per_sec": flows_per_sec,
            "total_time_sec": total_time_sec,
        },
        "model_size_kb": model_size_kb,
    }
    metrics_path.write_text(
        json.dumps(metrics_obj, indent=2, ensure_ascii=False, allow_nan=False, default=json_serializer),
        encoding="utf-8",
    )

    build_multiclass_tables_and_plots(out_dir=out_dir, stress_test_dir=stress_test_dir)
    print(
        f"[MC-XGB DONE] Test Default MacroF1={te_sum_def['macro_f1_10class']:.4f} "
        f"(5-Target={te_sum_def['macro_f1_5targets']:.4f}) | "
        f"Tuned MacroF1={te_sum_tuned['macro_f1_10class']:.4f} "
        f"(5-Target={te_sum_tuned['macro_f1_5targets']:.4f}) | "
        f"Size={model_size_kb:.1f} KB | Pred={test_pred_ms:.1f}ms ({flows_per_sec:,.0f} flows/s)",
        flush=True,
    )
    return metrics_obj


def _plot_confusion_matrix_heatmap(df_cm_pct: pd.DataFrame, save_path: Path) -> None:
    mat = df_cm_pct.to_numpy(dtype=np.float64)
    labels = df_cm_pct.index.tolist()
    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=180)
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title("10-Class XGBoost Confusion Matrix (Row-Normalized %, Full-478k Test)", fontsize=11.5, fontweight="bold")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            clr = "white" if v >= 55.0 else "#1e293b"
            txt = f"{v:.1f}%" if v >= 0.05 or i == j else "0"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=clr)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Recall / Row %", fontsize=9)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_f1(df_def: pd.DataFrame, df_tuned: pd.DataFrame, save_path: Path) -> None:
    classes = df_tuned["Class"].tolist()
    x = np.arange(len(classes))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=180)
    b1 = ax.bar(x - w / 2, df_def["F1"], w, label="Default argmax", color="#4299e1")
    b2 = ax.bar(x + w / 2, df_tuned["F1"], w, label="Val-Tuned Multipliers", color="#2f855a")
    for bars in (b1, b2):
        for b in bars:
            v = float(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Held-out Test F1-Score")
    ax.set_title("XGBoost 10-Class Per-Class F1 on Full-478k Mixed Test", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_top15_features(df_imp: pd.DataFrame, save_path: Path) -> None:
    sub = df_imp.head(15).iloc[::-1]
    colors = ["#dd6b20" if bool(is_iat) else "#2f855a" for is_iat in sub["is_v3_iat"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=180)
    ax.barh(sub["feature"], sub["gain_pct"], color=colors)
    for idx, (_, r) in enumerate(sub.iterrows()):
        ax.text(float(r["gain_pct"]) + 0.25, idx, f"{r['gain_pct']:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("Feature Gain (%) — Orange = NF-v3 New IAT Feature")
    ax.set_title("Top 15 Most Important Behavioral Features in 10-Class XGBoost", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_before_vs_after_mixed(df_cmp: pd.DataFrame, save_path: Path) -> None:
    attacks = df_cmp["Attack"].tolist()
    x = np.arange(len(attacks))
    w = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=180)
    series = [
        ("M1: RF Filtered (Mixed Test)", df_cmp["M1_RF_Mixed_F1"].tolist(), "#e53e3e"),
        ("M2: XGB Filtered (Mixed Test)", df_cmp["M2_XGB_Mixed_F1"].tolist(), "#dd6b20"),
        ("M3: XGB 10-Class Full-v3", df_cmp["M3_XGB10_Tuned_F1"].tolist(), "#2f855a"),
    ]
    for i, (lbl, vals, clr) in enumerate(series):
        offset = (i - 1.0) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=clr, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)

    ax.set_xticks(x)
    ax.set_xticklabels(attacks, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-Score on Full-478k Mixed Held-out Test")
    ax.set_title("Before vs After on Full-478k Mixed Test: Filtered Binary (M1/M2) vs 10-Class XGBoost (M3)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def build_multiclass_tables_and_plots(
    out_dir: Path = RESULTS_MULTICLASS_XGB_DIR,
    stress_test_dir: Path | None = None,
) -> dict[str, Path]:
    """Aggregate archived 10-class results into tables, charts, and Markdown report."""
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    m_path = out_dir / "metrics.json"
    if not m_path.exists():
        return outputs
    m = json.loads(m_path.read_text(encoding="utf-8"))

    df_def = pd.read_csv(tables_dir / "classification_report_test_default.csv")
    df_tuned = pd.read_csv(tables_dir / "classification_report_test_tuned.csv")
    df_cm_pct = pd.read_csv(tables_dir / "confusion_matrix_10x10_pct.csv", index_col=0)
    df_imp = pd.read_csv(tables_dir / "feature_importance_47features.csv")

    # IAT contribution table
    df_iat = df_imp[df_imp["is_v3_iat"]].copy()
    p_iat = tables_dir / "table_v3_iat_multiclass_contribution.csv"
    df_iat.to_csv(p_iat, index=False)
    outputs["iat_contribution"] = p_iat

    # Figures
    p_hm = figures_dir / "confusion_matrix_10x10_heatmap.png"
    _plot_confusion_matrix_heatmap(df_cm_pct, p_hm)
    outputs["fig_cm"] = p_hm

    p_f1 = figures_dir / "per_class_f1_10classes.png"
    _plot_per_class_f1(df_def, df_tuned, p_f1)
    outputs["fig_f1"] = p_f1

    p_imp = figures_dir / "top15_feature_importance_multiclass.png"
    _plot_top15_features(df_imp, p_imp)
    outputs["fig_imp"] = p_imp

    # Optional comparison against an external mixed stress test CSV if explicitly provided
    df_cmp: pd.DataFrame | None = None
    p_stress = (stress_test_dir / "tables" / "table_mixed_stress_test_m1_m2.csv") if stress_test_dir is not None else None
    if p_stress is not None and p_stress.exists():
        df_st = pd.read_csv(p_stress)
        st_rf_no = df_st[df_st["Model"] == "RF_NoSMOTE"].set_index("Attack")
        st_rf_sm = df_st[df_st["Model"] == "RF_SMOTE"].set_index("Attack")
        st_xgb = df_st[df_st["Model"] == "XGB_PaperRatio"].set_index("Attack")
        mc_def_map = df_def.set_index("Class")
        mc_tun_map = df_tuned.set_index("Class")

        cmp_rows = []
        for atk in TARGET_ATTACKS:
            m1_f1 = max(float(st_rf_no.loc[atk, "Mixed_F1"]), float(st_rf_sm.loc[atk, "Mixed_F1"]))
            m2_f1 = float(st_xgb.loc[atk, "Mixed_F1"])
            m3_def = float(mc_def_map.loc[atk, "F1"])
            m3_tun = float(mc_tun_map.loc[atk, "F1"])
            cmp_rows.append({
                "Attack": atk,
                "M1_RF_Mixed_F1": round(m1_f1, 4),
                "M2_XGB_Mixed_F1": round(m2_f1, 4),
                "M3_XGB10_Default_F1": round(m3_def, 4),
                "M3_XGB10_Tuned_F1": round(m3_tun, 4),
                "Gain_M3_vs_M1": round(m3_tun - m1_f1, 4),
                "Gain_M3_vs_M2": round(m3_tun - m2_f1, 4),
            })
        df_cmp = pd.DataFrame(cmp_rows)
        p_cmp = tables_dir / "table_comparison_mixed_478k_before_vs_after.csv"
        df_cmp.to_csv(p_cmp, index=False)
        outputs["comp_before_after"] = p_cmp

        p_cmp_fig = figures_dir / "comparison_mixed_478k_5targets_before_vs_after.png"
        _plot_before_vs_after_mixed(df_cmp, p_cmp_fig)
        outputs["fig_before_after"] = p_cmp_fig

    # Markdown report
    bp = m["best_params"]
    ti = m["timing"]
    sd = m["test_summary_default"]
    st = m["test_summary_tuned"]
    db = m["derived_binary_benign_vs_attack"]["val_tuned"]

    lines = [
        "# Báo cáo Mô hình 3 — XGBoost Đa lớp (10 lớp) trên Toàn tập NF-UNSW-NB15-v3",
        "",
        f"- **Dữ liệu:** 100% `data/processed/full_dedup/` (`47` đặc trưng hành vi thuần túy, `0%` data leakage, `heldout_test` = **{m['test_rows']:,} dòng** gồm đủ `Benign` + 9 loại tấn công).",
        f"- **Cấu hình thắng CV (`{m['n_cv_candidates']}` tổ hợp × `{m['cv_folds']}` folds):** `max_depth={bp['max_depth']}`, `min_child_weight={bp['min_child_weight']}`, `weight_mode={bp['weight_mode']}`, `n_estimators={bp['n_estimators']}`, `lr={bp['learning_rate']}` (`CV Macro F1 = {m['best_cv_macro_f1']:.4f}`).",
        f"- **Hiệu năng vận hành:** Train = `{ti['train_time_sec']:.1f}s` | CV = `{ti['cv_time_sec']:.1f}s` | Suy luận `478k` luồng = `{ti['test_predict_time_ms']:.1f} ms` (`{ti['test_throughput_flows_per_sec']:,.0f}` luồng/giây) | Dung lượng = `{m['model_size_kb']:.1f} KB`.",
        "",
        "## 1. Tổng quan chỉ số trên Full-478k Held-out Test (10 lớp)",
        "",
        "| Chế độ quyết định | Accuracy | Macro F1 (10 lớp) | **5-Target Macro F1** | Weighted F1 | Benign FPR | Macro OvR PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Default `argmax P(c|x)` | {sd['accuracy']:.4f} | {sd['macro_f1_10class']:.4f} | **{sd['macro_f1_5targets']:.4f}** | {sd['weighted_f1_10class']:.4f} | {sd['benign_fpr_pct']:.4f}% | {sd['macro_ovr_pr_auc']:.4f} |",
        f"| Val-Tuned Multipliers | {st['accuracy']:.4f} | {st['macro_f1_10class']:.4f} | **{st['macro_f1_5targets']:.4f}** | {st['weighted_f1_10class']:.4f} | {st['benign_fpr_pct']:.4f}% | {st['macro_ovr_pr_auc']:.4f} |",
        "",
        f"- **Phát hiện xâm nhập nhị phân suy ra (`Benign` vs `Any Attack`, ngưỡng `val={db['val_threshold']:.3f}`):** `Precision={db['precision']:.4f}`, `Recall={db['recall']:.4f}`, **`F1={db['f1']:.4f}`**, `PR-AUC={db['pr_auc']:.4f}` (`FP={db['FP']}`, `FN={db['FN']}`).",
        "",
        "## 2. Kết quả chi tiết từng lớp trên Full-478k Test (Val-Tuned Multipliers)",
        "",
        "| Class | Target Paper | Support | Precision | Recall | **F1** | OvR PR-AUC | TP | FP | FN |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_tuned.iterrows():
        mark = "Yes" if r["Is_Paper_Target"] else "-"
        lines.append(
            f"| `{r['Class']}` | {mark} | {int(r['Support']):,} | {r['Precision']:.4f} | {r['Recall']:.4f} | "
            f"**{r['F1']:.4f}** | {r['OvR_PR_AUC']:.4f} | {int(r['TP']):,} | {int(r['FP']):,} | {int(r['FN']):,} |"
        )

    if df_cmp is not None and not df_cmp.empty:
        lines.extend([
            "",
            "## 3. Đối chiếu Trước vs Sau trên cùng Tập Test Hỗn hợp 478k (5 lớp Target bài báo)",
            "",
            "| Attack | M1: RF Lọc lớp (Mixed F1) | M2: XGB Lọc lớp (Mixed F1) | **M3: XGB 10-Lớp Default** | **M3: XGB 10-Lớp Tuned** | Cải thiện vs M1 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for _, r in df_cmp.iterrows():
            lines.append(
                f"| `{r['Attack']}` | {r['M1_RF_Mixed_F1']:.4f} | {r['M2_XGB_Mixed_F1']:.4f} | "
                f"**{r['M3_XGB10_Default_F1']:.4f}** | **{r['M3_XGB10_Tuned_F1']:.4f}** | **{r['Gain_M3_vs_M1']:+.4f}** |"
            )

    lines.extend([
        "",
        f"## 4. Đóng góp của 8 đặc trưng IAT mới (NF-UNSW-NB15-v3): tổng `{m['v3_iat_gain_pct']:.2f}%` Gain",
        "",
        "| Rank | Đặc trưng IAT v3 | Gain (%) | Weight |",
        "|---:|---|---:|---:|",
    ])
    for _, r in df_iat.iterrows():
        lines.append(f"| #{int(r['rank'])} | `{r['feature']}` | {r['gain_pct']:.2f}% | {int(r['weight']):,} |")

    report_path = out_dir / "report_multiclass_xgb.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs["report"] = report_path
    return outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="10-Class XGBoost on Full NF-UNSW-NB15-v3")
    p.add_argument("--data-dir", type=Path, default=FULL_DEDUP_DIR)
    p.add_argument("--out-dir", type=Path, default=RESULTS_MULTICLASS_XGB_DIR)
    p.add_argument("--stress-test-dir", type=Path, default=None)
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--max-depths", type=int, nargs="+", default=XGB_MC_MAX_DEPTH_GRID)
    p.add_argument("--min-child-weights", type=int, nargs="+", default=XGB_MC_MIN_CHILD_WEIGHT_GRID)
    p.add_argument("--weight-modes", nargs="+", default=XGB_MC_WEIGHT_MODES)
    p.add_argument("--max-estimators", type=int, default=XGB_MC_MAX_ESTIMATORS)
    p.add_argument("--early-stopping-rounds", type=int, default=XGB_MC_EARLY_STOPPING_ROUNDS)
    p.add_argument("--learning-rate", type=float, default=XGB_MC_LEARNING_RATE)
    p.add_argument("--n-jobs", type=int, default=12)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--force", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--max-rows-debug", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.report_only:
        outputs = build_multiclass_tables_and_plots(out_dir=args.out_dir, stress_test_dir=args.stress_test_dir)
        print(f"[REPORT ONLY] Rebuilt: {list(outputs.keys())}", flush=True)
        return

    run_multiclass_xgb(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        stress_test_dir=args.stress_test_dir,
        cv=args.cv,
        max_depths=args.max_depths,
        min_child_weights=args.min_child_weights,
        weight_modes=args.weight_modes,
        max_estimators=args.max_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        learning_rate=args.learning_rate,
        n_jobs=args.n_jobs,
        device=args.device,
        force=args.force,
        max_rows_debug=args.max_rows_debug,
    )


if __name__ == "__main__":
    main()
