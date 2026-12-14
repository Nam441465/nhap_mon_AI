#!/usr/bin/env python3
"""
run_pipeline.py
Unified standalone entrypoint for the "Nhập môn AI" 10-Class IDS Benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyze_multiclass_errors import run_analysis  # noqa: E402
from pipeline_utils import (  # noqa: E402
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    MULTICLASS_TO_ID,
    RESULTS_MODELS_DIR,
    load_split_metadata,
)
from prepare_nf_v3_data import run_data_preparation  # noqa: E402
from train_additional_baselines import (  # noqa: E402
    MODEL_ORDER,
    build_benchmark_comparison,
    run_decision_tree,
    run_gaussian_nb,
    run_mlp,
)
from train_multiclass_logreg import run_multiclass_logreg  # noqa: E402
from train_multiclass_rf import run_multiclass_rf  # noqa: E402
from train_multiclass_xgb import run_multiclass_xgb  # noqa: E402


def verify_models_on_heldout(data_dir: Path = FULL_DEDUP_DIR, models_dir: Path = RESULTS_MODELS_DIR) -> bool:
    """Load all 6 trained models and verify predictions against archived metrics.json on heldout_test."""
    meta = load_split_metadata(data_dir)
    fcols: list[str] = list(meta["feature_columns"])
    df_te = pd.read_parquet(data_dir / "heldout_test.parquet", columns=fcols + ["Attack"])
    X_te = df_te[fcols].to_numpy(dtype=np.float32)
    y_te = df_te["Attack"].map(MULTICLASS_TO_ID).to_numpy(dtype=np.int8)

    all_ok = True
    for mkey, mlabel, _ in MODEL_ORDER:
        mdir = models_dir / mkey
        mpath = mdir / "model.joblib"
        jpath = mdir / "metrics.json"
        if not mpath.exists() or not jpath.exists():
            print(f"[MISSING] {mlabel} ({mkey}) -> missing model.joblib or metrics.json")
            all_ok = False
            continue

        metrics = json.loads(jpath.read_text(encoding="utf-8"))
        model = joblib.load(mpath)
        X_in = X_te.astype(np.float64) if mkey in ("gaussian_nb", "logreg", "mlp") else X_te
        proba = model.predict_proba(X_in).astype(np.float32)
        mult = np.asarray(metrics["val_multipliers"], dtype=np.float64)

        y_def = np.argmax(proba, axis=1)
        y_tun = np.argmax(proba.astype(np.float64) * mult[None, :], axis=1)

        f1_def = float(f1_score(y_te, y_def, average="macro", zero_division=0))
        f1_tun = float(f1_score(y_te, y_tun, average="macro", zero_division=0))
        acc_tun = float(accuracy_score(y_te, y_tun))
        exp_f1_tun = float(metrics["test_summary_tuned"]["macro_f1_10class"])
        ok = abs(f1_tun - exp_f1_tun) < 1e-6
        all_ok = all_ok and ok
        print(
            f"[{'OK' if ok else 'MISMATCH'}] {mkey:14s} | Acc={acc_tun:.4f} | "
            f"MacroF1(Def->Tuned)={f1_def:.4f}->{f1_tun:.4f} (archived={exp_f1_tun:.4f})"
        )
    return all_ok


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nhập môn AI — Standalone 10-Class IDS Benchmark Runner")
    p.add_argument("--verify-only", action="store_true", help="Verify all 6 trained models on heldout_test")
    p.add_argument("--prepare-data", action="store_true", help="Run raw data audit, cleaning, and full_dedup split")
    p.add_argument("--train-all", action="store_true", help="Train all 6 models, build comparison, and analyze errors")
    p.add_argument("--compare-only", action="store_true", help="Rebuild 6-model comparison tables & charts")
    p.add_argument("--error-analysis", action="store_true", help="Run XGBoost 10-class error & conflict analysis")
    p.add_argument("--n-jobs", type=int, default=12, help="CPU threads for XGBoost and Random Forest")
    p.add_argument("--force", action="store_true", help="Force re-training even if archived XGBoost exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not any([args.verify_only, args.prepare_data, args.train_all, args.compare_only, args.error_analysis]):
        args.verify_only = True

    if args.prepare_data:
        run_data_preparation(include_paper_ratio=False)

    if args.train_all:
        from sklearn.preprocessing import StandardScaler
        from pipeline_utils import load_multiclass_splits, trim_memory
        import time

        run_multiclass_xgb(n_jobs=args.n_jobs, force=args.force)
        run_multiclass_rf(n_jobs=args.n_jobs)
        run_multiclass_logreg()

        X_tr, y_tr, X_va, y_va, X_te, y_te, _, _ = load_multiclass_splits(dtype=np.float32)
        run_decision_tree(X_tr, y_tr, X_va, y_va, X_te, y_te, RESULTS_MODELS_DIR / "decision_tree")
        t0 = time.perf_counter()
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr.astype(np.float64, copy=False))
        X_va_sc = scaler.transform(X_va.astype(np.float64, copy=False))
        sc_sec = time.perf_counter() - t0
        del X_tr
        trim_memory()
        run_gaussian_nb(X_tr_sc, y_tr, X_va_sc, y_va, X_te, y_te, scaler, sc_sec, RESULTS_MODELS_DIR / "gaussian_nb")
        run_mlp(X_tr_sc, y_tr, X_va_sc, y_va, X_te, y_te, scaler, sc_sec, RESULTS_MODELS_DIR / "mlp")
        build_benchmark_comparison()
        run_analysis()

    if args.compare_only:
        build_benchmark_comparison()

    if args.error_analysis:
        run_analysis()

    if args.verify_only:
        ok = verify_models_on_heldout()
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
