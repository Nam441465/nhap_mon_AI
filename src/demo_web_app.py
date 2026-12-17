#!/usr/bin/env python3
"""
demo_web_app.py
Scientific Benchmark Explorer & CSV Multi-Model Simulation Web App
for 10-Class Network Intrusion Detection on NF-UNSW-NB15-v3.

Uses ONLY Python standard library `http.server` + existing project libraries
(no extra pip dependencies). Serves at http://127.0.0.1:8501 with 2 clean tabs:
  1. Kết quả thực nghiệm (6 mô hình): full benchmark metrics, trade-off charts,
     per-model confusion matrix / classification report / CV-Val tuning / feature
     importance, and label-conflict + TTL leakage audit tables.
  2. Mô phỏng CSV: upload CSV (raw 55-col or clean 47-col, with or without labels)
     or run 1-click sample from Held-out Test across all 6 models, with instant
     switch between Single-Model view (XGBoost main model by default) and
     Synchronized Split-Screen view across all 6 models.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import mimetypes
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import (  # noqa: E402
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    MULTICLASS_TO_ID,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_COMPARISON_DIR,
    RESULTS_MODELS_DIR,
    json_serializer,
    load_split_metadata,
)

RESULTS_DIR = RESULTS_MODELS_DIR.parent
TTL_EVIDENCE_DIR = RESULTS_DIR / "ttl_leakage_evidence"
DEMO_CSV_DIR = PROJECT_ROOT / "demo_csv"

DEMO_CSV_LABELS = {
    "01_test_hon_hop_5000_co_nhan.csv": "01 · Hỗn hợp 5,000 luồng (có nhãn)",
    "02_test_hon_hop_5000_khong_nhan.csv": "02 · Hỗn hợp 5,000 luồng (không nhãn)",
    "03_test_10_lop_can_bang_1835_co_nhan.csv": "03 · Cân bằng 10 lớp — 1,835 luồng (có nhãn)",
    "04_test_tan_cong_hiem_1000_co_nhan.csv": "04 · Tấn công hiếm — 1,000 luồng (có nhãn)",
    "05_test_benign_sach_5000_co_nhan.csv": "05 · Chỉ Benign sạch — 5,000 luồng (có nhãn)",
    "06_test_hon_hop_50000_co_nhan.csv": "06 · Hỗn hợp lớn 50,000 luồng (có nhãn)",
    "07_test_hon_hop_50000_khong_nhan.csv": "07 · Hỗn hợp lớn 50,000 luồng (không nhãn)",
    "08_test_hon_hop_100000_co_nhan.csv": "08 · Hỗn hợp rất lớn 100,000 luồng (có nhãn)",
    "09_test_toan_bo_tan_cong_50000_co_nhan.csv": "09 · Toàn bộ 25,712 tấn công + Benign — 50,000 luồng",
}

MODEL_SPECS = [
    ("xgboost", "XGBoost (10-Class)"),
    ("rf", "Random Forest (150)"),
    ("decision_tree", "Decision Tree"),
    ("mlp", "MLP Neural Net"),
    ("logreg", "Logistic Regression"),
    ("gaussian_nb", "Gaussian Naive Bayes"),
]
MODEL_KEY_TO_IDX = {k: i for i, (k, _) in enumerate(MODEL_SPECS)}

LEAKAGE_DROP_COLS = {
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "MIN_TTL",
    "MAX_TTL",
}

PROTO_MAP = {6: "TCP", 17: "UDP", 1: "ICMP", 47: "GRE", 58: "ICMPv6", 89: "OSPF"}

ALLOWED_RESULT_IMAGES = {
    "fig1_overview": RESULTS_COMPARISON_DIR / "fig1_benchmark_6models_overview.png",
    "fig2_heatmap": RESULTS_COMPARISON_DIR / "fig2_per_class_f1_heatmap_6models.png",
    "xgb_cm": RESULTS_MODELS_DIR / "xgboost" / "figures" / "confusion_matrix_10x10_heatmap.png",
    "xgb_f1": RESULTS_MODELS_DIR / "xgboost" / "figures" / "per_class_f1_10classes.png",
    "xgb_top15": RESULTS_MODELS_DIR / "xgboost" / "figures" / "top15_feature_importance_multiclass.png",
}

ATTACK_NAME_LOWER_MAP = {name.lower(): idx for idx, name in enumerate(MULTICLASS_NAMES)}


def _read_csv_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    df = df.replace([np.inf, -np.inf], np.nan)
    records = df.where(pd.notna(df), None).to_dict("records")
    return json.loads(json.dumps(records, default=json_serializer))


def _load_confusion_csv(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"labels": list(MULTICLASS_NAMES), "rows": []}
    df = pd.read_csv(path)
    row_col = df.columns[0]
    labels = [str(x) for x in df[row_col].tolist()]
    value_cols = [str(c) for c in df.columns[1:]]
    matrix = []
    for _, r in df.iterrows():
        matrix.append([0 if pd.isna(r[c]) else r[c] for c in value_cols])
    return {"labels": labels, "cols": value_cols, "matrix": json.loads(json.dumps(matrix, default=json_serializer))}


def _compute_metrics_from_cm(cm: np.ndarray, y_true_slice: np.ndarray, y_pred_slice: np.ndarray) -> dict[str, Any]:
    n = int(len(y_true_slice))
    if n == 0:
        return {
            "accuracy": None,
            "macro_f1": None,
            "benign_total": 0,
            "benign_fp": 0,
            "benign_fpr_pct": None,
            "attack_total": 0,
            "attack_caught": 0,
            "attack_recall_pct": None,
            "per_class_f1": {},
        }

    acc = float(np.mean(y_true_slice == y_pred_slice))
    tp_vec = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)

    present = support > 0
    f1s = np.zeros(len(MULTICLASS_NAMES), dtype=np.float64)
    denom = 2.0 * tp_vec + (pred_cnt - tp_vec) + (support - tp_vec)
    valid = denom > 0
    f1s[valid] = (2.0 * tp_vec[valid]) / denom[valid]
    macro_f1 = float(np.mean(f1s[present])) if np.any(present) else None

    ben_total = int(support[0])
    ben_fp = int(ben_total - tp_vec[0]) if ben_total > 0 else 0
    ben_fpr = round(ben_fp / ben_total * 100.0, 4) if ben_total > 0 else None

    atk_mask = y_true_slice != 0
    atk_total = int(np.sum(atk_mask))
    atk_caught = int(np.sum(y_pred_slice[atk_mask] != 0)) if atk_total > 0 else 0
    atk_rec = round(atk_caught / atk_total * 100.0, 2) if atk_total > 0 else None

    per_class = {}
    for cid, cname in enumerate(MULTICLASS_NAMES):
        if support[cid] > 0:
            per_class[cname] = {
                "support": int(support[cid]),
                "pred_count": int(pred_cnt[cid]),
                "tp": int(tp_vec[cid]),
                "f1": round(float(f1s[cid]), 4),
            }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4) if macro_f1 is not None else None,
        "benign_total": ben_total,
        "benign_fp": ben_fp,
        "benign_fpr_pct": ben_fpr,
        "attack_total": atk_total,
        "attack_caught": atk_caught,
        "attack_recall_pct": atk_rec,
        "per_class_f1": per_class,
    }


class DemoState:
    """Holds preloaded models, scientific experiment artifacts, and CSV simulation cache."""

    def __init__(self, data_dir: Path = FULL_DEDUP_DIR, models_dir: Path = RESULTS_MODELS_DIR) -> None:
        t0 = time.perf_counter()
        meta = load_split_metadata(data_dir)
        self.feature_cols: list[str] = list(meta["feature_columns"])
        self.feat_index: dict[str, int] = {c: i for i, c in enumerate(self.feature_cols)}

        # Load all 6 trained models with their canonical Val-tuned settings
        self.models: dict[str, dict[str, Any]] = {}
        self.model_details: dict[str, dict[str, Any]] = {}
        for mkey, label in MODEL_SPECS:
            mdir = models_dir / mkey
            tdir = mdir / "tables"
            metrics = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
            self.models[mkey] = {
                "key": mkey,
                "label": label,
                "model": joblib.load(mdir / "model.joblib"),
                "multipliers": np.asarray(metrics["val_multipliers"], dtype=np.float64),
                "binary_threshold": float(metrics["derived_binary_benign_vs_attack"]["val_tuned"]["val_threshold"]),
                "needs_float64": mkey in ("gaussian_nb", "logreg", "mlp"),
            }

            cand_file = tdir / ("cv_all_candidates.csv" if mkey == "xgboost" else "val_candidates.csv")
            fi_file = tdir / "feature_importance_47features.csv"
            self.model_details[mkey] = {
                "key": mkey,
                "label": label,
                "metrics": metrics,
                "report_tuned": _read_csv_records(tdir / "classification_report_test_tuned.csv"),
                "report_default": _read_csv_records(tdir / "classification_report_test_default.csv"),
                "cm_pct": _load_confusion_csv(tdir / "confusion_matrix_10x10_pct.csv"),
                "cm_counts": _load_confusion_csv(tdir / "confusion_matrix_10x10_counts.csv"),
                "candidates": _read_csv_records(cand_file, limit=25),
                "feature_importance": _read_csv_records(fi_file, limit=20) if fi_file.exists() else [],
            }

        # Load comparison, error analysis & TTL audit artifacts
        self.summary_rows = _read_csv_records(RESULTS_COMPARISON_DIR / "table_benchmark_summary.csv")
        self.per_class_rows = _read_csv_records(RESULTS_COMPARISON_DIR / "table_per_class_f1_6models.csv")

        xgb_err_dir = models_dir / "xgboost" / "error_analysis"
        xgb_tbl_dir = models_dir / "xgboost" / "tables"
        self.scientific_evidence = {
            "upper_bound": _read_csv_records(xgb_err_dir / "table_test_upper_bound_vs_actual.csv"),
            "label_conflicts": _read_csv_records(xgb_err_dir / "table_label_conflicts_by_class.csv"),
            "top_confusions": _read_csv_records(xgb_err_dir / "table_top_confusions.csv", limit=20),
            "iat_v3": _read_csv_records(xgb_tbl_dir / "table_v3_iat_multiclass_contribution.csv"),
            "ttl_distribution": _read_csv_records(TTL_EVIDENCE_DIR / "ttl_distribution_benign_vs_attack.csv", limit=30),
        }

        # Build canonical 47-feature hash index across NF-UNSW-NB15-v3 splits + sample 1,500 Held-out rows
        self.sample_df, self.hash_keys, self.hash_labels = self._build_sample_and_hash_index(data_dir)
        self.sample_csvs = self._scan_demo_csvs()

        # Thread-safe simulation buffer cache (keep most recent 2 uploaded/sampled runs)
        self._lock = threading.Lock()
        self.sim_cache: dict[str, dict[str, Any]] = {}
        self.sim_order: list[str] = []

        self.load_sec = round(time.perf_counter() - t0, 2)

    def _scan_demo_csvs(self) -> list[dict[str, Any]]:
        """List curated real Held-out Test CSV scenarios under demo_csv/."""
        items: list[dict[str, Any]] = []
        if DEMO_CSV_DIR.is_dir():
            for p in sorted(DEMO_CSV_DIR.glob("*.csv")):
                sz_mb = p.stat().st_size / (1024 * 1024)
                sz_txt = f"{sz_mb:.1f} MB" if sz_mb >= 1.0 else f"{p.stat().st_size / 1024:.0f} KB"
                base_lbl = DEMO_CSV_LABELS.get(p.name, p.name)
                items.append({
                    "file": p.name,
                    "label": f"{base_lbl} [{sz_txt}]",
                    "size_bytes": int(p.stat().st_size),
                })
        return items

    def resolve_demo_csv(self, filename: str) -> Path:
        """Safely resolve a sample CSV inside DEMO_CSV_DIR."""
        if not filename or "/" in filename or "\\" in filename:
            raise FileNotFoundError("Tên tệp mẫu không hợp lệ.")
        base = DEMO_CSV_DIR.resolve()
        target = (base / filename).resolve()
        if target.parent != base or target.suffix.lower() != ".csv" or not target.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp CSV mẫu: {filename}")
        return target

    def _build_sample_and_hash_index(self, data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Build 1,500-row sample df from heldout_test and a ~19 MB sorted hash index over clean v3."""
        rng = np.random.default_rng(RANDOM_STATE)
        sample_df: pd.DataFrame | None = None
        all_hashes: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        # Held-out first so mergesort preserves Held-out labels on rare cross-split collisions
        for fname in ("heldout_test.parquet", "val.parquet", "train.parquet"):
            fpath = data_dir / fname
            if not fpath.exists():
                continue
            df_sp = pd.read_parquet(fpath, columns=self.feature_cols + ["Attack"])
            if fname == "heldout_test.parquet":
                chosen: list[np.ndarray] = []
                targets = {
                    "Benign": 900,
                    "Exploits": 180,
                    "Fuzzers": 140,
                    "Reconnaissance": 90,
                    "Generic": 60,
                    "DoS": 50,
                    "Backdoor": 40,
                    "Shellcode": 20,
                    "Analysis": 12,
                    "Worms": 8,
                }
                attacks = df_sp["Attack"].to_numpy()
                for cname, n_pick in targets.items():
                    idx = np.flatnonzero(attacks == cname)
                    if len(idx) > 0:
                        chosen.append(rng.choice(idx, size=min(n_pick, len(idx)), replace=False))
                all_idx = np.concatenate(chosen)
                rng.shuffle(all_idx)
                sample_df = df_sp.iloc[all_idx].reset_index(drop=True)

            X_df = pd.DataFrame({c: df_sp[c].to_numpy(dtype=np.float32) for c in self.feature_cols})
            h = pd.util.hash_pandas_object(X_df, index=False).to_numpy(dtype=np.uint64)
            y = df_sp["Attack"].map(MULTICLASS_TO_ID).fillna(-1).to_numpy(dtype=np.int8)
            all_hashes.append(h)
            all_labels.append(y)
            del df_sp, X_df
            gc.collect()

        assert sample_df is not None, f"Missing {data_dir / 'heldout_test.parquet'}"
        H = np.concatenate(all_hashes)
        Y = np.concatenate(all_labels)
        order = np.argsort(H, kind="mergesort")
        return sample_df, np.ascontiguousarray(H[order]), np.ascontiguousarray(Y[order])

    def lookup_dataset_labels(self, X_f32: np.ndarray) -> tuple[np.ndarray, int]:
        """Match 47 behavioral float32 rows back to NF-UNSW-NB15-v3 ground-truth labels via hash."""
        if len(self.hash_keys) == 0 or len(X_f32) == 0:
            return np.full(len(X_f32), -1, dtype=np.int8), 0
        X_df = pd.DataFrame({c: X_f32[:, i] for i, c in enumerate(self.feature_cols)})
        hq = pd.util.hash_pandas_object(X_df, index=False).to_numpy(dtype=np.uint64)
        pos = np.searchsorted(self.hash_keys, hq, side="left")
        safe_pos = np.minimum(pos, len(self.hash_keys) - 1)
        matched = (pos < len(self.hash_keys)) & (self.hash_keys[safe_pos] == hq)
        y_found = np.where(matched, self.hash_labels[safe_pos], -1).astype(np.int8)
        return y_found, int(np.sum(matched))

    def parse_and_clean_csv(self, raw_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Parse uploaded CSV bytes and clean identically to pipeline rules."""
        if not raw_bytes:
            raise ValueError("Tệp CSV rỗng.")

        text_head = raw_bytes[:4096].decode("utf-8-sig", errors="replace").splitlines()[0] if raw_bytes else ""
        sep = ";" if text_head.count(";") > text_head.count(",") else ","

        df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]

        dropped_present = [c for c in df.columns if c in LEAKAGE_DROP_COLS]
        if dropped_present:
            df = df.drop(columns=dropped_present)

        missing_cols = [c for c in self.feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"CSV thiếu {len(missing_cols)} cột đặc trưng bắt buộc (ví dụ: {', '.join(missing_cols[:6])}). "
                f"Hỗ trợ CSV sạch 47 cột hoặc CSV thô chuẩn NF-UNSW-NB15-v3."
            )

        # Clean zero-duration Inf/NaN identical to prepare_nf_v3_data.py
        if {"FLOW_DURATION_MILLISECONDS", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "IN_BYTES", "OUT_BYTES"} <= set(df.columns):
            dur = pd.to_numeric(df["FLOW_DURATION_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
            s2d = pd.to_numeric(df["SRC_TO_DST_SECOND_BYTES"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            d2s = pd.to_numeric(df["DST_TO_SRC_SECOND_BYTES"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            dur0_mask = dur == 0
            repaired_dur0 = int(np.sum(dur0_mask))
            if repaired_dur0 > 0:
                out_b = pd.to_numeric(df["OUT_BYTES"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                in_b = pd.to_numeric(df["IN_BYTES"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                s2d[dur0_mask] = out_b[dur0_mask] / 1.0
                d2s[dur0_mask] = in_b[dur0_mask] / 1.0
                df["SRC_TO_DST_SECOND_BYTES"] = s2d
                df["DST_TO_SRC_SECOND_BYTES"] = d2s
        else:
            repaired_dur0 = 0

        for col in self.feature_cols:
            s = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            df[col] = s.astype(np.float32)

        schema_info = {
            "raw_leakage_dropped": dropped_present,
            "repaired_dur0_rows": repaired_dur0,
            "delimiter": sep,
            "n_rows": int(len(df)),
        }
        return df, schema_info

    def run_batch_simulation(
        self,
        df: pd.DataFrame,
        source_name: str,
        schema_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Vectorized inference across all 6 trained models and cache compact arrays for UI replay."""
        n = int(len(df))
        if n == 0:
            raise ValueError("Tệp CSV không có dòng dữ liệu nào.")

        X_f32 = np.ascontiguousarray(df[self.feature_cols].to_numpy(dtype=np.float32))
        X_f64 = X_f32.astype(np.float64, copy=False)

        # Detect ground-truth label mode cleanly
        label_mode = "none"
        y_true: np.ndarray | None = None
        y_binary: np.ndarray | None = None
        true_names: list[str] | None = None

        if "Attack" in df.columns:
            raw_atk = df["Attack"].astype(str).str.strip().tolist()
            mapped = [ATTACK_NAME_LOWER_MAP.get(a.lower(), -1) for a in raw_atk]
            arr = np.asarray(mapped, dtype=np.int8)
            if np.any(arr >= 0):
                label_mode = "multiclass"
                y_true = arr
                y_binary = (arr > 0).astype(np.int8)
                true_names = [MULTICLASS_NAMES[i] if i >= 0 else raw_atk[k] for k, i in enumerate(mapped)]
        if label_mode == "none" and "Label" in df.columns:
            lbl = pd.to_numeric(df["Label"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8)
            if np.any((lbl == 0) | (lbl == 1)):
                label_mode = "binary"
                y_binary = np.where(lbl > 0, 1, 0).astype(np.int8)
                true_names = ["Attack" if v == 1 else "Benign" for v in y_binary]

        n_models = len(MODEL_SPECS)
        preds = np.empty((n_models, n), dtype=np.int8)
        pred_probs = np.empty((n_models, n), dtype=np.float32)
        atk_probs = np.empty((n_models, n), dtype=np.float32)
        batch_times_ms: dict[str, float] = {}

        t_all = time.perf_counter()
        for m_idx, (mkey, _label) in enumerate(MODEL_SPECS):
            info = self.models[mkey]
            x_in = X_f64 if info["needs_float64"] else X_f32
            t0 = time.perf_counter()
            proba = info["model"].predict_proba(x_in).astype(np.float64)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            batch_times_ms[mkey] = round(dt_ms, 2)

            scores = proba * info["multipliers"][None, :]
            pred_ids = np.argmax(scores, axis=1).astype(np.int8)
            row_idx = np.arange(n)

            preds[m_idx] = pred_ids
            pred_probs[m_idx] = proba[row_idx, pred_ids].astype(np.float32)
            atk_probs[m_idx] = (1.0 - proba[:, 0]).astype(np.float32)

        total_infer_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

        # Compact per-flow network metadata for log table rendering
        fi = self.feat_index
        protos = np.rint(X_f32[:, fi["PROTOCOL"]]).astype(np.int32)
        src_ports = np.rint(X_f32[:, fi["L4_SRC_PORT"]]).astype(np.int32)
        dst_ports = np.rint(X_f32[:, fi["L4_DST_PORT"]]).astype(np.int32)
        dur_ms = X_f32[:, fi["FLOW_DURATION_MILLISECONDS"]]
        in_bytes = X_f32[:, fi["IN_BYTES"]]
        out_bytes = X_f32[:, fi["OUT_BYTES"]]
        in_pkts = np.rint(X_f32[:, fi["IN_PKTS"]]).astype(np.int32)
        out_pkts = np.rint(X_f32[:, fi["OUT_PKTS"]]).astype(np.int32)

        disagree_mask = np.any(preds != preds[0:1, :], axis=0)

        # If CSV has no labels, resolve dataset ground truth silently (revealed only when simulation ends)
        audit_y_true: np.ndarray | None = None
        audit_matched_count = 0
        audit_true_names: list[str] | None = None
        if label_mode == "none":
            audit_y_true, audit_matched_count = self.lookup_dataset_labels(X_f32)
            if audit_matched_count > 0:
                audit_true_names = [MULTICLASS_NAMES[int(i)] if i >= 0 else None for i in audit_y_true]

        sim_id = uuid.uuid4().hex[:12]
        entry = {
            "sim_id": sim_id,
            "source_name": source_name,
            "schema_info": schema_info,
            "n_rows": n,
            "label_mode": label_mode,
            "X_f32": X_f32,
            "y_true": y_true,
            "y_binary": y_binary,
            "true_names": true_names,
            "audit_y_true": audit_y_true,
            "audit_matched_count": audit_matched_count,
            "audit_true_names": audit_true_names,
            "preds": preds,
            "pred_probs": pred_probs,
            "atk_probs": atk_probs,
            "batch_times_ms": batch_times_ms,
            "total_infer_ms": total_infer_ms,
            "disagree_mask": disagree_mask,
            "meta": {
                "proto": protos,
                "src_port": src_ports,
                "dst_port": dst_ports,
                "dur_ms": dur_ms,
                "in_bytes": in_bytes,
                "out_bytes": out_bytes,
                "in_pkts": in_pkts,
                "out_pkts": out_pkts,
            },
        }

        with self._lock:
            self.sim_cache[sim_id] = entry
            self.sim_order.append(sim_id)
            while len(self.sim_order) > 2:
                old_id = self.sim_order.pop(0)
                self.sim_cache.pop(old_id, None)
            gc.collect()

        return {
            "sim_id": sim_id,
            "source_name": source_name,
            "n_rows": n,
            "label_mode": label_mode,
            "has_dataset_audit": audit_matched_count > 0,
            "audit_matched_count": audit_matched_count,
            "schema_info": schema_info,
            "total_infer_ms": total_infer_ms,
            "batch_times_ms": batch_times_ms,
        }

    def get_sim_progress(
        self,
        sim_id: str,
        upto: int,
        focus_model: str = "xgboost",
        row_filter: str = "all",
        page: int = 1,
        page_size: int = 60,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self.sim_cache.get(sim_id)
        if entry is None:
            raise KeyError("Phiên mô phỏng không tồn tại hoặc đã hết hạn. Vui lòng nạp lại CSV.")

        n = entry["n_rows"]
        k = max(0, min(int(upto), n))
        finished = n > 0 and k >= n
        raw_label_mode = entry["label_mode"]
        preds = entry["preds"]
        pred_probs = entry["pred_probs"]
        atk_probs = entry["atk_probs"]
        y_true = entry["y_true"]
        y_binary = entry["y_binary"]
        true_names = entry["true_names"]
        meta = entry["meta"]

        # Reveal dataset lookup truth ONLY once simulation completes
        audit_matched = int(entry.get("audit_matched_count", 0))
        using_dataset_audit = bool(finished and raw_label_mode == "none" and audit_matched > 0)
        if using_dataset_audit:
            eff_label_mode = "multiclass"
            eff_y_true = entry["audit_y_true"]
            eff_y_binary = np.where(eff_y_true >= 0, (eff_y_true > 0).astype(np.int8), -1)
            eff_true_names = entry["audit_true_names"]
            truth_source = "dataset_lookup"
        else:
            eff_label_mode = raw_label_mode
            eff_y_true = y_true
            eff_y_binary = y_binary
            eff_true_names = true_names
            truth_source = "csv" if raw_label_mode != "none" else "none"

        if focus_model not in MODEL_KEY_TO_IDX:
            focus_model = "xgboost"
        focus_idx = MODEL_KEY_TO_IDX[focus_model]

        per_model_stats: list[dict[str, Any]] = []
        recent_tail_start = max(0, k - 6)

        for m_idx, (mkey, mlabel) in enumerate(MODEL_SPECS):
            p_slice = preds[m_idx, :k]
            n_alerts = int(np.sum(p_slice != 0)) if k > 0 else 0
            n_benign_pred = k - n_alerts

            counts = np.bincount(p_slice, minlength=len(MULTICLASS_NAMES)) if k > 0 else np.zeros(len(MULTICLASS_NAMES), dtype=int)
            class_dist = [
                {"class_name": MULTICLASS_NAMES[c], "count": int(counts[c])}
                for c in range(len(MULTICLASS_NAMES))
                if counts[c] > 0 or c == 0
            ]

            eval_metrics: dict[str, Any] = {}
            cm_live: list[list[int]] | None = None
            if k > 0 and eff_label_mode == "multiclass" and eff_y_true is not None:
                valid = eff_y_true[:k] >= 0
                yt = eff_y_true[:k][valid]
                yp = p_slice[valid]
                if len(yt) > 0:
                    cm = np.bincount(yt.astype(np.int32) * 10 + yp.astype(np.int32), minlength=100).reshape(10, 10)
                    eval_metrics = _compute_metrics_from_cm(cm, yt, yp)
                    if mkey == focus_model:
                        cm_live = cm.tolist()
            elif k > 0 and eff_label_mode == "binary" and eff_y_binary is not None:
                valid = eff_y_binary[:k] >= 0
                yb = eff_y_binary[:k][valid]
                pb = (p_slice[valid] != 0).astype(np.int8)
                ben_m = yb == 0
                atk_m = yb == 1
                ben_tot = int(np.sum(ben_m))
                ben_fp = int(np.sum(pb[ben_m] == 1)) if ben_tot > 0 else 0
                atk_tot = int(np.sum(atk_m))
                atk_tp = int(np.sum(pb[atk_m] == 1)) if atk_tot > 0 else 0
                eval_metrics = {
                    "accuracy": round(float(np.mean(yb == pb)), 4) if len(yb) > 0 else None,
                    "macro_f1": None,
                    "benign_total": ben_tot,
                    "benign_fp": ben_fp,
                    "benign_fpr_pct": round(ben_fp / ben_tot * 100.0, 4) if ben_tot > 0 else None,
                    "attack_total": atk_tot,
                    "attack_caught": atk_tp,
                    "attack_recall_pct": round(atk_tp / atk_tot * 100.0, 2) if atk_tot > 0 else None,
                    "per_class_f1": {},
                }

            # Last 6 flows for split-screen mini log
            mini_rows = []
            for r_i in range(k - 1, recent_tail_start - 1, -1):
                pid = int(preds[m_idx, r_i])
                pname = MULTICLASS_NAMES[pid]
                tname = eff_true_names[r_i] if eff_true_names is not None else None
                status = "ok"
                if eff_label_mode == "multiclass" and eff_y_true is not None and eff_y_true[r_i] >= 0:
                    if pid == int(eff_y_true[r_i]):
                        status = "exact"
                    elif int(eff_y_true[r_i]) == 0 and pid != 0:
                        status = "fp"
                    else:
                        status = "miss"
                elif eff_label_mode == "binary" and eff_y_binary is not None and eff_y_binary[r_i] >= 0:
                    is_atk_p = pid != 0
                    if is_atk_p == bool(eff_y_binary[r_i]):
                        status = "exact"
                    elif eff_y_binary[r_i] == 0 and is_atk_p:
                        status = "fp"
                    else:
                        status = "miss"

                mini_rows.append({
                    "idx": r_i + 1,
                    "pred": pname,
                    "prob": round(float(pred_probs[m_idx, r_i]) * 100.0, 1),
                    "true": tname,
                    "status": status,
                })

            per_model_stats.append({
                "key": mkey,
                "label": mlabel,
                "is_main": mkey == "xgboost",
                "n_processed": k,
                "n_alerts": n_alerts,
                "n_benign_pred": n_benign_pred,
                "alert_rate_pct": round(n_alerts / k * 100.0, 2) if k > 0 else 0.0,
                "batch_time_ms": entry["batch_times_ms"][mkey],
                "throughput_fps": round(n * 1000.0 / max(entry["batch_times_ms"][mkey], 0.05)),
                "eval": eval_metrics,
                "class_dist": class_dist,
                "cm_live": cm_live if mkey == focus_model else None,
                "mini_rows": mini_rows,
            })

        # Post-simulation audit summary when finished
        post_audit: dict[str, Any] | None = None
        if finished:
            if eff_label_mode == "none":
                post_audit = {
                    "available": False,
                    "truth_source": "none",
                    "matched_count": 0,
                    "n_rows": n,
                }
            else:
                focus_stat = per_model_stats[focus_idx]
                focus_cm = np.asarray(focus_stat["cm_live"], dtype=np.int64) if focus_stat["cm_live"] is not None else None
                per_class_audit = []
                if focus_cm is not None:
                    for cid, cname in enumerate(MULTICLASS_NAMES):
                        true_c = int(focus_cm[cid].sum())
                        pred_c = int(focus_cm[:, cid].sum())
                        tp_c = int(focus_cm[cid, cid])
                        if true_c == 0 and pred_c == 0:
                            continue
                        missed_to_ben = int(focus_cm[cid, 0]) if cid != 0 else 0
                        fp_to_atk = int(true_c - tp_c) if cid == 0 else 0
                        per_class_audit.append({
                            "class_name": cname,
                            "true_count": true_c,
                            "pred_count": pred_c,
                            "exact_tp": tp_c,
                            "recall_pct": round(tp_c / true_c * 100.0, 2) if true_c > 0 else None,
                            "missed_benign": missed_to_ben,
                            "fp_attack": fp_to_atk,
                        })

                models_audit = []
                for m_idx, st in enumerate(per_model_stats):
                    ev = st["eval"]
                    atk_tot = int(ev.get("attack_total", 0))
                    atk_tp = int(ev.get("attack_caught", 0))
                    ben_tot = int(ev.get("benign_total", 0))
                    ben_fp = int(ev.get("benign_fp", 0))
                    models_audit.append({
                        "key": st["key"],
                        "label": st["label"],
                        "is_main": st["is_main"],
                        "accuracy": ev.get("accuracy"),
                        "macro_f1": ev.get("macro_f1"),
                        "attack_total": atk_tot,
                        "tp": atk_tp,
                        "fn": max(0, atk_tot - atk_tp),
                        "benign_total": ben_tot,
                        "fp": ben_fp,
                        "tn": max(0, ben_tot - ben_fp),
                        "attack_recall_pct": ev.get("attack_recall_pct"),
                        "benign_fpr_pct": ev.get("benign_fpr_pct"),
                        "n_alerts": st["n_alerts"],
                    })

                f_ev = focus_stat["eval"]
                post_audit = {
                    "available": True,
                    "truth_source": truth_source,
                    "raw_label_mode": raw_label_mode,
                    "matched_count": n if raw_label_mode != "none" else audit_matched,
                    "n_rows": n,
                    "focus_key": focus_model,
                    "focus_label": focus_stat["label"],
                    "true_attack_total": int(f_ev.get("attack_total", 0)),
                    "true_benign_total": int(f_ev.get("benign_total", 0)),
                    "focus_tp": int(f_ev.get("attack_caught", 0)),
                    "focus_fn": max(0, int(f_ev.get("attack_total", 0)) - int(f_ev.get("attack_caught", 0))),
                    "focus_fp": int(f_ev.get("benign_fp", 0)),
                    "focus_tn": max(0, int(f_ev.get("benign_total", 0)) - int(f_ev.get("benign_fp", 0))),
                    "focus_accuracy": f_ev.get("accuracy"),
                    "focus_macro_f1": f_ev.get("macro_f1"),
                    "focus_attack_recall_pct": f_ev.get("attack_recall_pct"),
                    "focus_benign_fpr_pct": f_ev.get("benign_fpr_pct"),
                    "models_audit": models_audit,
                    "per_class_audit": per_class_audit,
                }

        # Filter rows within [0, k) for detailed comparison table (newest first)
        if k == 0:
            filtered_indices = np.empty(0, dtype=np.int64)
        else:
            if row_filter == "attacks":
                mask = np.any(preds[:, :k] != 0, axis=0)
            elif row_filter == "focus_attacks":
                mask = preds[focus_idx, :k] != 0
            elif row_filter == "disagree":
                mask = entry["disagree_mask"][:k]
            elif row_filter == "xgb_win" and eff_label_mode == "multiclass" and eff_y_true is not None:
                yt = eff_y_true[:k]
                valid = yt >= 0
                xgb_ok = valid & (preds[0, :k] == yt)
                any_other_bad = np.any(preds[1:, :k] != yt[None, :], axis=0)
                mask = xgb_ok & any_other_bad
            elif row_filter == "focus_error":
                if eff_label_mode == "multiclass" and eff_y_true is not None:
                    mask = (eff_y_true[:k] >= 0) & (preds[focus_idx, :k] != eff_y_true[:k])
                elif eff_label_mode == "binary" and eff_y_binary is not None:
                    mask = (eff_y_binary[:k] >= 0) & ((preds[focus_idx, :k] != 0).astype(np.int8) != eff_y_binary[:k])
                else:
                    mask = np.zeros(k, dtype=bool)
            elif row_filter == "fn_only":
                if eff_y_binary is not None:
                    mask = (eff_y_binary[:k] == 1) & (preds[focus_idx, :k] == 0)
                else:
                    mask = np.zeros(k, dtype=bool)
            elif row_filter == "fp_only":
                if eff_y_binary is not None:
                    mask = (eff_y_binary[:k] == 0) & (preds[focus_idx, :k] != 0)
                else:
                    mask = np.zeros(k, dtype=bool)
            else:
                mask = np.ones(k, dtype=bool)

            filtered_indices = np.flatnonzero(mask)[::-1]

        total_filtered = int(len(filtered_indices))
        page_size = max(10, min(int(page_size), 200))
        total_pages = max(1, (total_filtered + page_size - 1) // page_size)
        page = max(1, min(int(page), total_pages))
        start_pos = (page - 1) * page_size
        page_idx = filtered_indices[start_pos : start_pos + page_size]

        table_rows = []
        for r_i in page_idx.tolist():
            pcode = int(meta["proto"][r_i])
            row_preds = {}
            for m_idx, (mkey, _) in enumerate(MODEL_SPECS):
                pid = int(preds[m_idx, r_i])
                row_preds[mkey] = {
                    "pred": MULTICLASS_NAMES[pid],
                    "prob": round(float(pred_probs[m_idx, r_i]) * 100.0, 1),
                    "atk_prob": round(float(atk_probs[m_idx, r_i]) * 100.0, 1),
                }
            table_rows.append({
                "idx": r_i + 1,
                "proto": PROTO_MAP.get(pcode, str(pcode)),
                "src_port": int(meta["src_port"][r_i]),
                "dst_port": int(meta["dst_port"][r_i]),
                "dur_ms": round(float(meta["dur_ms"][r_i]), 1),
                "in_bytes": int(round(float(meta["in_bytes"][r_i]))),
                "out_bytes": int(round(float(meta["out_bytes"][r_i]))),
                "in_pkts": int(meta["in_pkts"][r_i]),
                "out_pkts": int(meta["out_pkts"][r_i]),
                "true_label": eff_true_names[r_i] if eff_true_names is not None else None,
                "preds": row_preds,
            })

        return {
            "sim_id": sim_id,
            "source_name": entry["source_name"],
            "n_rows": n,
            "k": k,
            "finished": finished,
            "raw_label_mode": raw_label_mode,
            "has_dataset_audit": audit_matched > 0,
            "label_mode": eff_label_mode,
            "truth_source": truth_source,
            "focus_model": focus_model,
            "post_audit": post_audit,
            "per_model": per_model_stats,
            "total_filtered": total_filtered,
            "page": page,
            "total_pages": total_pages,
            "page_size": page_size,
            "rows": table_rows,
        }

    def inspect_sim_row(self, sim_id: str, row_num_1based: int, reveal: bool = False) -> dict[str, Any]:
        with self._lock:
            entry = self.sim_cache.get(sim_id)
        if entry is None:
            raise KeyError("Phiên mô phỏng không tồn tại.")
        idx = int(row_num_1based) - 1
        if idx < 0 or idx >= entry["n_rows"]:
            raise ValueError("Chỉ số dòng ngoài phạm vi.")

        x_f32 = entry["X_f32"][idx : idx + 1]
        x_f64 = x_f32.astype(np.float64, copy=False)
        model_probs: list[dict[str, Any]] = []
        for m_idx, (mkey, mlabel) in enumerate(MODEL_SPECS):
            info = self.models[mkey]
            x_in = x_f64 if info["needs_float64"] else x_f32
            proba = info["model"].predict_proba(x_in).astype(np.float64)[0]
            pred_id = int(entry["preds"][m_idx, idx])
            top_ids = np.argsort(proba)[::-1][:4]
            model_probs.append({
                "key": mkey,
                "label": mlabel,
                "pred": MULTICLASS_NAMES[pred_id],
                "attack_prob": round((1.0 - float(proba[0])) * 100.0, 2),
                "top_probs": [
                    {"class_name": MULTICLASS_NAMES[int(cid)], "prob_pct": round(float(proba[cid]) * 100.0, 2)}
                    for cid in top_ids
                ],
                "all_probs": [
                    {"class_name": MULTICLASS_NAMES[c], "prob_pct": round(float(proba[c]) * 100.0, 2)}
                    for c in range(len(MULTICLASS_NAMES))
                ],
            })

        key_feats = [
            "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
            "FLOW_DURATION_MILLISECONDS", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
            "TCP_FLAGS", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
            "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
            "SRC_TO_DST_IAT_AVG", "DST_TO_SRC_IAT_AVG",
        ]
        feat_vals = [
            {"name": fname, "value": round(float(x_f32[0, self.feat_index[fname]]), 4)}
            for fname in key_feats if fname in self.feat_index
        ]

        t_lbl = None
        if entry["true_names"] is not None:
            t_lbl = entry["true_names"][idx]
        elif reveal and entry.get("audit_true_names") is not None:
            t_lbl = entry["audit_true_names"][idx]

        return {
            "idx": row_num_1based,
            "true_label": t_lbl,
            "models": model_probs,
            "features": feat_vals,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NHẬP MÔN AI — NF-UNSW-NB15-v3 | Đánh giá 6 mô hình &amp; Mô phỏng CSV</title>
<style>
  :root {
    --bg: #f5f6f8;
    --surface: #ffffff;
    --surface-alt: #f9fafb;
    --border: #dfe3e8;
    --border-strong: #c9d0d8;
    --text: #1b1f24;
    --text-sec: #57606a;
    --text-muted: #76808a;
    --primary: #1f4e9e;
    --primary-soft: #eef4fc;
    --primary-border: #bfd4f2;
    --green: #166534;
    --green-bg: #eefaf2;
    --green-border: #bce3c9;
    --red: #b42318;
    --red-bg: #fef2f2;
    --red-border: #f3c1bd;
    --amber: #9a4a06;
    --amber-bg: #fff8eb;
    --amber-border: #f2d49b;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.48;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--mono); }
  .num { font-variant-numeric: tabular-nums; }

  /* Header */
  .topbar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }
  .topbar-inner {
    max-width: 1480px;
    margin: 0 auto;
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    height: 54px;
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .brand h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .brand-sub {
    font-size: 12px;
    color: var(--text-sec);
  }
  .nav-tabs {
    display: flex;
    gap: 4px;
    height: 100%;
    align-items: flex-end;
  }
  .nav-tab {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 14px 16px 12px;
    font-size: 13.5px;
    font-weight: 500;
    color: var(--text-sec);
    cursor: pointer;
  }
  .nav-tab:hover { color: var(--text); }
  .nav-tab.active {
    color: var(--primary);
    border-bottom-color: var(--primary);
    font-weight: 600;
  }
  .status-line {
    font-size: 12px;
    color: var(--text-sec);
    white-space: nowrap;
  }

  /* Layout */
  .wrap {
    max-width: 1480px;
    margin: 0 auto;
    padding: 20px 24px 40px;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .section { margin-bottom: 20px; }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px 18px;
  }
  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 14px;
  }
  .panel-title {
    margin: 0;
    font-size: 14.5px;
    font-weight: 600;
    color: var(--text);
  }
  .panel-note {
    font-size: 12px;
    color: var(--text-sec);
  }

  /* Experiment summary strip */
  .meta-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .meta-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 11px 14px;
  }
  .meta-box.main-box {
    border-color: var(--primary-border);
    background: var(--primary-soft);
  }
  .meta-label {
    font-size: 11.5px;
    color: var(--text-sec);
    margin-bottom: 3px;
  }
  .meta-val {
    font-size: 15px;
    font-weight: 600;
    color: var(--text);
  }
  .meta-sub {
    font-size: 11.5px;
    color: var(--text-muted);
    margin-top: 2px;
  }

  /* Controls & Buttons */
  .segmented {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 2px;
    gap: 2px;
    flex-wrap: wrap;
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--text-sec);
    padding: 5px 11px;
    border-radius: 4px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active {
    background: var(--surface);
    color: var(--text);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
    font-weight: 600;
  }
  .btn {
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text);
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .btn:hover:not(:disabled) { background: var(--surface-alt); border-color: #aeb7c2; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary {
    background: var(--primary);
    border-color: var(--primary);
    color: #ffffff;
  }
  .btn-primary:hover:not(:disabled) { background: #193f82; border-color: #193f82; }
  .btn-danger {
    background: var(--red-bg);
    border-color: var(--red-border);
    color: var(--red);
  }
  select, input[type="number"] {
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text);
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 12.5px;
    font-family: var(--sans);
  }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }
  th {
    background: var(--surface-alt);
    color: var(--text-sec);
    font-weight: 600;
    font-size: 11.5px;
    border-top: 1px solid var(--border);
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--text); background: #eff1f4; }
  th.num-col, td.num-col { text-align: right; }
  tbody tr:hover { background: #f8f9fb; }
  tr.row-main { background: #f5f8fd; }
  tr.row-main:hover { background: #ecf2fc; }
  tr.clickable { cursor: pointer; }
  tr.row-selected { background: var(--primary-soft) !important; }

  .tag {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid transparent;
  }
  .tag-main { background: var(--primary-soft); color: var(--primary); border-color: var(--primary-border); }
  .tag-safe { background: var(--green-bg); color: var(--green); border-color: var(--green-border); }
  .tag-atk { background: var(--red-bg); color: var(--red); border-color: var(--red-border); }
  .tag-warn { background: var(--amber-bg); color: var(--amber); border-color: var(--amber-border); }
  .tag-neutral { background: var(--surface-alt); color: var(--text-sec); border-color: var(--border); }

  /* Grids */
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .grid-split-6 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1180px) {
    .meta-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-2 { grid-template-columns: 1fr; }
    .grid-split-6 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 720px) {
    .grid-split-6 { grid-template-columns: 1fr; }
  }

  /* Charts & Heatmaps */
  .svg-box {
    width: 100%;
    overflow: hidden;
  }
  .hm-cell {
    text-align: right;
    font-family: var(--mono);
    font-size: 11.5px;
    padding: 5px 7px;
    border-right: 1px solid #eef0f3;
  }
  .cm-table th, .cm-table td {
    padding: 5px 6px;
    font-size: 11.5px;
    text-align: right;
  }
  .cm-table th:first-child, .cm-table td:first-child {
    text-align: left;
    font-weight: 600;
    background: var(--surface-alt);
    position: sticky;
    left: 0;
  }

  /* CSV Upload Bar */
  .csv-toolbar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 16px;
  }
  .csv-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }
  .dropzone {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    padding: 8px 12px;
    border: 1px dashed var(--border-strong);
    border-radius: 5px;
    background: var(--surface-alt);
  }
  .dropzone.dragover {
    border-color: var(--primary);
    background: var(--primary-soft);
  }
  .csv-ctrl-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  .progress-track {
    width: 220px;
    height: 7px;
    background: #e6e9ee;
    border-radius: 4px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: var(--primary);
    width: 0%;
    transition: width 0.12s linear;
  }

  /* Split-screen model cards */
  .model-pane {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .model-pane.main-pane {
    border-color: var(--primary-border);
    box-shadow: inset 0 2px 0 var(--primary);
  }
  .pane-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .pane-title {
    font-size: 13.5px;
    font-weight: 600;
  }
  .pane-kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 6px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 7px 8px;
  }
  .pk-label { font-size: 10.5px; color: var(--text-sec); }
  .pk-val { font-size: 13px; font-weight: 600; }
  .mini-table td, .mini-table th { padding: 3px 6px; font-size: 11.5px; }

  .bar-bg {
    height: 6px;
    background: #e9ecf0;
    border-radius: 3px;
    overflow: hidden;
  }
  .bar-fg { height: 100%; background: var(--primary); }

  .error-banner {
    margin-top: 10px;
    padding: 8px 12px;
    background: var(--red-bg);
    border: 1px solid var(--red-border);
    color: var(--red);
    border-radius: 4px;
    font-size: 12.5px;
    display: none;
  }
  .img-gallery {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }
  .img-card {
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 10px;
    background: var(--surface);
  }
  .img-card img { width: 100%; height: auto; display: block; border-radius: 3px; }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1>NF-UNSW-NB15-v3 IDS Benchmark</h1>
      <span class="brand-sub">Phân lớp 10 lớp trên 47 đặc trưng hành vi</span>
    </div>
    <nav class="nav-tabs">
      <button class="nav-tab active" onclick="switchTab('results', this)">Kết quả thực nghiệm (6 mô hình)</button>
      <button class="nav-tab" onclick="switchTab('csv', this)">Mô phỏng CSV</button>
    </nav>
    <div class="status-line" id="statusBadge">Đang khởi tạo...</div>
  </div>
</header>

<main class="wrap">
  <!-- ===================== TAB 1: SCIENTIFIC RESULTS ===================== -->
  <section id="tab-results" class="tab-pane active">
    <div class="meta-strip">
      <div class="meta-box">
        <div class="meta-label">Tập kiểm thử độc lập (Held-out Test)</div>
        <div class="meta-val num">478,513 luồng</div>
        <div class="meta-sub">Khử trùng lặp 47 đặc trưng (0% rò rỉ)</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Số đặc trưng đầu vào</div>
        <div class="meta-val num">47 đặc trưng</div>
        <div class="meta-sub">Đã loại IP, Timestamp, MIN/MAX_TTL</div>
      </div>
      <div class="meta-box main-box">
        <div class="meta-label">Mô hình chính 1</div>
        <div class="meta-val">XGBoost (10-Class)</div>
        <div class="meta-sub num">Macro F1 = 0.6702 | Benign FPR = 0.0040%</div>
      </div>
      <div class="meta-box main-box">
        <div class="meta-label">Mô hình chính 2</div>
        <div class="meta-val">Random Forest (150)</div>
        <div class="meta-sub num">Macro F1 = 0.6643 (Tuned) / 0.6716 (Def)</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Báo động giả trên 452,801 Benign</div>
        <div class="meta-val num">18 vs 39 vs 151,380</div>
        <div class="meta-sub">XGBoost thấp nhất (ít hơn RF 53.8%)</div>
      </div>
    </div>

    <!-- 1. Summary Table -->
    <div class="section panel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">1. Bảng tổng hợp hiệu năng 6 mô hình trên Held-out Test (Val-Tuned &amp; Default)</h2>
          <div class="panel-note">Bấm vào tiêu đề cột để sắp xếp. Chọn bất kỳ hàng nào để nạp chi tiết mô hình ở Mục 3.</div>
        </div>
        <div class="segmented" id="summaryModeSeg">
          <button class="seg-btn active" onclick="setSummaryMode('both', this)">Hiển thị Default &rarr; Tuned</button>
          <button class="seg-btn" onclick="setSummaryMode('tuned', this)">Chỉ Tuned (Chuẩn)</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="sortable" onclick="sortSummary('Model')">Mô hình</th>
              <th>Nhóm thuật toán</th>
              <th class="num-col sortable" onclick="sortSummary('Accuracy')">Accuracy</th>
              <th class="num-col sortable" onclick="sortSummary('Tuned_Macro_F1')">Macro F1 (10 lớp)</th>
              <th class="num-col sortable" onclick="sortSummary('Macro_OvR_PR_AUC')">OvR PR-AUC</th>
              <th class="num-col sortable" onclick="sortSummary('Benign_False_Alarms')">Benign FPR (Báo giả)</th>
              <th class="num-col sortable" onclick="sortSummary('Derived_Binary_F1')">Binary F1</th>
              <th class="num-col sortable" onclick="sortSummary('Test_Pred_ms')">Suy luận 478k</th>
              <th class="num-col sortable" onclick="sortSummary('Model_Size_KB')">Dung lượng</th>
            </tr>
          </thead>
          <tbody id="benchSummaryBody"></tbody>
        </table>
      </div>
    </div>

    <!-- 2. Scientific Trade-off Charts + Per-class F1 matrix -->
    <div class="section grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">2a. Đánh đổi Macro F1 và Báo động giả Benign (FPR log-scale)</h2>
            <div class="panel-note">Góc trên-trái là tối ưu: Macro F1 cao và FPR thấp nhất.</div>
          </div>
        </div>
        <div id="chartTradeoff" class="svg-box"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">2b. So sánh Macro F1 (10 lớp) vs Macro OvR PR-AUC giữa 6 mô hình</h2>
            <div class="panel-note">2 mô hình chính (XGBoost, Random Forest) so sánh trực tiếp với 4 baseline.</div>
          </div>
        </div>
        <div id="chartMacroCompare" class="svg-box"></div>
      </div>
    </div>

    <div class="section panel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">2c. Ma trận F1-Score từng lớp (10 lớp &times; 6 mô hình — Val-Tuned)</h2>
          <div class="panel-note">Giá trị đậm hơn thể hiện F1 cao hơn trong từng hàng.</div>
        </div>
      </div>
      <div class="table-wrap">
        <table id="benchPerClassTable"></table>
      </div>
    </div>

    <!-- 3. Interactive Model Inspector -->
    <div class="section panel" id="modelInspectorPanel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">3. Chi tiết từng mô hình (Ma trận nhầm lẫn, Classification Report, Tìm kiếm tham số)</h2>
          <div class="panel-note" id="inspectorMetaNote">Đang nạp...</div>
        </div>
        <div class="segmented" id="inspectorModelSeg"></div>
      </div>

      <div class="grid-2" style="margin-bottom:14px;">
        <div style="border:1px solid var(--border);border-radius:5px;padding:12px;">
          <div class="panel-header" style="margin-bottom:8px;">
            <strong style="font-size:13px;">Ma trận nhầm lẫn 10&times;10 (Held-out Test — Tuned)</strong>
            <div class="segmented">
              <button class="seg-btn active" onclick="setCmMode('pct', this)">% theo hàng thật</button>
              <button class="seg-btn" onclick="setCmMode('counts', this)">Số lượng mẫu</button>
            </div>
          </div>
          <div class="table-wrap" id="inspectorCmWrap"></div>
        </div>

        <div style="border:1px solid var(--border);border-radius:5px;padding:12px;">
          <div class="panel-header" style="margin-bottom:8px;">
            <strong style="font-size:13px;">Classification Report 10 lớp</strong>
            <div class="segmented">
              <button class="seg-btn active" onclick="setCrMode('tuned', this)">Val-Tuned</button>
              <button class="seg-btn" onclick="setCrMode('default', this)">Default argmax</button>
            </div>
          </div>
          <div class="table-wrap" id="inspectorCrWrap"></div>
        </div>
      </div>

      <div class="grid-2">
        <div style="border:1px solid var(--border);border-radius:5px;padding:12px;">
          <div style="font-size:13px;font-weight:600;margin-bottom:8px;" id="inspectorCandTitle">Lịch sử tìm kiếm cấu hình</div>
          <div class="table-wrap" style="max-height:290px;" id="inspectorCandWrap"></div>
        </div>

        <div style="border:1px solid var(--border);border-radius:5px;padding:12px;">
          <div style="font-size:13px;font-weight:600;margin-bottom:8px;" id="inspectorExtraTitle">Thông số tối ưu &amp; Trọng số đặc trưng</div>
          <div id="inspectorExtraWrap"></div>
        </div>
      </div>
    </div>

    <!-- 4. Scientific Evidence & Audit -->
    <div class="section panel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">4. Phân tích giới hạn dữ liệu &amp; Kiểm toán rò rỉ (Bằng chứng khoa học)</h2>
          <div class="panel-note">Giải thích giới hạn trần 47 đặc trưng hành vi, xung đột nhãn, vai trò IAT v3 và lý do loại bỏ MIN_TTL / MAX_TTL.</div>
        </div>
        <div class="segmented" id="evidenceTabs">
          <button class="seg-btn active" onclick="switchEvidence('conflicts', this)">Trần lý thuyết &amp; Xung đột nhãn</button>
          <button class="seg-btn" onclick="switchEvidence('ttl', this)">Kiểm toán TTL &amp; IAT v3</button>
          <button class="seg-btn" onclick="switchEvidence('figures', this)">Biểu đồ xuất bản (.png)</button>
        </div>
      </div>

      <div id="ev-conflicts">
        <div class="grid-2" style="margin-bottom:14px;">
          <div>
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Giới hạn Recall tối đa (Bayes Upper Bound) vs Thực tế XGBoost</div>
            <div class="table-wrap" id="tblUpperBound"></div>
          </div>
          <div>
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Tỷ lệ vector 47 đặc trưng trùng hệt nhau nhưng khác nhãn</div>
            <div class="table-wrap" id="tblConflicts"></div>
          </div>
        </div>
        <div>
          <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Các cặp nhầm lẫn lớn nhất trên Held-out Test (XGBoost)</div>
          <div class="table-wrap" id="tblTopConfusions"></div>
        </div>
      </div>

      <div id="ev-ttl" style="display:none;">
        <div class="grid-2" style="margin-bottom:14px;">
          <div>
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Phân bố giá trị MIN_TTL / MAX_TTL (Benign vs Attack) gây rò rỉ nhãn</div>
            <div class="table-wrap" id="tblTtlDist"></div>
          </div>
          <div>
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Đóng góp của 8 đặc trưng IAT mới trên NF-UNSW-NB15-v3 (XGBoost Gain)</div>
            <div class="table-wrap" id="tblIatV3"></div>
          </div>
        </div>
      </div>

      <div id="ev-figures" style="display:none;">
        <div class="img-gallery">
          <div class="img-card"><div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Tổng quan Benchmark 6 mô hình</div><img src="/assets/fig1_overview" alt="Overview 6 models" /></div>
          <div class="img-card"><div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Heatmap F1 từng lớp (6 mô hình)</div><img src="/assets/fig2_heatmap" alt="Heatmap 6 models" /></div>
          <div class="img-card"><div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Ma trận nhầm lẫn XGBoost 10&times;10</div><img src="/assets/xgb_cm" alt="XGB Confusion Matrix" /></div>
          <div class="img-card"><div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Top 15 Đặc trưng quan trọng (XGBoost)</div><img src="/assets/xgb_top15" alt="XGB Top 15 features" /></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 2: CSV SIMULATION ===================== -->
  <section id="tab-csv" class="tab-pane">
    <div class="csv-toolbar">
      <div class="csv-top-row">
        <div class="dropzone" id="csvDropzone">
          <input type="file" id="csvFileInput" accept=".csv,.txt" style="display:none;" onchange="handleFilePicked(this.files[0])" />
          <button class="btn btn-primary" onclick="document.getElementById('csvFileInput').click()">Tải tệp CSV lên</button>
          <span style="font-size:12.5px;color:var(--text-sec);">hoặc kéo thả tệp <span class="mono">.csv</span> vào đây (tự động đưa vào cả 6 mô hình)</span>
        </div>

        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <select id="sampleCsvSelect" style="max-width:340px;"></select>
          <button class="btn" onclick="downloadSelectedSampleCsv()">Tải CSV mẫu</button>
          <button class="btn" onclick="runSelectedSampleCsv()">Chạy luôn mẫu này</button>
          <button class="btn" onclick="loadSampleSimulation('mixed')">Chạy nhanh 1,500 dòng</button>
        </div>
      </div>

      <div id="csvErrorBanner" class="error-banner"></div>

      <div class="csv-ctrl-row" id="simControlRow" style="display:none;">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-primary" id="btnSimPlay" onclick="toggleSimPlay()">Phát mô phỏng</button>
          <button class="btn" id="btnSimStep" onclick="stepSimulation()">+1 bước</button>
          <button class="btn" id="btnSimFinish" onclick="finishSimulation()">Chạy hết ngay</button>
          <button class="btn" id="btnSimReset" onclick="resetSimulation()">Đặt lại</button>

          <label style="font-size:12px;color:var(--text-sec);margin-left:4px;">Tốc độ phát:
            <select id="simBatchSize">
              <option value="25">25 dòng/bước</option>
              <option value="100" selected>100 dòng/bước</option>
              <option value="500">500 dòng/bước</option>
              <option value="2000">2,000 dòng/bước</option>
              <option value="5000">5,000 dòng/bước</option>
            </select>
          </label>
        </div>

        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:8px;">
            <div class="progress-track"><div class="progress-fill" id="simProgressFill"></div></div>
            <span class="mono num" style="font-size:12px;" id="simProgressText">0 / 0</span>
          </div>

          <div class="segmented">
            <button class="seg-btn active" id="viewModeSingleBtn" onclick="setSimViewMode('single', this)">1 mô hình (Mô hình chính)</button>
            <button class="seg-btn" id="viewModeSplitBtn" onclick="setSimViewMode('split', this)">Tất cả mô hình (Chia màn hình)</button>
          </div>
        </div>
      </div>

      <div id="simFileSummaryLine" style="margin-top:8px;font-size:12px;color:var(--text-sec);display:none;"></div>
    </div>

    <!-- Empty prompt before CSV loaded -->
    <div id="simEmptyState" class="panel" style="padding:36px 24px;text-align:center;">
      <div style="font-size:15px;font-weight:600;margin-bottom:6px;">Chưa có dữ liệu CSV nào được nạp</div>
      <div style="font-size:13px;color:var(--text-sec);max-width:680px;margin:0 auto 14px;">
        Chọn một tệp <span class="mono">.csv</span> từ máy (hỗ trợ cả tệp thô 55 cột NF-UNSW-NB15-v3 lẫn tệp sạch 47 cột, có hoặc không có cột nhãn <span class="mono">Attack</span>/<span class="mono">Label</span>), hoặc bấm nút <strong>Chạy thử mẫu Held-out (1,500 dòng)</strong> ở thanh trên.
      </div>
    </div>

    <!-- Post-simulation Ground Truth Audit Summary (unlocked once run reaches 100%) -->
    <div id="postSimAuditBox" class="panel" style="display:none;margin-bottom:14px;border-color:var(--primary-border);"></div>

    <!-- VIEW A: SINGLE MODEL FOCUS (Default = XGBoost Main Model) -->
    <div id="simSingleView" style="display:none;">
      <div class="panel" style="margin-bottom:14px;">
        <div class="panel-header" style="margin-bottom:10px;">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <h2 class="panel-title" id="singleModelTitle">XGBoost (10-Class) — Mô hình chính</h2>
            <span class="tag tag-main" id="singleModelBadge">Mô hình chính đã chọn</span>
          </div>
          <label style="font-size:12px;color:var(--text-sec);">Đổi mô hình xem:
            <select id="singleModelSelect" onchange="changeFocusModel(this.value)"></select>
          </label>
        </div>

        <div class="meta-strip" style="margin-bottom:0;" id="singleKpiStrip"></div>
      </div>

      <div class="grid-2" style="margin-bottom:14px;">
        <div class="panel">
          <div class="panel-header" style="margin-bottom:8px;">
            <h3 class="panel-title" style="font-size:13.5px;">Phân bố lớp dự đoán trên luồng CSV đã xử lý</h3>
          </div>
          <div id="singleClassDist"></div>
          <div id="singleLiveCmBox" style="margin-top:14px;display:none;">
            <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Ma trận nhầm lẫn trực tiếp (trên các dòng CSV đã chạy)</div>
            <div class="table-wrap" id="singleLiveCmWrap"></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header" style="margin-bottom:8px;">
            <div>
              <h3 class="panel-title" style="font-size:13.5px;">Nhật ký dự đoán từng luồng</h3>
              <div class="panel-note">Bấm vào một dòng bất kỳ để soi xác suất 10 lớp và các đặc trưng mạng.</div>
            </div>
            <select id="singleRowFilter" onchange="setRowFilter(this.value)">
              <option value="all">Tất cả luồng</option>
              <option value="focus_attacks">Chỉ luồng cảnh báo tấn công</option>
              <option value="fn_only">Bỏ sót tấn công (FN — Thực là Attack, đoán Benign)</option>
              <option value="fp_only">Báo động giả (FP — Thực là Benign, đoán Attack)</option>
              <option value="focus_error">Tất cả dòng đoán lệch nhãn (kể cả nhầm tên lớp)</option>
            </select>
          </div>
          <div class="table-wrap" style="max-height:380px;">
            <table>
              <thead>
                <tr>
                  <th>Dòng</th><th>Giao thức / Cổng</th><th class="num-col">Thời lượng</th><th class="num-col">In/Out B</th>
                  <th>Nhãn thật</th><th>Dự đoán</th><th class="num-col">Xác suất</th>
                </tr>
              </thead>
              <tbody id="singleFlowBody"></tbody>
            </table>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:12px;color:var(--text-sec);">
            <span id="singlePageInfo"></span>
            <div style="display:flex;gap:6px;">
              <button class="btn" onclick="changePage(-1)">Trước</button>
              <button class="btn" onclick="changePage(1)">Sau</button>
            </div>
          </div>
        </div>
      </div>

      <div class="panel" id="singleRowInspector" style="display:none;"></div>
    </div>

    <!-- VIEW B: SPLIT-SCREEN ALL 6 MODELS -->
    <div id="simSplitView" style="display:none;">
      <div class="grid-split-6" id="splitGrid6" style="margin-bottom:16px;"></div>

      <div class="panel">
        <div class="panel-header" style="margin-bottom:8px;">
          <div>
            <h2 class="panel-title">Bảng đối chiếu đồng bộ 6 mô hình theo từng dòng CSV</h2>
            <div class="panel-note">Bấm vào một dòng để xem phân tích xác suất đầy đủ giữa cả 6 mô hình.</div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <select id="splitRowFilter" onchange="setRowFilter(this.value)">
              <option value="all">Tất cả luồng</option>
              <option value="disagree">Chỉ các luồng mô hình bất đồng</option>
              <option value="xgb_win">XGBoost đúng, mô hình khác sai (cần có nhãn)</option>
              <option value="attacks">Có ít nhất 1 mô hình báo tấn công</option>
            </select>
            <button class="btn" onclick="changePage(-1)">Trước</button>
            <span class="mono" style="font-size:12px;" id="splitPageInfo"></span>
            <button class="btn" onclick="changePage(1)">Sau</button>
          </div>
        </div>
        <div class="table-wrap" style="max-height:420px;">
          <table>
            <thead>
              <tr>
                <th>#</th><th>Luồng mạng</th><th>Nhãn thật</th>
                <th>XGBoost (Chính)</th><th>Random Forest</th><th>Decision Tree</th>
                <th>MLP Neural Net</th><th>Logistic Reg.</th><th>Gaussian NB</th>
              </tr>
            </thead>
            <tbody id="splitFlowBody"></tbody>
          </table>
        </div>
      </div>

      <div class="panel" id="splitRowInspector" style="margin-top:14px;display:none;"></div>
    </div>
  </section>
</main>

<script>
const APP = {
  overview: null,
  detailsCache: {},
  summaryMode: 'both',
  summarySortKey: 'Tuned_Macro_F1',
  summarySortAsc: false,
  inspectorKey: 'xgboost',
  cmMode: 'pct',
  crMode: 'tuned',
  sim: {
    simId: null,
    nRows: 0,
    k: 0,
    labelMode: 'none',
    timer: null,
    viewMode: 'single',
    focusModel: 'xgboost',
    filter: 'all',
    page: 1,
    totalPages: 1,
    selectedRowIdx: null,
    lastData: null,
  },
};

const MODEL_ORDER_KEYS = ['xgboost', 'rf', 'decision_tree', 'mlp', 'logreg', 'gaussian_nb'];

function esc(s) {
  if (s === null || s === undefined) return '';
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

function switchTab(name, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

async function initApp() {
  const res = await fetch('/api/overview');
  APP.overview = await res.json();
  document.getElementById('statusBadge').textContent = `6 mô hình sẵn sàng (${APP.overview.load_sec}s)`;

  const sel = document.getElementById('singleModelSelect');
  sel.innerHTML = APP.overview.models.map(m =>
    `<option value="${m.key}" ${m.key === 'xgboost' ? 'selected' : ''}>${esc(m.label)}${m.key === 'xgboost' ? ' (Mô hình chính)' : ''}</option>`
  ).join('');

  const csvSel = document.getElementById('sampleCsvSelect');
  const csvList = APP.overview.sample_csvs || [];
  if (csvList.length > 0) {
    csvSel.innerHTML = csvList.map((c, idx) =>
      `<option value="${esc(c.file)}" ${idx === 0 ? 'selected' : ''}>${esc(c.label)}</option>`
    ).join('');
  } else {
    csvSel.innerHTML = '<option value="with_label">Mẫu 1,500 luồng (có nhãn)</option><option value="no_label">Mẫu 1,500 luồng (không nhãn)</option>';
  }

  renderSummaryTable();
  renderTradeoffChart();
  renderMacroCompareChart();
  renderPerClassMatrix();
  renderInspectorSelector();
  await selectInspectorModel('xgboost');
  renderEvidenceTables();
  setupDropzone();
}

/* ================== TAB 1: RESULTS ================== */
function setSummaryMode(mode, btn) {
  APP.summaryMode = mode;
  document.querySelectorAll('#summaryModeSeg .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderSummaryTable();
}

function sortSummary(key) {
  if (APP.summarySortKey === key) {
    APP.summarySortAsc = !APP.summarySortAsc;
  } else {
    APP.summarySortKey = key;
    APP.summarySortAsc = (key === 'Benign_False_Alarms' || key === 'Test_Pred_ms' || key === 'Model_Size_KB');
  }
  renderSummaryTable();
}

function renderSummaryTable() {
  const rows = [...APP.overview.summary];
  const key = APP.summarySortKey;
  const asc = APP.summarySortAsc;
  rows.sort((a, b) => {
    const va = a[key], vb = b[key];
    if (typeof va === 'string') return asc ? va.localeCompare(vb) : vb.localeCompare(va);
    return asc ? Number(va) - Number(vb) : Number(vb) - Number(va);
  });

  const bestTunedF1 = Math.max(...rows.map(r => Number(r.Tuned_Macro_F1)));
  const minFP = Math.min(...rows.map(r => Number(r.Benign_False_Alarms)));

  document.getElementById('benchSummaryBody').innerHTML = rows.map(r => {
    const isMain = r.Model_Key === 'xgboost' || r.Model_Key === 'rf';
    const isActive = r.Model_Key === APP.inspectorKey;
    const f1Cell = APP.summaryMode === 'both'
      ? `${fmtNum(r.Default_Macro_F1)} &rarr; <strong style="${Number(r.Tuned_Macro_F1) === bestTunedF1 ? 'color:var(--primary)' : ''}">${fmtNum(r.Tuned_Macro_F1)}</strong>`
      : `<strong style="${Number(r.Tuned_Macro_F1) === bestTunedF1 ? 'color:var(--primary)' : ''}">${fmtNum(r.Tuned_Macro_F1)}</strong>`;
    const fpHighlight = Number(r.Benign_False_Alarms) === minFP ? 'tag-safe' : (Number(r.Benign_False_Alarms) > 500 ? 'tag-atk' : 'tag-neutral');

    return `<tr class="clickable ${isMain ? 'row-main' : ''} ${isActive ? 'row-selected' : ''}" onclick="selectInspectorModel('${r.Model_Key}', true)">
      <td><strong>${esc(r.Model)}</strong> ${isMain ? '<span class="tag tag-main">Chính</span>' : ''}</td>
      <td style="color:var(--text-sec)">${esc(r.Family)}</td>
      <td class="num-col">${fmtNum(r.Accuracy)}</td>
      <td class="num-col">${f1Cell}</td>
      <td class="num-col">${fmtNum(r.Macro_OvR_PR_AUC)}</td>
      <td class="num-col">${fmtNum(r.Benign_FPR_Pct)}% <span class="tag ${fpHighlight}">${Number(r.Benign_False_Alarms).toLocaleString()}</span></td>
      <td class="num-col">${fmtNum(r.Derived_Binary_F1)}</td>
      <td class="num-col">${Number(r.Test_Pred_ms).toFixed(1)} ms <span style="color:var(--text-muted)">(${Math.round(Number(r.Throughput_Flows_s)/1000)}k/s)</span></td>
      <td class="num-col">${(Number(r.Model_Size_KB) / 1024).toFixed(2)} MB</td>
    </tr>`;
  }).join('');
}

function renderTradeoffChart() {
  const rows = APP.overview.summary;
  const W = 620, H = 260, pad = { l: 54, r: 22, t: 18, b: 42 };
  const xMinLog = Math.log10(0.002), xMaxLog = Math.log10(60);
  const yMin = 0.1, yMax = 0.74;

  const xPos = fpr => {
    const lx = Math.log10(Math.max(Number(fpr), 0.0025));
    return pad.l + ((lx - xMinLog) / (xMaxLog - xMinLog)) * (W - pad.l - pad.r);
  };
  const yPos = f1 => pad.t + ((yMax - Number(f1)) / (yMax - yMin)) * (H - pad.t - pad.b);

  const xTicks = [0.004, 0.01, 0.05, 0.3, 1, 10, 35];
  const yTicks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7];

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (const yt of yTicks) {
    const y = yPos(yt);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#edf0f3" />`;
    svg += `<text x="${pad.l - 7}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#6b7280">${yt.toFixed(1)}</text>`;
  }
  for (const xt of xTicks) {
    const x = xPos(xt);
    svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="#edf0f3" />`;
    svg += `<text x="${x}" y="${H - pad.b + 15}" text-anchor="middle" font-size="10" fill="#6b7280">${xt}%</text>`;
  }
  svg += `<text x="${(pad.l + W - pad.r)/2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#374151">Benign FPR % (log scale — càng sang trái càng ít báo động giả)</text>`;
  svg += `<text x="14" y="${(pad.t + H - pad.b)/2}" transform="rotate(-90 14 ${(pad.t + H - pad.b)/2})" text-anchor="middle" font-size="11" fill="#374151">Tuned Macro F1</text>`;

  const labelOffsets = {
    xgboost: [10, -10, 'start'],
    rf: [10, 12, 'start'],
    decision_tree: [10, 4, 'start'],
    mlp: [10, 4, 'start'],
    logreg: [8, -6, 'start'],
    gaussian_nb: [-8, -10, 'end'],
  };

  for (const r of rows) {
    const x = xPos(r.Benign_FPR_Pct), y = yPos(r.Tuned_Macro_F1);
    const isMain = r.Model_Key === 'xgboost';
    const clr = isMain ? '#1f4e9e' : (r.Model_Key === 'rf' ? '#0f766e' : '#57606a');
    const [dx, dy, anch] = labelOffsets[r.Model_Key] || [8, 0, 'start'];
    svg += `<circle cx="${x}" cy="${y}" r="${isMain ? 6.5 : 5}" fill="${clr}" stroke="#ffffff" stroke-width="1.5" />`;
    svg += `<text x="${x + dx}" y="${y + dy}" text-anchor="${anch}" font-size="11" font-weight="${isMain ? '700' : '500'}" fill="${clr}">${esc(r.Model.split(' (')[0])} (${fmtNum(r.Tuned_Macro_F1)})</text>`;
  }
  svg += `</svg>`;
  document.getElementById('chartTradeoff').innerHTML = svg;
}

function renderMacroCompareChart() {
  const rows = [...APP.overview.summary].sort((a, b) => Number(b.Tuned_Macro_F1) - Number(a.Tuned_Macro_F1));
  const W = 620, H = 260, pad = { l: 138, r: 42, t: 18, b: 36 };
  const barAreaW = W - pad.l - pad.r;
  const rowH = (H - pad.t - pad.b) / rows.length;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
  for (const xt of [0, 0.2, 0.4, 0.6, 0.8]) {
    const x = pad.l + (xt / 0.8) * barAreaW;
    svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="#edf0f3" />`;
    svg += `<text x="${x}" y="${H - pad.b + 14}" text-anchor="middle" font-size="10.5" fill="#6b7280">${xt.toFixed(1)}</text>`;
  }
  rows.forEach((r, i) => {
    const y0 = pad.t + i * rowH + 4;
    const isMain = r.Model_Key === 'xgboost' || r.Model_Key === 'rf';
    const w1 = (Number(r.Tuned_Macro_F1) / 0.8) * barAreaW;
    const w2 = (Number(r.Macro_OvR_PR_AUC) / 0.8) * barAreaW;
    svg += `<text x="${pad.l - 8}" y="${y0 + 11}" text-anchor="end" font-size="11" font-weight="${isMain ? '700' : '500'}" fill="${isMain ? '#1f4e9e' : '#1b1f24'}">${esc(r.Model.split(' (')[0])}</text>`;
    svg += `<rect x="${pad.l}" y="${y0}" width="${w1}" height="10" rx="2" fill="${isMain ? '#1f4e9e' : '#5c78a8'}" />`;
    svg += `<text x="${pad.l + w1 + 5}" y="${y0 + 9}" font-size="10" fill="#1b1f24">${fmtNum(r.Tuned_Macro_F1)}</text>`;
    svg += `<rect x="${pad.l}" y="${y0 + 12}" width="${w2}" height="8" rx="2" fill="#9fb6d8" />`;
    svg += `<text x="${pad.l + w2 + 5}" y="${y0 + 20}" font-size="9.5" fill="#57606a">${fmtNum(r.Macro_OvR_PR_AUC)}</text>`;
  });
  svg += `<rect x="${pad.l}" y="${H - 14}" width="10" height="8" rx="1" fill="#1f4e9e" /><text x="${pad.l + 14}" y="${H - 6}" font-size="10.5" fill="#374151">Macro F1 (10 lớp)</text>`;
  svg += `<rect x="${pad.l + 130}" y="${H - 14}" width="10" height="8" rx="1" fill="#9fb6d8" /><text x="${pad.l + 144}" y="${H - 6}" font-size="10.5" fill="#374151">Macro OvR PR-AUC</text>`;
  svg += `</svg>`;
  document.getElementById('chartMacroCompare').innerHTML = svg;
}

function renderPerClassMatrix() {
  const rows = APP.overview.per_class;
  const cols = Object.keys(rows[0]);
  const modelCols = cols.filter(c => c !== 'Class' && c !== 'Support');

  const thead = `<thead><tr>${cols.map(c => `<th class="${c !== 'Class' ? 'num-col' : ''}">${esc(c)}</th>`).join('')}</tr></thead>`;
  const tbody = rows.map(r => {
    const vals = modelCols.map(c => Number(r[c]));
    const rowMax = Math.max(...vals);
    return `<tr>${cols.map(c => {
      if (c === 'Class') return `<td><strong>${esc(r[c])}</strong></td>`;
      if (c === 'Support') return `<td class="num-col">${Number(r[c]).toLocaleString()}</td>`;
      const v = Number(r[c]);
      const alpha = Math.max(0.03, Math.min(0.28, v * 0.28)).toFixed(3);
      const isRowMax = Math.abs(v - rowMax) < 1e-9;
      return `<td class="hm-cell" style="background:rgba(31,78,158,${alpha});${isRowMax ? 'font-weight:700;color:#11316b;' : ''}">${v.toFixed(4)}</td>`;
    }).join('')}</tr>`;
  }).join('');

  document.getElementById('benchPerClassTable').innerHTML = thead + `<tbody>${tbody}</tbody>`;
}

function renderInspectorSelector() {
  document.getElementById('inspectorModelSeg').innerHTML = APP.overview.models.map(m =>
    `<button class="seg-btn ${m.key === APP.inspectorKey ? 'active' : ''}" data-mkey="${m.key}" onclick="selectInspectorModel('${m.key}')">${esc(m.label)}${m.key === 'xgboost' ? ' (Chính)' : ''}</button>`
  ).join('');
}

async function selectInspectorModel(mkey, scrollIntoView = false) {
  APP.inspectorKey = mkey;
  document.querySelectorAll('#inspectorModelSeg .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.mkey === mkey);
  });
  renderSummaryTable();

  if (!APP.detailsCache[mkey]) {
    const res = await fetch(`/api/model_detail?key=${encodeURIComponent(mkey)}`);
    APP.detailsCache[mkey] = await res.json();
  }
  renderModelInspector(APP.detailsCache[mkey]);
  if (scrollIntoView) {
    document.getElementById('modelInspectorPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function setCmMode(mode, btn) {
  APP.cmMode = mode;
  btn.parentElement.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  if (APP.detailsCache[APP.inspectorKey]) renderModelInspector(APP.detailsCache[APP.inspectorKey]);
}

function setCrMode(mode, btn) {
  APP.crMode = mode;
  btn.parentElement.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  if (APP.detailsCache[APP.inspectorKey]) renderModelInspector(APP.detailsCache[APP.inspectorKey]);
}

function renderModelInspector(detail) {
  const m = detail.metrics;
  const ts = m.test_summary_tuned || {};
  const timing = m.timing || {};
  const predictMs = timing.test_predict_time_ms ?? timing.predict_time_ms ?? null;
  document.getElementById('inspectorMetaNote').textContent =
    `${detail.label} | Test Acc=${fmtNum(ts.accuracy)} | Macro F1=${fmtNum(ts.macro_f1_10class)} | Benign FP=${ts.benign_false_alarms ?? '—'} | Predict=${predictMs !== null ? Number(predictMs).toFixed(1)+'ms' : '—'}`;

  // Confusion Matrix
  const cmObj = APP.cmMode === 'pct' ? detail.cm_pct : detail.cm_counts;
  const cmHtml = `<table class="cm-table">
    <thead><tr><th>Thật \\ Dự đoán</th>${cmObj.cols.map(c => `<th>${esc(c.slice(0, 6))}</th>`).join('')}</tr></thead>
    <tbody>${cmObj.labels.map((lbl, i) => `<tr>
      <td>${esc(lbl)}</td>
      ${cmObj.matrix[i].map((val, j) => {
        const num = Number(val);
        if (APP.cmMode === 'pct') {
          const alpha = i === j ? Math.min(0.32, num / 260 + 0.04) : (num >= 5 ? Math.min(0.24, num / 140) : 0);
          const bg = i === j ? `rgba(31,78,158,${alpha.toFixed(3)})` : (alpha > 0 ? `rgba(180,35,24,${alpha.toFixed(3)})` : 'transparent');
          return `<td style="background:${bg};${i===j?'font-weight:700;':''}">${num.toFixed(1)}</td>`;
        }
        const bg = i === j ? 'rgba(31,78,158,0.12)' : (num > 50 ? 'rgba(180,35,24,0.08)' : 'transparent');
        return `<td style="background:${bg};${i===j?'font-weight:700;':''}">${num.toLocaleString()}</td>`;
      }).join('')}
    </tr>`).join('')}</tbody>
  </table>`;
  document.getElementById('inspectorCmWrap').innerHTML = cmHtml;

  // Classification Report
  const crRows = APP.crMode === 'tuned' ? detail.report_tuned : detail.report_default;
  document.getElementById('inspectorCrWrap').innerHTML = `<table>
    <thead><tr><th>Lớp</th><th class="num-col">Support</th><th class="num-col">Precision</th><th class="num-col">Recall</th><th class="num-col">F1</th><th class="num-col">PR-AUC</th><th class="num-col">TP / FP / FN</th></tr></thead>
    <tbody>${crRows.map(r => `<tr>
      <td><strong>${esc(r.Class)}</strong></td>
      <td class="num-col">${Number(r.Support).toLocaleString()}</td>
      <td class="num-col">${fmtNum(r.Precision)}</td>
      <td class="num-col">${fmtNum(r.Recall)}</td>
      <td class="num-col"><strong>${fmtNum(r.F1)}</strong></td>
      <td class="num-col">${fmtNum(r.OvR_PR_AUC)}</td>
      <td class="num-col mono" style="font-size:11px;">${Number(r.TP).toLocaleString()} / ${Number(r.FP).toLocaleString()} / ${Number(r.FN).toLocaleString()}</td>
    </tr>`).join('')}</tbody>
  </table>`;

  // Candidates table
  const cands = detail.candidates || [];
  document.getElementById('inspectorCandTitle').textContent = detail.key === 'xgboost'
    ? 'Lịch sử Cross-Validation 3-Fold (12 ứng viên XGBoost)'
    : `Lịch sử tìm kiếm cấu hình trên Validation (${cands.length} ứng viên)`;
  if (cands.length > 0) {
    const cCols = Object.keys(cands[0]).slice(0, 9);
    document.getElementById('inspectorCandWrap').innerHTML = `<table>
      <thead><tr>${cCols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
      <tbody>${cands.map(r => `<tr>${cCols.map(c => `<td>${typeof r[c] === 'number' ? Number(r[c]).toFixed(r[c] % 1 === 0 ? 0 : 4) : esc(r[c])}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
  } else {
    document.getElementById('inspectorCandWrap').innerHTML = '<div class="panel-note">Không có bảng ứng viên.</div>';
  }

  // Params + Val Multipliers + Feature Importance
  const bp = m.best_params || {};
  const mults = (m.val_multipliers || []).map((v, i) => `${MULTICLASS_LABEL_SHORT(i)}=${v}`).join(', ');
  let extraHtml = `<div style="font-size:12px;margin-bottom:10px;line-height:1.6;">
    <div><strong>Best Params:</strong> <span class="mono">${esc(JSON.stringify(bp))}</span></div>
    <div><strong>Val Multipliers:</strong> <span class="mono">${esc(mults)}</span></div>
    <div><strong>Binary Threshold (1 - P(Benign)):</strong> <span class="mono">${m.derived_binary_benign_vs_attack?.val_tuned?.val_threshold ?? '—'}</span></div>
  </div>`;

  if (detail.feature_importance && detail.feature_importance.length > 0) {
    extraHtml += `<div style="font-size:12px;font-weight:600;margin:8px 0 4px;">Top 15 đặc trưng quan trọng nhất</div>`;
    const fi = detail.feature_importance.slice(0, 15);
    const cols = Object.keys(fi[0]);
    const pctCol = cols.find(c => c.toLowerCase().includes('pct') || c.toLowerCase().includes('importance')) || cols[cols.length - 1];
    extraHtml += `<div class="table-wrap" style="max-height:190px;"><table>
      <thead><tr><th>#</th><th>Đặc trưng</th><th class="num-col">Tỷ trọng (%)</th></tr></thead>
      <tbody>${fi.map((f, idx) => `<tr><td>${f.rank ?? idx + 1}</td><td class="mono">${esc(f.feature)}</td><td class="num-col">${Number(f[pctCol]).toFixed(2)}%</td></tr>`).join('')}</tbody>
    </table></div>`;
  }
  document.getElementById('inspectorExtraWrap').innerHTML = extraHtml;
}

function MULTICLASS_LABEL_SHORT(i) {
  return ['Benign','Exploits','Fuzzers','Recon','Generic','DoS','Backdoor','Shellcode','Analysis','Worms'][i] || i;
}

function switchEvidence(id, btn) {
  document.querySelectorAll('#evidenceTabs .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  ['conflicts', 'ttl', 'figures'].forEach(k => {
    document.getElementById('ev-' + k).style.display = k === id ? 'block' : 'none';
  });
}

function renderSimpleTable(elId, rows) {
  if (!rows || rows.length === 0) {
    document.getElementById(elId).innerHTML = '<div class="panel-note">Không có dữ liệu.</div>';
    return;
  }
  const cols = Object.keys(rows[0]);
  document.getElementById(elId).innerHTML = `<table>
    <thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r => `<tr>${cols.map(c => {
      const v = r[c];
      if (typeof v === 'number' && !Number.isInteger(v)) return `<td>${v.toFixed(4)}</td>`;
      return `<td>${esc(v)}</td>`;
    }).join('')}</tr>`).join('')}</tbody>
  </table>`;
}

function renderEvidenceTables() {
  const ev = APP.overview.evidence;
  renderSimpleTable('tblUpperBound', ev.upper_bound);
  renderSimpleTable('tblConflicts', ev.label_conflicts);
  renderSimpleTable('tblTopConfusions', ev.top_confusions);
  renderSimpleTable('tblTtlDist', ev.ttl_distribution);
  renderSimpleTable('tblIatV3', ev.iat_v3);
}

/* ================== TAB 2: CSV SIMULATION ================== */
function setupDropzone() {
  const dz = document.getElementById('csvDropzone');
  ['dragenter', 'dragover'].forEach(evt => dz.addEventListener(evt, e => {
    e.preventDefault(); dz.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach(evt => dz.addEventListener(evt, e => {
    e.preventDefault(); dz.classList.remove('dragover');
  }));
  dz.addEventListener('drop', e => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFilePicked(file);
  });
}

function showCsvError(msg) {
  const el = document.getElementById('csvErrorBanner');
  if (!msg) { el.style.display = 'none'; el.textContent = ''; return; }
  el.style.display = 'block';
  el.textContent = msg;
}

function downloadSampleCsv(kind) {
  window.location.href = `/api/download_sample_csv?kind=${encodeURIComponent(kind)}`;
}

function downloadSelectedSampleCsv() {
  const val = document.getElementById('sampleCsvSelect').value;
  if (val === 'with_label' || val === 'no_label') {
    downloadSampleCsv(val);
    return;
  }
  window.location.href = `/api/download_sample_csv?file=${encodeURIComponent(val)}`;
}

async function runSelectedSampleCsv() {
  const val = document.getElementById('sampleCsvSelect').value;
  if (!val || val === 'with_label' || val === 'no_label') {
    return loadSampleSimulation('mixed');
  }
  showCsvError('');
  stopTimer();
  document.getElementById('statusBadge').textContent = `Đang nạp và chấm mẫu (${val})...`;
  try {
    const res = await fetch(`/api/simulate_sample?file=${encodeURIComponent(val)}`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lỗi nạp tập mẫu');
    await activateSimulation(data);
  } catch (err) {
    showCsvError(err.message);
    document.getElementById('statusBadge').textContent = `Lỗi nạp CSV`;
  }
}

async function handleFilePicked(file) {
  if (!file) return;
  showCsvError('');
  stopTimer();
  document.getElementById('statusBadge').textContent = `Đang nạp và chấm CSV (${file.name})...`;
  try {
    const res = await fetch(`/api/simulate_csv?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lỗi nạp tệp CSV');
    await activateSimulation(data);
  } catch (err) {
    showCsvError(err.message);
    document.getElementById('statusBadge').textContent = `Lỗi nạp CSV`;
  }
}

async function loadSampleSimulation(kind) {
  showCsvError('');
  stopTimer();
  document.getElementById('statusBadge').textContent = `Đang nạp tập mẫu Held-out Test...`;
  try {
    const res = await fetch(`/api/simulate_sample?kind=${encodeURIComponent(kind)}`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Lỗi nạp tập mẫu');
    await activateSimulation(data);
  } catch (err) {
    showCsvError(err.message);
  }
}

async function activateSimulation(initMeta) {
  APP.sim.simId = initMeta.sim_id;
  APP.sim.nRows = initMeta.n_rows;
  APP.sim.k = 0;
  APP.sim.labelMode = initMeta.label_mode;
  APP.sim.page = 1;
  APP.sim.selectedRowIdx = null;
  APP.sim.filter = 'all';
  document.getElementById('singleRowFilter').value = 'all';
  document.getElementById('splitRowFilter').value = 'all';

  document.getElementById('csvErrorBanner').style.display = 'none';
  document.getElementById('simEmptyState').style.display = 'none';
  document.getElementById('simControlRow').style.display = 'flex';

  const si = initMeta.schema_info || {};
  const lblTxt = initMeta.label_mode === 'multiclass'
    ? 'Có nhãn thật (10 lớp — đối chiếu trực tiếp Accuracy, Macro F1 & Benign FPR)'
    : (initMeta.label_mode === 'binary'
        ? 'Có nhãn nhị phân (Benign/Attack)'
        : (initMeta.has_dataset_audit
            ? `Không có cột nhãn (tìm thấy ${initMeta.audit_matched_count.toLocaleString()} dòng trong tập NF-UNSW-NB15-v3 — sẽ mở đối chiếu sau khi chạy xong)`
            : 'Không có nhãn thật (dữ liệu ngoài tập — chỉ suy luận dự đoán)'));
  const cleanTxt = (si.raw_leakage_dropped && si.raw_leakage_dropped.length > 0)
    ? `CSV thô (đã tự bỏ ${si.raw_leakage_dropped.length} cột rò rỉ${si.repaired_dur0_rows ? `, sửa ${si.repaired_dur0_rows} dòng dur=0` : ''})`
    : `47 đặc trưng hành vi`;

  const line = document.getElementById('simFileSummaryLine');
  line.style.display = 'block';
  line.innerHTML = `<strong>Tệp:</strong> <span class="mono">${esc(initMeta.source_name)}</span> &nbsp;|&nbsp; <strong>Số luồng:</strong> ${initMeta.n_rows.toLocaleString()} &nbsp;|&nbsp; <strong>Định dạng:</strong> ${cleanTxt} &nbsp;|&nbsp; <strong>Nhãn:</strong> ${lblTxt} &nbsp;|&nbsp; <strong>Thời gian chạy 6 mô hình:</strong> ${initMeta.total_infer_ms} ms`;

  document.getElementById('statusBadge').textContent = `CSV: ${initMeta.n_rows.toLocaleString()} dòng đã sẵn sàng`;
  applyViewModeVisibility();

  // Auto step once initially so UI shows live layout immediately, or let user play/finish
  const batch = Math.min(initMeta.n_rows, Number(document.getElementById('simBatchSize').value || 100));
  APP.sim.k = batch;
  await fetchSimProgress();
}

function stopTimer() {
  if (APP.sim.timer) {
    clearInterval(APP.sim.timer);
    APP.sim.timer = null;
  }
  const btn = document.getElementById('btnSimPlay');
  if (btn) btn.textContent = APP.sim.k > 0 && APP.sim.k < APP.sim.nRows ? 'Tiếp tục phát' : 'Phát mô phỏng';
}

function toggleSimPlay() {
  if (!APP.sim.simId) return;
  if (APP.sim.timer) {
    stopTimer();
    return;
  }
  if (APP.sim.k >= APP.sim.nRows) APP.sim.k = 0;
  document.getElementById('btnSimPlay').textContent = 'Tạm dừng';
  stepSimulation();
  APP.sim.timer = setInterval(stepSimulation, 350);
}

async function stepSimulation() {
  if (!APP.sim.simId) return;
  if (APP.sim.k >= APP.sim.nRows) {
    stopTimer();
    return;
  }
  const step = Number(document.getElementById('simBatchSize').value || 100);
  APP.sim.k = Math.min(APP.sim.nRows, APP.sim.k + step);
  APP.sim.page = 1;
  await fetchSimProgress();
  if (APP.sim.k >= APP.sim.nRows) {
    stopTimer();
    document.getElementById('postSimAuditBox')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

async function finishSimulation() {
  if (!APP.sim.simId) return;
  stopTimer();
  APP.sim.k = APP.sim.nRows;
  APP.sim.page = 1;
  await fetchSimProgress();
  document.getElementById('postSimAuditBox')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function resetSimulation() {
  if (!APP.sim.simId) return;
  stopTimer();
  APP.sim.k = 0;
  APP.sim.page = 1;
  APP.sim.selectedRowIdx = null;
  document.getElementById('singleRowInspector').style.display = 'none';
  document.getElementById('splitRowInspector').style.display = 'none';
  await fetchSimProgress();
}

function setSimViewMode(mode, btn) {
  APP.sim.viewMode = mode;
  document.getElementById('viewModeSingleBtn').classList.toggle('active', mode === 'single');
  document.getElementById('viewModeSplitBtn').classList.toggle('active', mode === 'split');
  applyViewModeVisibility();
  if (APP.sim.lastData) renderSimViews(APP.sim.lastData);
}

function applyViewModeVisibility() {
  if (!APP.sim.simId) return;
  document.getElementById('simSingleView').style.display = APP.sim.viewMode === 'single' ? 'block' : 'none';
  document.getElementById('simSplitView').style.display = APP.sim.viewMode === 'split' ? 'block' : 'none';
}

async function changeFocusModel(mkey) {
  APP.sim.focusModel = mkey;
  APP.sim.page = 1;
  await fetchSimProgress();
}

async function setRowFilter(val) {
  APP.sim.filter = val;
  APP.sim.page = 1;
  document.getElementById('singleRowFilter').value = val;
  document.getElementById('splitRowFilter').value = val;
  await fetchSimProgress();
}

async function changePage(delta) {
  const next = APP.sim.page + delta;
  if (next < 1 || next > APP.sim.totalPages) return;
  APP.sim.page = next;
  await fetchSimProgress();
}

async function fetchSimProgress() {
  if (!APP.sim.simId) return;
  const qs = new URLSearchParams({
    sim_id: APP.sim.simId,
    upto: String(APP.sim.k),
    focus_model: APP.sim.focusModel,
    filter: APP.sim.filter,
    page: String(APP.sim.page),
    page_size: '50',
  });
  const res = await fetch(`/api/sim_progress?${qs.toString()}`);
  const data = await res.json();
  if (!res.ok) {
    showCsvError(data.error || 'Lỗi đọc tiến độ mô phỏng');
    return;
  }
  APP.sim.lastData = data;
  APP.sim.totalPages = data.total_pages;
  renderSimViews(data);
}

function renderSimViews(data) {
  const pct = data.n_rows > 0 ? (data.k / data.n_rows * 100) : 0;
  document.getElementById('simProgressFill').style.width = pct.toFixed(1) + '%';
  document.getElementById('simProgressText').textContent = `${data.k.toLocaleString()} / ${data.n_rows.toLocaleString()}`;

  renderPostSimAudit(data);

  if (APP.sim.viewMode === 'single') {
    renderSingleModelView(data);
  } else {
    renderSplitScreenView(data);
  }
}

function renderPostSimAudit(data) {
  const box = document.getElementById('postSimAuditBox');
  if (!data.finished) {
    if (data.raw_label_mode === 'none' && data.has_dataset_audit && data.k > 0) {
      box.style.display = 'block';
      box.innerHTML = `<div style="font-size:12.5px;color:var(--text-sec);">
        <strong>Đang chạy mô phỏng ẩn nhãn (${data.k.toLocaleString()} / ${data.n_rows.toLocaleString()} luồng):</strong> hệ thống đang chạy dự đoán độc lập; bảng tổng kết đối chiếu với nhãn thật từ bộ dữ liệu <span class="mono">NF-UNSW-NB15-v3</span> sẽ tự động hiển thị ngay khi mô phỏng chạy xong 100%.
      </div>`;
    } else {
      box.style.display = 'none';
    }
    return;
  }

  const pa = data.post_audit;
  if (!pa || !pa.available) {
    box.style.display = 'block';
    box.innerHTML = `<div style="font-size:12.5px;color:var(--text-sec);">
      <strong>Đã hoàn tất mô phỏng ${data.n_rows.toLocaleString()} luồng.</strong> Tệp CSV không chứa cột nhãn và không khớp luồng nào với dữ liệu <span class="mono">NF-UNSW-NB15-v3</span> đã lưu, nên chỉ hiển thị kết quả dự đoán mô hình.
    </div>`;
    return;
  }

  box.style.display = 'block';
  const srcNote = pa.truth_source === 'dataset_lookup'
    ? `Đối chiếu tự động từ bộ dữ liệu gốc NF-UNSW-NB15-v3 (khớp ${pa.matched_count.toLocaleString()} / ${pa.n_rows.toLocaleString()} luồng sau khi chạy xong CSV không nhãn)`
    : `Đối chiếu trực tiếp từ nhãn thật có sẵn trong tệp CSV (${pa.n_rows.toLocaleString()} luồng)`;

  const exactCount = Math.round(Number(pa.focus_accuracy || 0) * pa.n_rows);
  const wrongClassStillAtk = Math.max(0, pa.n_rows - exactCount - pa.focus_fn - pa.focus_fp);
  const binDenom = 2 * pa.focus_tp + pa.focus_fp + pa.focus_fn;
  const binaryF1 = binDenom > 0 ? (2 * pa.focus_tp / binDenom) : null;
  const summarySentence = pa.true_attack_total > 0
    ? `<strong>Kết luận nhanh (${esc(pa.focus_label)}):</strong> Trong <strong>${pa.n_rows.toLocaleString()}</strong> luồng vừa chạy có <strong>${pa.true_attack_total.toLocaleString()} tấn công thật</strong> và <strong>${pa.true_benign_total.toLocaleString()} luồng sạch (Benign)</strong>.<br>` +
      `&bull; <strong>Phát hiện tấn công (Sạch vs Tấn công):</strong> bắt đúng <strong>${pa.focus_tp.toLocaleString()} / ${pa.true_attack_total.toLocaleString()}</strong> (${pa.focus_attack_recall_pct}%), bỏ sót lọt ra ngoài: <strong>${pa.focus_fn.toLocaleString()}</strong>, báo giả: <strong>${pa.focus_fp.toLocaleString()}</strong> &rArr; <strong>Binary F1 = ${binaryF1 !== null ? binaryF1.toFixed(4) : '—'}</strong>.<br>` +
      (pa.per_class_audit.length > 0
        ? `&bull; <strong>Phân biệt chi tiết tên từng họ tấn công (10 lớp):</strong> đoán đúng hoàn toàn cả tên loại <strong>${exactCount.toLocaleString()} / ${pa.n_rows.toLocaleString()}</strong> (${(Number(pa.focus_accuracy || 0) * 100).toFixed(2)}%); còn <strong>${wrongClassStillAtk.toLocaleString()}</strong> luồng đã chặn đúng là tấn công nhưng nhầm sang tên họ tấn công khác (như DoS / Backdoor / Fuzzers / Exploits), kéo <strong>Macro F1 (TB đều 10 lớp) = ${pa.focus_macro_f1 ?? '—'}</strong>.`
        : '')
    : `<strong>Kết luận nhanh (${esc(pa.focus_label)}):</strong> Toàn bộ <strong>${pa.true_benign_total.toLocaleString()}</strong> luồng đều là lưu lượng sạch <strong>Benign</strong>. Mô hình giữ đúng an toàn <strong>${pa.focus_tn.toLocaleString()} / ${pa.true_benign_total.toLocaleString()}</strong> luồng và báo giả <strong>${pa.focus_fp.toLocaleString()}</strong> ca (FPR = ${pa.focus_benign_fpr_pct}%).`;

  box.innerHTML = `
    <div class="panel-header" style="margin-bottom:10px;">
      <div>
        <h2 class="panel-title">Tổng kết đối chiếu thực tế sau đợt mô phỏng</h2>
        <div class="panel-note">${esc(srcNote)}</div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn" onclick="setRowFilter('all')">Hiện tất cả</button>
        <button class="btn" onclick="setRowFilter('fn_only')">Lọc bỏ sót tấn công FN (${pa.focus_fn})</button>
        <button class="btn" onclick="setRowFilter('fp_only')">Lọc báo giả Benign FP (${pa.focus_fp})</button>
        <button class="btn" onclick="setRowFilter('focus_error')">Lọc đoán sai 10 lớp</button>
      </div>
    </div>

    <div style="padding:9px 12px;background:var(--primary-soft);border:1px solid var(--primary-border);border-radius:5px;margin-bottom:12px;font-size:13px;">
      ${summarySentence}
    </div>

    <div class="meta-strip" style="margin-bottom:12px;">
      <div class="meta-box">
        <div class="meta-label">Tấn công thực tế trong CSV</div>
        <div class="meta-val num">${pa.true_attack_total.toLocaleString()} luồng</div>
        <div class="meta-sub">Benign thực tế: ${pa.true_benign_total.toLocaleString()} luồng</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Bắt trúng tấn công (TP)</div>
        <div class="meta-val num" style="color:var(--green);">${pa.focus_tp.toLocaleString()} / ${pa.true_attack_total.toLocaleString()}</div>
        <div class="meta-sub">Tỷ lệ phát hiện: ${pa.focus_attack_recall_pct !== null ? pa.focus_attack_recall_pct + '%' : '—'}</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Bỏ sót tấn công (FN)</div>
        <div class="meta-val num" style="${pa.focus_fn > 0 ? 'color:var(--amber);' : 'color:var(--green);'}">${pa.focus_fn.toLocaleString()}</div>
        <div class="meta-sub">Tấn công thật bị đoán nhầm là Benign</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Báo động giả trên Benign (FP)</div>
        <div class="meta-val num" style="${pa.focus_fp > 0 ? 'color:var(--red);' : 'color:var(--green);'}">${pa.focus_fp.toLocaleString()} / ${pa.true_benign_total.toLocaleString()}</div>
        <div class="meta-sub">Benign FPR = ${pa.focus_benign_fpr_pct !== null ? pa.focus_benign_fpr_pct + '%' : '—'}</div>
      </div>
      <div class="meta-box main-box">
        <div class="meta-label">Chính xác 10 lớp (${esc(pa.focus_label)})</div>
        <div class="meta-val num">${pa.focus_accuracy ?? '—'} / ${pa.focus_macro_f1 ?? '—'}</div>
        <div class="meta-sub">Accuracy / Macro F1 toàn đợt chạy</div>
      </div>
    </div>

    <div class="grid-2">
      <div>
        <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Đối chiếu cả 6 mô hình trên đợt mô phỏng vừa chạy</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Mô hình</th><th class="num-col">Đúng cả tên (10 lớp)</th><th class="num-col">Bắt tấn công</th>
                <th class="num-col">Bỏ sót (lọt Benign)</th><th class="num-col">Báo giả (trên Benign)</th><th class="num-col">Macro F1</th>
              </tr>
            </thead>
            <tbody>${pa.models_audit.map(ma => {
              const exN = ma.accuracy !== null ? Math.round(Number(ma.accuracy) * pa.n_rows) : null;
              return `<tr class="${ma.is_main ? 'row-main' : ''}">
                <td><strong>${esc(ma.label)}</strong> ${ma.is_main ? '<span class="tag tag-main">Chính</span>' : ''}</td>
                <td class="num-col">${exN !== null ? exN.toLocaleString() + '/' + pa.n_rows.toLocaleString() + ' (' + (Number(ma.accuracy)*100).toFixed(1) + '%)' : '—'}</td>
                <td class="num-col"><strong>${ma.tp.toLocaleString()}/${ma.attack_total.toLocaleString()}</strong></td>
                <td class="num-col" style="${ma.fn > 0 ? 'color:var(--amber);font-weight:600;' : ''}">${ma.fn.toLocaleString()}</td>
                <td class="num-col" style="${ma.fp > 0 ? 'color:var(--red);font-weight:600;' : 'color:var(--green);font-weight:600;'}">${ma.fp.toLocaleString()} (${ma.benign_fpr_pct !== null ? ma.benign_fpr_pct + '%' : '—'})</td>
                <td class="num-col"><strong>${fmtNum(ma.macro_f1)}</strong></td>
              </tr>`;
            }).join('')}</tbody>
          </table>
        </div>
      </div>

      <div>
        <div style="font-size:12.5px;font-weight:600;margin-bottom:6px;">Chi tiết từng lớp: Thực tế vs Dự đoán (${esc(pa.focus_label)})</div>
        <div class="table-wrap">
          ${pa.per_class_audit.length > 0 ? `<table>
            <thead>
              <tr>
                <th>Lớp</th><th class="num-col">Thực tế</th><th class="num-col">Dự đoán</th>
                <th class="num-col">Đúng tên (TP)</th><th class="num-col">Recall %</th><th class="num-col">Lọt thành Benign / Báo giả</th>
              </tr>
            </thead>
            <tbody>${pa.per_class_audit.map(pc => `
              <tr>
                <td><span class="tag ${pc.class_name === 'Benign' ? 'tag-safe' : 'tag-atk'}">${esc(pc.class_name)}</span></td>
                <td class="num-col">${pc.true_count.toLocaleString()}</td>
                <td class="num-col">${pc.pred_count.toLocaleString()}</td>
                <td class="num-col"><strong>${pc.exact_tp.toLocaleString()}</strong></td>
                <td class="num-col">${pc.recall_pct !== null ? pc.recall_pct.toFixed(1) + '%' : '—'}</td>
                <td class="num-col">${pc.class_name === 'Benign'
                  ? (pc.fp_attack > 0 ? `<span style="color:var(--red);font-weight:600;">${pc.fp_attack} báo giả</span>` : '0')
                  : (pc.missed_benign > 0 ? `<span style="color:var(--amber);font-weight:600;">${pc.missed_benign} lọt Benign</span>` : '0')}</td>
              </tr>`).join('')}</tbody>
          </table>` : '<div class="panel-note">CSV chỉ có nhãn nhị phân nên không tách chi tiết 10 lớp.</div>'}
        </div>
      </div>
    </div>`;
}

function renderSingleModelView(data) {
  const m = data.per_model.find(x => x.key === data.focus_model) || data.per_model[0];
  document.getElementById('singleModelTitle').textContent = m.label;
  document.getElementById('singleModelBadge').style.display = m.is_main ? 'inline-block' : 'none';

  const hasMult = data.label_mode === 'multiclass';
  const hasAnyLabel = data.label_mode !== 'none';
  const ev = m.eval || {};

  const kpis = [
    { label: 'Luồng đã xử lý', val: `${data.k.toLocaleString()} / ${data.n_rows.toLocaleString()}`, sub: `Tốc độ suy luận: ${(m.throughput_fps/1000).toFixed(1)}k flows/s` },
    { label: 'Số cảnh báo tấn công', val: `${m.n_alerts.toLocaleString()} (${m.alert_rate_pct}%)`, sub: `Dự đoán Benign: ${m.n_benign_pred.toLocaleString()}` },
    hasMult
      ? { label: 'Accuracy / Macro F1', val: `${ev.accuracy ?? '—'} / ${ev.macro_f1 ?? '—'}`, sub: `Trên ${data.k.toLocaleString()} luồng có nhãn` }
      : (hasAnyLabel
          ? { label: 'Accuracy nhị phân', val: `${ev.accuracy ?? '—'}`, sub: `Bắt được ${ev.attack_caught ?? 0}/${ev.attack_total ?? 0} tấn công` }
          : { label: 'Benign / Attack tỷ lệ', val: `${(100 - m.alert_rate_pct).toFixed(1)}% / ${m.alert_rate_pct}%`, sub: 'CSV không có nhãn đối chiếu' }),
    hasAnyLabel
      ? { label: 'Báo động giả (Benign FP)', val: `${ev.benign_fp ?? 0} / ${(ev.benign_total ?? 0).toLocaleString()}`, sub: `FPR = ${ev.benign_fpr_pct !== null && ev.benign_fpr_pct !== undefined ? ev.benign_fpr_pct + '%' : '—'}` }
      : { label: 'Độ trễ batch cả file', val: `${m.batch_time_ms} ms`, sub: `Cho toàn bộ ${data.n_rows.toLocaleString()} luồng` },
    { label: 'Thời gian batch CSV', val: `${m.batch_time_ms} ms`, sub: `${m.is_main ? 'Mô hình chính XGBoost' : 'Mô hình đối chứng'}` },
  ];

  document.getElementById('singleKpiStrip').innerHTML = kpis.map(k => `
    <div class="meta-box">
      <div class="meta-label">${esc(k.label)}</div>
      <div class="meta-val num">${esc(k.val)}</div>
      <div class="meta-sub">${esc(k.sub)}</div>
    </div>`).join('');

  // Class distribution
  const maxCnt = Math.max(1, ...m.class_dist.map(c => c.count));
  document.getElementById('singleClassDist').innerHTML = `<table>
    <thead><tr><th>Lớp dự đoán</th><th class="num-col">Số luồng</th><th style="width:45%;">Tỷ lệ</th>${hasMult ? '<th class="num-col">F1 thực tế</th>' : ''}</tr></thead>
    <tbody>${m.class_dist.map(c => {
      const w = (c.count / Math.max(1, data.k) * 100).toFixed(1);
      const barW = (c.count / maxCnt * 100).toFixed(1);
      const pf1 = ev.per_class_f1?.[c.class_name]?.f1;
      return `<tr>
        <td><span class="tag ${c.class_name === 'Benign' ? 'tag-safe' : 'tag-atk'}">${esc(c.class_name)}</span></td>
        <td class="num-col">${c.count.toLocaleString()}</td>
        <td><div style="display:flex;align-items:center;gap:8px;"><div class="bar-bg" style="flex:1;"><div class="bar-fg" style="width:${barW}%;background:${c.class_name === 'Benign' ? 'var(--green)' : 'var(--primary)'};"></div></div><span class="mono" style="width:42px;text-align:right;font-size:11px;">${w}%</span></div></td>
        ${hasMult ? `<td class="num-col">${pf1 !== undefined ? pf1.toFixed(4) : '—'}</td>` : ''}
      </tr>`;
    }).join('')}</tbody>
  </table>`;

  // Live confusion matrix
  const cmBox = document.getElementById('singleLiveCmBox');
  if (hasMult && m.cm_live) {
    cmBox.style.display = 'block';
    const names = ['Benign','Exploits','Fuzzers','Recon','Generic','DoS','Backdoor','Shellcode','Analysis','Worms'];
    document.getElementById('singleLiveCmWrap').innerHTML = `<table class="cm-table">
      <thead><tr><th>Thật \\ Đ.đoán</th>${names.map(n => `<th>${n.slice(0,5)}</th>`).join('')}</tr></thead>
      <tbody>${m.cm_live.map((row, i) => `<tr><td>${names[i]}</td>${row.map((cnt, j) => `<td style="${i===j && cnt>0 ? 'background:rgba(31,78,158,0.12);font-weight:700;' : (i!==j && cnt>0 ? 'color:var(--red);' : 'color:var(--text-muted);')}">${cnt}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
  } else {
    cmBox.style.display = 'none';
  }

  // Flow log table
  document.getElementById('singlePageInfo').textContent = `Trang ${data.page} / ${data.total_pages} (${data.total_filtered.toLocaleString()} dòng khớp bộ lọc)`;
  document.getElementById('singleFlowBody').innerHTML = data.rows.map(r => {
    const mp = r.preds[data.focus_model];
    const predTag = mp.pred === 'Benign' ? 'tag-safe' : 'tag-atk';
    let diffBadge = '';
    if (r.true_label) {
      const trueIsAtk = r.true_label !== 'Benign';
      const predIsAtk = mp.pred !== 'Benign';
      if (trueIsAtk && !predIsAtk) diffBadge = '<span class="tag tag-atk">Bỏ sót</span>';
      else if (!trueIsAtk && predIsAtk) diffBadge = '<span class="tag tag-atk">Báo giả</span>';
      else if (data.label_mode === 'multiclass' && r.true_label !== mp.pred) diffBadge = '<span class="tag tag-warn">Nhầm tên loại</span>';
    }
    return `<tr class="clickable ${APP.sim.selectedRowIdx === r.idx ? 'row-selected' : ''}" onclick="inspectSimRow(${r.idx}, 'single')">
      <td class="mono">#${r.idx}</td>
      <td class="mono">${esc(r.proto)} ${r.src_port}&rarr;${r.dst_port}</td>
      <td class="num-col">${r.dur_ms}ms</td>
      <td class="num-col">${r.in_bytes.toLocaleString()} / ${r.out_bytes.toLocaleString()}</td>
      <td>${r.true_label ? esc(r.true_label) : '<span style="color:var(--text-muted)">—</span>'}</td>
      <td><span class="tag ${predTag}">${esc(mp.pred)}</span> ${diffBadge}</td>
      <td class="num-col">${mp.prob.toFixed(1)}%</td>
    </tr>`;
  }).join('');
}

function renderSplitScreenView(data) {
  const hasMult = data.label_mode === 'multiclass';
  const hasAny = data.label_mode !== 'none';

  // Ensure canonical order in 6-pane grid: XGBoost first, then RF, DecisionTree, MLP, LogReg, GaussianNB
  const ordered = MODEL_ORDER_KEYS.map(k => data.per_model.find(m => m.key === k)).filter(Boolean);

  document.getElementById('splitGrid6').innerHTML = ordered.map(m => {
    const ev = m.eval || {};
    const metric1Label = hasMult ? 'Macro F1' : (hasAny ? 'Accuracy' : 'Cảnh báo');
    const metric1Val = hasMult ? (ev.macro_f1 ?? '—') : (hasAny ? (ev.accuracy ?? '—') : `${m.alert_rate_pct}%`);
    const metric2Label = hasAny ? 'Báo giả FP' : 'Số Alert';
    const metric2Val = hasAny ? `${ev.benign_fp ?? 0}` : `${m.n_alerts}`;
    const fpColor = hasAny && (ev.benign_fp || 0) > 0 ? 'color:var(--red)' : (hasAny ? 'color:var(--green)' : '');

    return `<div class="model-pane ${m.is_main ? 'main-pane' : ''}">
      <div class="pane-head">
        <div>
          <span class="pane-title">${esc(m.label)}</span>
          ${m.is_main ? '<span class="tag tag-main" style="margin-left:5px;">Chính</span>' : ''}
        </div>
        <span class="mono" style="font-size:11px;color:var(--text-muted);">${m.batch_time_ms} ms</span>
      </div>

      <div class="pane-kpis">
        <div><div class="pk-label">${metric1Label}</div><div class="pk-val num">${metric1Val}</div></div>
        <div><div class="pk-label">${metric2Label}</div><div class="pk-val num" style="${fpColor}">${metric2Val}</div></div>
        <div><div class="pk-label">Accuracy</div><div class="pk-val num">${hasAny ? (ev.accuracy ?? '—') : '—'}</div></div>
        <div><div class="pk-label">Bắt Attack</div><div class="pk-val num">${hasAny ? (ev.attack_caught ?? 0) + '/' + (ev.attack_total ?? 0) : m.n_alerts}</div></div>
      </div>

      <div class="table-wrap">
        <table class="mini-table">
          <thead><tr><th>#</th><th>Dự đoán</th><th class="num-col">XS</th>${hasAny ? '<th>Nhãn thật</th>' : ''}</tr></thead>
          <tbody>${m.mini_rows.length ? m.mini_rows.map(r => {
            const cls = r.pred === 'Benign' ? 'tag-safe' : 'tag-atk';
            const rowTint = r.status === 'fp' ? 'background:#fef2f2;' : (r.status === 'miss' ? 'background:#fffbeb;' : '');
            return `<tr class="clickable" style="${rowTint}" onclick="inspectSimRow(${r.idx}, 'split')">
              <td class="mono">#${r.idx}</td>
              <td><span class="tag ${cls}">${esc(r.pred)}</span></td>
              <td class="num-col">${r.prob.toFixed(0)}%</td>
              ${hasAny ? `<td>${esc(r.true)}</td>` : ''}
            </tr>`;
          }).join('') : `<tr><td colspan="${hasAny ? 4 : 3}" style="color:var(--text-muted);text-align:center;">Chưa chạy dòng nào</td></tr>`}</tbody>
        </table>
      </div>
    </div>`;
  }).join('');

  // Synchronized 6-model flow table
  document.getElementById('splitPageInfo').textContent = `Trang ${data.page}/${data.total_pages} (${data.total_filtered.toLocaleString()} dòng)`;
  document.getElementById('splitFlowBody').innerHTML = data.rows.map(r => {
    const cellFor = k => {
      const p = r.preds[k];
      const tagCls = p.pred === 'Benign' ? 'tag-safe' : 'tag-atk';
      const mismatch = r.true_label && ((data.label_mode === 'multiclass' && r.true_label !== p.pred) || (data.label_mode === 'binary' && (r.true_label !== 'Benign') !== (p.pred !== 'Benign')));
      return `<td style="${mismatch ? 'background:#fff9ec;' : ''}"><span class="tag ${tagCls}">${esc(p.pred)}</span> <span style="font-size:11px;color:var(--text-muted)">${p.prob.toFixed(0)}%</span></td>`;
    };
    return `<tr class="clickable ${APP.sim.selectedRowIdx === r.idx ? 'row-selected' : ''}" onclick="inspectSimRow(${r.idx}, 'split')">
      <td class="mono">#${r.idx}</td>
      <td class="mono">${esc(r.proto)} ${r.src_port}&rarr;${r.dst_port} <span style="color:var(--text-muted)">(${r.dur_ms}ms)</span></td>
      <td>${r.true_label ? `<strong>${esc(r.true_label)}</strong>` : '—'}</td>
      ${MODEL_ORDER_KEYS.map(cellFor).join('')}
    </tr>`;
  }).join('');
}

async function inspectSimRow(rowIdx, viewTarget) {
  if (!APP.sim.simId) return;
  APP.sim.selectedRowIdx = rowIdx;
  if (APP.sim.lastData) renderSimViews(APP.sim.lastData);

  const res = await fetch(`/api/sim_row?sim_id=${encodeURIComponent(APP.sim.simId)}&idx=${rowIdx}&reveal=${APP.sim.k >= APP.sim.nRows ? 1 : 0}`);
  const info = await res.json();
  if (!res.ok) return;

  const boxId = viewTarget === 'single' ? 'singleRowInspector' : 'splitRowInspector';
  const box = document.getElementById(boxId);
  box.style.display = 'block';

  const featsStr = info.features.map(f => `<span class="mono" style="font-size:11.5px;"><strong>${esc(f.name)}</strong>=${f.value}</span>`).join(' &nbsp;|&nbsp; ');
  box.innerHTML = `
    <div class="panel-header" style="margin-bottom:10px;">
      <div>
        <h3 class="panel-title">Chi tiết luồng #${info.idx} ${info.true_label ? `— Nhãn thật: ${esc(info.true_label)}` : ''}</h3>
      </div>
      <button class="btn" onclick="document.getElementById('${boxId}').style.display='none'">Đóng</button>
    </div>
    <div style="margin-bottom:12px;padding:8px 10px;background:var(--surface-alt);border:1px solid var(--border);border-radius:4px;line-height:1.7;">
      ${featsStr}
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Mô hình</th><th>Dự đoán</th><th class="num-col">Xác suất Tấn công</th><th>Top 4 lớp dự đoán có xác suất cao nhất</th></tr></thead>
        <tbody>${info.models.map(m => `<tr>
          <td><strong>${esc(m.label)}</strong></td>
          <td><span class="tag ${m.pred === 'Benign' ? 'tag-safe' : 'tag-atk'}">${esc(m.pred)}</span></td>
          <td class="num-col">${m.attack_prob.toFixed(2)}%</td>
          <td class="mono" style="font-size:11.5px;">${m.top_probs.map(tp => `${esc(tp.class_name)}: ${tp.prob_pct.toFixed(1)}%`).join(' &nbsp;|&nbsp; ')}</td>
        </tr>`).join('')}</tbody>
      </table>
    </div>`;
}

initApp();
</script>
</body>
</html>
"""


def make_handler(state: DemoState) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=json_serializer).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return b""
            chunks = []
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/overview":
                self._send_json({
                    "load_sec": state.load_sec,
                    "models": [{"key": k, "label": lbl} for k, lbl in MODEL_SPECS],
                    "summary": state.summary_rows,
                    "per_class": state.per_class_rows,
                    "evidence": state.scientific_evidence,
                    "sample_csvs": state.sample_csvs,
                })
                return

            if path == "/api/model_detail":
                key = qs.get("key", ["xgboost"])[0]
                detail = state.model_details.get(key)
                if detail is None:
                    self._send_json({"error": f"Unknown model key: {key}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(detail)
                return

            if path == "/api/download_sample_csv":
                req_file = qs.get("file", [""])[0]
                if req_file:
                    try:
                        fpath = state.resolve_demo_csv(req_file)
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                        return
                    raw = fpath.read_bytes()
                    fname = fpath.name
                else:
                    kind = qs.get("kind", ["with_label"])[0]
                    df_out = state.sample_df if kind == "with_label" else state.sample_df[state.feature_cols]
                    fname = f"nf_unsw_nb15_v3_sample_{'labeled' if kind == 'with_label' else 'unlabeled'}_1500.csv"
                    raw = df_out.to_csv(index=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/sim_progress":
                sim_id = qs.get("sim_id", [""])[0]
                upto = int(qs.get("upto", ["0"])[0])
                focus_model = qs.get("focus_model", ["xgboost"])[0]
                row_filter = qs.get("filter", ["all"])[0]
                page = int(qs.get("page", ["1"])[0])
                page_size = int(qs.get("page_size", ["50"])[0])
                try:
                    self._send_json(state.get_sim_progress(sim_id, upto, focus_model, row_filter, page, page_size))
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return

            if path == "/api/sim_row":
                sim_id = qs.get("sim_id", [""])[0]
                idx = int(qs.get("idx", ["1"])[0])
                reveal = qs.get("reveal", ["0"])[0] == "1"
                try:
                    self._send_json(state.inspect_sim_row(sim_id, idx, reveal=reveal))
                except (KeyError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path.startswith("/assets/"):
                key = path.split("/assets/", 1)[1]
                img_path = ALLOWED_RESULT_IMAGES.get(key)
                if img_path is not None and img_path.exists():
                    raw = img_path.read_bytes()
                    ctype = mimetypes.guess_type(str(img_path))[0] or "image/png"
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/api/simulate_csv":
                filename = unquote(qs.get("filename", ["uploaded.csv"])[0])
                try:
                    raw = self._read_body()
                    df, schema_info = state.parse_and_clean_csv(raw)
                    res = state.run_batch_simulation(df, filename, schema_info)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": f"Không thể xử lý CSV: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/simulate_sample":
                req_file = qs.get("file", [""])[0]
                if req_file:
                    try:
                        fpath = state.resolve_demo_csv(req_file)
                        df, schema_info = state.parse_and_clean_csv(fpath.read_bytes())
                        res = state.run_batch_simulation(df, fpath.name, schema_info)
                        self._send_json(res)
                    except FileNotFoundError as exc:
                        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    except Exception as exc:
                        self._send_json({"error": f"Không thể xử lý CSV mẫu: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                schema_info = {
                    "raw_leakage_dropped": [],
                    "repaired_dur0_rows": 0,
                    "delimiter": ",",
                    "n_rows": len(state.sample_df),
                }
                res = state.run_batch_simulation(state.sample_df, "heldout_test_sample_1500.csv", schema_info)
                self._send_json(res)
                return

            self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return DemoHandler


def serve_demo(host: str = "127.0.0.1", port: int = 8501) -> None:
    print("[WEB DEMO] Đang nạp 6 mô hình & dữ liệu kết quả...", flush=True)
    state = DemoState()
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(
        f"[WEB DEMO] Sẵn sàng trong {state.load_sec:.2f}s!\n"
        f"[WEB DEMO] Mở trình duyệt tại: http://{host}:{port}\n"
        f"[WEB DEMO] Nhấn Ctrl+C để dừng.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WEB DEMO] Đã dừng server.", flush=True)
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NF-UNSW-NB15-v3 IDS Benchmark & CSV Simulator Web App")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8501)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    serve_demo(host=args.host, port=args.port)
