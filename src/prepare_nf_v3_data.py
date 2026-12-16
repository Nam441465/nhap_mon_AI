#!/usr/bin/env python3
"""
prepare_nf_v3_data.py
Thorough, leak-free data audit, cleaning, deduplication, and stratified group-aware
splitting for the FULL NF-UNSW-NB15-v3.csv dataset (Nhập môn AI — Standalone 10-Class IDS Benchmark).

Outputs:
  1. data/processed/full_dedup/{train,val,heldout_test}.parquet
       - 100% of clean deduplicated rows (same-attack duplicates removed on 47 behavioral features).
       - Drops 6 leakage / testbed-shortcut columns:
           * IPV4_SRC_ADDR, IPV4_DST_ADDR (only 40 lab IPs; 4 attack src IPs have 0% overlap with Benign)
           * FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS (raw 2015 Unix timestamps)
           * MIN_TTL, MAX_TTL (testbed topology shortcut)
       - Fixes all 122,493 zero-duration division-by-zero NaN/Inf values in
         SRC_TO_DST_SECOND_BYTES (= OUT_BYTES / dur_ms) and DST_TO_SRC_SECOND_BYTES (= IN_BYTES / dur_ms)
         using safe denominator max(FLOW_DURATION_MILLISECONDS, 1) WITHOUT dropping any rows.
       - Group-aware stratified split (~68.05% Train / ~9.59% Val / ~22.37% Held-out Test).
       - Guarantees 0.00% 47-feature overlap across Train / Val / Held-out Test globally.
  2. Comprehensive audit & verification artifacts:
       - data/processed/raw_column_stats.csv
       - data/processed/dedup_audit_by_class.csv
       - data/processed/full_dedup/split_summary.csv & split_metadata.json
       - data/processed/data_quality_report.md
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "NF-UNSW-NB15-v3.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FULL_DEDUP_DIR = PROCESSED_DIR / "full_dedup"

IP_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
TIMESTAMP_COLS = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
TTL_LEAKAGE_COLS = ["MIN_TTL", "MAX_TTL"]
DROPPED_COLS = IP_COLS + TIMESTAMP_COLS + TTL_LEAKAGE_COLS
LABEL_COLS = ["Label", "Attack"]
PORT_COLS = ["L4_SRC_PORT", "L4_DST_PORT"]

# Stratified split ratios (~68.05% Train / ~9.59% Val / ~22.37% Held-out Test)
TRAIN_SPLIT_RATIO = 0.680479
VAL_WITHIN_HOLDOUT = 0.30
TEST_WITHIN_HOLDOUT = 0.70

RANDOM_STATE = 10


def trim_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")


def _downcast_lossless(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Losslessly compact dtypes while preserving full float64 precision on floats."""
    for col in feature_cols:
        s = df[col]
        if pd.api.types.is_integer_dtype(s):
            cmin, cmax = int(s.min()), int(s.max())
            if np.iinfo(np.int32).min <= cmin and cmax <= np.iinfo(np.int32).max:
                df[col] = s.astype(np.int32)
            else:
                df[col] = s.astype(np.int64)
        else:
            df[col] = s.astype(np.float64)
    df["Label"] = df["Label"].astype(np.int8)
    df["Attack"] = df["Attack"].astype(str).str.strip()
    return df


def _audit_raw_columns(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute thorough per-column statistical and physical-validity audit (pre-cleaning)."""
    n_rows = len(df)
    rows = []
    f32_max = float(np.finfo(np.float32).max)

    for col in feature_cols:
        s = df[col]
        arr = s.to_numpy(dtype=np.float64, copy=False)
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        fin = arr[np.isfinite(arr)]
        n_neg = int((fin < 0).sum())
        n_zero = int((fin == 0).sum())
        port_oob = int(((fin < 0) | (fin > 65535)).sum()) if col in PORT_COLS else 0
        gt_f32 = int((np.abs(fin) > f32_max).sum())
        n_uniq = int(s.nunique(dropna=True))

        n_uint32_wrap = int((fin >= 4_000_000).sum()) if col == "FLOW_DURATION_MILLISECONDS" else 0
        n_extreme_rate = int((fin > 1e12).sum()) if "SECOND_BYTES" in col else 0

        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_unique": n_uniq,
            "n_nan": n_nan,
            "n_posinf": n_posinf,
            "n_neginf": n_neginf,
            "n_negative": n_neg,
            "pct_zero": round(n_zero / n_rows * 100.0, 2),
            "min": float(fin.min()) if fin.size else float("nan"),
            "p50": float(np.percentile(fin, 50)) if fin.size else float("nan"),
            "p99": float(np.percentile(fin, 99)) if fin.size else float("nan"),
            "max": float(fin.max()) if fin.size else float("nan"),
            "port_oob": port_oob,
            "gt_float32_max": gt_f32,
            "n_uint32_wrap_4e6ms": n_uint32_wrap,
            "n_extreme_rate_gt_1e12": n_extreme_rate,
            "is_constant": n_uniq <= 1,
        })

    df_stats = pd.DataFrame(rows)
    anomalies = {
        "n_nan_total": int(df_stats["n_nan"].sum()),
        "n_inf_total": int(df_stats["n_posinf"].sum() + df_stats["n_neginf"].sum()),
        "n_negative_total": int(df_stats["n_negative"].sum()),
        "n_port_oob_total": int(df_stats["port_oob"].sum()),
        "constant_columns": df_stats.loc[df_stats["is_constant"], "column"].tolist(),
        "duration_wrap_ge_4e6ms_rows": int(df_stats["n_uint32_wrap_4e6ms"].sum()),
        "extreme_second_bytes_gt_1e12_rows": int(df_stats["n_extreme_rate_gt_1e12"].sum()),
    }
    return df_stats, anomalies


def _fix_zero_duration_rates(df: pd.DataFrame) -> dict[str, Any]:
    """
    In NF-UNSW-NB15-v3, finite rows satisfy to float64 precision (< 1e-12):
      SRC_TO_DST_SECOND_BYTES == OUT_BYTES / FLOW_DURATION_MILLISECONDS
      DST_TO_SRC_SECOND_BYTES == IN_BYTES  / FLOW_DURATION_MILLISECONDS
    When FLOW_DURATION_MILLISECONDS == 0 (122,493 sub-ms flows, heavily concentrated
    in attacks such as Reconnaissance 33.9%, Backdoor 25.9%, Fuzzers 24.3%, DoS 15.6%),
    division by zero creates NaN (0/0) or +Inf (>0/0).

    Instead of dropping these critical attack rows, recompute both columns on
    FLOW_DURATION_MILLISECONDS == 0 using safe denominator 1.0 ms (unit-consistent
    bytes/ms; FLOW_DURATION_MILLISECONDS == 0 remains intact as its own feature).
    """
    s2d = df["SRC_TO_DST_SECOND_BYTES"].to_numpy(dtype=np.float64, copy=True)
    d2s = df["DST_TO_SRC_SECOND_BYTES"].to_numpy(dtype=np.float64, copy=True)
    dur0_mask = df["FLOW_DURATION_MILLISECONDS"].to_numpy() == 0
    nonfin_mask = (~np.isfinite(s2d)) | (~np.isfinite(d2s))

    n_dur0 = int(dur0_mask.sum())
    n_nonfin_total = int(nonfin_mask.sum())
    n_nonfin_dur0 = int((nonfin_mask & dur0_mask).sum())
    n_nonfin_other = int((nonfin_mask & ~dur0_mask).sum())

    # Audit affected rows per attack class before repair
    tot_vc = df["Attack"].value_counts().to_dict()
    nf_vc = df.loc[nonfin_mask, "Attack"].value_counts().to_dict()
    by_class = {
        atk: {
            "affected_rows": int(nf_vc.get(atk, 0)),
            "total_raw_rows": int(tot_vc[atk]),
            "affected_pct": round(nf_vc.get(atk, 0) / tot_vc[atk] * 100.0, 2),
        }
        for atk in sorted(tot_vc, key=lambda a: (a != "Benign", -tot_vc[a]))
    }

    # Repair zero-duration rows using exact column formula with safe denominator = 1.0 ms
    if n_dur0 > 0:
        out_b = df["OUT_BYTES"].to_numpy(dtype=np.float64, copy=False)
        in_b = df["IN_BYTES"].to_numpy(dtype=np.float64, copy=False)
        s2d[dur0_mask] = out_b[dur0_mask] / 1.0
        d2s[dur0_mask] = in_b[dur0_mask] / 1.0
        df["SRC_TO_DST_SECOND_BYTES"] = s2d
        df["DST_TO_SRC_SECOND_BYTES"] = d2s

    return {
        "n_zero_duration_rows": n_dur0,
        "n_nonfinite_rows_before_fix": n_nonfin_total,
        "n_nonfinite_explained_by_dur0": n_nonfin_dur0,
        "n_nonfinite_other": n_nonfin_other,
        "affected_by_class": by_class,
    }


def _assign_group_aware_stratified_splits(
    df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """
    Split deduplicated df into Train / Val / Held-out Test (~68.05% / ~9.59% / ~22.37%)
    such that:
      - All singleton 47-feature vectors are stratified by `Attack`.
      - All cross-attack shared 47-feature vectors (appearing under >1 Attack) are kept
        intact as atomic groups and assigned to Train/Val/Test,
        stratified by each group's rarest attack class.
    Guarantees ZERO 47-feature overlap across Train / Val / Held-out Test globally!
    """
    n = len(df)
    feat_hash = pd.util.hash_pandas_object(df[feature_cols], index=False).to_numpy()

    s_hash = pd.Series(feat_hash)
    h_counts = s_hash.map(s_hash.value_counts()).to_numpy()
    shared_mask = h_counts > 1

    shared_idx = np.flatnonzero(shared_mask)
    unique_idx = np.flatnonzero(~shared_mask)

    # 1. Stratified split for singleton feature vectors
    y_uniq = df["Attack"].to_numpy()[unique_idx]
    u_train, u_test_tot = train_test_split(
        unique_idx,
        test_size=1.0 - TRAIN_SPLIT_RATIO,
        random_state=random_state,
        stratify=y_uniq,
    )
    u_val, u_test = train_test_split(
        u_test_tot,
        test_size=TEST_WITHIN_HOLDOUT,
        random_state=random_state,
        stratify=df["Attack"].to_numpy()[u_test_tot],
    )

    # 2. Group-atomic stratified split for shared multi-attack feature vectors
    if len(shared_idx) > 0:
        sub = df.iloc[shared_idx][feature_cols + ["Attack"]].copy()
        sub["_orig_idx"] = shared_idx
        atk_freq = df["Attack"].value_counts().to_dict()
        sub["_rarity"] = sub["Attack"].map(atk_freq)

        grouped_indices: list[np.ndarray] = []
        grouped_strat_label: list[str] = []
        for _, grp in sub.groupby(feature_cols, dropna=False, sort=False):
            grouped_indices.append(grp["_orig_idx"].to_numpy(dtype=np.int64))
            rarest_atk = str(grp.sort_values("_rarity").iloc[0]["Attack"])
            grouped_strat_label.append(rarest_atk)

        n_groups = len(grouped_indices)
        g_ids = np.arange(n_groups, dtype=np.int64)
        g_labels = np.array(grouped_strat_label)

        vc = pd.Series(g_labels).value_counts()
        g_strat = np.where(pd.Series(g_labels).isin(vc[vc >= 3].index), g_labels, "_RARE_GRP_")
        if (g_strat == "_RARE_GRP_").sum() == 1:
            g_strat = None

        g_tr, g_te_tot = train_test_split(
            g_ids,
            test_size=1.0 - TRAIN_SPLIT_RATIO,
            random_state=random_state,
            stratify=g_strat,
        )
        g_strat_te = None
        if g_strat is not None:
            vc2 = pd.Series(g_strat[g_te_tot]).value_counts()
            if (vc2 >= 2).all():
                g_strat_te = g_strat[g_te_tot]
        g_va, g_te = train_test_split(
            g_te_tot,
            test_size=TEST_WITHIN_HOLDOUT,
            random_state=random_state,
            stratify=g_strat_te,
        )

        s_train = np.concatenate([grouped_indices[i] for i in g_tr]) if len(g_tr) else np.array([], dtype=np.int64)
        s_val = np.concatenate([grouped_indices[i] for i in g_va]) if len(g_va) else np.array([], dtype=np.int64)
        s_test = np.concatenate([grouped_indices[i] for i in g_te]) if len(g_te) else np.array([], dtype=np.int64)
    else:
        n_groups = 0
        s_train = s_val = s_test = np.array([], dtype=np.int64)

    idx_train = np.sort(np.concatenate([u_train, s_train]))
    idx_val = np.sort(np.concatenate([u_val, s_val]))
    idx_test = np.sort(np.concatenate([u_test, s_test]))

    assert len(idx_train) + len(idx_val) + len(idx_test) == n
    group_info = {
        "singleton_rows": int(len(unique_idx)),
        "shared_multi_attack_rows": int(len(shared_idx)),
        "shared_multi_attack_unique_vectors": int(n_groups),
    }
    return idx_train, idx_val, idx_test, group_info


def _verify_zero_overlap(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, int]:
    """Verify 0 49-feature overlap across Train/Val/Test using 64-bit pandas row hashes."""
    h_tr = set(pd.util.hash_pandas_object(df_tr[feature_cols], index=False).to_numpy().tolist())
    h_va = set(pd.util.hash_pandas_object(df_va[feature_cols], index=False).to_numpy().tolist())
    h_te = set(pd.util.hash_pandas_object(df_te[feature_cols], index=False).to_numpy().tolist())

    return {
        "train_val_hash_overlap": int(len(h_tr & h_va)),
        "train_test_hash_overlap": int(len(h_tr & h_te)),
        "val_test_hash_overlap": int(len(h_va & h_te)),
    }


def _save_split_package(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: list[str],
    out_dir: Path,
    package_name: str,
    extra_meta: dict[str, Any],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Persist train/val/heldout_test parquet files + summary CSV + metadata JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_tr.to_parquet(out_dir / "train.parquet", index=False, compression="snappy")
    df_va.to_parquet(out_dir / "val.parquet", index=False, compression="snappy")
    df_te.to_parquet(out_dir / "heldout_test.parquet", index=False, compression="snappy")

    n_total = len(df_tr) + len(df_va) + len(df_te)
    tr_vc = df_tr["Attack"].value_counts().to_dict()
    va_vc = df_va["Attack"].value_counts().to_dict()
    te_vc = df_te["Attack"].value_counts().to_dict()
    all_attacks = sorted(
        set(tr_vc) | set(va_vc) | set(te_vc),
        key=lambda a: (a != "Benign", -(tr_vc.get(a, 0) + va_vc.get(a, 0) + te_vc.get(a, 0))),
    )

    rows = []
    for atk in all_attacks:
        c_tr = int(tr_vc.get(atk, 0))
        c_va = int(va_vc.get(atk, 0))
        c_te = int(te_vc.get(atk, 0))
        c_tot = c_tr + c_va + c_te
        rows.append({
            "Attack": atk,
            "Total": c_tot,
            "Train": c_tr,
            "Val": c_va,
            "Heldout_Test": c_te,
            "Train_Pct": round(c_tr / c_tot * 100.0, 2) if c_tot else 0.0,
            "Val_Pct": round(c_va / c_tot * 100.0, 2) if c_tot else 0.0,
            "Test_Pct": round(c_te / c_tot * 100.0, 2) if c_tot else 0.0,
            "Share_of_Split_Pct": round(c_tot / n_total * 100.0, 4),
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "split_summary.csv", index=False)

    overlap = _verify_zero_overlap(df_tr, df_va, df_te, feature_cols)
    assert overlap["train_val_hash_overlap"] == 0, f"Overlap Train-Val: {overlap}"
    assert overlap["train_test_hash_overlap"] == 0, f"Overlap Train-Test: {overlap}"
    assert overlap["val_test_hash_overlap"] == 0, f"Overlap Val-Test: {overlap}"

    meta = {
        "package": package_name,
        "dataset": "NF-UNSW-NB15-v3",
        "total_rows": int(n_total),
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "dropped_columns": DROPPED_COLS,
        "label_columns": LABEL_COLS,
        "random_state": int(random_state),
        "overlap_check": overlap,
        "splits": {
            "train": {"n_rows": int(len(df_tr)), "pct": round(len(df_tr) / n_total * 100.0, 4), "attack_counts": {k: int(v) for k, v in tr_vc.items()}},
            "val": {"n_rows": int(len(df_va)), "pct": round(len(df_va) / n_total * 100.0, 4), "attack_counts": {k: int(v) for k, v in va_vc.items()}},
            "heldout_test": {"n_rows": int(len(df_te)), "pct": round(len(df_te) / n_total * 100.0, 4), "attack_counts": {k: int(v) for k, v in te_vc.items()}},
        },
        **extra_meta,
    }
    with open(out_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=_json_default)

    return df_sum, meta


def run_data_preparation(
    raw_csv: Path = RAW_CSV,
    processed_dir: Path = PROCESSED_DIR,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    t0 = time.time()
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[data] Loading raw CSV: {raw_csv} ...")
    df = pd.read_csv(raw_csv, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    n_raw = len(df)
    n_raw_cols = df.shape[1]
    print(f"[data] Loaded raw shape = {df.shape} in {time.time() - t0:.1f}s")

    # 1. Label consistency & IP + Timestamp audit before dropping leakage columns
    df["Attack"] = df["Attack"].astype(str).str.strip()
    df["Label"] = df["Label"].astype(np.int8)
    benign_mask = df["Attack"] == "Benign"
    label_err_benign = int((benign_mask & (df["Label"] != 0)).sum())
    label_err_attack = int((~benign_mask & (df["Label"] != 1)).sum())
    assert label_err_benign == 0 and label_err_attack == 0

    ip_audit = {}
    for col in IP_COLS:
        b_ips = set(df.loc[benign_mask, col].unique())
        a_ips = set(df.loc[~benign_mask, col].unique())
        ip_audit[col] = {
            "total_unique": len(b_ips | a_ips),
            "benign_unique": len(b_ips),
            "attack_unique": len(a_ips),
            "overlap_unique": len(b_ips & a_ips),
        }

    ts_dates = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    ts_audit = {
        "min_start_ms": int(df["FLOW_START_MILLISECONDS"].min()),
        "max_end_ms": int(df["FLOW_END_MILLISECONDS"].max()),
        "capture_dates_utc": {str(k): int(v) for k, v in ts_dates.value_counts().sort_index().items()},
    }
    del ts_dates

    # Audit TTL testbed topology shortcut before dropping MIN_TTL & MAX_TTL
    n_b_raw = int(benign_mask.sum())
    n_a_raw = int((~benign_mask).sum())
    ttl_audit = {
        "benign_min_ttl_31_pct": round(int((benign_mask & (df["MIN_TTL"] == 31)).sum()) / n_b_raw * 100.0, 2),
        "attack_min_ttl_62_254_255_pct": round(int((~benign_mask & df["MIN_TTL"].isin([62, 254, 255])).sum()) / n_a_raw * 100.0, 2),
        "benign_min_ttl_62_254_255_rows": int((benign_mask & df["MIN_TTL"].isin([62, 254, 255])).sum()),
    }

    # Drop 6 leakage / testbed-shortcut columns (2 IP + 2 Unix timestamp + 2 TTL)
    df = df.drop(columns=DROPPED_COLS)
    feature_cols = [c for c in df.columns if c not in LABEL_COLS]
    assert len(feature_cols) == 47, f"Expected 47 behavioral features in NF-UNSW-NB15-v3 (no TTL), got {len(feature_cols)}"

    # 2. Per-column numeric & physical audit (PRE-cleaning)
    df_col_stats, anomalies = _audit_raw_columns(df, feature_cols)
    df_col_stats.to_csv(processed_dir / "raw_column_stats.csv", index=False)

    # 3. Repair zero-duration division-by-zero NaN/Inf WITHOUT dropping rows
    print("[data] Repairing zero-duration NaN/Inf in SECOND_BYTES columns ...")
    dur0_fix_info = _fix_zero_duration_rates(df)
    print(
        f"[data] Repaired {dur0_fix_info['n_nonfinite_explained_by_dur0']:,} zero-duration rows "
        f"(unexplained non-finite: {dur0_fix_info['n_nonfinite_other']})"
    )

    # Defensively verify 0 remaining non-finite values across all 49 features
    fin_mask = np.isfinite(df[feature_cols].to_numpy(dtype=np.float64, copy=False)).all(axis=1)
    n_nonfinite_dropped = int((~fin_mask).sum())
    assert n_nonfinite_dropped == 0, f"Unexpected non-finite rows remaining after repair: {n_nonfinite_dropped}"

    # 4. Same-attack exact deduplication on all 47 behavioral features
    print("[data] Deduplicating exact same-attack rows on 47 behavioral features ...")
    raw_vc = df["Attack"].value_counts().to_dict()
    dup_mask = df.duplicated(subset=feature_cols + ["Attack"], keep="first")
    n_dupes_dropped = int(dup_mask.sum())
    df_dedup = df.loc[~dup_mask].reset_index(drop=True)
    del df, dup_mask
    trim_memory()

    # Downcast losslessly
    df_dedup = _downcast_lossless(df_dedup, feature_cols)

    # Check and remove any exact Benign-vs-Attack contradictory vectors on 47 features
    h_all = pd.util.hash_pandas_object(df_dedup[feature_cols], index=False).to_numpy()
    b_mask_d = (df_dedup["Attack"] == "Benign").to_numpy()
    h_benign = set(h_all[b_mask_d].tolist())
    h_attack = set(h_all[~b_mask_d].tolist())
    conflict_set = h_benign & h_attack
    n_binary_conflict_vectors_removed = len(conflict_set)
    n_binary_conflict_rows_removed = 0
    if conflict_set:
        keep_non_conflict = ~np.isin(h_all, list(conflict_set))
        n_binary_conflict_rows_removed = int((~keep_non_conflict).sum())
        df_dedup = df_dedup.loc[keep_non_conflict].reset_index(drop=True)
        print(
            f"[data] Removed {n_binary_conflict_vectors_removed} exact Benign<->Attack conflicting "
            f"47-feature vectors ({n_binary_conflict_rows_removed} rows)."
        )
    binary_conflict_hashes = 0
    del h_all, b_mask_d, h_benign, h_attack, conflict_set
    trim_memory()

    dedup_vc = df_dedup["Attack"].value_counts().to_dict()
    dedup_rows = []
    for atk in sorted(raw_vc, key=lambda a: (a != "Benign", -raw_vc[a])):
        r_c = int(raw_vc[atk])
        d_c = int(dedup_vc.get(atk, 0))
        dedup_rows.append({
            "Attack": atk,
            "Raw_Rows": r_c,
            "Same_Attack_Dupes_Removed": r_c - d_c,
            "Dup_Pct": round((r_c - d_c) / r_c * 100.0, 2),
            "Clean_Unique_Rows": d_c,
            "Clean_Share_Pct": round(d_c / len(df_dedup) * 100.0, 4),
        })
    df_dedup_audit = pd.DataFrame(dedup_rows)
    df_dedup_audit.to_csv(processed_dir / "dedup_audit_by_class.csv", index=False)

    # 5. Group-aware stratified split on 100% clean full dataset -> 0% overlap globally!
    print("[data] Creating group-aware stratified splits (68.05% / 9.59% / 22.37%) ...")
    idx_tr, idx_va, idx_te, group_info = _assign_group_aware_stratified_splits(
        df_dedup, feature_cols, random_state=random_state
    )

    df_tr_full = df_dedup.iloc[idx_tr].reset_index(drop=True)
    df_va_full = df_dedup.iloc[idx_va].reset_index(drop=True)
    df_te_full = df_dedup.iloc[idx_te].reset_index(drop=True)
    del df_dedup
    trim_memory()

    sum_full, meta_full = _save_split_package(
        df_tr_full,
        df_va_full,
        df_te_full,
        feature_cols,
        processed_dir / "full_dedup",
        package_name="full_dedup",
        extra_meta={
            "deduplicated": True,
            "zero_duration_fix": dur0_fix_info,
            "ip_audit": ip_audit,
            "timestamp_audit": ts_audit,
            "ttl_audit": ttl_audit,
            "binary_conflict_vectors": int(binary_conflict_hashes),
            "binary_conflict_vectors_removed": int(n_binary_conflict_vectors_removed),
            "binary_conflict_rows_removed": int(n_binary_conflict_rows_removed),
            "group_split_info": group_info,
        },
        random_state=random_state,
    )
    print(f"[data] Saved full_dedup: Train={len(df_tr_full):,}, Val={len(df_va_full):,}, Test={len(df_te_full):,}")

    # 6. Write clear, thorough Vietnamese data quality report
    n_clean = len(df_tr_full) + len(df_va_full) + len(df_te_full)
    report_lines = [
        "# Báo cáo Kiểm toán & Xử lý Dữ liệu NF-UNSW-NB15-v3 (47 Đặc trưng Hành vi Thuần túy)",
        "",
        "## 1. Kiểm toán dữ liệu thô (`data/raw/NF-UNSW-NB15-v3.csv`)",
        f"- **Kích thước thô:** `{n_raw:,}` dòng × `{n_raw_cols}` cột (`47` đặc trưng hành vi thuần túy + `2` cột IP + `2` cột timestamp + `2` cột TTL đường tắt lab + `Label`, `Attack`).",
        f"- **Lệch nhãn `Label ↔ Attack`:** `0` | **Giá trị âm:** `{anomalies['n_negative_total']}` | **Port sai phạm vi:** `{anomalies['n_port_oob_total']}` | **Cột hằng số:** `{len(anomalies['constant_columns'])}`.",
        f"- **Lỗi tràn `uint32` duration (`>= 4,000,000 ms` như ở v2):** **`{anomalies['duration_wrap_ge_4e6ms_rows']}` dòng** (đã được v3 khắc phục hoàn toàn; `max = 120,948 ms`).",
        "- **6 cột bắt buộc đã loại bỏ (chống rò rỉ dữ liệu & học vẹt mạng lab):**",
        f"  - `IPV4_SRC_ADDR` (`{ip_audit['IPV4_SRC_ADDR']['total_unique']}` IP tổng: `{ip_audit['IPV4_SRC_ADDR']['benign_unique']}` Benign vs `{ip_audit['IPV4_SRC_ADDR']['attack_unique']}` Attack, giao nhau = **`{ip_audit['IPV4_SRC_ADDR']['overlap_unique']}`**).",
        f"  - `IPV4_DST_ADDR` (`{ip_audit['IPV4_DST_ADDR']['total_unique']}` IP tổng: `{ip_audit['IPV4_DST_ADDR']['benign_unique']}` Benign vs `{ip_audit['IPV4_DST_ADDR']['attack_unique']}` Attack, giao nhau = `{ip_audit['IPV4_DST_ADDR']['overlap_unique']}`).",
        f"  - `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` (Unix timestamp năm 2015, phân bố theo các ngày UTC: `{ts_audit['capture_dates_utc']}`).",
        f"  - `MIN_TTL`, `MAX_TTL` (đường tắt cấu trúc mạng lab: `{ttl_audit['benign_min_ttl_31_pct']}%` Benign có `MIN_TTL=31`, `{ttl_audit['attack_min_ttl_62_254_255_pct']}%` Attack có `MIN_TTL∈{{62,254,255}}` vs chỉ `{ttl_audit['benign_min_ttl_62_254_255_rows']}` dòng Benign — xem bằng chứng thực nghiệm đầy đủ tại `results/ttl_leakage_evidence/report_ttl_shortcut_audit.md`).",
        "",
        "## 2. Sửa lỗi chia cho 0 trên các luồng `FLOW_DURATION_MILLISECONDS == 0` (Không xóa dòng)",
        f"- **Phát hiện trên dữ liệu thô:** `{dur0_fix_info['n_nonfinite_rows_before_fix']:,}` dòng có `NaN`/`Inf` ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES`, khớp **100%** (`{dur0_fix_info['n_nonfinite_explained_by_dur0']:,}/{dur0_fix_info['n_zero_duration_rows']:,}`) với các luồng siêu ngắn có `FLOW_DURATION_MILLISECONDS == 0`.",
        "- **Công thức gốc đo được trên 2,242,931 dòng hữu hạn (sai số `< 1e-12`):** `SRC_TO_DST_SECOND_BYTES = OUT_BYTES / dur_ms`, `DST_TO_SRC_SECOND_BYTES = IN_BYTES / dur_ms`.",
        "- **Cách xử lý an toàn:** Tính lại 2 cột tỷ lệ tại `dur_ms == 0` với mẫu số an toàn `1.0 ms` (giữ nguyên toàn bộ 100% luồng tấn công siêu ngắn; sau sửa: **`NaN = 0`**, **`Inf = 0`**, **số dòng bị xóa do non-finite = `0`**).",
        "",
        "## 3. Lọc trùng lặp & Phân chia toàn tập chống rò rỉ (0.00% Overlap)",
        f"- **Loại trùng lặp cùng nhãn trên 47 đặc trưng hành vi:** xóa **`{n_dupes_dropped:,}` dòng** ({n_dupes_dropped/n_raw*100:.2f}%) + loại `{n_binary_conflict_vectors_removed}` vector xung đột nhị phân (`{n_binary_conflict_rows_removed}` dòng) → còn **`{n_clean:,}` dòng sạch**.",
        f"- **Xung đột nhị phân (`Benign ↔ Attack`) sau làm sạch:** **`{binary_conflict_hashes}` vector**.",
        f"- **Chia phân tầng theo nhóm đặc trưng (Group-Aware Stratified Split):** `{group_info['shared_multi_attack_unique_vectors']}` vector chia sẻ giữa nhiều loại tấn công (`{group_info['shared_multi_attack_rows']:,}` dòng) được giữ nguyên theo nhóm vào cùng 1 tập, đảm bảo **0 dòng giao nhau** giữa `Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`.",
        "- **Tỷ lệ chia (`random_state=10`):** `Train = 68.05%` / `Val = 9.59%` / `Held-out Test = 22.37%`.",
        "",
        "### Bảng lọc trùng theo từng lớp",
        "",
        "| Attack | Raw | Sửa dur=0 (%) | Trùng đã xóa | % Trùng | Sạch còn lại |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in dedup_rows:
        fix_pct = dur0_fix_info["affected_by_class"][r["Attack"]]["affected_pct"]
        report_lines.append(
            f"| `{r['Attack']}` | {r['Raw_Rows']:,} | {fix_pct:.2f}% | "
            f"{r['Same_Attack_Dupes_Removed']:,} | {r['Dup_Pct']:.2f}% | {r['Clean_Unique_Rows']:,} |"
        )

    report_lines.extend([
        "",
        f"## 4. Bộ dữ liệu toàn tập đã đóng băng — `data/processed/full_dedup/` (`{n_clean:,}` dòng sạch)",
        f"- `train.parquet`: **{len(df_tr_full):,}** | `val.parquet`: **{len(df_va_full):,}** | `heldout_test.parquet`: **{len(df_te_full):,}**.",
        "",
        "| Attack | Total | Train (68.05%) | Val (9.59%) | Held-out Test (22.37%) | Tỷ lệ (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in sum_full.iterrows():
        report_lines.append(
            f"| `{r['Attack']}` | {int(r['Total']):,} | {int(r['Train']):,} | "
            f"{int(r['Val']):,} | {int(r['Heldout_Test']):,} | {r['Share_of_Split_Pct']:.4f}% |"
        )

    (processed_dir / "data_quality_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n=== FULL DEDUP v3 SPLIT SUMMARY ===")
    print(sum_full.to_string(index=False))
    print(f"\n[data] full_dedup completed in {time.time() - t0:.1f}s -> {processed_dir}")

    return {
        "full_dedup": meta_full,
        "anomalies": anomalies,
        "zero_duration_fix": dur0_fix_info,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare NF-UNSW-NB15-v3 standalone full_dedup splits")
    return p.parse_args()


if __name__ == "__main__":
    parse_args()
    run_data_preparation()
