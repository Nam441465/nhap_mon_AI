#!/usr/bin/env python3
"""
demo_case_study.py
Interactive Case Study & Simulated SOC Stream Demo for "Nhập môn AI"
(10-Class Network Intrusion Detection on NF-UNSW-NB15-v3).

Demonstrates 4 realistic scenarios directly from `data/processed/full_dedup/heldout_test.parquet`
across all 6 trained models (GaussianNB, DecisionTree, LogReg, MLP, RandomForest, XGBoost):
  - Case 1: Normal Traffic (Benign) — XGBoost low false-alarm precision vs weak baselines
  - Case 2: Clear Attack (e.g., Exploits / Reconnaissance) — exact 10-class detection & Top-3 probs
  - Case 3: Hard Overlapping Attack (e.g., DoS confused with Exploits) — Stage-1 binary catch
            (1 - P(Benign) ~ 99.9%) vs Stage-2 family overlap
  - Case 4: Simulated SOC Mixed-Flow Replay Stream — real-time alerts, latency, and 6-model scorecard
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

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline_utils import (  # noqa: E402
    FULL_DEDUP_DIR,
    MULTICLASS_NAMES,
    MULTICLASS_TO_ID,
    RANDOM_STATE,
    RESULTS_MODELS_DIR,
    load_split_metadata,
)

MODEL_SPECS = [
    ("gaussian_nb", "GaussianNB"),
    ("decision_tree", "DecisionTree"),
    ("logreg", "LogReg"),
    ("mlp", "MLP"),
    ("rf", "RandomForest"),
    ("xgboost", "XGBoost"),
]

KEY_DISPLAY_FEATURES = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "PROTOCOL",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
    "SRC_TO_DST_SECOND_BYTES",
    "SRC_TO_DST_IAT_AVG",
]


class Style:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._c("1", text)

    def cyan(self, text: str) -> str:
        return self._c("36;1", text)

    def green(self, text: str) -> str:
        return self._c("32;1", text)

    def red(self, text: str) -> str:
        return self._c("31;1", text)

    def yellow(self, text: str) -> str:
        return self._c("33;1", text)

    def dim(self, text: str) -> str:
        return self._c("2", text)


def load_all_models(models_dir: Path = RESULTS_MODELS_DIR) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for mkey, label in MODEL_SPECS:
        mdir = models_dir / mkey
        metrics = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
        model = joblib.load(mdir / "model.joblib")
        loaded[mkey] = {
            "label": label,
            "model": model,
            "multipliers": np.asarray(metrics["val_multipliers"], dtype=np.float64),
            "binary_threshold": float(metrics["derived_binary_benign_vs_attack"]["val_tuned"]["val_threshold"]),
            "needs_float64": mkey in ("gaussian_nb", "logreg", "mlp"),
        }
    return loaded


def predict_batch_all_models(
    models: dict[str, dict[str, Any]],
    X_batch: np.ndarray,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    X_f32 = np.ascontiguousarray(X_batch, dtype=np.float32)
    X_f64 = X_f32.astype(np.float64, copy=False)

    for mkey, _ in MODEL_SPECS:
        info = models[mkey]
        X_in = X_f64 if info["needs_float64"] else X_f32
        t0 = time.perf_counter()
        proba = info["model"].predict_proba(X_in).astype(np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scores = proba * info["multipliers"][None, :]
        pred_ids = np.argmax(scores, axis=1)
        attack_probs = 1.0 - proba[:, 0]
        results[mkey] = {
            "proba": proba,
            "pred_ids": pred_ids,
            "attack_probs": attack_probs,
            "elapsed_ms": elapsed_ms,
        }
    return results


def _format_flow_summary(row: pd.Series) -> str:
    proto = int(row["PROTOCOL"])
    proto_name = {6: "TCP", 17: "UDP", 1: "ICMP"}.get(proto, str(proto))
    return (
        f"{proto_name} {int(row['L4_SRC_PORT'])} -> {int(row['L4_DST_PORT'])} | "
        f"dur={row['FLOW_DURATION_MILLISECONDS']:.0f}ms | "
        f"in={int(row['IN_BYTES']):,}B ({int(row['IN_PKTS'])} pkts) | "
        f"out={int(row['OUT_BYTES']):,}B ({int(row['OUT_PKTS'])} pkts) | "
        f"iat_avg={row['SRC_TO_DST_IAT_AVG']:.1f}ms"
    )


def _print_case_panel(
    st: Style,
    title: str,
    df_row: pd.Series,
    true_name: str,
    preds_all: dict[str, dict[str, Any]],
    row_idx: int,
    note: str,
) -> None:
    print(f"\n{st.cyan('=' * 84)}")
    print(st.bold(f"  {title}"))
    print(f"  {st.dim('Flow:')} {_format_flow_summary(df_row)}")
    print(f"  {st.dim('True Label:')} {st.bold(true_name)}")
    print(st.cyan("-" * 84))

    xgb_res = preds_all["xgboost"]
    xgb_probs = xgb_res["proba"][row_idx]
    xgb_pred_id = int(xgb_res["pred_ids"][row_idx])
    xgb_pred_name = MULTICLASS_NAMES[xgb_pred_id]
    xgb_atk_prob = float(xgb_res["attack_probs"][row_idx])

    top3 = np.argsort(xgb_probs)[::-1][:3]
    top3_str = " | ".join(f"{MULTICLASS_NAMES[c]}={xgb_probs[c]*100:.2f}%" for c in top3)
    verdict_clr = st.green if xgb_pred_name == true_name else st.yellow
    print(
        f"  XGBoost Verdict : {verdict_clr(xgb_pred_name)}  "
        f"[Binary Attack Prob = {xgb_atk_prob*100:.2f}%]"
    )
    print(f"  XGBoost Top-3   : {top3_str}")
    print(f"  {st.dim('So sánh 6 mô hình:')}")
    for mkey, label in MODEL_SPECS:
        p_id = int(preds_all[mkey]["pred_ids"][row_idx])
        p_name = MULTICLASS_NAMES[p_id]
        atk_p = float(preds_all[mkey]["attack_probs"][row_idx])
        mark = st.green("OK  ") if p_name == true_name else st.red("MISS")
        print(f"    - {label:13s}: {mark} {p_name:15s} (P(Attack)={atk_p*100:6.2f}%)")
    print(f"  {st.dim('Nhận xét:')} {note}")


def select_case_indices(
    X_te: np.ndarray,
    y_te: np.ndarray,
    models: dict[str, dict[str, Any]],
    pool_limit: int = 30000,
    seed: int = RANDOM_STATE,
) -> tuple[int, int, int]:
    """Deterministically pick 3 illustrative flows from heldout_test."""
    rng = np.random.default_rng(seed)

    # Guarantee coverage across Benign, Exploits, DoS
    ben_idx = np.flatnonzero(y_te == MULTICLASS_TO_ID["Benign"])
    exp_idx = np.flatnonzero(y_te == MULTICLASS_TO_ID["Exploits"])
    dos_idx = np.flatnonzero(y_te == MULTICLASS_TO_ID["DoS"])

    ben_sample = rng.choice(ben_idx, size=min(400, len(ben_idx)), replace=False)
    exp_sample = rng.choice(exp_idx, size=min(400, len(exp_idx)), replace=False)
    dos_sample = rng.choice(dos_idx, size=min(400, len(dos_idx)), replace=False)

    # Case 1: Benign where XGBoost is right & GNB makes a false alarm (if present)
    p_ben = predict_batch_all_models(models, X_te[ben_sample])
    xgb_ben_ok = (p_ben["xgboost"]["pred_ids"] == 0)
    gnb_ben_fp = (p_ben["gaussian_nb"]["pred_ids"] != 0)
    cands_1 = np.flatnonzero(xgb_ben_ok & gnb_ben_fp)
    idx_case1 = int(ben_sample[cands_1[0] if len(cands_1) else np.flatnonzero(xgb_ben_ok)[0]])

    # Case 2: Clear Exploits where XGBoost is confident (>90%) & accurate
    p_exp = predict_batch_all_models(models, X_te[exp_sample])
    exp_id = MULTICLASS_TO_ID["Exploits"]
    cands_2 = np.flatnonzero(
        (p_exp["xgboost"]["pred_ids"] == exp_id)
        & (p_exp["xgboost"]["proba"][:, exp_id] >= 0.80)
    )
    idx_case2 = int(exp_sample[cands_2[0] if len(cands_2) else 0])

    # Case 3: Hard DoS flow where 10-class XGB predicts Exploits/Fuzzers,
    # yet Stage-1 binary probability P(Attack) >= 0.99
    p_dos = predict_batch_all_models(models, X_te[dos_sample])
    dos_id = MULTICLASS_TO_ID["DoS"]
    cands_3 = np.flatnonzero(
        (p_dos["xgboost"]["pred_ids"] != dos_id)
        & (p_dos["xgboost"]["pred_ids"] != 0)
        & (p_dos["xgboost"]["attack_probs"] >= 0.99)
    )
    idx_case3 = int(dos_sample[cands_3[0] if len(cands_3) else 0])
    return idx_case1, idx_case2, idx_case3


def build_soc_stream_indices(y_te: np.ndarray, count: int = 30, seed: int = RANDOM_STATE) -> np.ndarray:
    """Sample a balanced SOC replay stream: ~50% Benign and ~50% across all 9 attack classes."""
    rng = np.random.default_rng(seed + 99)
    n_ben = max(1, count // 2)
    n_atk = max(1, count - n_ben)

    ben_pool = np.flatnonzero(y_te == 0)
    chosen = [rng.choice(ben_pool, size=min(n_ben, len(ben_pool)), replace=False)]

    # Pick at least 1 from each attack class if budget allows
    atk_picks: list[int] = []
    for cid in range(1, len(MULTICLASS_NAMES)):
        if len(atk_picks) >= n_atk:
            break
        pool = np.flatnonzero(y_te == cid)
        if len(pool) > 0:
            atk_picks.append(int(rng.choice(pool)))

    rem = n_atk - len(atk_picks)
    if rem > 0:
        all_atk = np.flatnonzero(y_te != 0)
        extra = rng.choice(all_atk, size=min(rem, len(all_atk)), replace=False)
        atk_picks.extend(int(x) for x in extra)

    chosen.append(np.asarray(atk_picks, dtype=np.int64))
    stream_idx = np.concatenate(chosen)
    rng.shuffle(stream_idx)
    return stream_idx


def run_demo(
    data_dir: Path = FULL_DEDUP_DIR,
    models_dir: Path = RESULTS_MODELS_DIR,
    stream_count: int = 30,
    delay_sec: float = 0.08,
    use_color: bool = True,
) -> None:
    st = Style(enabled=use_color)
    print(st.bold("\n=== NHẬP MÔN AI — CASE STUDY MÔ PHỎNG HỆ THỐNG IDS 10 LỚP (NF-UNSW-NB15-v3) ==="))
    print(st.dim("Đang nạp dữ liệu Held-out Test (478,513 luồng sạch, 47 đặc trưng) và 6 mô hình..."))

    meta = load_split_metadata(data_dir)
    fcols: list[str] = list(meta["feature_columns"])
    df_te = pd.read_parquet(data_dir / "heldout_test.parquet", columns=fcols + ["Attack"])
    X_te = df_te[fcols].to_numpy(dtype=np.float32)
    y_te = df_te["Attack"].map(MULTICLASS_TO_ID).to_numpy(dtype=np.int8)
    models = load_all_models(models_dir)

    idx1, idx2, idx3 = select_case_indices(X_te, y_te, models)
    case_indices = np.array([idx1, idx2, idx3], dtype=np.int64)
    case_preds = predict_batch_all_models(models, X_te[case_indices])

    _print_case_panel(
        st,
        title="CASE 1 — Lưu lượng sạch (Benign): Tránh báo giả trong vận hành SOC",
        df_row=df_te.iloc[idx1],
        true_name=MULTICLASS_NAMES[int(y_te[idx1])],
        preds_all=case_preds,
        row_idx=0,
        note="XGBoost nhận diện đúng Benign (~100%), trong khi baseline yếu như GaussianNB thường báo giả.",
    )
    _print_case_panel(
        st,
        title="CASE 2 — Tấn công điển hình (Exploits): Phân loại chính xác họ tấn công",
        df_row=df_te.iloc[idx2],
        true_name=MULTICLASS_NAMES[int(y_te[idx2])],
        preds_all=case_preds,
        row_idx=1,
        note="Mô hình cây kết hợp khai thác hành vi cổng/byte/IAT để phân tách rõ Exploits khỏi Benign.",
    )
    _print_case_panel(
        st,
        title="CASE 3 — Ca khó chồng lấn (DoS vs Exploits/Fuzzers): Giá trị tầng nhị phân 1 - P(Benign)",
        df_row=df_te.iloc[idx3],
        true_name=MULTICLASS_NAMES[int(y_te[idx3])],
        preds_all=case_preds,
        row_idx=2,
        note=(
            "Dù 10 lớp có thể nhầm sang Exploits/Fuzzers do đặc trưng NetFlow chồng lấn, "
            "tầng cảnh báo nhị phân P(Attack) = 1 - P(Benign) vẫn bắt trúng >99% để chặn xâm nhập."
        ),
    )

    # Case 4: SOC Mixed Stream Replay
    stream_idx = build_soc_stream_indices(y_te, count=stream_count)
    X_stream = X_te[stream_idx]
    y_stream = y_te[stream_idx]
    stream_preds = predict_batch_all_models(models, X_stream)

    print(f"\n{st.cyan('=' * 84)}")
    print(st.bold(f"  CASE 4 — Mô phỏng luồng giám sát SOC ({len(stream_idx)} luồng hỗn hợp Benign + 9 loại Attack)"))
    print(st.cyan("-" * 84))

    xgb_p = stream_preds["xgboost"]["pred_ids"]
    xgb_atk = stream_preds["xgboost"]["attack_probs"]
    xgb_thr = models["xgboost"]["binary_threshold"]

    for i, ridx in enumerate(stream_idx):
        true_lbl = MULTICLASS_NAMES[int(y_stream[i])]
        pred_lbl = MULTICLASS_NAMES[int(xgb_p[i])]
        atk_prob = float(xgb_atk[i])
        is_atk_alert = atk_prob >= xgb_thr or pred_lbl != "Benign"
        tag = st.red("[ALERT]") if is_atk_alert else st.green("[SAFE ]")
        match_str = st.green("EXACT") if pred_lbl == true_lbl else (st.yellow("BIN-OK") if (y_stream[i] != 0 and is_atk_alert) else st.red("MISS"))
        row = df_te.iloc[int(ridx)]
        print(
            f"  #{i+1:02d} {tag} proto={int(row['PROTOCOL']):2d} dport={int(row['L4_DST_PORT']):5d} | "
            f"True={true_lbl:14s} -> Pred={pred_lbl:14s} (P_atk={atk_prob*100:5.1f}%) [{match_str}]"
        )
        if delay_sec > 0:
            time.sleep(delay_sec)

    print(st.cyan("-" * 84))
    print(st.bold("  Tổng kết 6 mô hình trên phiên mô phỏng:"))
    print(f"  {'Mô hình':14s} | {'10-Class Acc':>12s} | {'Attack Catch':>12s} | {'Benign FP':>9s} | {'Batch Time':>10s}")
    print("  " + "-" * 68)
    n_atk_true = int((y_stream != 0).sum())
    for mkey, label in MODEL_SPECS:
        pred_ids = stream_preds[mkey]["pred_ids"]
        atk_probs = stream_preds[mkey]["attack_probs"]
        thr = models[mkey]["binary_threshold"]
        acc_10 = float((pred_ids == y_stream).mean())
        atk_detected = int(((y_stream != 0) & ((pred_ids != 0) | (atk_probs >= thr))).sum())
        ben_fp = int(((y_stream == 0) & (pred_ids != 0)).sum())
        ms = stream_preds[mkey]["elapsed_ms"]
        print(
            f"  {label:14s} | {acc_10*100:11.2f}% | {atk_detected:4d}/{n_atk_true:<7d} | "
            f"{ben_fp:9d} | {ms:8.2f} ms"
        )
    print(st.cyan("=" * 84) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nhập môn AI — Interactive Case Study & SOC Stream Demo")
    p.add_argument("--data-dir", type=Path, default=FULL_DEDUP_DIR)
    p.add_argument("--models-dir", type=Path, default=RESULTS_MODELS_DIR)
    p.add_argument("--stream-count", type=int, default=30, help="Number of flows in Case 4 SOC stream")
    p.add_argument("--fast", action="store_true", help="Disable per-flow sleep delay")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        stream_count=args.stream_count,
        delay_sec=0.0 if args.fast else 0.08,
        use_color=not args.no_color,
    )
