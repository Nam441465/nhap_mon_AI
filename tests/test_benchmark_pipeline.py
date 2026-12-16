import json
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline_utils import FULL_DEDUP_DIR, MULTICLASS_NAMES, PROJECT_ROOT, RESULTS_COMPARISON_DIR, RESULTS_MODELS_DIR, load_split_metadata
from train_additional_baselines import run_decision_tree, run_gaussian_nb, run_mlp
from sklearn.preprocessing import StandardScaler


def test_standalone_packaging_and_no_external_symlinks():
    raw_csv = PROJECT_ROOT / "data" / "raw" / "NF-UNSW-NB15-v3.csv"
    assert raw_csv.exists(), "Missing standalone raw CSV inside data/raw/"
    assert not raw_csv.is_symlink(), "Raw CSV must be a standalone file, not an external symlink"

    pyproject = PROJECT_ROOT / "pyproject.toml"
    assert pyproject.exists()
    assert 'name = "nhap-mon-ai"' in pyproject.read_text(encoding="utf-8")

    for sub in ("src", "tests", "data", "results"):
        base = PROJECT_ROOT / sub
        symlinks = [p for p in base.rglob("*") if p.is_symlink()]
        assert not symlinks, f"Found unexpected symlinks in {sub}: {symlinks}"


def test_full_dedup_metadata_clean():
    meta = load_split_metadata(FULL_DEDUP_DIR)
    assert meta["n_features"] == 47
    assert meta["total_rows"] == 2_139_422
    assert meta["overlap_check"]["train_val_hash_overlap"] == 0
    assert meta["overlap_check"]["train_test_hash_overlap"] == 0
    assert meta["overlap_check"]["val_test_hash_overlap"] == 0


def test_all_6_model_artifacts_present_and_consistent():
    expected = ["gaussian_nb", "decision_tree", "logreg", "mlp", "rf", "xgboost"]
    for key in expected:
        mdir = RESULTS_MODELS_DIR / key
        assert (mdir / "model.joblib").exists() and (mdir / "model.joblib").stat().st_size > 0
        assert (mdir / "tables" / "classification_report_test_tuned.csv").exists()
        assert (mdir / "tables" / "confusion_matrix_10x10_counts.csv").exists()
        m = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
        assert m["n_classes"] == 10
        assert m["n_features"] == 47
        assert 0.0 <= m["test_summary_tuned"]["macro_f1_10class"] <= 1.0

    df_sum = pd.read_csv(RESULTS_COMPARISON_DIR / "table_benchmark_summary.csv")
    assert len(df_sum) == 6
    df_cls = pd.read_csv(RESULTS_COMPARISON_DIR / "table_per_class_f1_6models.csv")
    assert list(df_cls["Class"]) == MULTICLASS_NAMES


def test_synthetic_smoke_dt_gnb_mlp(tmp_path):
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(200, 12)).astype(np.float32)
    y_tr = (np.arange(200) % 10).astype(np.int8)
    X_va = rng.normal(size=(60, 12)).astype(np.float32)
    y_va = (np.arange(60) % 10).astype(np.int8)
    X_te = rng.normal(size=(60, 12)).astype(np.float32)
    y_te = (np.arange(60) % 10).astype(np.int8)

    run_decision_tree(X_tr, y_tr, X_va, y_va, X_te, y_te, tmp_path / "dt")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr.astype(np.float64))
    X_va_s = sc.transform(X_va.astype(np.float64))
    run_gaussian_nb(X_tr_s, y_tr, X_va_s, y_va, X_te, y_te, sc, 0.01, tmp_path / "gnb")
    run_mlp(X_tr_s, y_tr, X_va_s, y_va, X_te, y_te, sc, 0.01, tmp_path / "mlp")
    assert (tmp_path / "dt" / "metrics.json").exists()
    assert (tmp_path / "gnb" / "metrics.json").exists()
    assert (tmp_path / "mlp" / "metrics.json").exists()


def test_demo_case_study_runs_cleanly():
    from demo_case_study import run_demo

    run_demo(stream_count=12, delay_sec=0.0, use_color=False)


def test_demo_web_app_endpoints():
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen
    from demo_web_app import DemoState, make_handler

    state = DemoState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_port
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urlopen(f"{base}/") as r:
            assert r.status == 200
            assert "NHẬP MÔN AI".encode("utf-8") in r.read()
        with urlopen(f"{base}/api/overview") as r:
            ov = json.loads(r.read().decode("utf-8"))
            assert len(ov["summary"]) == 6
            assert "ttl_distribution" in ov["evidence"]
        with urlopen(f"{base}/api/model_detail?key=xgboost") as r:
            md = json.loads(r.read().decode("utf-8"))
            assert len(md["report_tuned"]) == 10
        req = Request(f"{base}/api/simulate_sample", data=b"{}", method="POST")
        with urlopen(req) as r:
            sim = json.loads(r.read().decode("utf-8"))
            assert sim["n_rows"] == 1500
            sim_id = sim["sim_id"]
        with urlopen(f"{base}/api/sim_progress?sim_id={sim_id}&upto=50&focus_model=xgboost") as r:
            prog = json.loads(r.read().decode("utf-8"))
            assert len(prog["rows"]) == 50
            assert len(prog["per_model"]) == 6
        with urlopen(f"{base}/api/sim_row?sim_id={sim_id}&idx=1") as r:
            row = json.loads(r.read().decode("utf-8"))
            assert len(row["models"]) == 6
            assert len(row["models"][0]["all_probs"]) == 10
        with urlopen(f"{base}/assets/fig1_overview") as r:
            assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()
