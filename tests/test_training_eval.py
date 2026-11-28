"""Tests for rich features, BiGRU+Attention, training/evaluation roundtrip, viz, and Streamlit UI."""
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import evaluate
import preprocess as pp
import train
import utils
import viz
from dataset import LandmarkDataset
from infer import SlidingWindowPredictor, load_inference_model, predict_clip
from models import GRUClassifier, baseline_features, baseline_predict_proba


def _person(frames=32, left_hand=True, right_hand=False, seed=0):
    rng = np.random.default_rng(seed)
    seq = np.zeros((frames, config.N_LANDMARKS, 3), dtype=np.float32)
    seq[:, config.LEFT_SHOULDER] = (0.7, 0.4, 0.0)
    seq[:, config.RIGHT_SHOULDER] = (0.3, 0.4, 0.0)
    seq[:, 0] = (0.5, 0.2, 0.0)
    if left_hand:
        t = np.linspace(0, 1, frames)[:, None, None]
        seq[:, config.LEFT_HAND_SLICE] = 0.6 + 0.1 * t + rng.normal(0, 0.01, (frames, config.N_HAND, 3))
    if right_hand:
        seq[:, config.RIGHT_HAND_SLICE] = rng.uniform(0.1, 0.3, (frames, config.N_HAND, 3))
    return seq.astype(np.float32)


def test_rich_features_shape_and_velocity_masking():
    raw = _person(frames=32, left_hand=True, right_hand=False)
    raw[10:12, config.LEFT_HAND_SLICE] = 0.0  # temporary hand detection drop
    norm = pp.normalize(raw)
    feats = pp.extract_features(norm, "rich")
    assert feats.shape == (32, config.RICH_FEATURE_DIM)
    assert feats.dtype == np.float32
    # Last 2 columns are [left_hand_present, right_hand_present]
    np.testing.assert_array_equal(feats[10:12, -2:], 0.0)
    assert feats[0, -2] == 1.0 and feats[0, -1] == 0.0
    # Velocity columns at frame 10 (transition into missing) and frame 12 (recovery) must stay 0 for left hand
    # Position block is 201 dims (67*3), wrist-rel is 126 dims, velocity starts at 327; left hand is indices 25..45 in pos
    vel_lh_start = 201 + 126 + config.N_UPPER_POSE * 3
    vel_lh_end = vel_lh_start + config.N_HAND * 3
    np.testing.assert_array_equal(feats[10, vel_lh_start:vel_lh_end], 0.0)
    np.testing.assert_array_equal(feats[12, vel_lh_start:vel_lh_end], 0.0)


def test_bigru_attention_and_mean_max_forward_and_backward():
    for pooling in ("attn", "mean_max"):
        m = GRUClassifier(
            input_dim=config.RICH_FEATURE_DIM, hidden=32, layers=2,
            dropout=0.1, num_classes=10, bidirectional=True, pooling=pooling,
        )
        x = torch.randn(4, config.SEQ_LEN, config.RICH_FEATURE_DIM)
        out = m(x)
        assert out.shape == (4, 10)
        out.sum().backward()
        assert m.head.weight.grad is not None


def test_baseline_features_ignores_zero_frames():
    X = np.zeros((1, 4, 3), dtype=np.float32)
    X[0, 0] = (2.0, 4.0, 6.0)
    X[0, 1] = (4.0, 6.0, 8.0)
    # frames 2 and 3 are all zero (missing detection) -> ignored in temporal mean
    mean = baseline_features(X)
    np.testing.assert_allclose(mean[0], [3.0, 5.0, 7.0], atol=1e-6)


def test_end_to_end_dataset_train_eval_and_infer(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    lm_dir = data_dir / "landmarks"
    res_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "checkpoints"
    lm_dir.mkdir(parents=True)

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "LANDMARKS_DIR", lm_dir)
    monkeypatch.setattr(config, "MANIFEST_PATH", data_dir / "manifest.csv")
    monkeypatch.setattr(config, "RESULTS_DIR", res_dir)
    monkeypatch.setattr(config, "CHECKPOINT_DIR", ckpt_dir)

    rows = []
    vid = 0
    for c in range(4):
        for split, n in (("train", 4), ("val", 2), ("test", 2)):
            for _ in range(n):
                vid += 1
                video_id = f"{vid:05d}"
                clip = _person(frames=36, left_hand=True, right_hand=(c % 2 == 1), seed=vid + c * 100)
                clip[:, config.LEFT_HAND_SLICE, 0] += 0.25 * c
                np.save(lm_dir / f"{video_id}.npy", clip)
                rows.append({
                    "video_id": video_id, "gloss": f"sign{c}", "label": c, "split": split,
                    "signer_id": 0, "source": "test", "url": "", "frame_start": 1, "frame_end": -1,
                    "bbox": "", "fps": 25, "path": f"videos/{video_id}.mp4", "status": "ok", "reason": "",
                })
    manifest = pd.DataFrame(rows)
    utils.save_manifest(manifest)

    train_ds = LandmarkDataset("train", augment=True, feature_mode="rich", manifest=manifest)
    val_ds = LandmarkDataset("val", augment=False, feature_mode="rich", manifest=manifest)
    test_ds = LandmarkDataset("test", augment=False, feature_mode="rich", manifest=manifest)
    assert train_ds.class_weights(num_classes=4).shape == (4,)

    base_info = train.train_baseline(train_ds, val_ds, seed=42)
    assert (ckpt_dir / "baseline.joblib").exists()
    assert base_info["feature_mode"] == "rich"

    args = Namespace(
        feature_mode="rich", epochs=2, patience=5, batch_size=4, lr=1e-3,
        weight_decay=1e-2, hidden=32, layers=2, dropout=0.1, bidirectional=True,
        pooling="attn", label_smoothing=0.05, class_weights=True, scheduler="cosine",
        p_mirror=0.5, lr_patience=2, seed=42,
    )
    info = train.train_gru(args, train_ds, val_ds, torch.device("cpu"))
    assert info["epochs_run"] == 2
    assert (ckpt_dir / "gru_best.pt").exists()

    model, names = load_inference_model(ckpt_dir / "gru_best.pt", "cpu")
    assert getattr(model, "feature_mode", None) == "rich"
    assert len(names) == 4

    sample_raw = np.load(lm_dir / "00001.npy")
    probs = predict_clip(model, sample_raw)
    assert probs.shape == (4,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)

    pred = SlidingWindowPredictor(model, names, window=16, predict_every=1,
                                  conf_threshold=0.01, stability=1, smooth_window=2)
    for t in range(20):
        st_out = pred.push(sample_raw[t], now=float(t))
    assert st_out["status"] == "ok" and len(st_out["history"]) >= 1
    pred.clear_history()
    assert pred.state()["history"] == []

    X_test, y_test = test_ds.features("rich")
    gru_p = evaluate.gru_probs(model, X_test, torch.device("cpu"))
    metrics = evaluate.compute_metrics(gru_p, y_test)
    assert 0.0 <= metrics["top1"] <= 1.0
    assert 0.0 <= metrics["top5"] <= 1.0

    import joblib
    base_model = joblib.load(ckpt_dir / "baseline.joblib")
    bp = baseline_predict_proba(base_model, X_test, num_classes=4)
    assert bp.shape == (len(y_test), 4)
    pairs = evaluate.top_confused_pairs(np.array([[2, 1], [0, 2]]), ["a", "b"])
    assert len(pairs) == 1 and pairs.iloc[0]["total_confusions"] == 1


def test_viz_draw_and_render_landmarks_gif():
    raw = _person(frames=12, left_hand=True, right_hand=True)
    canvas = np.zeros((240, 320, 3), dtype=np.uint8)
    drawn = viz.draw_landmarks(canvas.copy(), raw[0])
    assert drawn.shape == canvas.shape and np.any(drawn != 0)
    gif = viz.render_landmarks_gif(raw, max_frames=6, size=180)
    assert gif.startswith(b"GIF8")


def test_streamlit_app_renders_cleanly(monkeypatch):
    from types import SimpleNamespace
    import streamlit_webrtc
    from streamlit.testing.v1 import AppTest

    # Streamlit's AppTest Runtime mock lacks `_session_mgr`, which streamlit_webrtc expects.
    monkeypatch.setattr(
        streamlit_webrtc,
        "webrtc_streamer",
        lambda **kwargs: SimpleNamespace(video_processor=None, state=SimpleNamespace(playing=False)),
    )
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
