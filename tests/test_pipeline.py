"""Sanity tests for preprocessing, the live-inference logic and model shapes."""
import numpy as np
import torch

import config
import preprocess as pp
from infer import SlidingWindowPredictor, StabilityFilter
from models import GRUClassifier


def person(frames=10, shoulder_width=0.4, offset=(0.9, 0.3), hands=True, seed=0):
    rng = np.random.default_rng(seed)
    seq = np.zeros((frames, config.N_LANDMARKS, 3), dtype=np.float32)
    cx, cy = offset
    seq[:, config.LEFT_SHOULDER] = (cx + shoulder_width / 2, cy, 0.0)
    seq[:, config.RIGHT_SHOULDER] = (cx - shoulder_width / 2, cy, 0.0)
    seq[:, 0] = (cx, cy - 0.75 * shoulder_width, 0.0)  # nose, scales with the body
    if hands:
        seq[:, config.LEFT_HAND_SLICE] = rng.uniform(0.5, 1.0, (frames, config.N_HAND, 3))
    return seq


def test_normalize_centers_and_scales():
    out = pp.normalize(person())
    mid = (out[:, config.LEFT_SHOULDER] + out[:, config.RIGHT_SHOULDER]) / 2
    np.testing.assert_allclose(mid, 0, atol=1e-6)
    width = np.linalg.norm(out[:, config.LEFT_SHOULDER, :2] - out[:, config.RIGHT_SHOULDER, :2], axis=1)
    np.testing.assert_allclose(width, 1.0, atol=1e-5)


def test_normalize_is_invariant_to_position_and_size():
    a = pp.normalize(person(shoulder_width=0.4, offset=(0.9, 0.3)))
    b = pp.normalize(person(shoulder_width=0.2, offset=(0.3, 0.7)))
    # same random hands in both -> identical after normalization only if hands are scaled too, so
    # compare the pose rows that are fully determined by (center, width)
    np.testing.assert_allclose(a[:, config.LEFT_SHOULDER], b[:, config.LEFT_SHOULDER], atol=1e-5)
    np.testing.assert_allclose(a[:, 0], b[:, 0], atol=1e-5)


def test_missing_hand_stays_zero_after_normalize():
    out = pp.normalize(person(hands=True))
    assert np.all(out[:, config.RIGHT_HAND_SLICE] == 0)     # never detected -> still exactly zero
    assert np.any(out[:, config.LEFT_HAND_SLICE] != 0)


def test_missing_pose_frame_becomes_zero_frame():
    seq = person()
    seq[3] = 0
    out = pp.normalize(seq)
    assert np.all(out[3] == 0) and not np.all(out[2] == 0)


def test_resample_lengths_and_endpoints():
    seq = person(frames=50)
    for t in (10, 50):
        out = pp.resample(seq, 32)
        assert out.shape == (32, config.N_LANDMARKS, 3)
    short = pp.resample(person(frames=5), 32)
    assert short.shape[0] == 32
    np.testing.assert_array_equal(pp.resample(seq, 32)[0], seq[0])
    np.testing.assert_array_equal(pp.resample(seq, 32)[-1], seq[-1])


def test_flatten_shape():
    assert pp.flatten(np.zeros((32, 75, 3))).shape == (32, 225)


def test_augment_keeps_shape_and_zeros():
    seq = pp.normalize(person(frames=32))
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = pp.augment(seq, rng, p_mirror=0.5)
        assert out.shape == seq.shape
        # right hand was never present in the source; after a mirror it may move to the left slot,
        # but a landmark that is zero must never become non-zero ('ghost' points)
        assert np.count_nonzero(np.any(out != 0, axis=2)) <= np.count_nonzero(np.any(seq != 0, axis=2))


def test_stability_filter_needs_consecutive_confident_predictions():
    f = StabilityFilter(threshold=0.6, n_consecutive=3, hold_seconds=1.0)
    assert f.update("book", 0.9, now=0) is None
    assert f.update("book", 0.9, now=1) is None
    assert f.update("book", 0.9, now=2) == "book"           # third in a row
    f.reset()
    assert f.update("book", 0.9, now=0) is None
    assert f.update("drink", 0.9, now=1) is None            # label changed -> streak restarts
    assert f.update("drink", 0.5, now=2) is None            # below threshold -> streak broken
    assert f.update("drink", 0.9, now=3) is None
    assert f.update("drink", 0.9, now=4) is None
    assert f.update("drink", 0.9, now=5) == "drink"


def test_stability_filter_word_expires():
    f = StabilityFilter(0.5, 1, hold_seconds=1.0)
    assert f.update("go", 0.9, now=0.0) == "go"
    assert f.current(now=0.9) == "go"
    assert f.current(now=1.5) is None


class _ConstModel(torch.nn.Module):
    """Always predicts class 2 with high confidence."""
    def forward(self, x):
        out = torch.full((x.shape[0], config.NUM_CLASSES), -10.0)
        out[:, 2] = 10.0
        return out


def test_sliding_window_waits_for_full_buffer_and_gates_on_hands():
    names = [f"sign{i}" for i in range(config.NUM_CLASSES)]
    p = SlidingWindowPredictor(_ConstModel(), names, window=32, predict_every=2,
                               conf_threshold=0.6, stability=2, hold_seconds=100)
    frame = person(frames=1)[0]
    st = None
    for i in range(31):                                    # buffer not full yet
        st = p.push(frame, now=i)
    assert st["word"] is None and st["buffer"] == "31/32"
    for i in range(31, 80):
        st = p.push(frame, now=i)
    assert st["word"] == "sign2" and "sign2" in p.history

    p.reset()
    no_hands = person(frames=1, hands=False)[0]
    for i in range(80):
        st = p.push(no_hands, now=i)
    assert st["word"] is None and st["status"] == "no_hands"


def test_gru_shapes_and_param_config():
    m = GRUClassifier()
    out = m(torch.randn(4, config.SEQ_LEN, config.FEATURE_DIM))
    assert out.shape == (4, config.NUM_CLASSES)
    assert m.gru.num_layers == 2 and m.gru.hidden_size == 256 and m.gru.dropout == 0.3
