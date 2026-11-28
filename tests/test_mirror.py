"""Proof that mirroring flips x AND swaps left/right correctly (run: pytest -q)."""
import numpy as np

import config
import preprocess as pp

L_SH, R_SH = config.LEFT_SHOULDER, config.RIGHT_SHOULDER


def labelled_sequence(frames: int = 5) -> np.ndarray:
    """Every landmark gets a unique, recognisable value: x = landmark index + 1, y = frame, z = 0.5."""
    seq = np.zeros((frames, config.N_LANDMARKS, 3), dtype=np.float32)
    for t in range(frames):
        for i in range(config.N_LANDMARKS):
            seq[t, i] = (i + 1, t, 0.5)
    return seq


def test_x_is_negated_and_y_z_untouched_where_not_swapped():
    seq = labelled_sequence()
    out = pp.mirror(seq)
    nose = 0  # the nose has no left/right partner, so it must only be flipped
    np.testing.assert_allclose(out[:, nose, 0], -seq[:, nose, 0])
    np.testing.assert_allclose(out[:, nose, 1:], seq[:, nose, 1:])


def test_left_and_right_hand_blocks_are_swapped_with_flipped_x():
    seq = labelled_sequence()
    out = pp.mirror(seq)
    L, R = config.LEFT_HAND_SLICE, config.RIGHT_HAND_SLICE
    # New left hand = old right hand, mirrored (point k stays point k: same finger joint).
    np.testing.assert_allclose(out[:, L, 0], -seq[:, R, 0])
    np.testing.assert_allclose(out[:, R, 0], -seq[:, L, 0])
    np.testing.assert_allclose(out[:, L, 1:], seq[:, R, 1:])
    np.testing.assert_allclose(out[:, R, 1:], seq[:, L, 1:])


def test_pose_left_right_pairs_are_swapped():
    seq = labelled_sequence()
    out = pp.mirror(seq)
    pairs = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]
    assert (L_SH, R_SH) in pairs
    for a, b in pairs:
        np.testing.assert_allclose(out[:, a, 0], -seq[:, b, 0])
        np.testing.assert_allclose(out[:, b, 0], -seq[:, a, 0])


def test_mirroring_twice_is_identity():
    seq = labelled_sequence()
    np.testing.assert_allclose(pp.mirror(pp.mirror(seq)), seq)


def test_mirror_does_not_modify_input():
    seq = labelled_sequence()
    before = seq.copy()
    pp.mirror(seq)
    np.testing.assert_array_equal(seq, before)


def test_semantic_check_person_still_has_left_side_on_image_right():
    """A real person facing the camera always has their LEFT shoulder/hand on the image's right
    (larger x after normalization). After a correct mirror this must STILL hold: the mirrored
    clip must look like a (left-handed) person, not like a skeleton with swapped sides."""
    seq = np.zeros((1, config.N_LANDMARKS, 3), dtype=np.float32)
    seq[0, L_SH] = (+0.5, 0, 0)                                   # left shoulder: image right
    seq[0, R_SH] = (-0.5, 0, 0)                                   # right shoulder: image left
    seq[0, config.LEFT_HAND_SLICE.start] = (+0.8, 0.3, 0)         # left wrist-of-hand: image right
    seq[0, config.RIGHT_HAND_SLICE.start] = (-0.2, 0.1, 0)        # right hand: image left

    out = pp.mirror(seq)
    assert out[0, L_SH, 0] > 0 > out[0, R_SH, 0]
    left_hand, right_hand = out[0, config.LEFT_HAND_SLICE.start], out[0, config.RIGHT_HAND_SLICE.start]
    # The signer's old RIGHT hand (x=-0.2) is now the LEFT hand at x=+0.2, y unchanged.
    np.testing.assert_allclose(left_hand, (+0.2, 0.1, 0), atol=1e-6)
    # The signer's old LEFT hand (x=+0.8) is now the RIGHT hand at x=-0.8, y unchanged.
    np.testing.assert_allclose(right_hand, (-0.8, 0.3, 0), atol=1e-6)


def test_missing_hand_stays_missing_after_mirror():
    seq = labelled_sequence(3)
    seq[:, config.RIGHT_HAND_SLICE] = 0.0            # right hand not detected
    out = pp.mirror(seq)
    assert np.all(out[:, config.LEFT_HAND_SLICE] == 0)      # ...so the NEW left hand is empty
    assert np.all(out[:, config.RIGHT_HAND_SLICE, 0] != 0)  # and the old left hand moved to the right slot (x is never 0 here)
