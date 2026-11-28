"""Landmark preprocessing: normalize, resample, mirror, augment.

All functions work on arrays shaped (T, 75, 3) and return the same layout, except
`flatten`, which returns (T, 225).

Convention: a landmark that is exactly (0, 0, 0) means "not detected". Every operation
below keeps missing landmarks at zero (centering would otherwise turn them into
bogus points at -center / width).
"""
from __future__ import annotations

import numpy as np

import config

_EPS = 1e-3  # minimum plausible shoulder width (in image-height units)


# --------------------------------------------------------------------------- normalize
def normalize(seq: np.ndarray) -> np.ndarray:
    """Center each frame on the shoulder midpoint and divide by the shoulder width.

    Shoulders are pose landmarks 11 and 12. Frames where the pose is missing (shoulder width
    ~ 0) are returned as all zeros. Missing hands stay zero.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.shape[0] == 0:
        return seq.copy()
    left, right = seq[:, config.LEFT_SHOULDER], seq[:, config.RIGHT_SHOULDER]   # (T, 3)
    center = (left + right) / 2.0
    width = np.linalg.norm((left - right)[:, :2], axis=1)                        # x,y only
    valid = width > _EPS

    present = np.any(seq != 0, axis=2)                                           # (T, 75)
    out = (seq - center[:, None, :]) / np.maximum(width, _EPS)[:, None, None]
    out[~present] = 0.0
    out[~valid] = 0.0
    return out.astype(np.float32)


# --------------------------------------------------------------------------- resample
def resample(seq: np.ndarray, n: int = config.SEQ_LEN) -> np.ndarray:
    """Resample to exactly n frames by uniform index selection (repeats frames if shorter).

    Nearest-index sampling is used instead of linear interpolation on purpose: interpolating
    between a frame with a detected hand and one without would blend real points with the
    zero "missing" placeholder and create ghost hands.
    """
    t = seq.shape[0]
    if t == 0:
        return np.zeros((n, *seq.shape[1:]), dtype=np.float32)
    idx = np.round(np.linspace(0, t - 1, n)).astype(int)
    return seq[idx]


def flatten(seq: np.ndarray) -> np.ndarray:
    """(T, 75, 3) -> (T, 225)."""
    return seq.reshape(seq.shape[0], -1)


def feature_dim(mode: str = "rich") -> int:
    """Output feature dimensionality for a given feature mode ('raw' or 'rich')."""
    if mode == "raw":
        return config.FEATURE_DIM
    if mode == "rich":
        return config.RICH_FEATURE_DIM
    raise ValueError(f"Unknown feature mode: {mode!r}")


def extract_features(seq: np.ndarray, mode: str = "rich") -> np.ndarray:
    """Build model input features from a normalized (T, 75, 3) landmark sequence.

    Modes:
      'raw'  -> flattened (T, 225) normalized coordinates.
      'rich' -> (T, 530): upper-body + hand positions (201), wrist-relative hand shapes (126),
                masked first-order frame velocities (201), and left/right hand presence flags (2).
    """
    if mode == "raw":
        return flatten(seq).astype(np.float32)
    if mode != "rich":
        raise ValueError(f"Unknown feature mode: {mode!r}")

    seq = np.asarray(seq, dtype=np.float32)
    t = seq.shape[0]
    upper_pose = seq[:, :config.N_UPPER_POSE]
    lh = seq[:, config.LEFT_HAND_SLICE]
    rh = seq[:, config.RIGHT_HAND_SLICE]
    pos = np.concatenate([upper_pose, lh, rh], axis=1)  # (T, 67, 3)

    lh_present = np.any(lh != 0, axis=(1, 2))
    rh_present = np.any(rh != 0, axis=(1, 2))

    # Wrist-relative hand coordinates capture finger posture independent of arm position.
    lh_rel = np.where(lh_present[:, None, None], lh - lh[:, :1, :], 0.0)
    rh_rel = np.where(rh_present[:, None, None], rh - rh[:, :1, :], 0.0)

    # First-order velocity masked so missing frames never create artificial jumps.
    vel = np.zeros_like(pos)
    if t > 1:
        present = np.any(pos != 0, axis=2)
        both_valid = present[1:] & present[:-1]
        vel[1:] = np.where(both_valid[..., None], pos[1:] - pos[:-1], 0.0)

    flags = np.stack([lh_present, rh_present], axis=1).astype(np.float32)  # (T, 2)
    return np.concatenate([
        pos.reshape(t, -1),
        lh_rel.reshape(t, -1),
        rh_rel.reshape(t, -1),
        vel.reshape(t, -1),
        flags,
    ], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- mirror
def _build_mirror_permutation() -> np.ndarray:
    perm = np.arange(config.N_LANDMARKS)
    # Pose: left/right pairs (MediaPipe BlazePose indices). 0 = nose is its own mirror.
    pose_pairs = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]
    for a, b in pose_pairs:
        perm[a], perm[b] = b, a
    # Hands: left block <-> right block, same anatomical index inside each block.
    for k in range(config.N_HAND):
        l, r = config.N_POSE + k, config.N_POSE + config.N_HAND + k
        perm[l], perm[r] = r, l
    return perm


MIRROR_PERM = _build_mirror_permutation()


def mirror(seq: np.ndarray) -> np.ndarray:
    """Horizontal flip of a NORMALIZED sequence.

    1. Flip x around 0 (the shoulder midpoint) -> x = -x.
    2. Swap left and right: the left-hand block with the right-hand block, and
       also the left/right pose pairs (shoulders, elbows, wrists, ...). Without the swap, the
       mirrored "left hand" slot would hold the person's right hand, and the model would see an
       anatomically impossible skeleton.
    Missing (zero) landmarks stay zero.
    """
    out = np.array(seq, dtype=np.float32, copy=True)
    out[..., 0] = -out[..., 0]
    return out[:, MIRROR_PERM, :]


# --------------------------------------------------------------------------- augment
def rotate_xy(seq: np.ndarray, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    out = seq.copy()
    out[..., 0] = c * seq[..., 0] - s * seq[..., 1]
    out[..., 1] = s * seq[..., 0] + c * seq[..., 1]
    return out


def augment(seq: np.ndarray, rng: np.random.Generator, max_rot_deg: float = 10.0,
            scale_range: tuple[float, float] = (0.9, 1.1), p_mirror: float = 0.5,
            noise_std: float = 0.005, p_hand_drop: float = 0.05,
            p_time_warp: float = 0.5) -> np.ndarray:
    """Training-time augmentation on a normalized (T, 75, 3) sequence.

    Applies coherent rotation about shoulder midpoint, isotropic scaling, optional mirroring,
    subtle temporal jitter/speed warp, Gaussian landmark noise (masked to present joints), and
    occasional whole-frame hand dropouts to mimic live MediaPipe misses.
    """
    out = np.asarray(seq, dtype=np.float32)
    t = out.shape[0]
    if t > 4 and rng.random() < p_time_warp:
        # Slight speed/crop perturbation while staying within [0, t - 1]
        start = int(rng.integers(0, max(1, t // 10)))
        end = int(t - rng.integers(0, max(1, t // 10)))
        if end - start >= 4:
            idx = np.round(np.linspace(start, end - 1, t)).astype(int)
            out = out[idx]

    out = rotate_xy(out, rng.uniform(-max_rot_deg, max_rot_deg))
    out = out * rng.uniform(*scale_range)
    if rng.random() < p_mirror:
        out = mirror(out)

    present = np.any(out != 0, axis=2)  # (T, 75)
    if noise_std > 0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32) * present[..., None]
    if p_hand_drop > 0 and t > 2:
        drop_mask = rng.random(t) < p_hand_drop
        if not np.all(drop_mask):  # never wipe every frame in the clip
            out = out.copy()
            out[drop_mask, config.N_POSE:] = 0.0
    return out.astype(np.float32)


# --------------------------------------------------------------------------- pipeline helpers
def preprocess_clip(raw: np.ndarray, seq_len: int = config.SEQ_LEN) -> np.ndarray:
    """Raw cached landmarks (T, 75, 3) -> normalized, resampled (seq_len, 75, 3)."""
    return resample(normalize(raw), seq_len)


def hand_fraction(seq: np.ndarray) -> float:
    """Fraction of frames in which at least one hand was detected (works on raw or normalized)."""
    if seq.shape[0] == 0:
        return 0.0
    return float(np.mean(np.any(seq[:, config.N_POSE:] != 0, axis=(1, 2))))
