"""Central configuration: paths, constants, landmark layout.

Paths can be redirected with environment variables, which is how the synthetic
smoke test avoids touching your real data/results:
    WLASL_DATA_DIR, WLASL_RESULTS_DIR, WLASL_CHECKPOINT_DIR
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("WLASL_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("WLASL_RESULTS_DIR", ROOT / "results"))
CHECKPOINT_DIR = Path(os.environ.get("WLASL_CHECKPOINT_DIR", ROOT / "checkpoints"))

VIDEOS_DIR = DATA_DIR / "videos"
LANDMARKS_DIR = DATA_DIR / "landmarks"
METADATA_PATH = DATA_DIR / "WLASL_v0.3.json"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

WLASL_METADATA_URL = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)

# ---- Task constants --------------------------------------------------------
NUM_CLASSES = 100          # WLASL100 = first 100 glosses of WLASL_v0.3.json
SPLITS = ("train", "val", "test")
SEED = 42

# ---- Landmark layout: (frames, 75, 3) --------------------------------------
N_POSE, N_HAND = 33, 21
N_LANDMARKS = N_POSE + 2 * N_HAND   # 75
POSE_SLICE = slice(0, N_POSE)                          # 0..32
LEFT_HAND_SLICE = slice(N_POSE, N_POSE + N_HAND)       # 33..53
RIGHT_HAND_SLICE = slice(N_POSE + N_HAND, N_LANDMARKS) # 54..74
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12                 # MediaPipe pose indices

SEQ_LEN = 32
FEATURE_DIM = N_LANDMARKS * 3  # 225 (raw normalized flattened landmarks)
N_UPPER_POSE = 25              # pose 0..24 (head, arms, torso; excludes noisy legs/feet)
RICH_FEATURE_DIM = (N_UPPER_POSE + 2 * N_HAND) * 3 * 2 + (2 * N_HAND) * 3 + 2  # 530

# MediaPipe settings. Extraction and live inference MUST use the same ones,
# otherwise the live landmarks are distributed slightly differently from training.
MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
MAX_FRAME_SIDE = 640       # frames are downscaled to this before MediaPipe (speed)


def resolve_video_path(p: str) -> Path:
    """Manifest paths are relative to DATA_DIR unless absolute (Kaggle mirror)."""
    path = Path(p)
    return path if path.is_absolute() else DATA_DIR / path
