"""Generate a FAKE, learnable landmark dataset to smoke-test train -> evaluate -> app in minutes.

Numbers produced from this data mean NOTHING about sign language. It exists only to check that
the code runs end to end. It writes to separate folders so real data/results are never touched:

    python tests/synthetic_data.py            # creates data_synthetic/ (and prints the commands)

Then run the normal scripts with the three env vars pointing at the synthetic folders
(the script prints the exact lines for your shell).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("WLASL_DATA_DIR", str(ROOT / "data_synthetic"))
os.environ.setdefault("WLASL_RESULTS_DIR", str(ROOT / "results_synthetic"))
os.environ.setdefault("WLASL_CHECKPOINT_DIR", str(ROOT / "checkpoints_synthetic"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
import utils  # noqa: E402


def make_clip(label: int, rng: np.random.Generator, class_params: dict) -> np.ndarray:
    p = class_params[label]
    T = int(rng.integers(40, 90))
    t = np.linspace(0, 1, T)[:, None]
    center = np.array([rng.uniform(0.6, 1.2), rng.uniform(0.3, 0.6)])      # body position in the image
    width = rng.uniform(0.25, 0.5)                                         # shoulder width
    seq = np.zeros((T, config.N_LANDMARKS, 3), dtype=np.float32)

    # static upper body, expressed relative to the shoulders so normalization recovers it
    layout = {0: (0, -0.8), 11: (0.5, 0), 12: (-0.5, 0), 13: (0.6, 0.9), 14: (-0.6, 0.9),
              23: (0.4, 2.0), 24: (-0.4, 2.0)}
    for i, (dx, dy) in layout.items():
        seq[:, i, 0] = center[0] + width * dx
        seq[:, i, 1] = center[1] + width * dy

    for side_slice, active in ((config.LEFT_HAND_SLICE, p["left"]), (config.RIGHT_HAND_SLICE, p["right"])):
        if not active:
            continue
        sign = 1 if side_slice == config.LEFT_HAND_SLICE else -1
        traj = np.concatenate([
            p["amp"] * np.cos(2 * np.pi * p["freq"] * t + p["phase"]) * p["dir"][0],
            p["amp"] * np.sin(2 * np.pi * p["freq"] * t + p["phase"]) * p["dir"][1],
        ], axis=1) + p["offset"] * np.array([sign, 1])
        for k in range(config.N_HAND):
            seq[:, side_slice.start + k, 0] = center[0] + width * (traj[:, 0] + 0.02 * p["shape"][k, 0])
            seq[:, side_slice.start + k, 1] = center[1] + width * (traj[:, 1] + 0.02 * p["shape"][k, 1])
        seq[:, side_slice, 2] = 0.01 * p["shape"][None, :, 0]
    seq += rng.normal(0, 0.003, seq.shape).astype(np.float32) * (seq != 0)
    drop = rng.random(T) < 0.1                                             # detector misses
    seq[drop, config.N_POSE:] = 0
    return seq


def main(n_train=12, n_val=3, n_test=3, missing_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    class_params = {}
    for c in range(config.NUM_CLASSES):
        class_params[c] = dict(
            left=bool(c % 3 != 1), right=bool(c % 3 != 0), freq=int(rng.integers(1, 5)),
            phase=rng.uniform(0, 2 * np.pi), amp=rng.uniform(0.4, 1.0),
            dir=rng.normal(size=(2, 1)), offset=rng.uniform(-0.8, 0.8, size=2),
            shape=rng.normal(size=(config.N_HAND, 2)))
    config.LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)

    rows, vid = [], 0
    for c in range(config.NUM_CLASSES):
        for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
            for _ in range(n):
                vid += 1
                video_id = f"{vid:05d}"
                missing = rng.random() < missing_frac            # simulate dead links
                if not missing:
                    np.save(utils.landmark_path(video_id), make_clip(c, rng, class_params))
                rows.append(dict(video_id=video_id, gloss=f"sign{c:03d}", label=c, split=split,
                                 signer_id=0, source="synthetic", url="", frame_start=1, frame_end=-1,
                                 bbox="", fps=25, path=f"videos/{video_id}.mp4" if not missing else "",
                                 status="failed" if missing else "ok",
                                 reason="synthetic_dead_link" if missing else ""))
    df = pd.DataFrame(rows)
    utils.save_manifest(df)
    utils.write_dataset_counts(df)
    print(f"\nSynthetic data written to {config.DATA_DIR}")
    print("\nRun the pipeline on it (PowerShell):")
    print('  $env:WLASL_DATA_DIR="data_synthetic"; $env:WLASL_RESULTS_DIR="results_synthetic"; '
          '$env:WLASL_CHECKPOINT_DIR="checkpoints_synthetic"')
    print("  python src/train.py --epochs 40 --patience 10\n  python src/evaluate.py\n  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
