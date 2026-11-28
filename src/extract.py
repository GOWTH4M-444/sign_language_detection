"""Run MediaPipe Holistic on every frame of every downloaded video and cache the result.

Output: data/landmarks/<video_id>.npy, float32, shape (frames, 75, 3)
    rows  0..32 : pose        (33 points)
    rows 33..53 : left hand   (21 points)
    rows 54..74 : right hand  (21 points)
A hand that was not detected in a frame is filled with zeros.

Coordinates are MediaPipe's normalized x, y, z, with x and z multiplied by the frame's
aspect ratio (width / height) so that x and y are in the same unit ("image heights").
Without this, shoulder-width normalization would be distorted for non-square videos.

Only the signing segment given in the WLASL metadata (frame_start..frame_end) is processed.
Existing .npy files are skipped, so the script can be stopped and resumed.

Usage:
    python src/extract.py
    python src/extract.py --workers 4 --model-complexity 0   # faster, slightly less accurate
"""
from __future__ import annotations

import argparse
import multiprocessing as mproc
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
import utils


# --------------------------------------------------------------------------- MediaPipe wrapper
def _holistic_module():
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            f"mediapipe {getattr(mp, '__version__', '?')} has no legacy `mp.solutions` API "
            "(removed in recent releases). Install the pinned version:\n"
            "    pip install mediapipe==0.10.14 numpy==1.26.4   (Python 3.10-3.12)"
        )
    return mp.solutions.holistic


def _lm_to_np(landmark_list) -> np.ndarray:
    return np.array([[l.x, l.y, l.z] for l in landmark_list.landmark], dtype=np.float32)


class LandmarkExtractor:
    """Frame-by-frame Holistic wrapper. Use one instance per video / per live stream."""

    def __init__(self, model_complexity: int = config.MODEL_COMPLEXITY,
                 max_side: int = config.MAX_FRAME_SIDE):
        self.max_side = max_side
        self._holistic = _holistic_module().Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR frame -> (75, 3) float32 array (zeros where nothing was detected)."""
        h, w = frame_bgr.shape[:2]
        if max(h, w) > self.max_side:
            s = self.max_side / max(h, w)
            frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._holistic.process(rgb)

        out = np.zeros((config.N_LANDMARKS, 3), dtype=np.float32)
        if res.pose_landmarks:
            out[config.POSE_SLICE] = _lm_to_np(res.pose_landmarks)
        if res.left_hand_landmarks:
            out[config.LEFT_HAND_SLICE] = _lm_to_np(res.left_hand_landmarks)
        if res.right_hand_landmarks:
            out[config.RIGHT_HAND_SLICE] = _lm_to_np(res.right_hand_landmarks)
        aspect = w / h
        out[:, 0] *= aspect
        out[:, 2] *= aspect
        return out

    def close(self) -> None:
        self._holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- video -> landmarks
def _crop_bbox(frame: np.ndarray, bbox, margin: float = 0.1) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, x2 = int(max(0, x1 - mx)), int(min(w, x2 + mx))
    y1, y2 = int(max(0, y1 - my)), int(min(h, y2 + my))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return frame
    return frame[y1:y2, x1:x2]


def extract_video_landmarks(video_path, frame_start: int = 1, frame_end: int = -1,
                            bbox=None, model_complexity: int = config.MODEL_COMPLEXITY) -> np.ndarray:
    """Landmarks for frames [frame_start, frame_end] (1-indexed, inclusive, -1 = until the end).

    Falls back to the whole video if the metadata range yields no frames.
    """
    start0 = max(int(frame_start) - 1, 0)
    end0 = None if frame_end is None or int(frame_end) < 0 else int(frame_end)

    def run(s: int, e: int | None) -> np.ndarray:
        cap = cv2.VideoCapture(str(video_path))
        out: list[np.ndarray] = []
        try:
            with LandmarkExtractor(model_complexity) as ext:
                i = 0
                while e is None or i < e:
                    if i < s:
                        if not cap.grab():
                            break
                        i += 1
                        continue
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if bbox:
                        frame = _crop_bbox(frame, bbox)
                    out.append(ext.process(frame))
                    i += 1
        finally:
            cap.release()
        return np.stack(out) if out else np.zeros((0, config.N_LANDMARKS, 3), np.float32)

    seq = run(start0, end0)
    if len(seq) == 0 and (start0 > 0 or end0 is not None):
        seq = run(0, None)
    return seq


# --------------------------------------------------------------------------- multiprocessing worker
def _init_worker():
    cv2.setNumThreads(1)


def _process_task(task: dict) -> dict:
    vid = task["video_id"]
    res = {"video_id": vid, "saved": False, "n_frames": 0, "pose_rate": 0.0,
           "hand_rate": 0.0, "reason": ""}
    try:
        bbox = None
        if task["use_bbox"] and task["bbox"]:
            b = [int(v) for v in task["bbox"].split(",")]
            bbox = b if len(b) == 4 else None
        seq = extract_video_landmarks(task["path"], task["frame_start"], task["frame_end"],
                                      bbox, task["model_complexity"])
    except Exception as exc:  # noqa: BLE001
        res["reason"] = f"error: {type(exc).__name__}: {exc}"[:120]
        return res

    n = len(seq)
    res["n_frames"] = n
    if n == 0:
        res["reason"] = "no_frames"
        return res
    res["pose_rate"] = float(np.mean(np.any(seq[:, config.POSE_SLICE] != 0, axis=(1, 2))))
    res["hand_rate"] = float(np.mean(np.any(seq[:, config.N_POSE:] != 0, axis=(1, 2))))
    if n < task["min_frames"]:
        res["reason"] = f"too_short(<{task['min_frames']} frames)"
        return res
    if res["pose_rate"] < task["min_pose_rate"]:
        res["reason"] = f"pose_detected_in_only_{res['pose_rate']:.0%}_of_frames"
        return res

    out = utils.landmark_path(vid)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{vid}.tmp.npy")
    np.save(tmp, seq.astype(np.float32))
    os.replace(tmp, out)  # atomic: a half-written file is never mistaken for a finished one
    res["saved"] = True
    return res


# --------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="parallel processes (each runs its own MediaPipe)")
    ap.add_argument("--model-complexity", type=int, default=config.MODEL_COMPLEXITY, choices=[0, 1, 2])
    ap.add_argument("--min-pose-rate", type=float, default=0.5,
                    help="discard clips where the body is detected in fewer than this fraction of frames")
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--use-bbox", action="store_true",
                    help="crop to the metadata bbox first. OFF by default: bboxes refer to the "
                         "original video resolution and may not match a downscaled download.")
    ap.add_argument("--force", action="store_true", help="re-extract even if a .npy exists")
    ap.add_argument("--limit", type=int, default=None, help="process at most N videos (testing)")
    return ap.parse_args()


def main():
    args = parse_args()
    manifest = utils.load_manifest()
    avail = manifest[manifest["status"] == "ok"]
    if avail.empty:
        raise SystemExit("No downloaded videos in the manifest. Run `python src/download.py` first.")

    todo = avail if args.force else avail[[not utils.landmark_path(v).exists() for v in avail["video_id"]]]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(avail)} videos available, {len(avail) - len(todo)} already extracted, "
          f"{len(todo)} to process with {args.workers} worker(s).")

    tasks = [{
        "video_id": r.video_id, "path": str(config.resolve_video_path(r.path)),
        "frame_start": int(r.frame_start), "frame_end": int(r.frame_end), "bbox": r.bbox,
        "use_bbox": args.use_bbox, "model_complexity": args.model_complexity,
        "min_pose_rate": args.min_pose_rate, "min_frames": args.min_frames,
    } for r in todo.itertuples()]

    results = []
    t0 = time.time()
    if tasks:
        if args.workers > 1:
            with mproc.Pool(args.workers, initializer=_init_worker) as pool:
                for res in tqdm(pool.imap_unordered(_process_task, tasks, chunksize=1),
                                total=len(tasks), unit="video"):
                    results.append(res)
        else:
            for t in tqdm(tasks, unit="video"):
                results.append(_process_task(t))

    if results:
        rdf = pd.DataFrame(results)
        stats_path = config.DATA_DIR / "extract_stats.csv"
        rdf.to_csv(stats_path, index=False, mode="a", header=not stats_path.exists())
        fails = rdf[~rdf["saved"]]
        fails.to_csv(config.DATA_DIR / "extract_failures.csv", index=False)
        print(f"\nSaved {int(rdf['saved'].sum())} / {len(rdf)} in {(time.time() - t0) / 60:.1f} min. "
              f"Mean hand-detection rate on saved clips: "
              f"{rdf.loc[rdf['saved'], 'hand_rate'].mean():.0%}")
        if len(fails):
            print(f"{len(fails)} clips discarded (see data/extract_failures.csv):")
            print(fails["reason"].str.replace(r"\d+%", "N%", regex=True).value_counts().head(5).to_string())

    utils.write_dataset_counts(manifest)
    print("\nNext: python src/train.py")


if __name__ == "__main__":
    mproc.freeze_support()  # needed for Windows
    main()
