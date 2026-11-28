"""Inference helpers shared by the Streamlit app and the command line.

* predict_video():          offline prediction for a whole clip (used by the upload tab)
* SlidingWindowPredictor:   feed it one landmark frame at a time; it keeps a window, predicts
                            every N frames, and only reports a word when the prediction is
                            confident AND stable.
* CLI fallback:             python src/infer.py --webcam      (OpenCV window, no browser needed)
                            python src/infer.py --video clip.mp4

Training-vs-live note: models are trained on whole signs (about 1-3 s) resampled to 32 frames.
A live window of exactly 32 frames covers ~1 s at 30 FPS but ~2 s at 15 FPS. `window` can be
larger than `seq_len`; the buffer is then resampled to `seq_len` exactly like training clips.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import config
import preprocess as pp
from models import load_gru_checkpoint


# --------------------------------------------------------------------------- model helpers
def load_inference_model(checkpoint: str | Path | None = None, device: str = "cpu"):
    """Returns (model, class_names) with `.feature_mode` attached from checkpoint metadata."""
    checkpoint = checkpoint or (config.CHECKPOINT_DIR / "gru_best.pt")
    model, class_names, ckpt = load_gru_checkpoint(checkpoint, device)
    model.feature_mode = ckpt.get("feature_mode", "raw")
    return model, class_names


@torch.no_grad()
def predict_probs(model, x: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """x: (B, T, D) float32 -> softmax probabilities (B, num_classes)."""
    logits = model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device))
    return torch.softmax(logits, dim=1).cpu().numpy()


def predict_clip(model, raw_landmarks: np.ndarray, device="cpu") -> np.ndarray:
    """Raw cached-format landmarks (T, 75, 3) -> probabilities (num_classes,)."""
    seq = pp.preprocess_clip(raw_landmarks)
    mode = getattr(model, "feature_mode", "raw")
    feats = pp.extract_features(seq, mode)
    return predict_probs(model, feats[None], device)[0]


def top_k(probs: np.ndarray, class_names: list[str], k: int = 5) -> list[tuple[str, float]]:
    n = min(len(probs), len(class_names))
    k = min(k, n)
    order = np.argsort(-probs[:n])[:k]
    return [(class_names[i], float(probs[i])) for i in order]


def predict_video(video_path, model, class_names, device="cpu", progress=None,
                  frame_start: int = 1, frame_end: int = -1):
    """Extract landmarks from the video (or trimmed frame range) and classify it.

    Returns (raw_landmarks (T,75,3), top5 list of (name, prob)).
    """
    from extract import extract_video_landmarks
    raw = extract_video_landmarks(video_path, frame_start=frame_start, frame_end=frame_end)
    if len(raw) == 0:
        raise RuntimeError("The video could not be decoded or contains no frames.")
    if not np.any(raw[:, config.POSE_SLICE] != 0):
        raise RuntimeError("No person/body was detected in the video.")
    return raw, top_k(predict_clip(model, raw, device), class_names)


# --------------------------------------------------------------------------- stability filter
class StabilityFilter:
    """Accept a word only if it is the top-1 prediction with confidence >= threshold for
    `n_consecutive` predictions in a row. An accepted word stays visible for `hold_seconds`."""

    def __init__(self, threshold: float = 0.6, n_consecutive: int = 3, hold_seconds: float = 1.5):
        self.threshold, self.n, self.hold = threshold, n_consecutive, hold_seconds
        self.reset()

    def reset(self) -> None:
        self.label, self.streak = None, 0
        self.word, self.word_time = None, -1e18

    def break_streak(self) -> None:
        self.label, self.streak = None, 0

    def update(self, label: str, confidence: float, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if confidence >= self.threshold:
            if label == self.label:
                self.streak += 1
            else:
                self.label, self.streak = label, 1
        else:
            self.break_streak()
        if self.streak >= self.n:
            self.word, self.word_time = label, now
        return self.current(now)

    def current(self, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if self.word is not None and now - self.word_time <= self.hold:
            return self.word
        return None


# --------------------------------------------------------------------------- sliding window
class SlidingWindowPredictor:
    def __init__(self, model, class_names: list[str], device: str = "cpu",
                 window: int = config.SEQ_LEN, seq_len: int = config.SEQ_LEN,
                 predict_every: int = 3, conf_threshold: float = 0.6, stability: int = 3,
                 min_hand_fraction: float = 0.3, hold_seconds: float = 1.5,
                 smooth_window: int = 3):
        self.model, self.class_names, self.device = model, class_names, device
        self.feature_mode = getattr(model, "feature_mode", "raw")
        self.seq_len = seq_len
        self.window = window
        self.predict_every = predict_every
        self.min_hand_fraction = min_hand_fraction
        self.smooth_window = max(1, smooth_window)
        self.buf: deque[np.ndarray] = deque(maxlen=window)
        self._prob_buf: deque[np.ndarray] = deque(maxlen=self.smooth_window)
        self.filter = StabilityFilter(conf_threshold, stability, hold_seconds)
        self.frame_count = 0
        self.last: dict = {"status": "warming_up", "top5": [], "hand_fraction": 0.0}
        self.history: deque[str] = deque(maxlen=12)
        self._shown: str | None = None

    def configure(self, *, window: int | None = None, predict_every: int | None = None,
                  conf_threshold: float | None = None, stability: int | None = None,
                  min_hand_fraction: float | None = None, smooth_window: int | None = None) -> None:
        """Change settings on the fly (the app calls this when sidebar controls move)."""
        if window is not None and window != self.window:
            self.window = window
            self.buf = deque(self.buf, maxlen=window)
        if predict_every is not None:
            self.predict_every = max(1, predict_every)
        if conf_threshold is not None:
            self.filter.threshold = conf_threshold
        if stability is not None:
            self.filter.n = max(1, stability)
        if min_hand_fraction is not None:
            self.min_hand_fraction = min_hand_fraction
        if smooth_window is not None and max(1, smooth_window) != self.smooth_window:
            self.smooth_window = max(1, smooth_window)
            self._prob_buf = deque(self._prob_buf, maxlen=self.smooth_window)

    def clear_history(self) -> None:
        self.history.clear()
        self._shown = None

    def reset(self) -> None:
        self.buf.clear()
        self._prob_buf.clear()
        self.filter.reset()
        self.frame_count = 0
        self.last = {"status": "warming_up", "top5": [], "hand_fraction": 0.0}
        self._shown = None

    def push(self, landmarks: np.ndarray, now: float | None = None) -> dict:
        """Add one RAW (75, 3) landmark frame (from LandmarkExtractor); returns current state."""
        self.buf.append(pp.normalize(landmarks[None])[0])
        self.frame_count += 1
        if len(self.buf) == self.buf.maxlen and self.frame_count % self.predict_every == 0:
            self._predict(now)
        return self.state(now)

    def _predict(self, now: float | None) -> None:
        window = np.stack(self.buf)
        hand_frac = pp.hand_fraction(window)
        if hand_frac < self.min_hand_fraction:
            # Nobody is signing: do not let the model hallucinate a word from an idle pose.
            self.filter.break_streak()
            self._prob_buf.clear()
            self.last = {"status": "no_hands", "top5": [], "hand_fraction": hand_frac}
            return
        seq = pp.resample(window, self.seq_len)
        feats = pp.extract_features(seq, self.feature_mode)
        probs = predict_probs(self.model, feats[None], self.device)[0]
        self._prob_buf.append(probs)
        smoothed = np.mean(self._prob_buf, axis=0)
        top5 = top_k(smoothed, self.class_names)
        word = self.filter.update(top5[0][0], top5[0][1], now)
        if word is not None and word != self._shown:
            self.history.append(word)
        self._shown = word
        self.last = {"status": "ok", "top5": top5, "hand_fraction": hand_frac}

    def state(self, now: float | None = None) -> dict:
        return {
            **self.last,
            "word": self.filter.current(now),
            "streak": self.filter.streak,
            "buffer": f"{len(self.buf)}/{self.buf.maxlen}",
            "history": list(self.history),
        }


# --------------------------------------------------------------------------- CLI
def _run_webcam(args) -> None:
    import cv2
    from extract import LandmarkExtractor
    from viz import draw_landmarks

    model, names = load_inference_model(args.checkpoint)
    pred = SlidingWindowPredictor(model, names, window=args.window, predict_every=args.every,
                                  conf_threshold=args.threshold, stability=args.stability)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Try --camera 1, and close other apps using it.")
    fps, t_prev = 0.0, time.perf_counter()
    print("Press q to quit.")
    with LandmarkExtractor() as ext:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lm = ext.process(frame)                 # model sees the UN-mirrored frame (as in training)
            st = pred.push(lm)
            frame = cv2.flip(draw_landmarks(frame, lm), 1)   # mirror only for display
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            label = st["word"] or "..."
            cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(frame, f"{fps:4.1f} FPS  buf {st['buffer']}  hands {st['hand_fraction']:.0%}",
                        (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow("WLASL100 live (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Command-line inference.")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--video", default=None, help="classify one video file and print the top-5")
    ap.add_argument("--webcam", action="store_true", help="live OpenCV demo (no browser)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=int, default=config.SEQ_LEN)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--stability", type=int, default=3)
    args = ap.parse_args()

    if args.video:
        model, names = load_inference_model(args.checkpoint)
        _, top5 = predict_video(args.video, model, names)
        for name, p in top5:
            print(f"{name:20s} {p:6.1%}")
    elif args.webcam:
        _run_webcam(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
