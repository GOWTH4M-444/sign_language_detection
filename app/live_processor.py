"""Video processor for the live-webcam tab (streamlit-webrtc).

`recv()` runs in a background thread for every webcam frame:
    frame -> MediaPipe landmarks -> SlidingWindowPredictor -> annotated frame.
The Streamlit script thread reads `get_snapshot()` to show the word, top-5 and FPS next to the
video, and pushes sidebar settings in through `update_settings()`.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract import LandmarkExtractor  # noqa: E402
from infer import SlidingWindowPredictor  # noqa: E402
from viz import draw_landmarks  # noqa: E402


class SignProcessor(VideoProcessorBase):
    def __init__(self, model, class_names, settings: dict | None = None):
        super().__init__()
        self.extractor = LandmarkExtractor()          # same MediaPipe settings as training
        self.predictor = SlidingWindowPredictor(model, class_names)
        self.lock = threading.Lock()
        self.mirror_view = True
        self.show_landmarks = True
        self.fps = 0.0
        self._t_prev: float | None = None
        self.snapshot: dict = {**self.predictor.state(), "fps": 0.0}
        if settings:
            self.update_settings(**settings)

    # -- called from the Streamlit script thread --------------------------------------------
    def update_settings(self, conf_threshold=None, stability=None, predict_every=None,
                        window=None, min_hand_fraction=None, mirror_view=None,
                        show_landmarks=None, smooth_window=None) -> None:
        with self.lock:
            self.predictor.configure(window=window, predict_every=predict_every,
                                     conf_threshold=conf_threshold, stability=stability,
                                     min_hand_fraction=min_hand_fraction,
                                     smooth_window=smooth_window)
            if mirror_view is not None:
                self.mirror_view = mirror_view
            if show_landmarks is not None:
                self.show_landmarks = show_landmarks

    def clear_history(self) -> None:
        with self.lock:
            self.predictor.clear_history()
            self.snapshot = {**self.predictor.state(), "fps": self.fps}

    def get_snapshot(self) -> dict:
        with self.lock:
            return dict(self.snapshot)

    # -- called from the WebRTC thread -----------------------------------------------------
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = np.ascontiguousarray(frame.to_ndarray(format="bgr24"))
        now = time.perf_counter()
        if self._t_prev is not None:
            inst = 1.0 / max(now - self._t_prev, 1e-6)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._t_prev = now

        lm = self.extractor.process(img)              # the model always sees the un-mirrored frame
        with self.lock:
            state = self.predictor.push(lm)
            self.snapshot = {**state, "fps": self.fps}
            mirror = self.mirror_view
            show_lm = self.show_landmarks

        if show_lm:
            img = draw_landmarks(img, lm)
        if mirror:                                     # selfie view for the human only
            img = cv2.flip(img, 1)
        h, w = img.shape[:2]
        word = state["word"] or ("..." if state["status"] == "ok" else
                                 ("no hands" if state["status"] == "no_hands" else "warming up"))
        color = (212, 182, 6) if state["word"] else (200, 200, 220)
        cv2.rectangle(img, (8, 8), (min(w - 8, 22 + 24 * max(len(word), 4)), 54), (20, 14, 42), -1)
        cv2.putText(img, word, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.15, color, 2, cv2.LINE_AA)
        cv2.rectangle(img, (8, h - 32), (118, h - 6), (20, 14, 42), -1)
        cv2.putText(img, f"{self.fps:4.1f} FPS", (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (245, 243, 255), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def on_ended(self) -> None:
        self.extractor.close()
