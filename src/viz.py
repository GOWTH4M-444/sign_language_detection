"""Drawing helpers for landmark overlays (used by the Streamlit app and the OpenCV demo)."""
from __future__ import annotations

import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

import config

_POSE_COLOR = (212, 182, 6)       # BGR: vibrant cyan (#06B6D4)
_LEFT_COLOR = (237, 58, 124)      # BGR: electric violet (#7C3AED)
_RIGHT_COLOR = (160, 89, 240)     # BGR: bright pink (#F059A0)
_UPPER_BODY_MAX_INDEX = 24        # skip legs/feet: they are almost never in frame


@lru_cache(maxsize=1)
def _connections():
    import mediapipe as mp
    h = mp.solutions.holistic
    pose = [(a, b) for a, b in h.POSE_CONNECTIONS if a <= _UPPER_BODY_MAX_INDEX and b <= _UPPER_BODY_MAX_INDEX]
    return pose, list(h.HAND_CONNECTIONS)


def draw_landmarks(img_bgr: np.ndarray, lm: np.ndarray) -> np.ndarray:
    """Draw one frame's raw (75, 3) landmarks (as returned by LandmarkExtractor) onto img_bgr.

    LandmarkExtractor stores x multiplied by width/height, so pixel x = x * H and pixel y = y * H.
    """
    h = img_bgr.shape[0]
    pts = np.stack([lm[:, 0] * h, lm[:, 1] * h], axis=1).astype(int)
    present = np.any(lm != 0, axis=1)
    pose_conn, hand_conn = _connections()

    def draw(conn, offset, indices, color, radius):
        for a, b in conn:
            if present[offset + a] and present[offset + b]:
                cv2.line(img_bgr, tuple(pts[offset + a]), tuple(pts[offset + b]), color, 2, cv2.LINE_AA)
        for i in indices:
            if present[i]:
                cv2.circle(img_bgr, tuple(pts[i]), radius, color, -1, cv2.LINE_AA)

    draw(pose_conn, 0, range(0, _UPPER_BODY_MAX_INDEX + 1), _POSE_COLOR, 3)
    draw(hand_conn, config.N_POSE, range(config.LEFT_HAND_SLICE.start, config.LEFT_HAND_SLICE.stop), _LEFT_COLOR, 2)
    draw(hand_conn, config.N_POSE + config.N_HAND,
         range(config.RIGHT_HAND_SLICE.start, config.RIGHT_HAND_SLICE.stop), _RIGHT_COLOR, 2)
    return img_bgr


def render_overlay_gif(video_path: str, landmarks: np.ndarray, max_frames: int = 48,
                       width: int = 400, fps: int = 10,
                       frame_start: int = 1, frame_end: int = -1) -> bytes:
    """Animated GIF (bytes) of the video with landmarks drawn, for display in Streamlit.

    `landmarks` corresponds to frames [frame_start, frame_end] (1-indexed, inclusive) of the video.
    """
    n = len(landmarks)
    if n == 0:
        raise RuntimeError("No landmark frames to render.")
    keep = set(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int).tolist())
    start0 = max(int(frame_start) - 1, 0)
    end0 = None if frame_end is None or int(frame_end) < 0 else int(frame_end)

    def _read_frames(s0: int, e0: int | None):
        frames = []
        cap = cv2.VideoCapture(str(video_path))
        vid_idx, rel_idx = 0, 0
        try:
            while rel_idx < n and (e0 is None or vid_idx < e0):
                if vid_idx < s0:
                    if not cap.grab():
                        break
                    vid_idx += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                if rel_idx in keep:
                    h0, w0 = frame.shape[:2]
                    if max(h0, w0) > config.MAX_FRAME_SIDE:   # same downscale as extraction
                        s = config.MAX_FRAME_SIDE / max(h0, w0)
                        frame = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
                    frame = draw_landmarks(frame, landmarks[rel_idx])
                    h, w = frame.shape[:2]
                    frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                vid_idx += 1
                rel_idx += 1
        finally:
            cap.release()
        return frames

    frames = _read_frames(start0, end0)
    if not frames and (start0 > 0 or end0 is not None):
        frames = _read_frames(0, None)
    if not frames:
        raise RuntimeError("Could not read any frames to render the overlay.")
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    return buf.getvalue()


def render_landmarks_gif(landmarks: np.ndarray, max_frames: int = 48, size: int = 380,
                         fps: int = 10, bg_bgr: tuple[int, int, int] = (24, 17, 46)) -> bytes:
    """Render an animated skeleton GIF directly from a (T, 75, 3) landmark array."""
    import preprocess as pp

    norm = pp.normalize(landmarks)
    n = len(norm)
    if n == 0:
        raise RuntimeError("No landmark frames to render.")
    indices = np.linspace(0, n - 1, min(n, max_frames)).round().astype(int)
    frames = []
    for idx in indices:
        canvas = np.full((size, size, 3), bg_bgr, dtype=np.uint8)
        lm = norm[idx].copy()
        present = np.any(lm != 0, axis=1)
        lm[present, 0] = 0.5 + 0.16 * lm[present, 0]
        lm[present, 1] = 0.42 + 0.16 * lm[present, 1]
        draw_landmarks(canvas, lm)
        frames.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    return buf.getvalue()
