"""Shared helpers: manifest I/O, dataset counts, seeding, device selection."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

import config

MANIFEST_COLUMNS = [
    "video_id", "gloss", "label", "split", "signer_id", "source", "url",
    "frame_start", "frame_end", "bbox", "fps", "path", "status", "reason",
]


def load_manifest(path: Path | None = None) -> pd.DataFrame:
    path = path or config.MANIFEST_PATH
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/download.py` first "
            "(or pass --kaggle-dir to point it at an existing folder of videos)."
        )
    df = pd.read_csv(path, dtype={"video_id": str, "path": str, "reason": str,
                                  "bbox": str, "url": str})
    df["path"] = df["path"].fillna("")
    df["reason"] = df["reason"].fillna("")
    return df


def save_manifest(df: pd.DataFrame, path: Path | None = None) -> None:
    path = Path(path or config.MANIFEST_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[MANIFEST_COLUMNS].to_csv(path, index=False)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Tiny dependency-free DataFrame -> GitHub Markdown table."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def landmark_path(video_id: str, landmarks_dir: Path | None = None) -> Path:
    return Path(landmarks_dir or config.LANDMARKS_DIR) / f"{video_id}.npy"


def class_names_from_manifest(df: pd.DataFrame) -> list[str]:
    """Gloss names ordered by label index."""
    m = df[["label", "gloss"]].drop_duplicates().sort_values("label")
    return m["gloss"].tolist()


def write_dataset_counts(df: pd.DataFrame, results_dir: Path | None = None,
                         verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write per-split and per-class availability tables and return them.

    Three numbers per cell:
      meta        - instances listed in the official metadata
      downloaded  - video file obtained (status == 'ok')
      usable      - landmark .npy exists (video decoded AND a body was detected)
    Only 'usable' videos can ever be used for training/evaluation.
    """
    results_dir = Path(results_dir or config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["downloaded"] = df["status"].eq("ok")
    df["usable"] = [landmark_path(v).exists() for v in df["video_id"]]

    split_rows = []
    for s in config.SPLITS:
        d = df[df["split"] == s]
        split_rows.append({
            "split": s, "meta": len(d), "downloaded": int(d["downloaded"].sum()),
            "usable": int(d["usable"].sum()),
        })
    tot = {k: sum(r[k] for r in split_rows) for k in ("meta", "downloaded", "usable")}
    split_rows.append({"split": "total", **tot})
    split_df = pd.DataFrame(split_rows)
    split_df["pct_downloaded"] = (100 * split_df["downloaded"] / split_df["meta"]).round(1)
    split_df["pct_usable"] = (100 * split_df["usable"] / split_df["meta"]).round(1)

    class_rows = []
    for (label, gloss), g in df.groupby(["label", "gloss"], sort=True):
        row = {"label": int(label), "gloss": gloss}
        for s in config.SPLITS:
            gs = g[g["split"] == s]
            row[f"{s}_meta"] = len(gs)
            row[f"{s}_downloaded"] = int(gs["downloaded"].sum())
            row[f"{s}_usable"] = int(gs["usable"].sum())
        row["total_usable"] = int(g["usable"].sum())
        class_rows.append(row)
    class_df = pd.DataFrame(class_rows)

    split_df.to_csv(results_dir / "dataset_counts_split.csv", index=False)
    class_df.to_csv(results_dir / "dataset_counts_class.csv", index=False)
    (results_dir / "dataset_counts_split.md").write_text(df_to_markdown(split_df.fillna("-")))

    if verbose:
        print("\nVideos per split (meta = in official metadata):")
        print(split_df.to_string(index=False))
        empty = class_df[class_df["total_usable"] == 0]
        thin = class_df[(class_df["train_usable"] < 5) | (class_df["test_usable"] == 0)]
        print(f"\nPer-class table: {results_dir / 'dataset_counts_class.csv'}")
        print(f"  classes with 0 usable videos: {len(empty)}")
        print(f"  classes with <5 train videos or 0 test videos: {len(thin)}")
    return split_df, class_df


def set_seed(seed: int = config.SEED) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # download.py / extract.py do not need torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto"):
    """'auto' -> CUDA if available, else CPU."""
    import torch
    if preference == "auto":
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; using CPU.")
        preference = "cpu"
    return torch.device(preference)
