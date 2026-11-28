"""PyTorch Dataset over cached landmarks, using the OFFICIAL WLASL train/val/test split.

Only videos that were downloaded AND have a landmark file are included. The split of each
video comes straight from the WLASL metadata (manifest column `split`); nothing is shuffled
across splits.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

import config
import preprocess as pp
import utils


class LandmarkDataset(Dataset):
    def __init__(self, split: str, augment: bool = False, seed: int = config.SEED,
                 p_mirror: float = 0.5, seq_len: int = config.SEQ_LEN, manifest=None,
                 feature_mode: str = "raw"):
        if split not in config.SPLITS:
            raise ValueError(f"split must be one of {config.SPLITS}")
        pp.feature_dim(feature_mode)  # validate eagerly
        manifest = utils.load_manifest() if manifest is None else manifest
        self.class_names = utils.class_names_from_manifest(manifest)
        rows = manifest[manifest["split"] == split]
        rows = rows[[utils.landmark_path(v).exists() for v in rows["video_id"]]]
        if rows.empty:
            raise RuntimeError(
                f"No landmark files found for split '{split}'. Run `python src/extract.py` "
                "(and check results/dataset_counts_split.csv)."
            )
        self.split, self.augment, self.p_mirror = split, augment, p_mirror
        self.feature_mode = feature_mode
        self.video_ids = rows["video_id"].tolist()
        self.y = rows["label"].to_numpy(dtype=np.int64)
        # Normalize + resample once; augmentation is applied on the fly in __getitem__.
        self.X = np.stack([
            pp.preprocess_clip(np.load(utils.landmark_path(v)), seq_len) for v in self.video_ids
        ]).astype(np.float32)                                    # (N, 32, 75, 3)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            x = pp.augment(x, self.rng, p_mirror=self.p_mirror)
        feats = pp.extract_features(x, self.feature_mode)
        return torch.from_numpy(np.ascontiguousarray(feats)), int(self.y[i])

    def features(self, feature_mode: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Un-augmented (N, T, D) features and labels, for the baseline / evaluation."""
        mode = self.feature_mode if feature_mode is None else feature_mode
        X_feat = np.stack([pp.extract_features(x, mode) for x in self.X]).astype(np.float32)
        return X_feat, self.y

    def class_weights(self, num_classes: int | None = None, power: float = 0.5) -> torch.Tensor:
        """Inverse-frequency class weights (softened by `power`), safe for absent classes."""
        n_cls = num_classes or len(self.class_names)
        counts = np.bincount(self.y, minlength=n_cls).astype(np.float32)
        weights = np.ones(n_cls, dtype=np.float32)
        present = counts > 0
        if np.any(present):
            raw = np.power(counts[present], -power)
            weights[present] = raw / raw.mean()
        return torch.from_numpy(weights)
