"""Baseline (mean landmarks -> logistic regression) and the main 2-layer GRU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config


# --------------------------------------------------------------------------- baseline
def baseline_features(X: np.ndarray) -> np.ndarray:
    """(N, T, D) -> (N, D): temporal mean ignoring all-zero missing-detection frames."""
    nonzero = np.any(X != 0, axis=2, keepdims=True)
    counts = np.maximum(nonzero.sum(axis=1), 1)
    return (X * nonzero).sum(axis=1) / counts


def build_baseline(C: float = 1.0, seed: int = config.SEED) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=3000, random_state=seed)),
    ])


def baseline_predict_proba(model: Pipeline, X: np.ndarray, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """predict_proba as a full (N, num_classes) matrix.

    scikit-learn only returns columns for classes seen in training; classes with no
    available training video get probability 0 here, so top-k stays well defined.
    """
    p = model.predict_proba(baseline_features(X))
    full = np.zeros((len(X), num_classes), dtype=np.float64)
    full[:, model.named_steps["clf"].classes_] = p
    return full


# --------------------------------------------------------------------------- GRU
class GRUClassifier(nn.Module):
    """Multi-layer GRU (uni- or bi-directional) with configurable temporal pooling."""

    def __init__(self, input_dim: int = config.FEATURE_DIM, hidden: int = 256, layers: int = 2,
                 dropout: float = 0.3, num_classes: int = config.NUM_CLASSES,
                 bidirectional: bool = False, pooling: str = "last"):
        super().__init__()
        if pooling not in ("last", "attn", "mean_max"):
            raise ValueError(f"Unsupported pooling: {pooling!r}")
        self.cfg = dict(
            input_dim=input_dim, hidden=hidden, layers=layers, dropout=dropout,
            num_classes=num_classes, bidirectional=bidirectional, pooling=pooling,
        )
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional,
        )
        feat_dim = hidden * (2 if bidirectional else 1)
        if pooling == "attn":
            self.norm = nn.LayerNorm(feat_dim)
            self.attn = nn.Sequential(
                nn.Linear(feat_dim, max(16, feat_dim // 2)),
                nn.Tanh(),
                nn.Linear(max(16, feat_dim // 2), 1),
            )
            head_in = feat_dim
        elif pooling == "mean_max":
            self.norm = nn.LayerNorm(feat_dim * 2)
            self.attn = None
            head_in = feat_dim * 2
        else:
            self.norm = None
            self.attn = None
            head_in = feat_dim
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(head_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, T, input_dim)
        out, _ = self.gru(x)
        pooling = self.cfg["pooling"]
        if pooling == "attn":
            h = self.norm(out)
            weights = torch.softmax(self.attn(h), dim=1)
            pooled = (weights * h).sum(dim=1)
        elif pooling == "mean_max":
            mean_p = out.mean(dim=1)
            max_p = out.max(dim=1).values
            pooled = self.norm(torch.cat([mean_p, max_p], dim=1))
        else:
            pooled = out[:, -1]
        return self.head(self.drop(pooled))


def load_gru_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Returns (model in eval mode, class_names, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GRUClassifier(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["class_names"], ckpt
