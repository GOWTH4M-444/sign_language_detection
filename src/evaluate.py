"""Evaluate the baseline and the GRU on the OFFICIAL TEST split (and only there).

Both models were selected using the validation split in train.py; nothing here changes
a model. Every number printed or saved is computed from the test predictions.

Outputs (results/):
    metrics.md                  the same table as Markdown, ready to paste into the README
    metrics.csv                 baseline vs GRU: top-1, top-5, macro F1 (+95% bootstrap CI for top-1)
    per_class_metrics.csv       per-class precision / recall / support for both models
    confusion_matrix.png        GRU (row-normalised); confusion_matrix_baseline.png for the baseline
    top_confused_pairs.csv      10 most confused sign pairs per model
    eval_info.json              what was evaluated (checkpoint epoch, counts, seed)

Usage:
    python src/evaluate.py
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
import utils  # noqa: E402
from dataset import LandmarkDataset  # noqa: E402
from models import baseline_predict_proba, load_gru_checkpoint  # noqa: E402

N_BOOT = 2000


def topk_acc(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean())


def bootstrap_ci(correct: np.ndarray, seed: int = config.SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(N_BOOT, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    present = np.unique(y)  # macro F1 only over classes that exist in the test set
    lo, hi = bootstrap_ci((pred == y).astype(float))
    return {
        "n_test": int(len(y)),
        "n_classes_in_test": int(len(present)),
        "top1": float((pred == y).mean()),
        "top1_ci95_low": lo, "top1_ci95_high": hi,
        "top5": topk_acc(probs, y, 5),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
    }


def top_confused_pairs(cm: np.ndarray, names: list[str], k: int = 10) -> pd.DataFrame:
    """Unordered pairs {a, b} ranked by (a predicted as b) + (b predicted as a)."""
    rows = []
    n = cm.shape[0]
    for a in range(n):
        for b in range(a + 1, n):
            total = int(cm[a, b] + cm[b, a])
            if total > 0:
                rows.append({"sign_a": names[a], "sign_b": names[b],
                             "a_predicted_as_b": int(cm[a, b]), "b_predicted_as_a": int(cm[b, a]),
                             "total_confusions": total})
    df = pd.DataFrame(rows, columns=["sign_a", "sign_b", "a_predicted_as_b", "b_predicted_as_a", "total_confusions"])
    df = df.sort_values("total_confusions", ascending=False).head(k).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


def plot_confusion(cm: np.ndarray, names: list[str], title: str, path) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=5)
    ax.set_yticklabels(names, fontsize=5)
    ax.set(xlabel="Predicted sign", ylabel="True sign", title=title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="fraction of true-class clips")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def gru_probs(model, X: np.ndarray, device) -> np.ndarray:
    out = []
    for i in range(0, len(X), 128):
        xb = torch.from_numpy(X[i:i + 128]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    utils.set_seed(config.SEED)
    device = utils.get_device("auto")
    manifest = utils.load_manifest()

    gru, _, ckpt = load_gru_checkpoint(config.CHECKPOINT_DIR / "gru_best.pt", device)
    gru_mode = ckpt.get("feature_mode", "raw")
    gru_label = ckpt.get("model_label") or f"GRU ({ckpt['model_cfg']['layers']}x{ckpt['model_cfg']['hidden']})"

    baseline = joblib.load(config.CHECKPOINT_DIR / "baseline.joblib")
    base_in = getattr(baseline.named_steps["scale"], "n_features_in_", config.FEATURE_DIM)
    base_mode = "rich" if base_in == config.RICH_FEATURE_DIM else "raw"

    test_ds = LandmarkDataset("test", augment=False, manifest=manifest, feature_mode=gru_mode)
    X_gru, y = test_ds.features(feature_mode=gru_mode)
    X_base, _ = test_ds.features(feature_mode=base_mode)
    names = test_ds.class_names
    print(f"TEST split: {len(y)} clips, {len(np.unique(y))} distinct signs")

    probs = {"Baseline (mean landmarks + LogReg)": baseline_predict_proba(baseline, X_base, len(names)),
             gru_label: gru_probs(gru, X_gru, device)}

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows, per_class, pair_rows = [], pd.DataFrame({"label": range(len(names)), "gloss": names}), []
    for (model_name, p), tag in zip(probs.items(), ["baseline", "gru"]):
        metric_rows.append({"model": model_name, **compute_metrics(p, y)})
        pred = p.argmax(1)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y, pred, labels=range(len(names)), zero_division=0)
        per_class[f"{tag}_precision"], per_class[f"{tag}_recall"], per_class[f"{tag}_f1"] = prec, rec, f1
        if tag == "gru":
            per_class.insert(2, "support", sup)
        cm = confusion_matrix(y, pred, labels=range(len(names)))
        if tag == "gru":
            row_sums = cm.sum(axis=1, keepdims=True)
            rates = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
            nz_i, nz_j = np.nonzero(cm)
            cells_df = pd.DataFrame({
                "true_gloss": [names[i] for i in nz_i],
                "pred_gloss": [names[j] for j in nz_j],
                "count": [int(cm[i, j]) for i, j in zip(nz_i, nz_j)],
                "rate": [float(rates[i, j]) for i, j in zip(nz_i, nz_j)],
            })
            cells_df.to_csv(config.RESULTS_DIR / "confusion_cells.csv", index=False)
        suffix = "" if tag == "gru" else "_baseline"
        plot_confusion(cm, names, f"Confusion matrix - {model_name} (test split, row-normalised)",
                       config.RESULTS_DIR / f"confusion_matrix{suffix}.png")
        pairs = top_confused_pairs(cm, names)
        pairs.insert(0, "model", model_name)
        pair_rows.append((model_name, pairs))

    metrics = pd.DataFrame(metric_rows)
    metrics.round(6).to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    per_class.to_csv(config.RESULTS_DIR / "per_class_metrics.csv", index=False)
    pd.concat([df for _, df in pair_rows]).to_csv(config.RESULTS_DIR / "top_confused_pairs.csv", index=False)
    (config.RESULTS_DIR / "eval_info.json").write_text(json.dumps({
        "split": "test", "n_test": int(len(y)), "gru_best_epoch": ckpt["best_epoch"],
        "gru_best_val_top1": ckpt["best_val_acc"], "seed": ckpt["seed"],
        "model_label": gru_label, "feature_mode": gru_mode,
    }, indent=2))

    show = metrics.copy()
    for c in ["top1", "top1_ci95_low", "top1_ci95_high", "top5", "macro_f1"]:
        show[c] = (100 * show[c]).round(2)
    readme = pd.DataFrame({
        "Model": metrics["model"], "Test clips": metrics["n_test"],
        "Top-1 (%)": (100 * metrics["top1"]).round(1),
        "Top-1 95% CI (%)": [f"{100 * a:.1f}-{100 * b:.1f}" for a, b in
                             zip(metrics["top1_ci95_low"], metrics["top1_ci95_high"])],
        "Top-5 (%)": (100 * metrics["top5"]).round(1),
        "Macro F1 (%)": (100 * metrics["macro_f1"]).round(1),
    })
    (config.RESULTS_DIR / "metrics.md").write_text(utils.df_to_markdown(readme))

    print("\n=== TEST RESULTS (percent) ===")
    print(show.to_string(index=False))
    print("\nTop-1 CI is a 95% bootstrap interval over test clips; with a small test set it is wide.")
    for model_name, df in pair_rows:
        print(f"\n10 most confused sign pairs - {model_name}")
        print(df.drop(columns="model").to_string(index=False) if len(df) else "  (no misclassifications)")
    print(f"\nSaved to {config.RESULTS_DIR}/ (metrics.csv, metrics.md [paste into README], "
          "per_class_metrics.csv, confusion_matrix*.png, top_confused_pairs.csv)")


if __name__ == "__main__":
    main()
