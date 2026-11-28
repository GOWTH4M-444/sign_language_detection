"""Train the baseline and the GRU.

The TRAIN split is used for fitting and the VAL split for early stopping / model
selection / baseline regularization. The TEST split is never loaded in this file.

Outputs:
    checkpoints/gru_best.pt          best GRU (highest val top-1)
    checkpoints/baseline.joblib      best baseline (C chosen on val)
    results/training_log.csv         per-epoch train/val loss and accuracy
    results/training_curves.png
    results/train_summary.json, results/baseline_val.json

Usage:
    python src/train.py                      # baseline + GRU
    python src/train.py --model gru --epochs 100 --patience 15
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
import preprocess as pp  # noqa: E402
import utils  # noqa: E402
from dataset import LandmarkDataset  # noqa: E402
from models import GRUClassifier, baseline_features, build_baseline  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["both", "gru", "baseline"], default="both")
    ap.add_argument("--feature-mode", choices=["rich", "raw"], default="rich",
                    help="rich = upper body + wrist-relative hands + masked velocity + visibility flags")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20, help="early stopping on val top-1")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pooling", choices=["attn", "mean_max", "last"], default="attn")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True,
                    help="use softened inverse-frequency class weights in CrossEntropyLoss")
    ap.add_argument("--scheduler", choices=["plateau", "cosine"], default="plateau")
    ap.add_argument("--p-mirror", type=float, default=0.5, help="probability of mirroring a training clip")
    ap.add_argument("--lr-patience", type=int, default=6, help="epochs without val gain before LR is halved")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    return ap.parse_args()


# --------------------------------------------------------------------------- baseline
def train_baseline(train_ds, val_ds, seed: int, Cs=(0.01, 0.1, 1.0, 10.0)) -> dict:
    Xtr, ytr = train_ds.features()
    Xva, yva = val_ds.features()
    best = None
    for C in Cs:
        model = build_baseline(C, seed).fit(baseline_features(Xtr), ytr)
        acc = float((model.predict(baseline_features(Xva)) == yva).mean())
        print(f"  baseline C={C:<5} val top-1 = {acc:.4f}")
        if best is None or acc > best["val_top1"]:
            best = {"C": C, "val_top1": acc, "model": model}
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], config.CHECKPOINT_DIR / "baseline.joblib")
    info = {
        "C": best["C"], "val_top1": best["val_top1"], "n_train": len(ytr), "n_val": len(yva),
        "feature_mode": getattr(train_ds, "feature_mode", "raw"),
    }
    (config.RESULTS_DIR / "baseline_val.json").write_text(json.dumps(info, indent=2))
    print(f"Baseline: chose C={best['C']} (val top-1 {best['val_top1']:.4f}) -> checkpoints/baseline.joblib")
    return info


# --------------------------------------------------------------------------- GRU
def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


def plot_curves(log: pd.DataFrame, best_epoch: int, path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(log["epoch"], log["train_loss"], label="train")
    ax[0].plot(log["epoch"], log["val_loss"], label="val")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(log["epoch"], log["train_acc"], label="train (augmented)")
    ax[1].plot(log["epoch"], log["val_acc"], label="val")
    ax[1].set(title="Top-1 accuracy", xlabel="epoch")
    for a in ax:
        a.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _model_label(args) -> str:
    prefix = "BiGRU" if args.bidirectional else "GRU"
    pool = {"attn": "+Attn", "mean_max": "+MeanMax", "last": ""}[args.pooling]
    return f"{prefix}{pool} ({args.layers}x{args.hidden})"


def train_gru(args, train_ds, val_ds, device) -> dict:
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    input_dim = pp.feature_dim(args.feature_mode)
    num_classes = len(train_ds.class_names) or config.NUM_CLASSES
    model = GRUClassifier(
        input_dim=input_dim, hidden=args.hidden, layers=args.layers, dropout=args.dropout,
        num_classes=num_classes, bidirectional=args.bidirectional, pooling=args.pooling,
    ).to(device)
    model_label = _model_label(args)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=args.lr_patience)
    weights = train_ds.class_weights(num_classes=num_classes).to(device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    print(f"{model_label}: {n_params:,} parameters | features={args.feature_mode} ({input_dim}d) | "
          f"device={device} | train={len(train_ds)} val={len(val_ds)} clips")

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.CHECKPOINT_DIR / "gru_best.pt"
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    rows, bad, t0 = [], 0, time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, device, criterion)
        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(va_acc)
        lr = optimizer.param_groups[0]["lr"]
        rows.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_acc": va_acc, "lr": lr})
        pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "training_log.csv", index=False)

        improved = va_acc > best["val_acc"] or (va_acc == best["val_acc"] and va_loss < best["val_loss"])
        if improved:
            strictly_better = va_acc > best["val_acc"]
            best = {"val_acc": va_acc, "val_loss": va_loss, "epoch": epoch}
            torch.save({
                "model_state": model.state_dict(), "model_cfg": model.cfg,
                "model_label": model_label, "feature_mode": args.feature_mode,
                "class_names": train_ds.class_names, "seed": args.seed,
                "best_epoch": epoch, "best_val_acc": va_acc, "args": vars(args),
                "seq_len": config.SEQ_LEN,
            }, ckpt_path)
            bad = 0 if strictly_better else bad + 1
        else:
            bad += 1
        flag = " *" if improved else ""
        print(f"epoch {epoch:3d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} | lr {lr:.1e}{flag}")
        if bad >= args.patience:
            print(f"Early stopping: no val top-1 gain for {args.patience} epochs.")
            break

    log = pd.DataFrame(rows)
    plot_curves(log, best["epoch"], config.RESULTS_DIR / "training_curves.png")
    info = {"best_epoch": best["epoch"], "best_val_top1": best["val_acc"], "epochs_run": len(rows),
            "n_train": len(train_ds), "n_val": len(val_ds), "device": str(device),
            "seed": args.seed, "n_params": n_params, "model_label": model_label,
            "feature_mode": args.feature_mode, "minutes": round((time.time() - t0) / 60, 2)}
    (config.RESULTS_DIR / "train_summary.json").write_text(json.dumps(info, indent=2))
    print(f"Best val top-1 {best['val_acc']:.4f} at epoch {best['epoch']} -> {ckpt_path}")
    return info


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    utils.set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = utils.get_device(args.device)

    manifest = utils.load_manifest()
    train_ds = LandmarkDataset("train", augment=True, seed=args.seed, p_mirror=args.p_mirror,
                               manifest=manifest, feature_mode=args.feature_mode)
    val_ds = LandmarkDataset("val", augment=False, manifest=manifest, feature_mode=args.feature_mode)
    if len(val_ds) < 50:
        print(f"[warn] only {len(val_ds)} validation clips: early stopping will be noisy.")

    if args.model in ("both", "baseline"):
        print("\n== Baseline: mean landmarks -> logistic regression ==")
        train_baseline(train_ds, val_ds, args.seed)
    if args.model in ("both", "gru"):
        print(f"\n== {_model_label(args)} ==")
        train_gru(args, train_ds, val_ds, device)
    print("\nNext: python src/evaluate.py   (the first and only time the TEST split is used)")


if __name__ == "__main__":
    main()
