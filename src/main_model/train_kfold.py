# src/main_model/train_kfold.py
#
# Track-level stratified k-fold cross-validation.
#
# Reuses everything from train.py/evaluate.py/model.py/temporal_dataset.py
# unchanged -- this file only adds the fold loop, fold-specific split
# remapping (via temporal_dataset.py's split_override), and cross-fold
# aggregation. It does NOT rebuild tensors per fold: the same tensor .npz
# is reused for every fold, with the split assignment remapped in memory
# via kfold_splits.py's output.
#
# Feature importance (Integrated Gradients) is deliberately SKIPPED during
# k-fold runs (per your choice) -- it's slow and its main purpose
# (understanding what the model attends to) doesn't need to be repeated
# 5x on near-identical models. Run it once separately on a model trained on
# the full dataset if you want it (see run_full_dataset_model below, or
# just call src.main_model.kfold.train directly without k-fold).
#
# Checkpoint selection within each fold is still validation-loss-based,
# exactly like the non-k-fold pipeline -- k-fold does not change per-fold
# training methodology, only how train/val/test are assigned and how
# results are aggregated at the end.

import argparse
import json
import logging
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.main_model.model import build_model
from src.main_model.evaluate import full_evaluate, evaluate_track_aggregated
from src.main_model.temporal_dataset import (
    compute_class_weights,
    make_dataloaders,
    make_split_datasets,
)

# AUDIT NOTE: the constants and helper functions below were previously
# imported from src.main_model.train (the single-split baseline trainer).
# That created a cross-folder dependency (kfold/ silently depending on
# baseline/), which defeats the point of separating the two folders. They
# are inlined here instead, kept byte-identical to baseline/train.py's
# versions. If you ever change segment_length/channel definitions, update
# BOTH copies (baseline/train.py and this file) -- there is no shared
# source of truth between the two folders by design.

import random

# channel counts per mode (matches build_temporal_tensor_dataset.py exactly)
IN_CHANNELS = {
    "static":   13,
    "movement": 17,
    "hybrid":   30,   # 13 + 17
}
PHRASE_DIM = 321   # 144 + 27 + 150

STATIC_CHANNEL_NAMES = ["pitch", "velocity", "energy"] + [f"harmonic_{i}" for i in range(10)]
MOVEMENT_CHANNEL_NAMES = [
    "delta_pitch", "abs_delta_pitch", "acceleration", "direction",
    "curvature", "local_slope", "local_slope_variance", "oscillation_rate",
    "oscillation_amplitude", "pitch_movement_energy", "gamaka_intensity",
    "melodic_motion_smoothness",
] + [f"windowed_movement_stats_{i}" for i in range(5)]
HYBRID_CHANNEL_NAMES = STATIC_CHANNEL_NAMES + MOVEMENT_CHANNEL_NAMES
PHRASE_FEATURE_NAMES = (
    [f"transition_probability_matrix_{i}" for i in range(144)]
    + [f"ngram_counts_{i}" for i in range(27)]
    + [f"contour_embed_mean_{i}" for i in range(50)]
    + [f"contour_embed_std_{i}" for i in range(50)]
    + [f"contour_embed_max_{i}" for i in range(50)]
)
FEATURE_NAMES = {
    "static": STATIC_CHANNEL_NAMES, "movement": MOVEMENT_CHANNEL_NAMES,
    "hybrid": HYBRID_CHANNEL_NAMES, "phrase": PHRASE_FEATURE_NAMES,
}

DEFAULT_CFG = dict(
    batch_size=32, lr=1e-3, weight_decay=1e-4, max_epochs=80,
    patience=12, lr_patience=5, lr_factor=0.5, min_lr=1e-6,
    dropout=0.3, num_workers=2,
)


def set_seed(seed: int, deterministic_cuda: bool = True):
    """See baseline/train.py for the tradeoff note on deterministic cudnn."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        temporal = batch.get("temporal")
        phrase   = batch.get("phrase")
        y        = batch["y"].to(device)
        if temporal is not None:
            temporal = temporal.to(device)
        if phrase is not None:
            phrase = phrase.to(device)
        optimizer.zero_grad()
        logits = model(temporal=temporal, phrase=phrase)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        temporal = batch.get("temporal")
        phrase   = batch.get("phrase")
        y        = batch["y"].to(device)
        if temporal is not None:
            temporal = temporal.to(device)
        if phrase is not None:
            phrase = phrase.to(device)
        logits = model(temporal=temporal, phrase=phrase)
        loss   = criterion(logits, y)
        total_loss += loss.item()
        correct += (logits.argmax(1) == y).sum().item()
        total   += y.size(0)
    return total_loss / len(loader), correct / total

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

TENSOR_DIR  = Path("data/processed/temporal_tensors")
RESULTS_DIR = Path("results")


def run_single_fold(
    mode: str,
    fold_idx: int,
    split_override: dict,
    cfg: dict,
    device: torch.device,
    npz_path: Path,
    out_dir: Path,
    seed: int,
    aggregate_tracks: bool,
    aggregation_method: str,
) -> dict:
    """Train + evaluate one (mode, fold) combination. Returns the segment-level
    test metrics dict (plus track-level, if requested) for aggregation."""

    scaler_t = StandardScaler() if mode != "phrase" else None
    scaler_p = StandardScaler() if mode in ("phrase", "hybrid") else None

    train_ds, val_ds, test_ds = make_split_datasets(
        npz_path, scaler_temporal=scaler_t, scaler_phrase=scaler_p,
        fit_scaler=True, split_override=split_override,
    )
    log.info(f"  [fold {fold_idx}] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError(
            f"Fold {fold_idx} mode={mode}: empty split (train={len(train_ds)}, "
            f"val={len(val_ds)}, test={len(test_ds)}). Check kfold_splits.json "
            f"and the tensor npz's track_ids for a mismatch."
        )

    train_dl, val_dl, test_dl = make_dataloaders(
        train_ds, val_ds, test_ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
    )

    data        = dict(np.load(npz_path, allow_pickle=True))
    class_names = list(data["class_names"].astype(str))
    n_classes   = len(class_names)
    y_train     = train_ds.y.numpy()

    in_ch = IN_CHANNELS.get(mode)
    p_dim = PHRASE_DIM if mode in ("phrase", "hybrid") else None
    model = build_model(mode, n_classes, in_ch, p_dim, cfg["dropout"]).to(device)

    weights   = compute_class_weights(y_train, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=cfg["lr_patience"],
                                  factor=cfg["lr_factor"], min_lr=cfg["min_lr"])

    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience_count = 0
    history = []

    for epoch in range(1, cfg["max_epochs"] + 1):
        train_loss = train_one_epoch(model, train_dl, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_dl, criterion, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(dict(epoch=epoch, train_loss=train_loss,
                            val_loss=val_loss, val_acc=val_acc, lr=current_lr))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            patience_count += 1
            if patience_count >= cfg["patience"]:
                log.info(f"  [fold {fold_idx}] Early stopping at epoch {epoch}")
                break

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if scaler_t is not None:
        with open(out_dir / "scaler_temporal.pkl", "wb") as f:
            pickle.dump(scaler_t, f)
    if scaler_p is not None:
        with open(out_dir / "scaler_phrase.pkl", "wb") as f:
            pickle.dump(scaler_p, f)

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))

    test_result = full_evaluate(
        model=model, loader=test_dl, device=device,
        class_names=class_names, output_dir=out_dir, prefix=f"cnn_{mode}_fold{fold_idx}",
    )

    fold_result = {
        "fold": fold_idx,
        "mode": mode,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "best_val_loss": best_val_loss,
        "segment_metrics": {
            k: v for k, v in test_result["metrics"].items()
            if k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
                     "precision_macro", "recall_macro", "f1_macro")
        },
    }

    if aggregate_tracks:
        track_metrics = evaluate_track_aggregated(
            y_true=test_result["y_true"], y_probs=test_result["y_probs"],
            track_ids=test_result["track_ids"], class_names=class_names,
            output_dir=out_dir, prefix=f"cnn_{mode}_fold{fold_idx}",
            method=aggregation_method,
        )
        fold_result["track_metrics"] = {
            k: v for k, v in track_metrics.items()
            if k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
                     "precision_macro", "recall_macro", "f1_macro")
        }

    return fold_result


def aggregate_fold_results(fold_results: list, metric_group: str) -> dict:
    """Mean +/- std across folds for each metric in `metric_group`
    ('segment_metrics' or 'track_metrics')."""
    keys = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
            "precision_macro", "recall_macro", "f1_macro"]
    agg = {}
    for k in keys:
        values = [
            fr[metric_group][k] for fr in fold_results
            if metric_group in fr and k in fr[metric_group]
        ]
        if not values:
            continue
        agg[k] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values_per_fold": values,
        }
    return agg


def run_kfold_for_mode(
    mode: str,
    kfold_data: dict,
    cfg: dict,
    device: torch.device,
    npz_path: Path,
    results_root: Path,
    experiment_name: str,
    seed: int,
    aggregate_tracks: bool,
    aggregation_method: str,
) -> dict:
    folds = kfold_data["folds"]
    k = kfold_data["k"]

    fold_results = []
    for fold_idx_str, split_override in folds.items():
        fold_idx = int(fold_idx_str)
        log.info(f"=== {mode} | fold {fold_idx + 1}/{k} ===")

        # Vary the weight-init seed per fold (base_seed + fold_idx) so folds
        # aren't identical runs of the same initialization -- documented,
        # not a silent choice. Data splitting itself is fixed by kfold_splits.json.
        set_seed(seed + fold_idx)

        out_dir = results_root / experiment_name / mode / f"fold_{fold_idx}"
        fold_result = run_single_fold(
            mode=mode, fold_idx=fold_idx, split_override=split_override,
            cfg=cfg, device=device, npz_path=npz_path, out_dir=out_dir,
            seed=seed + fold_idx, aggregate_tracks=aggregate_tracks,
            aggregation_method=aggregation_method,
        )
        fold_results.append(fold_result)

    summary = {
        "mode": mode,
        "k": k,
        "n_folds_completed": len(fold_results),
        "segment_metrics_summary": aggregate_fold_results(fold_results, "segment_metrics"),
    }
    if aggregate_tracks:
        summary["track_metrics_summary"] = aggregate_fold_results(fold_results, "track_metrics")

    summary_dir = results_root / experiment_name / mode
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / "kfold_summary.json", "w", encoding="utf-8") as f:
        json.dump({"fold_results": fold_results, "summary": summary}, f, indent=2)

    acc = summary["segment_metrics_summary"].get("accuracy", {})
    f1m = summary["segment_metrics_summary"].get("f1_macro", {})
    log.info(
        f"[{mode}] {k}-fold segment-level: "
        f"accuracy={acc.get('mean', float('nan')):.4f}±{acc.get('std', float('nan')):.4f}  "
        f"f1_macro={f1m.get('mean', float('nan')):.4f}±{f1m.get('std', float('nan')):.4f}"
    )
    if aggregate_tracks:
        tacc = summary["track_metrics_summary"].get("accuracy", {})
        tf1m = summary["track_metrics_summary"].get("f1_macro", {})
        log.info(
            f"[{mode}] {k}-fold track-level:   "
            f"accuracy={tacc.get('mean', float('nan')):.4f}±{tacc.get('std', float('nan')):.4f}  "
            f"f1_macro={tf1m.get('mean', float('nan')):.4f}±{tf1m.get('std', float('nan')):.4f}"
        )

    return summary


def main():
    parser = argparse.ArgumentParser(description="Track-level stratified k-fold CV training")
    parser.add_argument("--kfold_splits_json", type=Path, required=True,
                        help="Output of kfold_splits.py")
    parser.add_argument("--modes", nargs="+",
                        default=["static", "movement", "phrase", "hybrid"],
                        choices=["static", "movement", "phrase", "hybrid"])
    parser.add_argument("--segment_length", type=int, default=60)
    parser.add_argument("--overlap", type=str, default="false", choices=["true", "false"])
    parser.add_argument("--tensor_dir", type=Path, default=TENSOR_DIR)
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--aggregate_tracks", action="store_true")
    parser.add_argument("--aggregation_method", type=str, default="mean_probs",
                        choices=["mean_probs", "majority_vote", "max_confidence", "weighted_mean"])
    parser.add_argument("--batch_size",  type=int,   default=DEFAULT_CFG["batch_size"])
    parser.add_argument("--lr",          type=float, default=DEFAULT_CFG["lr"])
    parser.add_argument("--max_epochs",  type=int,   default=DEFAULT_CFG["max_epochs"])
    parser.add_argument("--patience",    type=int,   default=DEFAULT_CFG["patience"])
    parser.add_argument("--dropout",     type=float, default=DEFAULT_CFG["dropout"])
    parser.add_argument("--num_workers", type=int,   default=DEFAULT_CFG["num_workers"])
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--no_gpu",      action="store_true")
    args = parser.parse_args()

    with open(args.kfold_splits_json, "r", encoding="utf-8") as f:
        kfold_data = json.load(f)

    overlap = args.overlap.lower() == "true"
    overlap_tag = "with_overlap" if overlap else "no_overlap"

    device = torch.device("cpu" if args.no_gpu or not torch.cuda.is_available() else "cuda")
    log.info(f"Device: {device}  |  k={kfold_data['k']}  |  base seed={args.seed}")

    cfg = {
        **DEFAULT_CFG,
        "batch_size": args.batch_size, "lr": args.lr,
        "max_epochs": args.max_epochs, "patience": args.patience,
        "dropout": args.dropout, "num_workers": args.num_workers,
    }

    all_mode_summaries = {}
    for mode in args.modes:
        npz_path = args.tensor_dir / f"temporal_{mode}_{args.segment_length}sec_{overlap_tag}.npz"
        if not npz_path.exists():
            log.warning(f"Dataset not found for mode={mode}: {npz_path} — skipping")
            continue

        summary = run_kfold_for_mode(
            mode=mode, kfold_data=kfold_data, cfg=cfg, device=device,
            npz_path=npz_path, results_root=args.results_dir,
            experiment_name=args.experiment_name, seed=args.seed,
            aggregate_tracks=args.aggregate_tracks,
            aggregation_method=args.aggregation_method,
        )
        all_mode_summaries[mode] = summary

    overall_path = args.results_dir / args.experiment_name / "kfold_overall_summary.json"
    overall_path.parent.mkdir(parents=True, exist_ok=True)
    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment_name": args.experiment_name,
            "k": kfold_data["k"],
            "base_seed": args.seed,
            "kfold_splits_json": str(args.kfold_splits_json),
            "modes": all_mode_summaries,
        }, f, indent=2)

    log.info(f"[DONE] Overall k-fold summary saved to {overall_path}")


if __name__ == "__main__":
    main()
